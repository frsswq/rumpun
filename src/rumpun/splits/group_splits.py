"""Deterministic group-level and crosswalk-aligned splitters with leakage checks."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import polars as pl

VALID_SPLITS = ("train", "val", "test")
_WS_RE = re.compile(r"\s+")


def normalize_text(value: str | None) -> str:
    """Normalize text for global deduplication and cross-split leakage checks."""
    if not value:
        return ""
    return _WS_RE.sub(" ", value.strip().lower())


def _split_targets(total: int, train_frac: float, val_frac: float) -> dict[str, float]:
    test_frac = 1.0 - train_frac - val_frac
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and 0.0 < test_frac < 1.0):
        raise ValueError("train_frac, val_frac, and implied test_frac must each be in (0, 1)")
    return {
        "train": total * train_frac,
        "val": total * val_frac,
        "test": total * test_frac,
    }


def assign_group_splits(
    df: pl.DataFrame,
    id_col: str,
    group_col: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    split_col: str = "split",
) -> pl.DataFrame:
    """Assign entire groups to train/val/test deterministically without group overlap."""
    if df.is_empty():
        raise ValueError("Cannot split an empty DataFrame")
    if df[id_col].n_unique() != df.height:
        raise ValueError(f"Column {id_col!r} must be unique before splitting")
    if df[group_col].null_count() > 0:
        raise ValueError(f"Column {group_col!r} contains null values")

    group_counts = (
        df.group_by(group_col).agg(pl.len().alias("n_rows")).sort(group_col).iter_rows(named=True)
    )
    groups = [(str(row[group_col]), int(row["n_rows"])) for row in group_counts]
    if len(groups) < 3:
        raise ValueError("Need at least 3 distinct groups to produce train, val, and test splits")

    rng = random.Random(seed)
    # Shuffle deterministically first, then place larger groups with balanced fill ratios.
    rng.shuffle(groups)
    groups.sort(key=lambda item: item[1], reverse=True)

    targets = _split_targets(df.height, train_frac=train_frac, val_frac=val_frac)
    counts = {"train": 0, "val": 0, "test": 0}
    assignment: dict[str, str] = {}

    for group_id, size in groups:
        # Ensure every split gets at least one group before purely ratio-based placement.
        empty_splits = [s for s in VALID_SPLITS if counts[s] == 0]
        if empty_splits:
            chosen = max(empty_splits, key=lambda s: targets[s])
        else:
            chosen = min(
                VALID_SPLITS,
                key=lambda s: ((counts[s] + size) / targets[s], counts[s] / targets[s], s),
            )
        assignment[group_id] = chosen
        counts[chosen] += size

    map_df = pl.DataFrame(
        {
            group_col: list(assignment.keys()),
            split_col: list(assignment.values()),
        }
    )
    return df.with_columns(pl.col(group_col).cast(pl.String)).join(map_df, on=group_col, how="left")


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


@dataclass(frozen=True)
class CrosswalkSplitResult:
    """Joint split assignments and connected-component diagnostics across ESCO and O*NET."""

    esco_splits: pl.DataFrame
    onet_splits: pl.DataFrame
    diagnostics: dict[str, Any]


def assign_crosswalk_aligned_splits(
    esco_df: pl.DataFrame,
    onet_df: pl.DataFrame,
    crosswalk_df: pl.DataFrame,
    esco_id_col: str = "esco_uri",
    esco_group_col: str = "isco_minor_group",
    onet_id_col: str = "onetsoc_code",
    onet_group_col: str = "onet_broad_group",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    max_component_fraction: float = 0.40,
) -> CrosswalkSplitResult:
    """Split ESCO and O*NET jointly while inspecting crosswalk connected components.

    If crosswalk transitive closure stays fragmented (largest component <= max_component_fraction),
    entire connected components of (ESCO minor group, O*NET broad group) are assigned together so
    zero crosswalk edges cross split boundaries.
    If transitive closure creates a giant component (> max_component_fraction), fall back to
    independent group splits and report the exact cross-split edge count so callers can filter
    cross-boundary edges explicitly.
    """
    uf = _UnionFind()

    esco_uri_to_group: dict[str, str] = {}
    for row in esco_df.select([esco_id_col, esco_group_col]).iter_rows(named=True):
        grp = f"esco:{row[esco_group_col]}"
        esco_uri_to_group[str(row[esco_id_col])] = grp
        uf.find(grp)

    onet_code_to_group: dict[str, str] = {}
    for row in onet_df.select([onet_id_col, onet_group_col]).iter_rows(named=True):
        grp = f"onet:{row[onet_group_col]}"
        onet_code_to_group[str(row[onet_id_col])] = grp
        uf.find(grp)

    matched_edges = 0
    for row in crosswalk_df.select([esco_id_col, onet_id_col]).iter_rows(named=True):
        e_grp = esco_uri_to_group.get(str(row[esco_id_col]))
        o_grp = onet_code_to_group.get(str(row[onet_id_col]))
        if e_grp is not None and o_grp is not None:
            uf.union(e_grp, o_grp)
            matched_edges += 1

    comp_esco_counts: dict[str, int] = defaultdict(int)
    comp_onet_counts: dict[str, int] = defaultdict(int)
    for grp in esco_uri_to_group.values():
        comp_esco_counts[uf.find(grp)] += 1
    for grp in onet_code_to_group.values():
        comp_onet_counts[uf.find(grp)] += 1

    all_roots = sorted(set(comp_esco_counts) | set(comp_onet_counts))
    total_occ = esco_df.height + onet_df.height
    largest_esco_frac = max(comp_esco_counts.values(), default=0) / max(esco_df.height, 1)
    largest_onet_frac = max(comp_onet_counts.values(), default=0) / max(onet_df.height, 1)
    largest_total_frac = max(
        (comp_esco_counts[r] + comp_onet_counts[r] for r in all_roots),
        default=0,
    ) / max(total_occ, 1)

    can_use_components = (
        len(all_roots) >= 3
        and largest_esco_frac <= max_component_fraction
        and largest_onet_frac <= max_component_fraction
    )

    if can_use_components:
        strategy = "connected_components_zero_cross_edges"
        esco_with_comp = esco_df.with_columns(
            pl.col(esco_group_col)
            .cast(pl.String)
            .map_elements(lambda g: uf.find(f"esco:{g}"), return_dtype=pl.String)
            .alias("joint_component")
        )
        onet_with_comp = onet_df.with_columns(
            pl.col(onet_group_col)
            .cast(pl.String)
            .map_elements(lambda g: uf.find(f"onet:{g}"), return_dtype=pl.String)
            .alias("joint_component")
        )
        comp_items = [(root, comp_esco_counts[root], comp_onet_counts[root]) for root in all_roots]
        rng = random.Random(seed)
        rng.shuffle(comp_items)
        comp_items.sort(key=lambda item: item[1] + item[2], reverse=True)

        esco_targets = _split_targets(esco_df.height, train_frac=train_frac, val_frac=val_frac)
        onet_targets = _split_targets(onet_df.height, train_frac=train_frac, val_frac=val_frac)
        esco_counts = {"train": 0, "val": 0, "test": 0}
        onet_counts = {"train": 0, "val": 0, "test": 0}
        comp_assignment: dict[str, str] = {}

        for root, e_size, o_size in comp_items:
            needs_esco = [s for s in VALID_SPLITS if esco_counts[s] == 0] if e_size > 0 else []
            needs_onet = [s for s in VALID_SPLITS if onet_counts[s] == 0] if o_size > 0 else []
            needs_both = [s for s in needs_esco if s in needs_onet]
            if needs_both:
                chosen = max(needs_both, key=lambda s: esco_targets[s] + onet_targets[s])
            elif needs_esco:
                chosen = max(needs_esco, key=lambda s: esco_targets[s])
            elif needs_onet:
                chosen = max(needs_onet, key=lambda s: onet_targets[s])
            else:
                chosen = min(
                    VALID_SPLITS,
                    key=lambda s: (
                        max(
                            (esco_counts[s] + e_size) / esco_targets[s],
                            (onet_counts[s] + o_size) / onet_targets[s],
                        ),
                        (esco_counts[s] + onet_counts[s]) / (esco_targets[s] + onet_targets[s]),
                        s,
                    ),
                )
            comp_assignment[root] = chosen
            esco_counts[chosen] += e_size
            onet_counts[chosen] += o_size

        comp_map = pl.DataFrame(
            {
                "joint_component": list(comp_assignment.keys()),
                "split": list(comp_assignment.values()),
            }
        )
        esco_splits = esco_with_comp.join(comp_map, on="joint_component", how="left")
        onet_splits = onet_with_comp.join(comp_map, on="joint_component", how="left")
    else:
        # Giant component detected: split each taxonomy strictly by its own occupation family,
        # then align O*NET broad groups to the majority split of their crosswalk-linked ESCO
        # occupations (reducing cross-boundary edges without collapsing val/test into one fold).
        strategy = "esco_anchored_majority_alignment"
        esco_splits = assign_group_splits(
            esco_df,
            id_col=esco_id_col,
            group_col=esco_group_col,
            train_frac=train_frac,
            val_frac=val_frac,
            seed=seed,
        ).with_columns(
            pl.col(esco_group_col)
            .cast(pl.String)
            .map_elements(lambda g: uf.find(f"esco:{g}"), return_dtype=pl.String)
            .alias("joint_component")
        )
        esco_split_lookup = dict(esco_splits.select([esco_id_col, "split"]).iter_rows())
        onet_group_votes: dict[str, dict[str, int]] = defaultdict(
            lambda: {"train": 0, "val": 0, "test": 0}
        )
        for row in crosswalk_df.select([esco_id_col, onet_id_col]).iter_rows(named=True):
            o_code = str(row[onet_id_col])
            e_split = esco_split_lookup.get(str(row[esco_id_col]))
            if e_split is not None and o_code in onet_code_to_group:
                o_broad = onet_code_to_group[o_code].removeprefix("onet:")
                onet_group_votes[o_broad][e_split] += 1

        # Assign linked O*NET broad groups by majority ESCO vote; unlinked groups via balanced hash.
        onet_group_counts = dict(
            onet_df.group_by(onet_group_col).agg(pl.len().alias("n")).iter_rows()
        )
        targets = _split_targets(onet_df.height, train_frac=train_frac, val_frac=val_frac)
        assigned_onet_groups: dict[str, str] = {}
        onet_counts = {"train": 0, "val": 0, "test": 0}

        for o_broad in sorted(onet_group_votes):
            votes = onet_group_votes[o_broad]
            chosen = max(VALID_SPLITS, key=lambda s: (votes[s], -onet_counts[s] / targets[s]))
            assigned_onet_groups[o_broad] = chosen
            onet_counts[chosen] += int(onet_group_counts.get(o_broad, 0))

        unlinked = [
            (str(g), int(n))
            for g, n in sorted(onet_group_counts.items())
            if str(g) not in assigned_onet_groups
        ]
        rng = random.Random(seed + 1)
        rng.shuffle(unlinked)
        unlinked.sort(key=lambda item: item[1], reverse=True)
        for o_broad, size in unlinked:
            chosen = min(
                VALID_SPLITS,
                key=lambda s: ((onet_counts[s] + size) / targets[s], s),
            )
            assigned_onet_groups[o_broad] = chosen
            onet_counts[chosen] += size

        onet_map = pl.DataFrame(
            {
                onet_group_col: list(assigned_onet_groups.keys()),
                "split": list(assigned_onet_groups.values()),
            }
        )
        onet_splits = onet_df.with_columns(
            pl.col(onet_group_col).cast(pl.String),
            pl.col(onet_group_col)
            .cast(pl.String)
            .map_elements(lambda g: uf.find(f"onet:{g}"), return_dtype=pl.String)
            .alias("joint_component"),
        ).join(onet_map, on=onet_group_col, how="left")

    edge_stats = audit_crosswalk_split_edges(
        esco_splits=esco_splits,
        onet_splits=onet_splits,
        crosswalk_df=crosswalk_df,
        esco_id_col=esco_id_col,
        onet_id_col=onet_id_col,
    )
    diagnostics = {
        "strategy": strategy,
        "num_connected_components": len(all_roots),
        "matched_crosswalk_edges": matched_edges,
        "largest_component_esco_fraction": round(largest_esco_frac, 4),
        "largest_component_onet_fraction": round(largest_onet_frac, 4),
        "largest_component_total_fraction": round(largest_total_frac, 4),
        "same_split_crosswalk_edges": edge_stats["same_split_edges"],
        "cross_split_crosswalk_edges": edge_stats["cross_split_edges"],
        "cross_split_edge_rate": edge_stats["cross_split_edge_rate"],
    }
    return CrosswalkSplitResult(
        esco_splits=esco_splits,
        onet_splits=onet_splits,
        diagnostics=diagnostics,
    )


def audit_crosswalk_split_edges(
    esco_splits: pl.DataFrame,
    onet_splits: pl.DataFrame,
    crosswalk_df: pl.DataFrame,
    esco_id_col: str = "esco_uri",
    onet_id_col: str = "onetsoc_code",
    split_col: str = "split",
) -> dict[str, Any]:
    """Count crosswalk edges whose endpoints land in the same split versus different splits."""
    joined = (
        crosswalk_df.select([esco_id_col, onet_id_col])
        .join(
            esco_splits.select([esco_id_col, pl.col(split_col).alias("esco_split")]),
            on=esco_id_col,
            how="inner",
        )
        .join(
            onet_splits.select([onet_id_col, pl.col(split_col).alias("onet_split")]),
            on=onet_id_col,
            how="inner",
        )
    )
    total = joined.height
    same = joined.filter(pl.col("esco_split") == pl.col("onet_split")).height
    cross = total - same
    return {
        "total_evaluated_edges": total,
        "same_split_edges": same,
        "cross_split_edges": cross,
        "cross_split_edge_rate": round(cross / total, 4) if total > 0 else 0.0,
    }


def verify_zero_leakage(
    df: pl.DataFrame,
    id_col: str,
    group_col: str,
    text_cols: tuple[str, ...] = (),
    split_col: str = "split",
) -> dict[str, Any]:
    """Assert zero ID, group, or exact normalized-text leakage across splits."""
    splits_present = set(df[split_col].drop_nulls().unique().to_list())
    if splits_present != set(VALID_SPLITS):
        raise AssertionError(f"Expected splits {set(VALID_SPLITS)}, got {splits_present}")
    if df[split_col].null_count() > 0:
        raise AssertionError("Found null split assignments")

    # Check ID uniqueness across splits
    id_multi = (
        df.group_by(id_col).agg(pl.col(split_col).n_unique().alias("n")).filter(pl.col("n") > 1)
    )
    if id_multi.height > 0:
        raise AssertionError(f"ID leakage detected for {id_multi.height} rows in {id_col}")

    # Check group uniqueness across splits
    grp_multi = (
        df.group_by(group_col).agg(pl.col(split_col).n_unique().alias("n")).filter(pl.col("n") > 1)
    )
    if grp_multi.height > 0:
        raise AssertionError(f"Group leakage detected for {grp_multi.height} groups in {group_col}")

    text_leaks: dict[str, int] = {}
    for col in text_cols:
        norm_df = (
            df.select([split_col, pl.col(col).cast(pl.String).alias("_raw")])
            .with_columns(
                pl.col("_raw").map_elements(normalize_text, return_dtype=pl.String).alias("_norm")
            )
            .filter(pl.col("_norm") != "")
        )
        leaked = (
            norm_df.group_by("_norm")
            .agg(pl.col(split_col).n_unique().alias("n"))
            .filter(pl.col("n") > 1)
        )
        text_leaks[col] = leaked.height
        if leaked.height > 0:
            raise AssertionError(
                f"Exact normalized text leakage detected in {col!r}: {leaked.height} values"
            )

    split_sizes = {
        str(row[split_col]): int(row["len"])
        for row in df.group_by(split_col).len().iter_rows(named=True)
    }
    split_groups = {
        str(row[split_col]): int(row["n_groups"])
        for row in df.group_by(split_col)
        .agg(pl.col(group_col).n_unique().alias("n_groups"))
        .iter_rows(named=True)
    }

    canonical_rows = df.select([id_col, group_col, split_col]).sort(id_col).iter_rows()
    split_hash = hashlib.sha256(
        "\n".join(f"{r[0]}\t{r[1]}\t{r[2]}" for r in canonical_rows).encode("utf-8")
    ).hexdigest()

    return {
        "row_count": df.height,
        "split_sizes": split_sizes,
        "split_groups": split_groups,
        "text_leaks": text_leaks,
        "split_sha256": split_hash,
    }
