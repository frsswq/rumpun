"""Tests for leakage-free group and crosswalk-aligned splitting."""

from __future__ import annotations

import polars as pl
import pytest

from rumpun.splits.group_splits import (
    assign_crosswalk_aligned_splits,
    assign_group_splits,
    verify_zero_leakage,
)


def test_assign_group_splits_is_deterministic_and_leak_free() -> None:
    df = pl.DataFrame(
        {
            "occ_id": [f"occ_{i}" for i in range(24)],
            "group_id": [f"grp_{i // 4}" for i in range(24)],
            "title": [f"Occupation Title {i}" for i in range(24)],
        }
    )
    split_a = assign_group_splits(df, id_col="occ_id", group_col="group_id", seed=42)
    split_b = assign_group_splits(df, id_col="occ_id", group_col="group_id", seed=42)

    assert split_a.equals(split_b)
    audit = verify_zero_leakage(
        split_a, id_col="occ_id", group_col="group_id", text_cols=("title",)
    )
    assert audit["row_count"] == 24
    assert sum(audit["split_sizes"].values()) == 24
    assert sum(audit["split_groups"].values()) == 6


def test_verify_zero_leakage_catches_group_and_text_overlap() -> None:
    leaked_group = pl.DataFrame(
        {
            "occ_id": ["a", "b", "c", "d"],
            "group_id": ["g1", "g1", "g2", "g3"],
            "title": ["Dev", "Engineer", "Nurse", "Chef"],
            "split": ["train", "test", "val", "test"],
        }
    )
    with pytest.raises(AssertionError, match="Group leakage"):
        verify_zero_leakage(leaked_group, id_col="occ_id", group_col="group_id")

    leaked_text = pl.DataFrame(
        {
            "occ_id": ["a", "b", "c"],
            "group_id": ["g1", "g2", "g3"],
            "title": ["Data  Analyst", "data analyst ", "Chef"],
            "split": ["train", "test", "val"],
        }
    )
    with pytest.raises(AssertionError, match="text leakage"):
        verify_zero_leakage(
            leaked_text, id_col="occ_id", group_col="group_id", text_cols=("title",)
        )


def test_crosswalk_aligned_splits_keep_linked_components_together() -> None:
    esco_df = pl.DataFrame(
        {
            "esco_uri": [f"e{i}" for i in range(12)],
            "isco_minor_group": [f"25{i // 2}" for i in range(12)],
        }
    )
    onet_df = pl.DataFrame(
        {
            "onetsoc_code": [f"15-12{i}.00" for i in range(12)],
            "onet_broad_group": [f"15-12{i // 2}" for i in range(12)],
        }
    )
    # 1-to-1 group links form 6 independent components -> zero cross-split edges.
    crosswalk_df = pl.DataFrame(
        {
            "esco_uri": [f"e{i}" for i in range(12)],
            "onetsoc_code": [f"15-12{i}.00" for i in range(12)],
        }
    )
    result = assign_crosswalk_aligned_splits(esco_df, onet_df, crosswalk_df, seed=7)
    assert result.diagnostics["strategy"] == "connected_components_zero_cross_edges"
    assert result.diagnostics["cross_split_crosswalk_edges"] == 0
    verify_zero_leakage(result.esco_splits, id_col="esco_uri", group_col="isco_minor_group")
    verify_zero_leakage(result.onet_splits, id_col="onetsoc_code", group_col="onet_broad_group")
