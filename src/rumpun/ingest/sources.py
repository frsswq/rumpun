"""Pinned public dataset definitions for Milestone 1 ingestion."""

from __future__ import annotations

from dataclasses import dataclass

ONET_VERSION = "31.0"
ESCO_VERSION = "1.1.1"
TABIYA_COMMIT = "1a8a32efb786c7f72052c893b144beb911fa7db1"
SKILLSPAN_COMMIT = "19305c85e35a74fb2a5128d8ee3798b06470b596"

_TABIYA_RAW_BASE = (
    f"https://raw.githubusercontent.com/tabiya-tech/tabiya-esco-datasets-and-tools/{TABIYA_COMMIT}"
    f"/datasets/esco/v{ESCO_VERSION}"
)
_SKILLSPAN_RAW_BASE = (
    f"https://raw.githubusercontent.com/jensjorisdecorte/Skill-Extraction-benchmark/"
    f"{SKILLSPAN_COMMIT}"
)


@dataclass(frozen=True)
class RemoteFile:
    """Metadata for one pinned public download artifact."""

    dataset: str
    url: str
    rel_path: str
    license: str
    attribution: str
    extract_dir: str | None = None


MILESTONE1_FILES: tuple[RemoteFile, ...] = (
    RemoteFile(
        dataset="onet",
        url="https://www.onetcenter.org/dl_files/database/db_31_0_text.zip",
        rel_path="onet/db_31_0_text.zip",
        license="CC BY 4.0",
        attribution="U.S. Department of Labor, Employment and Training Administration (O*NET 31.0)",
        extract_dir="onet/db_31_0_text",
    ),
    RemoteFile(
        dataset="esco_onet_crosswalk",
        url="https://esco.ec.europa.eu/system/files/2023-08/ONET_%28Occupations%29_0_updated.csv",
        rel_path="crosswalk/esco_onet_occupations_crosswalk.csv",
        license="CC BY 4.0",
        attribution="European Commission (ESCO Secretariat) and U.S. Department of Labor (ETA)",
    ),
    *(
        RemoteFile(
            dataset="esco",
            url=f"{_TABIYA_RAW_BASE}/{remote_subpath}",
            rel_path=f"esco/v{ESCO_VERSION}/{local_name}",
            license="CC BY 4.0",
            attribution=(
                "European Commission (ESCO v1.1.1 classification, mirrored via "
                "tabiya-tech/tabiya-esco-datasets-and-tools)"
            ),
        )
        for remote_subpath, local_name in (
            ("classification/en/csv/occupations_en.csv", "occupations_en.csv"),
            ("classification/en/csv/skills_en.csv", "skills_en.csv"),
            ("classification/en/csv/ISCOGroups_en.csv", "ISCOGroups_en.csv"),
            ("classification/en/csv/skillGroups_en.csv", "skillGroups_en.csv"),
            ("classification/en/csv/skillsHierarchy_en.csv", "skillsHierarchy_en.csv"),
            ("relations/csv/occupationSkillRelations.csv", "occupationSkillRelations.csv"),
            ("relations/csv/skillSkillRelations.csv", "skillSkillRelations.csv"),
            ("relations/csv/broaderRelationsOccPillar.csv", "broaderRelationsOccPillar.csv"),
            ("relations/csv/broaderRelationsSkillPillar.csv", "broaderRelationsSkillPillar.csv"),
        )
    ),
    *(
        RemoteFile(
            dataset="skillspan_esco",
            url=f"{_SKILLSPAN_RAW_BASE}/{remote_subpath}",
            rel_path=f"skillspan_esco/{local_name}",
            license="Academic research dataset (see upstream readme.md)",
            attribution=(
                "Zhang et al. (2022) and Decorte et al. (2022, 2023) via "
                "jensjorisdecorte/Skill-Extraction-benchmark"
            ),
        )
        for remote_subpath, local_name in (
            ("data/tech_validation_annotations.csv", "tech_validation_annotations.csv"),
            ("data/tech_test_annotations.csv", "tech_test_annotations.csv"),
            ("data/house_validation_annotations.csv", "house_validation_annotations.csv"),
            ("data/house_test_annotations.csv", "house_test_annotations.csv"),
            ("data/techwolf_test_annotations.csv", "techwolf_test_annotations.csv"),
            ("data/skills_en_label.txt", "skills_en_label.txt"),
            ("data/esco_priors.json", "esco_priors.json"),
            ("readme.md", "readme.md"),
        )
    ),
)
