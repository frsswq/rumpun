"""Tests for Milestone 1 ingestion, crosswalk parsing, and lexical-overlap diagnostics."""

from __future__ import annotations

from pathlib import Path

from rumpun.ingest.build_graph import (
    build_milestone1,
    compute_token_containment,
    parse_crosswalk_csv,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_compute_token_containment() -> None:
    assert (
        compute_token_containment("manage budgets", "Managers manage company budgets daily") == 1.0
    )
    assert compute_token_containment("manage budgets", "Plan project schedules") == 0.0
    assert compute_token_containment("python programming", "Write python scripts") == 0.5


def test_parse_crosswalk_csv_skips_metadata_preamble(tmp_path: Path) -> None:
    csv_path = tmp_path / "crosswalk.csv"
    _write(
        csv_path,
        "\ufeffMapping project name,ESCO-O*NET Crosswalk,,,,,\n"
        "Mapping project version,1,,,,,\n"
        ",,,,,,\n"
        "O*NET Id,O*NET Title,O*NET Description,ESCO or ISCO URI,"
        "ESCO or ISCO Title,ESCO or ISCO Description,Type of Match\n"
        "11-1011.00,Chief Executives,Lead org,http://esco/occ/1,ceo,Lead org,exactMatch\n"
        "15-1252.00,Software Developers,Write code,http://esco/occ/2,"
        "developer,Write code,closeMatch\n",
    )
    df = parse_crosswalk_csv(csv_path)
    assert df.height == 2
    assert set(df["match_type"].to_list()) == {"exactMatch", "closeMatch"}


def test_build_milestone1_end_to_end_on_synthetic_fixture(tmp_path: Path) -> None:
    onet_dir = tmp_path / "data" / "raw" / "onet" / "db_31_0_text"
    esco_dir = tmp_path / "data" / "raw" / "esco" / "v1.1.1"
    cw_path = tmp_path / "data" / "raw" / "crosswalk" / "esco_onet_occupations_crosswalk.csv"
    ss_dir = tmp_path / "data" / "raw" / "skillspan_esco"

    # Synthetic O*NET 31.0 tables (6 broad groups so train/val/test are all populated).
    _write(
        onet_dir / "Occupation Data.txt",
        "O*NET-SOC Code\tTitle\tDescription\n"
        "11-1011.00\tChief Executives\tDirect organizational strategy and budgets.\n"
        "13-2011.00\tAccountants\tPrepare financial statements and audit ledgers.\n"
        "15-1252.00\tSoftware Developers\tDesign and build Python software applications.\n"
        "29-1141.00\tRegistered Nurses\tProvide patient care and monitor vitals.\n"
        "35-1011.00\tChefs\tPrepare menus and supervise kitchen staff.\n"
        "47-2111.00\tElectricians\tInstall and repair electrical wiring systems.\n",
    )
    _write(
        onet_dir / "Job Titles.txt",
        "O*NET-SOC Code\tJob Title\tShort Title\tSource(s)\n"
        "15-1252.00\tBackend Engineer\tn/a\t10\n",
    )
    _write(
        onet_dir / "Task Statements.txt",
        "O*NET-SOC Code\tTask ID\tTask\tTask Type\tIncumbents Responding\tDate\tDomain Source\n"
        "15-1252.00\t1\tWrite clean Python code.\tCore\t40\t08/2025\tIncumbent\n",
    )
    _write(
        onet_dir / "Tasks to DWAs.txt",
        "O*NET-SOC Code\tTask ID\tDWA Element ID\tDate\tDomain Source\n"
        "15-1252.00\t1\t4.A.1\t08/2025\tAnalyst\n",
    )
    _write(
        onet_dir / "Job Zones.txt",
        "O*NET-SOC Code\tJob Zone\tDate\tDomain Source\n15-1252.00\t4\t08/2025\tAnalyst\n",
    )
    _write(
        onet_dir / "Software Skills.txt",
        "O*NET-SOC Code\tWorkplace Example\tElement ID\tElement Name\tHot Technology\tIn Demand\n"
        "15-1252.00\tPython\t2.E.1\tDevelopment software\tY\tY\n",
    )
    rating_header = (
        "O*NET-SOC Code\tElement ID\tElement Name\tScale ID\tData Value\tN\tStandard Error\t"
        "Lower CI Bound\tUpper CI Bound\tRecommend Suppress\tNot Relevant\tDate\tDomain Source\n"
    )
    _write(
        onet_dir / "Essential Skills.txt",
        rating_header
        + "15-1252.00\t2.A.1.a\tReading Comprehension\tLV\t4.50\t10\t0.20\t4.1\t4.9\t"
        + "N\tN\t08/2025\tAnalyst\n"
        + "15-1252.00\t2.A.1.a\tReading Comprehension\tIM\t4.00\t10\t0.15\t3.7\t4.3\t"
        + "N\tn/a\t08/2025\tAnalyst\n"
        + "15-1252.00\t2.A.1.b\tSuppressed Skill\tLV\t1.00\t3\t0.90\t0.1\t2.0\t"
        + "Y\tN\t08/2025\tAnalyst\n",
    )
    _write(
        onet_dir / "Transferable Skills.txt",
        rating_header
        + "11-1011.00\t2.B.1.a\tSocial Perceptiveness\tLV\t5.00\t12\t0.25\t4.5\t5.5\t"
        + "N\tN\t08/2025\tAnalyst\n",
    )
    _write(onet_dir / "Knowledge.txt", rating_header)
    _write(onet_dir / "Abilities.txt", rating_header)

    # Synthetic ESCO tables (6 minor groups).
    esco_occ_hdr = (
        "conceptType,conceptUri,iscoGroup,preferredLabel,altLabels,hiddenLabels,status,"
        "modifiedDate,regulatedProfessionNote,scopeNote,definition,inScheme,description,code\n"
    )
    _write(
        esco_dir / "occupations_en.csv",
        esco_occ_hdr
        + "Occupation,http://esco/occ/1,1120,chief executive,,,released,,,,,,"
        + "Direct organizational strategy and budgets.,1120.1\n"
        + "Occupation,http://esco/occ/2,2411,accountant,,,released,,,,,,"
        + "Prepare financial statements and audit ledgers.,2411.1\n"
        + "Occupation,http://esco/occ/3,2512,software developer,,,released,,,,,,"
        + "Design and build Python software applications.,2512.1\n"
        + "Occupation,http://esco/occ/4,2221,nurse,,,released,,,,,,"
        + "Provide patient care and monitor vitals.,2221.1\n"
        + "Occupation,http://esco/occ/5,3434,chef,,,released,,,,,,"
        + "Prepare menus and supervise kitchen staff.,3434.1\n"
        + "Occupation,http://esco/occ/6,7411,electrician,,,released,,,,,,"
        + "Install and repair electrical wiring systems.,7411.1\n"
        + "Occupation,http://esco/occ/old,7411,old role,,,deprecated,,,,,,"
        + "Deprecated role.,7411.9\n",
    )
    esco_skill_hdr = (
        "conceptType,conceptUri,skillType,reuseLevel,preferredLabel,altLabels,hiddenLabels,"
        "status,modifiedDate,scopeNote,definition,inScheme,description\n"
    )
    _write(
        esco_dir / "skills_en.csv",
        esco_skill_hdr
        + "KnowledgeSkillCompetence,http://esco/skill/1,skill/competence,sector-specific,"
        + "Python,,,released,,,,,Write software using Python.\n"
        + "KnowledgeSkillCompetence,http://esco/skill/2,knowledge,transversal,"
        + "financial accounting,,,released,,,,,Manage financial ledgers.\n",
    )
    _write(
        esco_dir / "occupationSkillRelations.csv",
        "occupationUri,relationType,skillType,skillUri\n"
        "http://esco/occ/3,essential,skill/competence,http://esco/skill/1\n"
        "http://esco/occ/2,essential,knowledge,http://esco/skill/2\n"
        "http://esco/occ/old,optional,knowledge,http://esco/skill/2\n",
    )
    _write(
        esco_dir / "skillSkillRelations.csv",
        "originalSkillUri,originalSkillType,relationType,relatedSkillType,relatedSkillUri\n"
        "http://esco/skill/1,skill/competence,optional,knowledge,http://esco/skill/2\n",
    )
    _write(
        esco_dir / "ISCOGroups_en.csv",
        "conceptType,conceptUri,code,preferredLabel,status,altLabels,inScheme,description\n"
        "ISCOGroup,http://esco/isco/C251,251,Software developers,released,,,Software roles\n",
    )
    _write(
        esco_dir / "skillGroups_en.csv",
        "conceptType,conceptUri,preferredLabel,altLabels,hiddenLabels,status,modifiedDate,scopeNote,inScheme,description,code\n"
        "SkillGroup,http://esco/sg/1,ICT skills,,,released,,,,,S5\n",
    )
    _write(
        esco_dir / "broaderRelationsSkillPillar.csv",
        "conceptType,conceptUri,broaderType,broaderUri\n"
        "KnowledgeSkillCompetence,http://esco/skill/1,SkillGroup,http://esco/sg/1\n",
    )

    _write(
        cw_path,
        "Mapping project name,ESCO-O*NET Crosswalk,,,,,\n"
        "O*NET Id,O*NET Title,O*NET Description,ESCO or ISCO URI,"
        "ESCO or ISCO Title,ESCO or ISCO Description,Type of Match\n"
        "15-1252.00,Software Developers,Build software,http://esco/occ/3,"
        "software developer,Build software,exactMatch\n"
        "13-2011.00,Accountants,Audit ledgers,http://esco/occ/2,"
        "accountant,Audit ledgers,exactMatch\n",
    )

    for fname in (
        "tech_validation_annotations.csv",
        "tech_test_annotations.csv",
        "house_validation_annotations.csv",
        "house_test_annotations.csv",
    ):
        _write(
            ss_dir / fname,
            "sentence,span,sub_span,label\n"
            "We need strong Python skills.,Python,,Python\n"
            "Be nice.,nice,,LABEL NOT PRESENT\n",
        )
    _write(
        ss_dir / "techwolf_test_annotations.csv",
        "sentence,label\nExperience with financial accounting,financial accounting\n",
    )

    diag = build_milestone1(tmp_path, seed=42)
    assert diag["onet"]["ratings_dropped_recommend_suppress"] == 1
    assert diag["onet"]["ratings_clean"] == 3
    assert "IM" in diag["onet"]["human_rater_se_floor"]
    assert "LV" in diag["onet"]["human_rater_se_floor"]
    assert diag["esco"]["occupations_dropped_deprecated"] == 1
    assert diag["esco"]["occ_skill_relations_dropped_orphan"] == 1
    assert diag["crosswalk"]["rows_matched_both"] == 2
    assert diag["skillspan_esco"]["tech_test"]["match_rate"] == 1.0
    assert diag["splits"]["joint_crosswalk_diagnostics"]["cross_split_crosswalk_edges"] == 0
    assert (tmp_path / "data" / "processed" / "rumpun.duckdb").exists()
