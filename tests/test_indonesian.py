"""Unit tests for Milestone 3 Indonesian KBJI, SKKNI, and KKNI ingestion."""

from __future__ import annotations

import json
from pathlib import Path

from rumpun.ingest.indonesian import build_milestone3


def test_build_milestone3_on_synthetic_indonesian_fixture(tmp_path: Path) -> None:
    kbji_path = tmp_path / "data" / "raw" / "kbji" / "kbji_2026_jabatan.csv"
    kbji_path.parent.mkdir(parents=True, exist_ok=True)
    kbji_path.write_text(
        "kode,kode_normalisasi,kode_golongan_pokok,kode_subgolongan_pokok,"
        "kode_golongan,kode_subgolongan,nama_resmi,uraian_resmi,nama_golongan,nama_subgolongan\n"
        "2512.01,251201,2,25,251,2512,PENGEMBANG PERANGKAT LUNAK,"
        "Merancang dan menulis kode perangkat lunak.,"
        "Pengembang Perangkat Lunak,Pengembang Aplikasi\n"
        "2411.01,241101,2,24,241,2411,AKUNTAN,"
        "Menyusun laporan keuangan dan audit.,Profesional Keuangan,Akuntan\n",
        encoding="utf-8",
    )

    skkni_dir = tmp_path / "data" / "raw" / "skkni"
    skkni_dir.mkdir(parents=True, exist_ok=True)
    (skkni_dir / "kemnaker_skkni_documents.json").write_text(
        json.dumps(
            {
                "data": [
                    {
                        "id": "doc_1",
                        "sector": "Teknologi Informasi",
                        "number_kepmen": "Nomor 100 Tahun 2024",
                        "status": "published",
                        "availability": "applied",
                        "published_at": "2024-01-01",
                        "units": [
                            {
                                "code": "J.620100.001.01",
                                "title": "Menulis Kode Program Python",
                                "availability": "applied",
                            }
                        ],
                    },
                    {
                        "id": "doc_old",
                        "sector": "Lama",
                        "status": "published",
                        "availability": "revoked",
                        "units": [
                            {
                                "code": "X.000.001.01",
                                "title": "Unit Dicabut",
                                "availability": "applied",
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    kkni_docs = []
    for idx, (doc_id, sector, pos, code, title) in enumerate(
        [
            ("k1", "TIK", "Programmer Python", "J.620100.001.01", "Menulis Kode Program Python"),
            ("k2", "Keuangan", "Staf Akuntansi", "M.692000.001.01", "Menyusun Laporan Keuangan"),
            ("k3", "SDM", "Staf HRD", "M.701000.001.01", "Menyusun Uraian Jabatan"),
            ("k4", "Logistik", "Admin Gudang", "H.522900.001.01", "Mengelola Persediaan Gudang"),
            ("k5", "Pariwisata", "Resepsionis Hotel", "I.551100.001.01", "Melayani Tamu Hotel"),
            ("k6", "Manufaktur", "Operator Mesin", "C.281000.001.01", "Mengoperasikan Mesin CNC"),
        ]
    ):
        kkni_docs.append(
            {
                "id": doc_id,
                "title": f"KKNI Bidang {sector}",
                "scope": sector,
                "desc": f"Kualifikasi bidang {sector}",
                "availability": "applied",
                "agency": {"name": "Kemnaker"},
                "levels": [
                    {
                        "id": f"lvl_{idx}",
                        "level": 4,
                        "codification": f"Kualifikasi 4 {sector}",
                        "packing_rules": "1 Inti + 1 Pilihan",
                        "positions": [{"position": pos}],
                        "units": [
                            {
                                "status": "inti",
                                "unit": {"code": code, "title": title, "document_id": "doc_1"},
                            },
                            {
                                "status": "pilihan",
                                "unit": {
                                    "code": f"{code}.OPT",
                                    "title": f"Komunikasi Kerja {sector}",
                                    "document_id": "doc_1",
                                },
                            },
                        ],
                    }
                ],
            }
        )
    kkni_docs.append(
        {"id": "k_revoked", "title": "Dicabut", "availability": "revoked", "levels": []}
    )
    (skkni_dir / "kemnaker_kkni_documents.json").write_text(
        json.dumps({"data": kkni_docs}), encoding="utf-8"
    )

    diag = build_milestone3(tmp_path, seed=42)
    assert diag["kbji"]["rows_clean"] == 2
    assert diag["skkni_kkni"]["skkni_docs_dropped_inactive"] == 1
    assert diag["skkni_kkni"]["kkni_docs_dropped_inactive"] == 1
    assert diag["skkni_kkni"]["kkni_essential_inti"] == 6
    assert diag["skkni_kkni"]["kkni_optional_pilihan"] == 6
    assert sum(diag["kkni_split_audit"]["split_sizes"].values()) == 6
