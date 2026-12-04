"""Tests for SQLite + FTS5 database search and key-points-only filtering."""

from pathlib import Path

from scraper.db import Database, build_fts_query


def test_build_fts_query_sanitizes_punctuation() -> None:
    expr = build_fts_query("Section 65B(44) ST/52273/2018")
    assert '"Section"*' in expr
    assert '"65B"*' in expr
    assert '"52273"*' in expr

    scoped = build_fts_query("extended period", columns=("core_issue", "key_points"))
    assert scoped.startswith("{core_issue key_points} :")


def test_key_points_only_vs_full_text_search(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    oid, needs = db.upsert_order_metadata(
        bench="DELHI",
        bench_id="107079",
        case_no="ST/52273/2018",
        appellant="DELHI I",
        respondent="HAAMID REAL ESTATE PVT LTD",
        order_date="04/11/2024",
        order_date_iso="2024-11-04",
        pdf_rel_url="./weborders/file/delhi/374801",
        pdf_full_url="https://cestat.gov.in/weborders/file/delhi/374801",
    )
    assert needs is True

    db.update_order_extraction(
        oid,
        core_issue="Whether Transfer of Development Rights (TDR) is taxable under Finance Act, 1994.",
        key_points=[
            "Extended period of limitation cannot be invoked without wilful suppression.",
            "Self-assessment alone does not establish fraud or collusion.",
        ],
        ratio_decidendi="Extended period requires positive evidence of intent to evade tax.",
        disposition="Dismissed",
        sections_cited=["Section 73(1) of Finance Act, 1994", "Section 65B(44)"],
        cases_cited=["2021 (47) GSTL 140"],
        full_text="Full body text mentions arbitrarywordonlyinbody and Okhla Industrial Estate.",
        status="processed",
    )

    # Match in key points
    res_kp = db.search_orders(query="extended period", key_points_only=True)
    assert res_kp["total"] == 1
    assert res_kp["results"][0]["case_no"] == "ST/52273/2018"

    # Term only in full_text must NOT match when key_points_only=True
    res_miss = db.search_orders(query="arbitrarywordonlyinbody", key_points_only=True)
    assert res_miss["total"] == 0

    # Same term MUST match when key_points_only=False
    res_full = db.search_orders(query="arbitrarywordonlyinbody", key_points_only=False)
    assert res_full["total"] == 1

    # Filter by bench and disposition
    res_filtered = db.search_orders(bench="DELHI", disposition="Dismissed")
    assert res_filtered["total"] == 1
    assert db.search_orders(bench="MUMBAI")["total"] == 0
