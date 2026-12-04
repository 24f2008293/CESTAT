"""Tests for FastAPI endpoints, shareable permalinks, and scrape protection."""

from pathlib import Path

from fastapi.testclient import TestClient

from scraper.db import Database
from web_app.app import create_app


def test_web_app_routes_and_security(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "web_test.db"
    db = Database(db_file)
    oid, _ = db.upsert_order_metadata(
        bench="DELHI",
        bench_id="107079",
        case_no="E/52718/2019",
        appellant="ACC LIMITED",
        respondent="JODHPUR 1",
        order_date="04/11/2024",
        order_date_iso="2024-11-04",
        pdf_rel_url="./weborders/file/delhi/373037",
        pdf_full_url="https://cestat.gov.in/weborders/file/delhi/373037",
    )
    db.update_order_extraction(
        oid,
        core_issue="Admissibility of Cenvat credit on outward GTA service.",
        key_points=["Outward transportation on FOR destination basis is eligible input service."],
        ratio_decidendi="Credit of service tax paid on FOR outward GTA is admissible.",
        disposition="Allowed",
        sections_cited=["Rule 2(l) of Cenvat Credit Rules, 2004"],
        status="processed",
    )

    app = create_app(db_file)
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert '<option value="Unknown">Unknown</option>' in home_resp.text

    stats = client.get("/api/stats").json()
    assert stats["total_orders"] == 1
    assert stats["processed_orders"] == 1

    search = client.get("/api/search", params={"q": "GTA", "key_points_only": "true"}).json()
    assert search["total"] == 1
    assert search["results"][0]["disposition"] == "Allowed"

    permalink = client.get(f"/order/{oid}")
    assert permalink.status_code == 200
    assert 'property="og:title"' in permalink.text
    assert "E/52718/2019" in permalink.text

    # Scrape endpoint should block unauthorized callers when ADMIN_TOKEN is set
    monkeypatch.setenv("ADMIN_TOKEN", "secret-token")
    blocked = client.post(
        "/api/scrape",
        json={"bench": "DELHI", "from_date": "01-11-2024", "to_date": "05-11-2024"},
    )
    assert blocked.status_code == 403
