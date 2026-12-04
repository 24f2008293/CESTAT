"""Tests for orchestrator --reextract, --limit chunk safety, and failed-order retry cap."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from scraper.client import OrderRecord
from scraper.db import Database
from scraper.orchestrator import (
    process_pending_queue,
    reextract_stored_orders,
    run_orchestrator,
)


class _StubClient:
    """Fake CestatClient returning deterministic records and failing PDF downloads."""

    def __init__(self, records: list[OrderRecord], fail_pdf: bool = False) -> None:
        self._records = records
        self._fail_pdf = fail_pdf
        self.pdf_calls = 0

    def fetch_orders(self, bench: str, from_date: str, to_date: str) -> list[OrderRecord]:
        return list(self._records)

    def fetch_pdf_bytes(self, pdf_url: str) -> bytes:
        self.pdf_calls += 1
        if self._fail_pdf:
            raise RuntimeError("Simulated PDF download error")
        raise AssertionError("fetch_pdf_bytes should not be called in this test")

    def close(self) -> None:
        pass


def _make_record(idx: int) -> OrderRecord:
    return OrderRecord(
        bench="DELHI",
        bench_id="107079",
        case_no=f"C/5000{idx}/2024",
        appellant=f"APPELLANT {idx}",
        respondent="COMMISSIONER",
        order_date="04/11/2024",
        order_date_iso="2024-11-04",
        pdf_rel_url=f"./weborders/file/delhi/100{idx}",
        pdf_full_url=f"https://cestat.gov.in/weborders/file/delhi/100{idx}",
    )


def test_reextract_uses_stored_full_text_without_network(tmp_path: Path) -> None:
    db = Database(tmp_path / "reextract.db")
    oid, _ = db.upsert_order_metadata(
        bench="DELHI",
        bench_id="107079",
        case_no="C/51996/2024",
        appellant="DEHASU LOGISTICS",
        respondent="COMMISSIONER",
        order_date="04/11/2024",
        order_date_iso="2024-11-04",
        pdf_rel_url="./weborders/file/delhi/999",
        pdf_full_url="https://cestat.gov.in/weborders/file/delhi/999",
    )
    db.update_order_extraction(
        oid,
        extraction_method="old+pymupdf",
        core_issue="Stale issue",
        disposition="Disposed",
        full_text=(
            "DATE OF DECISION: 04.11.2024\n"
            "FINAL ORDER NO. 59432/2024\n"
            "The order revoking the Customs Broker licence under Regulation 14 of CBLR, 2018 is assailed.\n"
            "10. In such circumstances, the appeal is, accordingly, allowed.\n"
        ),
        status="processed",
    )

    updated = reextract_stored_orders(db=db, use_gemini=False)
    assert updated == 1
    refreshed = db.get_order_by_id(oid)
    assert refreshed is not None
    assert refreshed["disposition"] == "Allowed"
    assert refreshed["final_order_no"] == "59432/2024"
    assert "Regulation 14 of CBLR, 2018" in refreshed["sections_cited"]


def test_limit_never_marks_truncated_chunk_completed(tmp_path: Path) -> None:
    db = Database(tmp_path / "limit.db")
    stub = _StubClient([_make_record(1), _make_record(2), _make_record(3)])

    result = run_orchestrator(
        db=db,
        benches=["DELHI"],
        from_date=date(2024, 11, 1),
        to_date=date(2024, 11, 5),
        chunk_days=15,
        metadata_only=True,
        limit=2,
        client=stub,  # type: ignore[arg-type]
    )

    assert result["found"] == 2
    assert db.is_job_completed("DELHI", "01-11-2024", "05-11-2024", "metadata") is False

    with db.connect() as conn:
        row = conn.execute(
            "SELECT status, orders_found FROM scrape_jobs WHERE bench = 'DELHI'"
        ).fetchone()
    assert row is not None
    assert row["status"] == "partial"
    assert row["orders_found"] == 2


def test_failed_order_retries_are_capped(tmp_path: Path) -> None:
    db = Database(tmp_path / "retry.db")
    rec = _make_record(1)
    oid, _ = db.upsert_order_metadata(
        bench=rec.bench,
        bench_id=rec.bench_id,
        case_no=rec.case_no,
        appellant=rec.appellant,
        respondent=rec.respondent,
        order_date=rec.order_date,
        order_date_iso=rec.order_date_iso,
        pdf_rel_url=rec.pdf_rel_url,
        pdf_full_url=rec.pdf_full_url,
    )

    stub = _StubClient([rec], fail_pdf=True)
    for _ in range(5):
        process_pending_queue(
            db=db,
            limit=10,
            workers=1,
            max_retries=2,
            client=stub,  # type: ignore[arg-type]
        )

    # Should attempt at most 2 times (retry_count goes 0 -> 1 -> 2), then stop
    assert stub.pdf_calls == 2
    assert db.get_pending_orders(limit=10, max_retries=2) == []

    _, needs_extraction = db.upsert_order_metadata(
        bench=rec.bench,
        bench_id=rec.bench_id,
        case_no=rec.case_no,
        appellant=rec.appellant,
        respondent=rec.respondent,
        order_date=rec.order_date,
        order_date_iso=rec.order_date_iso,
        pdf_rel_url=rec.pdf_rel_url,
        pdf_full_url=rec.pdf_full_url,
        max_retries=2,
    )
    assert needs_extraction is False
    with db.connect() as conn:
        row = conn.execute("SELECT retry_count, status FROM orders WHERE id = ?", (oid,)).fetchone()
    assert row["retry_count"] == 2
    assert row["status"] == "failed"
