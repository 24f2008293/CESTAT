"""Resumable, concurrent orchestrator for scraping CESTAT orders (2016 - Present)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
import re
from typing import Iterable

from dotenv import load_dotenv

from extractor.key_points_extractor import (
    DEFAULT_GEMINI_LIMITER,
    GeminiQuotaExhausted,
    extract_key_points,
)
from extractor.text_parser import extract_text_from_pdf
from scraper.benches import BENCHES, normalize_bench
from scraper.client import CestatClient, OrderRecord
from scraper.db import DEFAULT_DB_PATH, Database

load_dotenv()

DEFAULT_PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "pdfs"


def parse_dd_mm_yyyy(value: str) -> date:
    return datetime.strptime(value.strip(), "%d-%m-%Y").date()


def format_dd_mm_yyyy(d: date) -> str:
    return d.strftime("%d-%m-%Y")


def iter_date_chunks(start_date: date, end_date: date, chunk_days: int = 15) -> Iterable[tuple[str, str]]:
    """Yield inclusive (DD-MM-YYYY, DD-MM-YYYY) slices from newest to oldest or oldest to newest."""
    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(end_date, cursor + timedelta(days=chunk_days - 1))
        yield format_dd_mm_yyyy(cursor), format_dd_mm_yyyy(chunk_end)
        cursor = chunk_end + timedelta(days=1)


def _safe_filename(case_no: str, order_id: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", case_no).strip("_")
    return f"{order_id}_{slug or 'order'}.pdf"


def process_single_order(
    *,
    db: Database,
    client: CestatClient,
    order_id: int,
    bench: str,
    case_no: str,
    pdf_full_url: str,
    keep_pdf: bool = False,
    pdf_dir: Path = DEFAULT_PDF_DIR,
    use_gemini: bool = True,
) -> bool:
    """Download PDF (in memory unless keep_pdf=True), extract text + key points, and update DB."""
    try:
        pdf_bytes = client.fetch_pdf_bytes(pdf_full_url)
        local_path = ""
        if keep_pdf:
            bench_dir = pdf_dir / bench.lower()
            bench_dir.mkdir(parents=True, exist_ok=True)
            target = bench_dir / _safe_filename(case_no, order_id)
            target.write_bytes(pdf_bytes)
            local_path = str(target)

        parsed = extract_text_from_pdf(pdf_bytes)
        insights = extract_key_points(parsed.text, case_no=case_no, use_gemini=use_gemini)
        method = f"{insights.extractor_used}+{parsed.method}"

        db.update_order_extraction(
            order_id,
            local_pdf_path=local_path,
            pdf_size_bytes=len(pdf_bytes),
            page_count=parsed.page_count,
            extraction_method=method,
            final_order_no=insights.final_order_no,
            coram=insights.coram,
            date_of_hearing=insights.date_of_hearing,
            date_of_decision=insights.date_of_decision,
            related_appeals=insights.related_appeals,
            all_appellants=insights.all_appellants,
            is_cover_order=insights.is_cover_order,
            lead_case_no=insights.lead_case_no,
            core_issue=insights.core_issue,
            key_points=insights.key_points,
            ratio_decidendi=insights.ratio_decidendi,
            disposition=insights.disposition,
            sections_cited=insights.sections_cited,
            cases_cited=insights.cases_cited,
            full_text=parsed.text,
            status="processed",
        )
        return True
    except Exception as exc:
        db.mark_order_failed(order_id, str(exc))
        return False


def ingest_records_concurrently(
    *,
    db: Database,
    client: CestatClient,
    records: list[OrderRecord],
    metadata_only: bool = False,
    keep_pdf: bool = False,
    workers: int = 5,
    pdf_dir: Path = DEFAULT_PDF_DIR,
    use_gemini: bool = True,
    max_retries: int = 3,
) -> tuple[int, int]:
    """Upsert metadata rows and optionally extract PDFs in a thread pool."""
    pending_tasks: list[tuple[int, OrderRecord]] = []
    for rec in records:
        order_id, needs_extraction = db.upsert_order_metadata(
            bench=rec.bench,
            bench_id=rec.bench_id,
            case_no=rec.case_no,
            appellant=rec.appellant,
            respondent=rec.respondent,
            order_date=rec.order_date,
            order_date_iso=rec.order_date_iso,
            pdf_rel_url=rec.pdf_rel_url,
            pdf_full_url=rec.pdf_full_url,
            max_retries=max_retries,
        )
        if not metadata_only and needs_extraction:
            pending_tasks.append((order_id, rec))

    if metadata_only or not pending_tasks:
        return len(records), 0

    processed = 0
    max_workers = max(1, min(workers, 12))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                process_single_order,
                db=db,
                client=client,
                order_id=oid,
                bench=rec.bench,
                case_no=rec.case_no,
                pdf_full_url=rec.pdf_full_url,
                keep_pdf=keep_pdf,
                pdf_dir=pdf_dir,
                use_gemini=use_gemini,
            )
            for oid, rec in pending_tasks
        ]
        for fut in as_completed(futures):
            if fut.result():
                processed += 1

    db.link_cover_orders()
    return len(records), processed


def run_orchestrator(
    *,
    db: Database,
    benches: list[str],
    from_date: date,
    to_date: date,
    chunk_days: int = 15,
    workers: int = 5,
    metadata_only: bool = False,
    keep_pdf: bool = False,
    newest_first: bool = True,
    limit: int | None = None,
    resume: bool = True,
    max_retries: int = 3,
    client: CestatClient | None = None,
) -> dict[str, int]:
    """Run resumable chunked scraping across benches and date slices."""
    owns_client = client is None
    if client is None:
        client = CestatClient()
    mode = "metadata" if metadata_only else "full"
    chunks = list(iter_date_chunks(from_date, to_date, chunk_days=chunk_days))
    if newest_first:
        chunks.reverse()

    total_found = 0
    total_processed = 0

    try:
        for bench_input in benches:
            bench_name, _ = normalize_bench(bench_input)
            for c_from, c_to in chunks:
                if resume and db.is_job_completed(bench_name, c_from, c_to, mode):
                    continue
                try:
                    records = client.fetch_orders(bench_name, c_from, c_to)
                    truncated = False
                    if limit is not None and limit > 0:
                        remaining = max(0, limit - total_found)
                        if len(records) > remaining:
                            records = records[:remaining]
                            truncated = True
                    found, processed = ingest_records_concurrently(
                        db=db,
                        client=client,
                        records=records,
                        metadata_only=metadata_only,
                        keep_pdf=keep_pdf,
                        workers=workers,
                        max_retries=max_retries,
                    )
                    total_found += found
                    total_processed += processed
                    chunk_status = "partial" if truncated else "completed"
                    db.record_scrape_job(
                        bench=bench_name,
                        from_date=c_from,
                        to_date=c_to,
                        mode=mode,
                        status=chunk_status,
                        orders_found=found,
                        orders_processed=processed,
                    )
                    print(
                        f"[{bench_name}] {c_from} -> {c_to}: "
                        f"found={found}, extracted={processed}, status={chunk_status}"
                    )
                    if limit is not None and total_found >= limit:
                        return {"found": total_found, "processed": total_processed}
                except Exception as exc:
                    db.record_scrape_job(
                        bench=bench_name,
                        from_date=c_from,
                        to_date=c_to,
                        mode=mode,
                        status="failed",
                        error_message=str(exc),
                    )
                    print(f"[{bench_name}] {c_from} -> {c_to}: ERROR {exc}")
    finally:
        if owns_client:
            client.close()

    return {"found": total_found, "processed": total_processed}


def process_pending_queue(
    *,
    db: Database,
    benches: list[str] | None = None,
    limit: int = 200,
    workers: int = 5,
    keep_pdf: bool = False,
    max_retries: int = 3,
    client: CestatClient | None = None,
) -> int:
    """Tier-2 worker: extract PDFs and key points for already-indexed metadata_only/failed orders."""
    pending = db.get_pending_orders(
        limit=limit,
        benches=benches,
        newest_first=True,
        max_retries=max_retries,
    )
    if not pending:
        return 0
    owns_client = client is None
    if client is None:
        client = CestatClient()
    processed = 0
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, 12))) as pool:
            futures = [
                pool.submit(
                    process_single_order,
                    db=db,
                    client=client,
                    order_id=row["id"],
                    bench=row["bench"],
                    case_no=row["case_no"],
                    pdf_full_url=row["pdf_full_url"],
                    keep_pdf=keep_pdf,
                )
                for row in pending
            ]
            for fut in as_completed(futures):
                if fut.result():
                    processed += 1
    finally:
        if owns_client:
            client.close()
    db.link_cover_orders()
    return processed


def reextract_stored_orders(
    *,
    db: Database,
    benches: list[str] | None = None,
    limit: int | None = None,
    use_gemini: bool = True,
    only_needs_gemini: bool = False,
    stop_on_quota: bool = True,
) -> int:
    """Re-run key-point extraction using stored full_text without downloading PDFs."""
    orders = db.get_orders_for_reextract(
        limit=limit,
        benches=benches,
        only_needs_gemini=only_needs_gemini,
    )
    updated = 0
    for order in orders:
        try:
            insights = extract_key_points(
                order["full_text"],
                case_no=order["case_no"],
                use_gemini=use_gemini,
                raise_on_quota=bool(use_gemini and stop_on_quota),
            )
        except GeminiQuotaExhausted:
            print(
                f"Gemini daily quota exhausted after {DEFAULT_GEMINI_LIMITER.quota_used} requests; "
                f"stopping cleanly (remaining orders stay marked for next run)."
            )
            break
        prior_method = order.get("extraction_method") or ""
        parser_suffix = prior_method.split("+", 1)[1] if "+" in prior_method else "pymupdf"
        db.update_order_extraction(
            order["id"],
            local_pdf_path=order.get("local_pdf_path", ""),
            pdf_size_bytes=order.get("pdf_size_bytes", 0),
            page_count=order.get("page_count", 0),
            extraction_method=f"{insights.extractor_used}+{parser_suffix}",
            final_order_no=insights.final_order_no,
            coram=insights.coram,
            date_of_hearing=insights.date_of_hearing,
            date_of_decision=insights.date_of_decision,
            related_appeals=insights.related_appeals,
            all_appellants=insights.all_appellants,
            is_cover_order=insights.is_cover_order,
            lead_case_no=insights.lead_case_no,
            core_issue=insights.core_issue,
            key_points=insights.key_points,
            ratio_decidendi=insights.ratio_decidendi,
            disposition=insights.disposition,
            sections_cited=insights.sections_cited,
            cases_cited=insights.cases_cited,
            full_text=order["full_text"],
            status="processed",
        )
        updated += 1
    db.link_cover_orders()
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="CESTAT Resumable Final Orders Orchestrator")
    parser.add_argument("--from-date", default="01-11-2016", help="Start date DD-MM-YYYY")
    parser.add_argument(
        "--to-date",
        default=date.today().strftime("%d-%m-%Y"),
        help="End date DD-MM-YYYY",
    )
    parser.add_argument(
        "--benches",
        nargs="+",
        default=list(BENCHES.keys()),
        help="Bench names (default: all 9 benches)",
    )
    parser.add_argument("--chunk-days", type=int, default=15, help="Days per date slice")
    parser.add_argument("--workers", type=int, default=5, help="Concurrent PDF workers (1-12)")
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Tier 1 fast mode: index metadata & PDF URLs only",
    )
    parser.add_argument(
        "--process-pending",
        type=int,
        default=0,
        help="Tier 2 mode: extract key points for N pending metadata-only orders",
    )
    parser.add_argument(
        "--keep-pdf",
        action="store_true",
        help="Save PDFs on disk (default is Option 1 lightweight --no-keep-pdf mode)",
    )
    parser.add_argument(
        "--no-keep-pdf",
        action="store_true",
        help="Explicitly disable saving PDFs on disk (default behavior)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Stop after N orders found")
    parser.add_argument("--no-resume", action="store_true", help="Re-query completed chunks")
    parser.add_argument(
        "--reextract",
        action="store_true",
        help="Re-extract key points from stored full_text in DB without fetching PDFs",
    )
    parser.add_argument(
        "--resume-gemini",
        action="store_true",
        help="With --reextract, process only orders that still need Gemini extraction",
    )
    parser.add_argument("--no-gemini", action="store_true", help="Force rule-based extraction")
    parser.add_argument(
        "--max-order-retries",
        type=int,
        default=3,
        help="Maximum retry attempts for failed orders",
    )
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="SQLite DB path")

    args = parser.parse_args()
    db = Database(args.db_path)
    keep_pdf = bool(args.keep_pdf and not args.no_keep_pdf)

    if args.reextract:
        benches_norm = [normalize_bench(b)[0] for b in args.benches] if args.benches else None
        updated = reextract_stored_orders(
            db=db,
            benches=benches_norm,
            limit=args.limit or None,
            use_gemini=not args.no_gemini,
            only_needs_gemini=args.resume_gemini,
        )
        print(f"Re-extracted {updated} orders from stored full_text.")
        return

    if args.process_pending > 0:
        benches_norm = [normalize_bench(b)[0] for b in args.benches] if args.benches else None
        done = process_pending_queue(
            db=db,
            benches=benches_norm,
            limit=args.process_pending,
            workers=args.workers,
            keep_pdf=keep_pdf,
            max_retries=args.max_order_retries,
        )
        print(f"Processed {done} pending orders.")
        return

    summary = run_orchestrator(
        db=db,
        benches=args.benches,
        from_date=parse_dd_mm_yyyy(args.from_date),
        to_date=parse_dd_mm_yyyy(args.to_date),
        chunk_days=args.chunk_days,
        workers=args.workers,
        metadata_only=args.metadata_only,
        keep_pdf=keep_pdf,
        limit=args.limit or None,
        resume=not args.no_resume,
        max_retries=args.max_order_retries,
    )
    print(f"Orchestration finished: {summary}")


if __name__ == "__main__":
    main()
