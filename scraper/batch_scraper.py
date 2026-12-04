"""Targeted CLI batch scraper for a single bench and date range."""

from __future__ import annotations

import argparse

from scraper.benches import BENCHES, normalize_bench
from scraper.db import DEFAULT_DB_PATH, Database
from scraper.orchestrator import parse_dd_mm_yyyy, run_orchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape a targeted CESTAT bench/date batch")
    parser.add_argument("--bench", default="DELHI", choices=list(BENCHES.keys()), help="Regional bench")
    parser.add_argument("--from-date", required=True, help="Start date DD-MM-YYYY")
    parser.add_argument("--to-date", required=True, help="End date DD-MM-YYYY")
    parser.add_argument("--workers", type=int, default=5, help="Concurrent PDF workers")
    parser.add_argument("--metadata-only", action="store_true", help="Only index metadata")
    parser.add_argument("--keep-pdf", action="store_true", help="Save downloaded PDFs locally")
    parser.add_argument("--no-keep-pdf", action="store_true", help="Stream in memory (Option 1)")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on orders")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="SQLite DB path")

    args = parser.parse_args()
    bench_name, _ = normalize_bench(args.bench)
    db = Database(args.db_path)
    keep_pdf = bool(args.keep_pdf and not args.no_keep_pdf)

    result = run_orchestrator(
        db=db,
        benches=[bench_name],
        from_date=parse_dd_mm_yyyy(args.from_date),
        to_date=parse_dd_mm_yyyy(args.to_date),
        chunk_days=31,
        workers=args.workers,
        metadata_only=args.metadata_only,
        keep_pdf=keep_pdf,
        limit=args.limit or None,
        resume=False,
    )
    print(f"Batch complete for {bench_name}: {result}")


if __name__ == "__main__":
    main()
