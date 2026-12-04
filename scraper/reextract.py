"""Re-extract key points on existing DB orders and compare old vs new side by side."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from extractor.key_points_extractor import extract_key_points
from scraper.db import DEFAULT_DB_PATH, Database


def reextract_orders(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    use_gemini: bool = False,
    apply: bool = True,
    limit: int = 100,
) -> list[dict]:
    """Re-run extraction on stored orders and return old-vs-new comparison records."""
    if use_gemini and not os.getenv("GEMINI_API_KEY", "").strip():
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set GEMINI_API_KEY in environment or .env to run Gemini extraction."
        )

    db = Database(db_path)
    rows = db.search_orders(per_page=limit)["results"]
    comparisons: list[dict] = []

    for r in rows:
        order = db.get_order_by_id(r["id"], include_full_text=True)
        if not order or not order.get("full_text"):
            continue
        insights = extract_key_points(order["full_text"], case_no=order["case_no"], use_gemini=use_gemini)
        old_snapshot = {
            "disposition": order["disposition"],
            "core_issue": order["core_issue"],
            "key_points": order["key_points"],
            "ratio_decidendi": order["ratio_decidendi"],
            "sections_cited": order["sections_cited"],
            "extraction_method": order["extraction_method"],
        }
        new_snapshot = {
            "disposition": insights.disposition,
            "core_issue": insights.core_issue,
            "key_points": insights.key_points,
            "ratio_decidendi": insights.ratio_decidendi,
            "sections_cited": insights.sections_cited,
            "related_appeals": insights.related_appeals,
            "all_appellants": insights.all_appellants,
            "extraction_method": f"{insights.extractor_used}+pymupdf",
        }
        if apply:
            db.update_order_extraction(
                order["id"],
                local_pdf_path=order.get("local_pdf_path", ""),
                pdf_size_bytes=order.get("pdf_size_bytes", 0),
                page_count=order.get("page_count", 0),
                extraction_method=new_snapshot["extraction_method"],
                final_order_no=insights.final_order_no,
                coram=insights.coram,
                date_of_hearing=insights.date_of_hearing,
                date_of_decision=insights.date_of_decision,
                related_appeals=insights.related_appeals,
                all_appellants=insights.all_appellants,
                core_issue=insights.core_issue,
                key_points=insights.key_points,
                ratio_decidendi=insights.ratio_decidendi,
                disposition=insights.disposition,
                sections_cited=insights.sections_cited,
                cases_cited=insights.cases_cited,
                full_text=order["full_text"],
                status="processed",
            )
        comparisons.append(
            {
                "id": order["id"],
                "case_no": order["case_no"],
                "bench": order["bench"],
                "old": old_snapshot,
                "new": new_snapshot,
            }
        )
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-extract existing orders and compare old vs new")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--use-gemini", action="store_true", help="Require Gemini 2.5 Flash extraction")
    parser.add_argument("--dry-run", action="store_true", help="Do not write updates back to DB")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--json-out", default="", help="Optional path to save comparison JSON")
    args = parser.parse_args()

    comps = reextract_orders(
        db_path=args.db_path,
        use_gemini=args.use_gemini,
        apply=not args.dry_run,
        limit=args.limit,
    )
    print(f"Re-extracted {len(comps)} orders (use_gemini={args.use_gemini}, applied={not args.dry_run})")
    for c in comps:
        print(f"[{c['case_no']} | {c['bench']}] disp: {c['old']['disposition']} -> {c['new']['disposition']} | secs: {len(c['old']['sections_cited'])} -> {len(c['new']['sections_cited'])}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(comps, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
