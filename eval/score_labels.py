"""Evaluate rules vs Gemini 2.5 Flash predictions against manual gold labels in eval/blind_30_labels.json."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from extractor.key_points_extractor import extract_with_gemini
from scraper.db import Database

LABELS_PATH = Path(__file__).resolve().parent / "blind_30_labels.json"


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _norm_sec_set(items: list[str]) -> set[str]:
    return {re.sub(r"\s+", " ", s.strip().lower()) for s in items if s.strip()}


def score_model(records: list[dict], pred_key: str) -> dict[str, str]:
    labeled = [r for r in records if r.get("gold_disposition")]
    if not labeled:
        return {"error": "No gold_disposition labels filled yet."}

    n = len(labeled)
    disp_ok = 0
    issue_ok = 0
    ratio_ok = 0
    sec_ok = 0
    available = 0

    for r in labeled:
        pred = r.get(pred_key)
        if not pred:
            continue
        available += 1
        if pred.get("disposition", "").strip().lower() == r["gold_disposition"].strip().lower():
            disp_ok += 1
        if _jaccard(pred.get("core_issue", ""), r.get("gold_core_issue", "")) >= 0.35:
            issue_ok += 1

        gold_ratio = r.get("gold_ratio", "").strip()
        pred_ratio = pred.get("ratio_decidendi", "").strip()
        if (not gold_ratio and not pred_ratio) or (gold_ratio and _jaccard(pred_ratio, gold_ratio) >= 0.30):
            ratio_ok += 1

        gold_secs = _norm_sec_set(r.get("gold_sections") or [])
        pred_secs = _norm_sec_set(pred.get("sections_cited") or [])
        if gold_secs == pred_secs or (gold_secs and len(gold_secs & pred_secs) / len(gold_secs) >= 0.75):
            sec_ok += 1

    if available == 0:
        return {"status": f"No predictions present for {pred_key}"}

    return {
        "evaluated": f"{available}/{n}",
        "disposition": f"{disp_ok}/{available} ({100*disp_ok/available:.1f}%)",
        "core_issue": f"{issue_ok}/{available} ({100*issue_ok/available:.1f}%)",
        "ratio": f"{ratio_ok}/{available} ({100*ratio_ok/available:.1f}%)",
        "sections": f"{sec_ok}/{available} ({100*sec_ok/available:.1f}%)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gemini (optional) and score rules vs Gemini on blind_30_labels.json")
    parser.add_argument("--labels", default=str(LABELS_PATH))
    parser.add_argument("--db-path", default="data/blind_30.db")
    parser.add_argument("--run-gemini", action="store_true", help="Populate gemini_pred using GEMINI_API_KEY")
    args = parser.parse_args()

    labels_file = Path(args.labels)
    records = json.loads(labels_file.read_text(encoding="utf-8"))

    if args.run_gemini:
        if not os.getenv("GEMINI_API_KEY", "").strip():
            raise SystemExit("GEMINI_API_KEY is not set.")
        db = Database(args.db_path)
        for rec in records:
            order = db.get_order_by_id(rec["id"], include_full_text=True)
            if not order or not order.get("full_text"):
                continue
            g = extract_with_gemini(order["full_text"], case_no=order["case_no"])
            if g is not None:
                rec["gemini_pred"] = {
                    "disposition": g.disposition,
                    "core_issue": g.core_issue,
                    "ratio_decidendi": g.ratio_decidendi,
                    "sections_cited": g.sections_cited,
                }
        labels_file.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Updated {labels_file} with Gemini 2.5 Flash predictions.")

    print("Rules accuracy :", score_model(records, "rules_pred"))
    print("Gemini accuracy:", score_model(records, "gemini_pred"))


if __name__ == "__main__":
    main()
