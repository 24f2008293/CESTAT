"""SQLite + FTS5 database layer for CESTAT LawPoint."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from scraper.benches import infer_appeal_type

DEFAULT_DB_PATH = Path(
    os.getenv(
        "CESTAT_DB_PATH",
        Path(__file__).resolve().parent.parent / "data" / "cestat_orders.db",
    )
)

KEY_POINT_FTS_COLS = (
    "core_issue",
    "key_points",
    "ratio_decidendi",
    "sections_cited",
    "cases_cited",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_dumps(value: list[str] | None) -> str:
    return json.dumps(value or [], ensure_ascii=False)


def _json_loads(value: str | None) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
        return [str(x) for x in parsed] if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        return []


def build_fts_query(raw_query: str, columns: tuple[str, ...] | None = None) -> str:
    """Convert arbitrary user input (e.g. 'Section 65B(44)' or 'ST/52273/2018') into safe FTS5 syntax."""
    text = (raw_query or "").strip()
    if not text:
        return ""

    # Preserve quoted phrases; split remaining tokens on non-alphanumeric separators.
    parts: list[str] = []
    pos = 0
    for match in re.finditer(r'"([^"]+)"', text):
        before = text[pos : match.start()]
        parts.extend(re.findall(r"[A-Za-z0-9]+", before))
        phrase_tokens = re.findall(r"[A-Za-z0-9]+", match.group(1))
        if phrase_tokens:
            parts.append('"' + " ".join(phrase_tokens) + '"')
        pos = match.end()
    parts.extend(re.findall(r"[A-Za-z0-9]+", text[pos:]))

    if not parts:
        return ""

    terms = [p if p.startswith('"') else f'"{p}"*' for p in parts]
    expr = " AND ".join(terms)
    if columns:
        col_group = "{" + " ".join(columns) + "}"
        return f"{col_group} : ({expr})"
    return expr


class Database:
    """Thread-safe SQLite + FTS5 wrapper for CESTAT orders and scrape checkpoints."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bench TEXT NOT NULL,
                    bench_id TEXT NOT NULL,
                    case_no TEXT NOT NULL,
                    appeal_type TEXT NOT NULL DEFAULT 'Other',
                    appellant TEXT NOT NULL DEFAULT '',
                    respondent TEXT NOT NULL DEFAULT '',
                    order_date TEXT NOT NULL DEFAULT '',
                    order_date_iso TEXT NOT NULL DEFAULT '',
                    final_order_no TEXT NOT NULL DEFAULT '',
                    coram TEXT NOT NULL DEFAULT '',
                    date_of_hearing TEXT NOT NULL DEFAULT '',
                    date_of_decision TEXT NOT NULL DEFAULT '',
                    related_appeals TEXT NOT NULL DEFAULT '[]',
                    all_appellants TEXT NOT NULL DEFAULT '[]',
                    is_cover_order INTEGER NOT NULL DEFAULT 0,
                    lead_case_no TEXT NOT NULL DEFAULT '',
                    needs_gemini INTEGER NOT NULL DEFAULT 1,
                    pdf_rel_url TEXT NOT NULL DEFAULT '',
                    pdf_full_url TEXT NOT NULL UNIQUE,
                    local_pdf_path TEXT NOT NULL DEFAULT '',
                    pdf_size_bytes INTEGER NOT NULL DEFAULT 0,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    extraction_method TEXT NOT NULL DEFAULT 'metadata_only',
                    core_issue TEXT NOT NULL DEFAULT '',
                    key_points TEXT NOT NULL DEFAULT '[]',
                    ratio_decidendi TEXT NOT NULL DEFAULT '',
                    disposition TEXT NOT NULL DEFAULT 'Pending',
                    sections_cited TEXT NOT NULL DEFAULT '[]',
                    cases_cited TEXT NOT NULL DEFAULT '[]',
                    full_text TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'metadata_only',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_orders_bench ON orders(bench);
                CREATE INDEX IF NOT EXISTS idx_orders_date_iso ON orders(order_date_iso DESC);
                CREATE INDEX IF NOT EXISTS idx_orders_case_no ON orders(case_no);
                CREATE INDEX IF NOT EXISTS idx_orders_disposition ON orders(disposition);
                CREATE INDEX IF NOT EXISTS idx_orders_appeal_type ON orders(appeal_type);
                CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);

                CREATE VIRTUAL TABLE IF NOT EXISTS orders_fts USING fts5(
                    case_no,
                    appellant,
                    respondent,
                    bench,
                    final_order_no,
                    core_issue,
                    key_points,
                    ratio_decidendi,
                    disposition,
                    sections_cited,
                    cases_cited,
                    full_text,
                    content='orders',
                    content_rowid='id',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS orders_ai AFTER INSERT ON orders BEGIN
                    INSERT INTO orders_fts(
                        rowid, case_no, appellant, respondent, bench, final_order_no,
                        core_issue, key_points, ratio_decidendi, disposition,
                        sections_cited, cases_cited, full_text
                    ) VALUES (
                        new.id, new.case_no, new.appellant, new.respondent, new.bench,
                        new.final_order_no, new.core_issue, new.key_points,
                        new.ratio_decidendi, new.disposition, new.sections_cited,
                        new.cases_cited, new.full_text
                    );
                END;

                CREATE TRIGGER IF NOT EXISTS orders_ad AFTER DELETE ON orders BEGIN
                    INSERT INTO orders_fts(
                        orders_fts, rowid, case_no, appellant, respondent, bench,
                        final_order_no, core_issue, key_points, ratio_decidendi,
                        disposition, sections_cited, cases_cited, full_text
                    ) VALUES (
                        'delete', old.id, old.case_no, old.appellant, old.respondent,
                        old.bench, old.final_order_no, old.core_issue, old.key_points,
                        old.ratio_decidendi, old.disposition, old.sections_cited,
                        old.cases_cited, old.full_text
                    );
                END;

                CREATE TRIGGER IF NOT EXISTS orders_au AFTER UPDATE ON orders BEGIN
                    INSERT INTO orders_fts(
                        orders_fts, rowid, case_no, appellant, respondent, bench,
                        final_order_no, core_issue, key_points, ratio_decidendi,
                        disposition, sections_cited, cases_cited, full_text
                    ) VALUES (
                        'delete', old.id, old.case_no, old.appellant, old.respondent,
                        old.bench, old.final_order_no, old.core_issue, old.key_points,
                        old.ratio_decidendi, old.disposition, old.sections_cited,
                        old.cases_cited, old.full_text
                    );
                    INSERT INTO orders_fts(
                        rowid, case_no, appellant, respondent, bench, final_order_no,
                        core_issue, key_points, ratio_decidendi, disposition,
                        sections_cited, cases_cited, full_text
                    ) VALUES (
                        new.id, new.case_no, new.appellant, new.respondent, new.bench,
                        new.final_order_no, new.core_issue, new.key_points,
                        new.ratio_decidendi, new.disposition, new.sections_cited,
                        new.cases_cited, new.full_text
                    );
                END;

                CREATE TABLE IF NOT EXISTS scrape_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bench TEXT NOT NULL,
                    from_date TEXT NOT NULL,
                    to_date TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'full',
                    status TEXT NOT NULL DEFAULT 'pending',
                    orders_found INTEGER NOT NULL DEFAULT 0,
                    orders_processed INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    UNIQUE(bench, from_date, to_date, mode)
                );
                """
            )
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(orders)").fetchall()
            }
            for col_name in ("related_appeals", "all_appellants"):
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE orders ADD COLUMN {col_name} TEXT NOT NULL DEFAULT '[]'"
                    )
            if "retry_count" not in existing_cols:
                conn.execute(
                    "ALTER TABLE orders ADD COLUMN retry_count INTEGER NOT NULL DEFAULT 0"
                )
            if "is_cover_order" not in existing_cols:
                conn.execute(
                    "ALTER TABLE orders ADD COLUMN is_cover_order INTEGER NOT NULL DEFAULT 0"
                )
            if "lead_case_no" not in existing_cols:
                conn.execute(
                    "ALTER TABLE orders ADD COLUMN lead_case_no TEXT NOT NULL DEFAULT ''"
                )
            if "needs_gemini" not in existing_cols:
                conn.execute(
                    "ALTER TABLE orders ADD COLUMN needs_gemini INTEGER NOT NULL DEFAULT 1"
                )

    def upsert_order_metadata(
        self,
        *,
        bench: str,
        bench_id: str,
        case_no: str,
        appellant: str,
        respondent: str,
        order_date: str,
        order_date_iso: str,
        pdf_rel_url: str,
        pdf_full_url: str,
        max_retries: int = 3,
    ) -> tuple[int, bool]:
        """Insert or update metadata for an order. Returns (order_id, needs_extraction)."""
        now = _utc_now()
        appeal_type = infer_appeal_type(case_no)
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id, status, retry_count FROM orders WHERE pdf_full_url = ?",
                (pdf_full_url,),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE orders
                    SET bench = ?, bench_id = ?, case_no = ?, appeal_type = ?,
                        appellant = ?, respondent = ?, order_date = ?, order_date_iso = ?,
                        pdf_rel_url = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        bench,
                        bench_id,
                        case_no,
                        appeal_type,
                        appellant,
                        respondent,
                        order_date,
                        order_date_iso,
                        pdf_rel_url,
                        now,
                        existing["id"],
                    ),
                )
                retries = int(existing["retry_count"] or 0)
                needs = existing["status"] != "processed" and retries < max_retries
                return int(existing["id"]), needs

            cur = conn.execute(
                """
                INSERT INTO orders (
                    bench, bench_id, case_no, appeal_type, appellant, respondent,
                    order_date, order_date_iso, pdf_rel_url, pdf_full_url,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'metadata_only', ?, ?)
                """,
                (
                    bench,
                    bench_id,
                    case_no,
                    appeal_type,
                    appellant,
                    respondent,
                    order_date,
                    order_date_iso,
                    pdf_rel_url,
                    pdf_full_url,
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid), True

    def update_order_extraction(
        self,
        order_id: int,
        *,
        local_pdf_path: str = "",
        pdf_size_bytes: int = 0,
        page_count: int = 0,
        extraction_method: str = "",
        final_order_no: str = "",
        coram: str = "",
        date_of_hearing: str = "",
        date_of_decision: str = "",
        related_appeals: list[str] | None = None,
        all_appellants: list[str] | None = None,
        is_cover_order: bool = False,
        lead_case_no: str = "",
        core_issue: str = "",
        key_points: list[str] | None = None,
        ratio_decidendi: str = "",
        disposition: str = "Disposed",
        sections_cited: list[str] | None = None,
        cases_cited: list[str] | None = None,
        full_text: str = "",
        status: str = "processed",
    ) -> None:
        now = _utc_now()
        method_lower = str(extraction_method).lower()
        needs_gemini = 0 if (method_lower.startswith("gemini") or "flash" in method_lower) else 1
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE orders
                SET local_pdf_path = ?,
                    pdf_size_bytes = ?,
                    page_count = ?,
                    extraction_method = ?,
                    final_order_no = ?,
                    coram = ?,
                    date_of_hearing = ?,
                    date_of_decision = ?,
                    related_appeals = ?,
                    all_appellants = ?,
                    is_cover_order = ?,
                    lead_case_no = ?,
                    needs_gemini = ?,
                    core_issue = ?,
                    key_points = ?,
                    ratio_decidendi = ?,
                    disposition = ?,
                    sections_cited = ?,
                    cases_cited = ?,
                    full_text = ?,
                    status = ?,
                    retry_count = 0,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    local_pdf_path,
                    pdf_size_bytes,
                    page_count,
                    extraction_method,
                    final_order_no,
                    coram,
                    date_of_hearing,
                    date_of_decision,
                    _json_dumps(related_appeals),
                    _json_dumps(all_appellants),
                    1 if is_cover_order else 0,
                    lead_case_no,
                    needs_gemini,
                    core_issue,
                    _json_dumps(key_points),
                    ratio_decidendi,
                    disposition,
                    _json_dumps(sections_cited),
                    _json_dumps(cases_cited),
                    full_text,
                    status,
                    now,
                    order_id,
                ),
            )

    def mark_order_failed(self, order_id: int, reason: str) -> int:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE orders
                SET status = 'failed',
                    extraction_method = ?,
                    retry_count = retry_count + 1,
                    updated_at = ?
                WHERE id = ?
                """,
                (reason[:120], _utc_now(), order_id),
            )
            row = conn.execute(
                "SELECT retry_count FROM orders WHERE id = ?",
                (order_id,),
            ).fetchone()
            return int(row["retry_count"]) if row else 0

    def get_pending_orders(
        self,
        *,
        limit: int = 100,
        benches: list[str] | None = None,
        newest_first: bool = True,
        max_retries: int = 3,
    ) -> list[dict[str, Any]]:
        order_dir = "DESC" if newest_first else "ASC"
        params: list[Any] = [max_retries]
        where = ["status != 'processed'", "retry_count < ?"]
        if benches:
            placeholders = ",".join("?" for _ in benches)
            where.append(f"bench IN ({placeholders})")
            params.extend(benches)
        params.append(limit)
        sql = f"""
            SELECT id, bench, bench_id, case_no, order_date, order_date_iso, pdf_full_url, retry_count
            FROM orders
            WHERE {' AND '.join(where)}
            ORDER BY order_date_iso {order_dir}, id {order_dir}
            LIMIT ?
        """
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_orders_for_reextract(
        self,
        *,
        limit: int | None = None,
        benches: list[str] | None = None,
        only_needs_gemini: bool = False,
    ) -> list[dict[str, Any]]:
        params: list[Any] = []
        where = ["full_text != ''"]
        if only_needs_gemini:
            where.append("(needs_gemini = 1 OR (extraction_method NOT LIKE 'gemini%' AND extraction_method NOT LIKE '%flash%'))")
        if benches:
            placeholders = ",".join("?" for _ in benches)
            where.append(f"bench IN ({placeholders})")
            params.extend(benches)
        limit_sql = ""
        if limit is not None and limit > 0:
            limit_sql = "LIMIT ?"
            params.append(limit)
        sql = f"""
            SELECT *
            FROM orders
            WHERE {' AND '.join(where)}
            ORDER BY order_date_iso DESC, id DESC
            {limit_sql}
        """
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._serialize_order(r, include_full_text=True) for r in rows]

    def link_cover_orders(self) -> int:
        """Link cover orders ('For order, see ...') to their lead order in the DB and copy issue/ratio."""
        updated = 0
        with self.connect() as conn:
            cover_rows = conn.execute(
                """
                SELECT id, lead_case_no, core_issue, ratio_decidendi, key_points, sections_cited
                FROM orders
                WHERE is_cover_order = 1 AND lead_case_no != ''
                """
            ).fetchall()
            for cov in cover_rows:
                lead = conn.execute(
                    """
                    SELECT core_issue, ratio_decidendi, key_points, sections_cited
                    FROM orders
                    WHERE case_no = ? AND is_cover_order = 0
                    ORDER BY order_date_iso DESC, id DESC
                    LIMIT 1
                    """,
                    (cov["lead_case_no"],),
                ).fetchone()
                if not lead:
                    continue
                new_issue = (
                    f"[Cover Order -> Lead: {cov['lead_case_no']}] {lead['core_issue']}"
                    if lead["core_issue"]
                    else cov["core_issue"]
                )
                new_ratio = lead["ratio_decidendi"] or cov["ratio_decidendi"]
                new_kps = lead["key_points"] if lead["key_points"] not in ("", "[]") else cov["key_points"]
                new_secs = lead["sections_cited"] if lead["sections_cited"] not in ("", "[]") else cov["sections_cited"]
                conn.execute(
                    """
                    UPDATE orders
                    SET core_issue = ?, ratio_decidendi = ?, key_points = ?, sections_cited = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_issue, new_ratio, new_kps, new_secs, _utc_now(), cov["id"]),
                )
                updated += 1
        return updated

    def is_job_completed(self, bench: str, from_date: str, to_date: str, mode: str) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT status FROM scrape_jobs WHERE bench = ? AND from_date = ? AND to_date = ? AND mode = ?",
                (bench, from_date, to_date, mode),
            ).fetchone()
            return bool(row and row["status"] == "completed")

    def record_scrape_job(
        self,
        *,
        bench: str,
        from_date: str,
        to_date: str,
        mode: str,
        status: str,
        orders_found: int = 0,
        orders_processed: int = 0,
        error_message: str = "",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO scrape_jobs (
                    bench, from_date, to_date, mode, status,
                    orders_found, orders_processed, error_message, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bench, from_date, to_date, mode) DO UPDATE SET
                    status = excluded.status,
                    orders_found = excluded.orders_found,
                    orders_processed = excluded.orders_processed,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    bench,
                    from_date,
                    to_date,
                    mode,
                    status,
                    orders_found,
                    orders_processed,
                    error_message[:500],
                    _utc_now(),
                ),
            )

    def _serialize_order(self, row: sqlite3.Row, include_full_text: bool = False) -> dict[str, Any]:
        item = {
            "id": row["id"],
            "bench": row["bench"],
            "bench_id": row["bench_id"],
            "case_no": row["case_no"],
            "appeal_type": row["appeal_type"],
            "appellant": row["appellant"],
            "respondent": row["respondent"],
            "order_date": row["order_date"],
            "order_date_iso": row["order_date_iso"],
            "final_order_no": row["final_order_no"],
            "coram": row["coram"],
            "date_of_hearing": row["date_of_hearing"],
            "date_of_decision": row["date_of_decision"],
            "related_appeals": _json_loads(row["related_appeals"]) if "related_appeals" in row.keys() else [],
            "all_appellants": _json_loads(row["all_appellants"]) if "all_appellants" in row.keys() else [],
            "is_cover_order": bool(row["is_cover_order"]) if "is_cover_order" in row.keys() else False,
            "lead_case_no": row["lead_case_no"] if "lead_case_no" in row.keys() else "",
            "needs_gemini": bool(row["needs_gemini"]) if "needs_gemini" in row.keys() else True,
            "pdf_rel_url": row["pdf_rel_url"],
            "pdf_full_url": row["pdf_full_url"],
            "has_local_pdf": bool(row["local_pdf_path"] and Path(row["local_pdf_path"]).exists()),
            "local_pdf_path": row["local_pdf_path"],
            "pdf_size_bytes": row["pdf_size_bytes"],
            "page_count": row["page_count"],
            "extraction_method": row["extraction_method"],
            "core_issue": row["core_issue"],
            "key_points": _json_loads(row["key_points"]),
            "ratio_decidendi": row["ratio_decidendi"],
            "disposition": row["disposition"],
            "sections_cited": _json_loads(row["sections_cited"]),
            "cases_cited": _json_loads(row["cases_cited"]),
            "status": row["status"],
            "updated_at": row["updated_at"],
        }
        if include_full_text:
            item["full_text"] = row["full_text"]
        return item

    def get_order_by_id(self, order_id: int, include_full_text: bool = True) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
            if not row:
                return None
            return self._serialize_order(row, include_full_text=include_full_text)

    def search_orders(
        self,
        *,
        query: str = "",
        key_points_only: bool = True,
        bench: str = "",
        disposition: str = "",
        appeal_type: str = "",
        date_from: str = "",
        date_to: str = "",
        page: int = 1,
        per_page: int = 20,
    ) -> dict[str, Any]:
        page = max(1, page)
        per_page = min(max(1, per_page), 100)
        offset = (page - 1) * per_page

        where_clauses: list[str] = []
        params: list[Any] = []
        joins = ""
        order_by = "o.order_date_iso DESC, o.id DESC"

        fts_expr = build_fts_query(
            query,
            columns=KEY_POINT_FTS_COLS if key_points_only else None,
        )
        if fts_expr:
            joins = "JOIN orders_fts f ON f.rowid = o.id"
            where_clauses.append("orders_fts MATCH ?")
            params.append(fts_expr)
            order_by = "bm25(orders_fts, 2.0, 1.5, 1.5, 1.0, 2.0, 5.0, 4.0, 4.0, 1.0, 3.0, 2.0, 0.5), o.order_date_iso DESC"

        if bench:
            where_clauses.append("o.bench = ?")
            params.append(bench.strip().upper())
        if disposition:
            where_clauses.append("LOWER(o.disposition) = LOWER(?)")
            params.append(disposition.strip())
        if appeal_type:
            where_clauses.append("LOWER(o.appeal_type) = LOWER(?)")
            params.append(appeal_type.strip())
        if date_from:
            where_clauses.append("o.order_date_iso >= ?")
            params.append(date_from.strip())
        if date_to:
            where_clauses.append("o.order_date_iso <= ?")
            params.append(date_to.strip())

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        count_sql = f"SELECT COUNT(*) AS cnt FROM orders o {joins} {where_sql}"
        data_sql = f"""
            SELECT o.*
            FROM orders o
            {joins}
            {where_sql}
            ORDER BY {order_by}
            LIMIT ? OFFSET ?
        """

        with self.connect() as conn:
            total = int(conn.execute(count_sql, params).fetchone()["cnt"])
            rows = conn.execute(data_sql, [*params, per_page, offset]).fetchall()
            items = [self._serialize_order(r, include_full_text=False) for r in rows]

        return {
            "total": total,
            "page": page,
            "per_page": per_page,
            "total_pages": max(1, (total + per_page - 1) // per_page),
            "key_points_only": key_points_only,
            "results": items,
        }

    def get_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            summary = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_orders,
                    SUM(CASE WHEN status = 'processed' THEN 1 ELSE 0 END) AS processed_orders,
                    SUM(CASE WHEN status = 'metadata_only' THEN 1 ELSE 0 END) AS metadata_only_orders,
                    SUM(CASE WHEN local_pdf_path != '' THEN 1 ELSE 0 END) AS local_pdfs,
                    MIN(NULLIF(order_date_iso, '')) AS earliest_date,
                    MAX(NULLIF(order_date_iso, '')) AS latest_date
                FROM orders
                """
            ).fetchone()
            bench_rows = conn.execute(
                "SELECT bench, COUNT(*) AS cnt FROM orders GROUP BY bench ORDER BY cnt DESC"
            ).fetchall()
            disp_rows = conn.execute(
                "SELECT disposition, COUNT(*) AS cnt FROM orders GROUP BY disposition ORDER BY cnt DESC"
            ).fetchall()
            type_rows = conn.execute(
                "SELECT appeal_type, COUNT(*) AS cnt FROM orders GROUP BY appeal_type ORDER BY cnt DESC"
            ).fetchall()

        return {
            "total_orders": int(summary["total_orders"] or 0),
            "processed_orders": int(summary["processed_orders"] or 0),
            "metadata_only_orders": int(summary["metadata_only_orders"] or 0),
            "local_pdfs": int(summary["local_pdfs"] or 0),
            "earliest_date": summary["earliest_date"] or "",
            "latest_date": summary["latest_date"] or "",
            "benches": {r["bench"]: int(r["cnt"]) for r in bench_rows},
            "dispositions": {r["disposition"]: int(r["cnt"]) for r in disp_rows},
            "appeal_types": {r["appeal_type"]: int(r["cnt"]) for r in type_rows},
        }
