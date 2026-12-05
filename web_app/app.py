"""FastAPI web server for CESTAT LawPoint (search, shareable permalinks, on-demand PDF streaming)."""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from string import Template
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from scraper.benches import BENCHES, normalize_bench
from scraper.client import CestatClient
from scraper.db import DEFAULT_DB_PATH, Database
from scraper.orchestrator import parse_dd_mm_yyyy, run_orchestrator

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def get_db() -> Database:
    db_path = os.getenv("CESTAT_DB_PATH", str(DEFAULT_DB_PATH))
    return Database(db_path)


def _is_scrape_authorized(request: Request) -> bool:
    """Protect /api/scrape in public production deployments."""
    if os.getenv("PUBLIC_READONLY", "").strip().lower() in {"1", "true", "yes"}:
        return False

    admin_token = os.getenv("ADMIN_TOKEN", "").strip()
    if admin_token:
        supplied = request.headers.get("X-Admin-Token", "").strip()
        return supplied == admin_token

    client_host = request.client.host if request.client else ""
    return client_host in {"127.0.0.1", "::1", "localhost", "testclient"}


class ScrapeRequest(BaseModel):
    bench: str = Field(default="DELHI", description="Bench name or ALL")
    from_date: str = Field(..., description="DD-MM-YYYY")
    to_date: str = Field(..., description="DD-MM-YYYY")
    metadata_only: bool = Field(default=False)
    keep_pdf: bool = Field(default=False)
    workers: int = Field(default=5, ge=1, le=10)
    limit: int = Field(default=30, ge=1, le=500)


def create_app(db_path: str | Path | None = None) -> FastAPI:
    """Create and configure the CESTAT LawPoint FastAPI application."""
    if db_path is not None:
        os.environ["CESTAT_DB_PATH"] = str(db_path)

    app = FastAPI(
        title="CESTAT LawPoint",
        description="Searchable Key-Points Portal for CESTAT Final Orders",
        version="1.0.0",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        index_file = TEMPLATES_DIR / "index.html"
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/order/{order_id}", response_class=HTMLResponse)
    def order_permalink(order_id: int, request: Request) -> HTMLResponse:
        db = get_db()
        order = db.get_order_by_id(order_id, include_full_text=True)
        if not order:
            raise HTTPException(status_code=404, detail="Order not found")

        tmpl = Template((TEMPLATES_DIR / "order_detail.html").read_text(encoding="utf-8"))
        parties = f"{order['appellant']} vs {order['respondent']}".strip(" vs")
        og_title = f"{order['case_no']} ({order['bench']} · {order['order_date']}) — CESTAT LawPoint"
        og_desc = (
            order["core_issue"]
            or (order["key_points"][0] if order["key_points"] else "")
            or f"CESTAT Final Order in {parties}"
        )[:240]
        canonical_url = str(request.url)

        rendered = tmpl.safe_substitute(
            ORDER_ID=str(order_id),
            OG_TITLE=html.escape(og_title, quote=True),
            OG_DESC=html.escape(og_desc, quote=True),
            OG_URL=html.escape(canonical_url, quote=True),
            CASE_NO=html.escape(order["case_no"]),
            BENCH=html.escape(order["bench"]),
            ORDER_DATE=html.escape(order["order_date"]),
            DISPOSITION=html.escape(order["disposition"]),
            ORDER_JSON=json.dumps(order, ensure_ascii=False).replace("</", "<\\/"),
        )
        return HTMLResponse(rendered)

    @app.get("/api/stats")
    def api_stats() -> dict[str, Any]:
        db = get_db()
        stats = db.get_stats()
        stats["available_benches"] = sorted(BENCHES.keys())
        return stats

    @app.get("/api/search")
    def api_search(
        q: str = Query(default="", max_length=300),
        key_points_only: bool = Query(default=True),
        bench: str = Query(default=""),
        disposition: str = Query(default=""),
        appeal_type: str = Query(default=""),
        date_from: str = Query(default=""),
        date_to: str = Query(default=""),
        page: int = Query(default=1, ge=1),
        per_page: int = Query(default=15, ge=1, le=100),
    ) -> dict[str, Any]:
        db = get_db()
        return db.search_orders(
            query=q,
            key_points_only=key_points_only,
            bench=bench,
            disposition=disposition,
            appeal_type=appeal_type,
            date_from=date_from,
            date_to=date_to,
            page=page,
            per_page=per_page,
        )

    @app.get("/api/order/{order_id}")
    def api_order_detail(order_id: int) -> dict[str, Any]:
        db = get_db()
        order = db.get_order_by_id(order_id, include_full_text=True)
        if not order:
            raise HTTPException(status_code=404, detail="Order not found")
        return order

    @app.get("/api/order/{order_id}/pdf")
    def api_order_pdf(order_id: int, download: bool = Query(default=False)) -> Response:
        db = get_db()
        order = db.get_order_by_id(order_id, include_full_text=False)
        if not order:
            raise HTTPException(status_code=404, detail="Order not found")

        safe_case = re.sub(r"[^A-Za-z0-9._-]+", "_", order["case_no"]).strip("_") or f"order_{order_id}"
        filename = f"CESTAT_{order['bench']}_{safe_case}.pdf"
        disp_type = "attachment" if download else "inline"
        headers = {"Content-Disposition": f'{disp_type}; filename="{filename}"'}

        local_path = order.get("local_pdf_path") or ""
        if local_path and Path(local_path).is_file():
            pdf_bytes = Path(local_path).read_bytes()
            return Response(content=pdf_bytes, media_type="application/pdf", headers=headers)

        pdf_url = order.get("pdf_full_url") or ""
        if not pdf_url:
            raise HTTPException(status_code=404, detail="Official PDF URL unavailable")

        client = CestatClient()
        try:
            pdf_bytes = client.fetch_pdf_bytes(pdf_url)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to stream PDF from CESTAT: {exc}") from exc
        finally:
            client.close()

        return StreamingResponse(
            iter([pdf_bytes]),
            media_type="application/pdf",
            headers=headers,
        )

    @app.post("/api/scrape")
    def api_scrape(payload: ScrapeRequest, request: Request) -> JSONResponse:
        if not _is_scrape_authorized(request):
            raise HTTPException(
                status_code=403,
                detail="Scrape endpoint is restricted in public mode. Provide X-Admin-Token or run locally.",
            )

        try:
            start = parse_dd_mm_yyyy(payload.from_date)
            end = parse_dd_mm_yyyy(payload.to_date)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Dates must be DD-MM-YYYY") from exc

        if start > end:
            raise HTTPException(status_code=400, detail="from_date cannot be after to_date")

        if payload.bench.strip().upper() == "ALL":
            benches = list(BENCHES.keys())
        else:
            benches = [normalize_bench(payload.bench)[0]]

        db = get_db()
        result = run_orchestrator(
            db=db,
            benches=benches,
            from_date=start,
            to_date=end,
            chunk_days=31,
            workers=payload.workers,
            metadata_only=payload.metadata_only,
            keep_pdf=payload.keep_pdf,
            limit=payload.limit,
            resume=False,
        )
        return JSONResponse({"status": "completed", **result})

    return app


app = create_app()
