"""HTTP client for querying final orders and streaming PDFs from cestat.gov.in."""

from __future__ import annotations

import html as html_lib
import re
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

import httpx

from scraper.benches import normalize_bench

BASE_URL = "https://cestat.gov.in"
STATUS_PAGE_URL = f"{BASE_URL}/final-order-status"
ORDER_API_URL = f"{BASE_URL}/order-status-web"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Referer": STATUS_PAGE_URL,
}


@dataclass(slots=True)
class OrderRecord:
    """Normalized metadata row returned by CESTAT's order-status-web endpoint."""

    bench: str
    bench_id: str
    case_no: str
    appellant: str
    respondent: str
    order_date: str
    order_date_iso: str
    pdf_rel_url: str
    pdf_full_url: str


def parse_order_date_iso(order_date: str) -> str:
    """Convert DD/MM/YYYY (or DD-MM-YYYY) to YYYY-MM-DD for reliable sorting/filtering."""
    cleaned = order_date.strip()
    m = re.match(r"^(\d{2})[/\-](\d{2})[/\-](\d{4})$", cleaned)
    if not m:
        return ""
    day, month, year = m.groups()
    return f"{year}-{month}-{day}"


def _clean_party_html(raw: str) -> tuple[str, str]:
    """Split 'APPELLANT<br>vs<br>RESPONDENT' into clean (appellant, respondent)."""
    text = html_lib.unescape(raw or "")
    parts = re.split(r"<br\s*/?>\s*vs\.?\s*<br\s*/?>", text, flags=re.IGNORECASE)
    if len(parts) < 2:
        parts = re.split(r"\bvs\.?\b", re.sub(r"<[^>]+>", " ", text), maxsplit=1, flags=re.IGNORECASE)
    clean = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()
    appellant = clean(parts[0]) if parts else ""
    respondent = clean(parts[1]) if len(parts) > 1 else ""
    return appellant, respondent


def _extract_pdf_url(cell_html: str) -> tuple[str, str]:
    """Extract relative and absolute PDF URL from the anchor tag in column 4."""
    m = re.search(r'href=["\']([^"\']+)["\']', cell_html or "", flags=re.IGNORECASE)
    if not m:
        return "", ""
    rel = m.group(1).strip()
    normalized = rel.lstrip("./")
    full = urljoin(f"{BASE_URL}/", normalized)
    return rel, full


class CestatClient:
    """Thread-safe HTTP client for cestat.gov.in with CSRF management and retries."""

    def __init__(self, timeout: float = 30.0, max_retries: int = 3) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self._local = threading.local()

    def _get_client(self) -> httpx.Client:
        client = getattr(self._local, "client", None)
        if client is None or client.is_closed:
            client = httpx.Client(
                timeout=self.timeout,
                follow_redirects=True,
                headers=DEFAULT_HEADERS,
            )
            self._local.client = client
        return client

    def _refresh_csrf(self) -> str:
        client = self._get_client()
        resp = client.get(STATUS_PAGE_URL)
        resp.raise_for_status()
        m = re.search(
            r'name=["\']csrf_test_name["\']\s+value=["\']([^"\']+)["\']',
            resp.text,
        )
        if not m:
            m = re.search(
                r'<meta\s+name=["\']csrf_test_name["\']\s+content=["\']([^"\']+)["\']',
                resp.text,
            )
        if not m:
            raise RuntimeError("Could not locate csrf_test_name token on cestat.gov.in")
        token = m.group(1)
        self._local.csrf_token = token
        return token

    def fetch_orders(self, bench: str, from_date: str, to_date: str) -> list[OrderRecord]:
        """Query final orders for a bench and date range (DD-MM-YYYY)."""
        bench_name, bench_id = normalize_bench(bench)
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                csrf = getattr(self._local, "csrf_token", None) or self._refresh_csrf()
                client = self._get_client()
                payload = {
                    "csrf_test_name": csrf,
                    "s": "s",
                    "bench": bench_id,
                    "order_type": "F",
                    "tab": "4",
                    "from": from_date,
                    "to": to_date,
                    "captcha_code": "111111",
                }
                resp = client.post(
                    ORDER_API_URL,
                    data=payload,
                    headers={"X-Requested-With": "XMLHttpRequest"},
                )
                if resp.status_code in (403, 419):
                    self._refresh_csrf()
                    continue
                resp.raise_for_status()
                body: dict[str, Any] = resp.json()
                if "csrf_token" in body and body["csrf_token"]:
                    self._local.csrf_token = body["csrf_token"]
                rows = body.get("data", [])
                if not isinstance(rows, list):
                    return []
                records: list[OrderRecord] = []
                for row in rows:
                    if not isinstance(row, list) or len(row) < 5:
                        continue
                    case_no = re.sub(r"\s+", " ", html_lib.unescape(str(row[1]))).strip()
                    appellant, respondent = _clean_party_html(str(row[2]))
                    order_date = str(row[3]).strip()
                    pdf_rel, pdf_full = _extract_pdf_url(str(row[4]))
                    if not pdf_full:
                        continue
                    records.append(
                        OrderRecord(
                            bench=bench_name,
                            bench_id=bench_id,
                            case_no=case_no,
                            appellant=appellant,
                            respondent=respondent,
                            order_date=order_date,
                            order_date_iso=parse_order_date_iso(order_date),
                            pdf_rel_url=pdf_rel,
                            pdf_full_url=pdf_full,
                        )
                    )
                return records
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                last_err = exc
                self._local.csrf_token = None
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)

        raise RuntimeError(
            f"Failed to query {bench_name} ({from_date} to {to_date}): {last_err}"
        )

    def fetch_pdf_bytes(self, pdf_url: str) -> bytes:
        """Download a CESTAT PDF into memory and verify its %PDF- signature."""
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                client = self._get_client()
                resp = client.get(pdf_url)
                resp.raise_for_status()
                content = resp.content
                if not content.startswith(b"%PDF-"):
                    raise ValueError(
                        f"Invalid PDF payload from {pdf_url} (starts with {content[:20]!r})"
                    )
                return content
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.2 * attempt)
        raise RuntimeError(f"Failed to download PDF {pdf_url}: {last_err}")

    def close(self) -> None:
        client = getattr(self._local, "client", None)
        if client is not None and not client.is_closed:
            client.close()
