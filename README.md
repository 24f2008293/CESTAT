# CESTAT LawPoint — Final Orders Scraper & Key-Points Search Portal

**CESTAT LawPoint** indexes Final Orders across all 9 regional benches of the Customs, Excise and Service Tax Appellate Tribunal (`cestat.gov.in`), extracts structured legal **key points**, **core issues**, **ratio decidendi**, and **cited sections**, and serves a fast full-text search web portal with on-demand official PDF streaming.

## Regional Benches Supported
`DELHI`, `MUMBAI`, `KOLKATA`, `CHENNAI`, `BANGALORE`, `AHMEDABAD`, `ALLAHABAD`, `CHANDIGARH`, `HYDERABAD`

## Architecture (Option 1: Lightweight Storage Mode)
- **Scraper (`scraper/client.py`, `scraper/orchestrator.py`, `scraper/batch_scraper.py`)**: Queries `POST https://cestat.gov.in/order-status-web` using date-chunked slices across all 9 benches, validates PDFs (`%PDF-`), and processes them concurrently in memory (`--no-keep-pdf` default) with resumable `scrape_jobs` checkpoints.
- **Text & OCR Parser (`extractor/text_parser.py`)**: Uses `PyMuPDF` (`pymupdf`) with automatic OCR fallback (`rapidocr_onnxruntime` / `pytesseract`) for scanned orders.
- **Key-Points Extractor (`extractor/key_points_extractor.py`)**: Extracts `core_issue`, `key_points`, `ratio_decidendi`, `disposition`, `sections_cited`, `cases_cited`, `coram`, and `final_order_no` (supports `GEMINI_API_KEY` with Gemini 2.5 Flash or enhanced rule-based legal NLP).
- **Database (`scraper/db.py`)**: SQLite with **FTS5** virtual table (`orders_fts`) supporting sub-50ms search restricted to **Key Points Alone** or full order text.
- **Web App (`web_app/app.py`, `web_app/templates/`)**: FastAPI + Uvicorn portal featuring:
  - **Search Important Key Points Alone** toggle
  - Bench, Disposition, Appeal Type & Date filters
  - Shareable permalinks (`/order/<id>`) with Open Graph preview tags
  - Copy Key Points, inline PDF Viewer Modal, and on-demand PDF streaming (`/api/order/<id>/pdf`)

## Quick Start

```bash
pip install -r requirements.txt

# 1. Scrape a sample batch (Option 1 lightweight mode: no raw PDFs saved to disk)
python -m scraper.batch_scraper --bench DELHI --from-date 01-11-2024 --to-date 05-11-2024 --no-keep-pdf

# 2. Or run two-tier historical backfill (2016 - present)
python -m scraper.orchestrator --from-date 01-11-2016 --metadata-only
python -m scraper.orchestrator --process-pending 200 --workers 8 --no-keep-pdf

# 3. Start the CESTAT LawPoint web portal
uvicorn web_app.app:app --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` in your browser.
