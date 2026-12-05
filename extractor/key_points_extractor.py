"""Structured legal key-point extraction (Gemini 2.5 Flash + enhanced rule-based NLP)."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
import httpx

from scraper.benches import infer_appeal_type

load_dotenv()

logger = logging.getLogger(__name__)

ALLOWED_DISPOSITIONS: tuple[str, ...] = (
    "Allowed",
    "Partly Allowed",
    "Dismissed",
    "Remanded",
    "Withdrawn",
    "Disposed",
    "Unknown",
)
_DISPOSITION_CANONICAL: dict[str, str] = {d.lower(): d for d in ALLOWED_DISPOSITIONS}


class GeminiQuotaExhausted(RuntimeError):
    """Raised when Gemini daily free-tier quota is exhausted or a fatal 401/403/404 stops the run."""


class GeminiRateLimiter:
    """Thread-safe throttle, 429 backoff, and daily-quota stop tracker for Gemini API."""

    def __init__(self, min_interval_sec: float | None = None, max_429_retries: int = 3) -> None:
        self.min_interval_sec = (
            float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "4.2"))
            if min_interval_sec is None
            else float(min_interval_sec)
        )
        self.max_429_retries = max_429_retries
        self._lock = threading.Lock()
        self._last_call_ts = 0.0
        self.quota_used = 0
        self.quota_exhausted = False

    def reset(self) -> None:
        with self._lock:
            self.quota_used = 0
            self.quota_exhausted = False
            self._last_call_ts = 0.0

    def wait_slot(self) -> None:
        with self._lock:
            if self.quota_exhausted:
                raise GeminiQuotaExhausted("Gemini daily quota exhausted.")
            now = time.monotonic()
            elapsed = now - self._last_call_ts
            if self._last_call_ts > 0 and elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_call_ts = time.monotonic()
            self.quota_used += 1

    def mark_quota_exhausted(self) -> None:
        with self._lock:
            self.quota_exhausted = True


DEFAULT_GEMINI_LIMITER = GeminiRateLimiter()


def _is_daily_quota_error(status_code: int, body_text: str) -> bool:
    if status_code not in (429, 403):
        return False
    lower = (body_text or "").lower()
    daily_markers = (
        "generaterequestsperday",
        "perday",
        "daily",
        "quota_limit_value\": \"0\"",
        "rpd",
    )
    return any(m in lower for m in daily_markers)

ABBREVIATIONS = (
    "M/s",
    "No",
    "Nos",
    "Ltd",
    "Pvt",
    "Co",
    "Corp",
    "Inc",
    "vs",
    "v",
    "Smt",
    "Shri",
    "Mr",
    "Ms",
    "Mrs",
    "Dr",
    "Ld",
    "Adv",
    "Hon",
    "Hon'ble",
    "w.e.f",
    "i.e",
    "e.g",
    "viz",
    "etc",
    "Dt",
    "dt",
    "Rs",
    "Sec",
    "Art",
    "Para",
    "Reg",
    "Cl",
    "Sr",
    "Vol",
    "Ch",
    "Supp",
    "Supra",
    "Ibid",
    "Tri",
    "LB",
    "SC",
    "HC",
    "Del",
    "Bom",
    "Mad",
    "Cal",
    "All",
    "Guj",
    "Kar",
    "A.P",
    "P&H",
    "U.O.I",
    "O.I.O",
    "O.I.A",
    "S.C.N",
    "C.B.L.R",
    "St",
)

ACT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"Customs\s+Brokers\s+Licensing\s+Regulations(?:\s*\(CBLR\))?(?:,\s*|\s+)2018|\bCBLR(?:,\s*|\s+)2018|\b2018\s+Regulations\b", "CBLR, 2018"),
    (r"Customs\s+House\s+Agents\s+Licensing\s+Regulations(?:,\s*|\s+)?\d{0,4}|\bCHALR\b", "CHALR, 1984"),
    (r"Customs\s+Valuation\s*\([^)]+\)\s*Rules(?:,\s*|\s+)2007|\bCustoms\s+Valuation\s+Rules(?:,\s*|\s+)2007", "Customs Valuation Rules, 2007"),
    (r"Cenvat\s+Credit\s+Rules(?:,\s*|\s+)2004", "Cenvat Credit Rules, 2004"),
    (r"Central\s+Excise\s+Rules(?:,\s*|\s+)2002", "Central Excise Rules, 2002"),
    (r"Central\s+Excise\s+Rules(?:,\s*|\s+)1944", "Central Excise Rules, 1944"),
    (r"Service\s+Tax\s+Rules(?:,\s*|\s+)1994", "Service Tax Rules, 1994"),
    (r"Service\s+Tax\s*\(Determination\s+of\s+Value\)\s*Rules(?:,\s*|\s+)2006", "Service Tax (Determination of Value) Rules, 2006"),
    (r"Customs\s+Act(?:,\s*|\s+)1962", "Customs Act, 1962"),
    (r"Central\s+Excise\s+Act(?:,\s*|\s+)1944", "Central Excise Act, 1944"),
    (r"Finance\s+Act(?:,\s*|\s+)1994|\bFinance\s+Act\b(?!\s*,?\s*\d{4})", "Finance Act, 1994"),
    (r"Central\s+Goods(?:\s+and|\s*,)\s+Service[s]?\s+Tax\s+Act(?:,\s*|\s+)?\d{0,4}|\bCGST\s+Act(?:,\s*|\s+)?\d{0,4}", "CGST Act, 2017"),
)

APPEAL_PREFIX_MAP = {
    "CUSTOMS": "C",
    "EXCISE": "E",
    "CENTRAL EXCISE": "E",
    "SERVICE TAX": "ST",
    "ANTI-DUMPING": "AD",
    "ANTIDUMPING": "AD",
    "CST": "CST",
}


@dataclass(slots=True)
class ExtractedOrderInsights:
    """Structured legal features extracted from a CESTAT Final Order."""

    final_order_no: str = ""
    coram: str = ""
    date_of_hearing: str = ""
    date_of_decision: str = ""
    related_appeals: list[str] = field(default_factory=list)
    all_appellants: list[str] = field(default_factory=list)
    appeal_appellant_pairs: list[tuple[str, str]] = field(default_factory=list)
    is_cover_order: bool = False
    lead_case_no: str = ""
    core_issue: str = ""
    key_points: list[str] = field(default_factory=list)
    ratio_decidendi: str = ""
    disposition: str = "Disposed"
    sections_cited: list[str] = field(default_factory=list)
    cases_cited: list[str] = field(default_factory=list)
    extractor_used: str = "rules"


def _extract_appellant_from_block(blk: str) -> str:
    """Extract a single appellant name from its own cause-title block."""
    # Restrict to the appellant half before 'versus' / 'Vs.'
    app_half = re.split(r"\n\s*(?:versus|vs\.?)\b", blk, maxsplit=1, flags=re.IGNORECASE)[0]
    m_app = re.search(
        r"(?:passed\s+by[^\]]+\]\s*|\]\s*|\)\s*\n|\bOF\s+\d{4}\s*\n)([\s\S]{2,350}?)(?:\n\s*|[ \t]+)[.\u2026:]*\s*Appellants?\s*(?:\n|$)",
        app_half,
        re.IGNORECASE,
    )
    if not m_app:
        m_app = re.search(
            r"(?:^|\n)([A-Z][A-Za-z0-9&.,'()/\-\s]{2,180}?)(?:\n|[ \t]+)[.\u2026:]*\s*Appellants?\s*(?:\n|$)",
            app_half,
            re.IGNORECASE,
        )
    if not m_app:
        return ""
    candidate_lines = [
        re.sub(r"\s+", " ", ln).strip(" .\u2026:-")
        for ln in m_app.group(1).splitlines()
        if ln.strip()
    ]
    cleaned_lines: list[str] = []
    for ln in candidate_lines:
        if ln.startswith("[") or ln.startswith("(") or re.match(r"^(?:Arising|passed|Order|Appeal|CUSTOMS|EXCISE|SERVICE)", ln, re.I):
            continue
        if re.match(r"^\d+[\s,/\-]", ln):
            break
        if re.search(r"\b(?:Floor|Tower|Building|Road|Marg|Street|Estate|Area|Nagar|Plaza|Chambers|Apartment|Suit|Suite|PIN|Mumbai|Delhi|Surat|Gujarat|Gujrat|Maharashtra|Rajasthan|Uttarakhand)\b|\d{6}", ln, re.I):
            break
        cleaned_lines.append(ln)
        if len(cleaned_lines) >= 2:
            break
    if not cleaned_lines:
        return ""
    name = re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip(" ,.")
    name = re.sub(r"^M/s\.?\s+", "", name, flags=re.I)
    if len(name) < 3 or "VERSUS" in name.upper():
        return ""
    return name


def _extract_common_order_entities(
    text: str,
    primary_case_no: str = "",
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Extract all appeal numbers, appellants, and per-block (appeal_no, appellant) pairs."""
    header_end = re.search(
        r"\b(?:APPEARANCE\s*:|CORAM\s*:|FINAL\s+ORDER\s+NO|DATE\s+OF\s+(?:HEARING|DECISION))",
        text[:6500],
        re.IGNORECASE,
    )
    head = text[: header_end.start()] if header_end else text[:2000]

    appeals: list[str] = []
    seen_appeals: set[str] = set()
    if primary_case_no:
        norm_primary = re.sub(r"\s+", "", primary_case_no).upper()
        appeals.append(norm_primary)
        seen_appeals.add(norm_primary)

    appeal_pat = re.compile(
        r"\b(CUSTOMS|CENTRAL\s+EXCISE|EXCISE|SERVICE\s+TAX|ANTI-?DUMPING|CST)\s+"
        r"APPEAL\s+NO\.?\s*[:\-]?\s*(\d{1,7})\s+OF\s+(\d{4})\b",
        re.IGNORECASE,
    )
    for m in appeal_pat.finditer(head):
        kind_key = re.sub(r"\s+", " ", m.group(1).upper())
        prefix = APPEAL_PREFIX_MAP.get(kind_key, "O")
        code = f"{prefix}/{m.group(2)}/{m.group(3)}"
        if code not in seen_appeals:
            seen_appeals.add(code)
            appeals.append(code)

    appellants: list[str] = []
    seen_apps: set[str] = set()
    pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    blocks = re.split(
        r"\n\s*(?:WITH|AND)\s*\n|(?=(?:CUSTOMS|CENTRAL\s+EXCISE|EXCISE|SERVICE\s+TAX|ANTI-?DUMPING)\s+APPEAL\s+NO)",
        head,
        flags=re.IGNORECASE,
    )
    for blk in blocks:
        m_ap = appeal_pat.search(blk)
        blk_appeal = ""
        if m_ap:
            kind_key = re.sub(r"\s+", " ", m_ap.group(1).upper())
            blk_appeal = f"{APPEAL_PREFIX_MAP.get(kind_key, 'O')}/{m_ap.group(2)}/{m_ap.group(3)}"
        elif len(appeals) == 1:
            blk_appeal = appeals[0]

        name = _extract_appellant_from_block(blk)
        if not name:
            continue
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key and key not in seen_apps:
            seen_apps.add(key)
            appellants.append(name)
        if blk_appeal and (blk_appeal, name) not in seen_pairs:
            seen_pairs.add((blk_appeal, name))
            pairs.append((blk_appeal, name))

    return appeals, appellants, pairs


def _strip_headers_and_footnotes(text: str, case_no: str = "", related_appeals: list[str] | None = None) -> str:
    """Remove page numbers, running case headers, footnotes, and inline footnote digits."""
    lines = text.splitlines()
    case_tokens = {re.sub(r"\s+", "", case_no).upper()} if case_no else set()
    for ap in related_appeals or []:
        case_tokens.add(re.sub(r"\s+", "", ap).upper())

    cleaned: list[str] = []
    in_bracketed_footnote = False

    for raw_ln in lines:
        s = raw_ln.strip()
        if not s:
            if in_bracketed_footnote:
                continue
            # Keep paragraph break only if the previous kept line actually ended a sentence/heading.
            if cleaned and re.search(r"[.!?:\"'\])]$", cleaned[-1]):
                cleaned.append("")
            continue

        if in_bracketed_footnote:
            if "]" in s:
                in_bracketed_footnote = False
            continue

        # 1. Bracketed footnote start: "1 [customs broker licence no. 11/145]"
        if re.match(r"^\d{1,2}\s+\[", s):
            if "]" not in s:
                in_bracketed_footnote = True
            continue

        # 2. Unbracketed footnotes: "1 the appellant", "2 Order-in-Appeal...", "10 2020(13) GSTL...", "12 Interim Order..."
        if re.match(
            r"^\d{1,2}\s+(?:the\s+(?:appellant|respondent|impugned\s+order|SCN|20\d{2}\s+Regulations|Commissioner|Department|Revenue|assessee)|"
            r"order-in-(?:appeal|original)\b|SCN\b|GTA\b|BAS\b|CBLR\b|[A-Z]{2,6}$|"
            r"(?:19|20)\d{2}\s*\(\d+\)|(?:Interim|Final)\s+Order\s+No\.?)",
            s,
            re.IGNORECASE,
        ):
            continue

        # 3. Standalone page numbers ("2", "Page 3", "- 4 -")
        if re.fullmatch(r"(?:Page\s*)?\d{1,3}|-\s*\d{1,3}\s*-", s, re.IGNORECASE):
            continue

        # 4. Running case headers across pages ("C/85142 & 85144/2024", "ST/50041-50042/2017", "Excise Appeal No. 86114 of 2014")
        compact = re.sub(r"\s+", "", s).upper()
        if compact in case_tokens:
            continue
        if re.fullmatch(
            r"(?:ST|C|E|AD|CST)/\s*\d+(?:\s*(?:&|-|to)\s*\d+)*\s*/\s*\d{4}",
            s,
            re.IGNORECASE,
        ):
            continue
        if re.fullmatch(
            r"(?:CUSTOMS|CENTRAL\s+EXCISE|EXCISE|SERVICE\s+TAX|ANTI-?DUMPING)\s+APPEAL\s+NO\.?\s*[:\-]?\s*\d+\s+OF\s+\d{4}",
            s,
            re.IGNORECASE,
        ):
            continue

        cleaned.append(s)

    joined = "\n".join(cleaned)
    # Remove inline superscript footnote markers glued to the end of words: "licence1," -> "licence,", "Delhi2." -> "Delhi."
    joined = re.sub(r"([a-z]{3,})([1-9])(?=[,.;:\s]|$)", r"\1", joined)
    joined = re.sub(r"(\b(?:Ltd|Pvt)\.)([1-9])(?=[,.;:\s]|$)", r"\1", joined)
    # Remove inline multi-footnote citation sequences like "10 2020(13) GSTL-OL-173 (MP) 11 2022(66) GSTL 434 (Kar.)"
    joined = re.sub(
        r"(?:\b\d{1,2}\s+(?:(?:19|20)\d{2}\s*\(\d+\)\s*(?:ELT|STR|GSTL|RLT|TMI|SCC)[^\n]{5,70}|(?:Interim|Final)\s+Order\s+No\.?[^\n]{5,70})){2,}",
        " ",
        joined,
        flags=re.IGNORECASE,
    )
    return joined


def _extract_header_metadata(text: str) -> tuple[str, str, str, str]:
    """Extract Final Order No (including ranges like 86679-86680/2024), Coram, and Dates."""
    head = text[:4000]
    fo_match = re.search(
        r"FINAL\s+ORDER\s+NOs?\.?\s*[:\-]?\s*([A-Z0-9/\-\s&]+?/\s*\d{4})\b",
        head,
        re.IGNORECASE,
    )
    final_order_no = ""
    if fo_match:
        raw_fo = re.sub(r"\s+", " ", fo_match.group(1)).strip()
        raw_fo = re.sub(r"\s*([/\-])\s*", r"\1", raw_fo)
        final_order_no = raw_fo

    coram = ""
    coram_match = re.search(
        r"CORAM\s*:?\s*(.+?)(?=FINAL\s+ORDER|DATE\s+OF\s+HEARING|DATE\s+OF\s+DECISION)",
        head,
        re.IGNORECASE | re.DOTALL,
    )
    if coram_match:
        coram_lines = [
            re.sub(r"\s+", " ", ln).strip()
            for ln in coram_match.group(1).splitlines()
            if ln.strip()
        ]
        coram = "; ".join(coram_lines[:4])[:260]

    doh_match = re.search(
        r"DATE\s+OF\s+HEARING(?:/\s*DECISION)?\s*[:\-]?\s*([A-Za-z0-9,./\-\s]{6,22}?\d{4})",
        head,
        re.IGNORECASE,
    )
    dod_match = re.search(
        r"DATE\s+OF\s+(?:HEARING/\s*)?DECISION\s*[:\-]?\s*([A-Za-z0-9,./\-\s]{6,22}?\d{4})",
        head,
        re.IGNORECASE,
    )
    clean_dt = lambda m: re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
    return final_order_no, coram, clean_dt(doh_match), clean_dt(dod_match)


def _locate_body_text(text: str) -> str:
    """Strip cause title, DATE/FINAL ORDER/PER lines, judge names, and trailing signatures."""
    matches = list(
        re.finditer(
            r"(?:DATE\s+OF\s+(?:HEARING/\s*)?DECISION[^\n]*\n(?:\s*\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}\s*\n)?|"
            r"DATE\s+OF\s+HEARING[^\n]*\n(?:\s*\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}\s*\n)?|"
            r"FINAL\s+ORDER\s+NOs?\.?[^\n]*\n)",
            text[:5500],
            re.IGNORECASE,
        )
    )
    body = text[matches[-1].end() :] if matches else text

    # Strip leading date lines, "PER: <Judge>" lines, "ORDER" heading, and single-line ALL-CAPS judge/author headers
    leading_ci_noise = (
        r"^[ \t]*(?:DATE[ \t]*[:\-]?[ \t]*)?\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}[ \t]*(?:\n|$)",
        r"^[ \t]*(?:PER[ \t]*:[^\n]{2,70}|ORDERSHEET|ORDER)[ \t]*(?:\n|$)",
    )
    leading_cs_author = (
        r"^[ \t]*(?:HON'BLE[ \t]+|JUSTICE[ \t]+|DR\.?[ \t]+|SHRI[ \t]+|MS\.?[ \t]+)*"
        r"(?:[A-Z][A-Z.]{1,18}(?:[ \t]+[A-Z][A-Z.]{0,18}){1,4}):?[ \t]*(?:\n|$)"
    )
    for _ in range(6):
        changed = False
        for pat in leading_ci_noise:
            new_body = re.sub(pat, "", body, count=1, flags=re.IGNORECASE)
            if new_body != body:
                body = new_body
                changed = True
        new_body = re.sub(leading_cs_author, "", body, count=1)
        if new_body != body:
            body = new_body
            changed = True
        if not changed:
            break

    # Strip inline leading "05/11/2024 PER: C. J. MATHEW " if reflowed on same line
    body = re.sub(
        r"^(?:\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}[ \t]+)?PER[ \t]*:[ \t]*(?:(?:JUSTICE|DR\.?|MR\.?|MS\.?)[ \t]+)?(?:[A-Z]\.?[ \t]*){0,4}[A-Z]{2,}(?:[ \t]+[A-Z]{2,})*:?[ \t]+",
        "",
        body.lstrip(),
        flags=re.IGNORECASE,
    )

    # Strip trailing signature / pronouncement / Chennai DRAFT dispatch blocks
    body = re.sub(
        r"(?:[\[(](?:Order|Operative[ \t]+part|Dictated|Pronounced)[^\n]*(?:pronounced|dictated|open[ \t]+court|\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})|\b(?:Order|Dictated)[ \t]+and[ \t]+pronounced[ \t]+in[ \t]+the[ \t]+open[ \t]+court\b)[\s\S]{0,900}$",
        "",
        body,
        flags=re.IGNORECASE,
    )
    body = re.sub(
        r"\n\s*(?:Sd/?-?\s*\n\s*)?(?:\([A-Z.\s]{3,45}\)\s*\n\s*){1,2}(?:MEMBER|PRESIDENT)[\s\S]{0,600}$",
        "",
        body,
        flags=re.IGNORECASE,
    )
    body = re.sub(
        r"\n[ \t]*Sd/?-?[ \t]*\n[ \t]*(?:\([A-Z.\s]{3,45}\)[ \t]*\n?){1,2}[\s\S]{0,350}$",
        "",
        body,
        flags=re.IGNORECASE,
    )
    body = re.sub(
        r"\n[ \t]*DRAFT[ \t]*\n[ \t]*Remarks[\s\S]{0,600}$",
        "",
        body,
        flags=re.IGNORECASE,
    )
    return body.strip()


def _split_sentences(text: str) -> list[str]:
    """Split legal prose into complete sentences without breaking on abbreviations or initials."""
    if not text:
        return []

    # Preserve paragraph breaks and numbered paragraph boundaries before reflowing lines.
    para_text = re.sub(r"\n(?=(?:\d{1,3}\.|[a-z]\))\s+[A-Z])", "\n\n", text)
    paragraphs = re.split(r"\n\s*\n+", para_text)

    sentences: list[str] = []
    for para in paragraphs:
        collapsed = re.sub(r"\s+", " ", para).strip()
        if not collapsed:
            continue

        # Collapse accidental double periods after abbreviations like "no.." -> "no."
        collapsed = re.sub(r"\b(no|nos|ltd|pvt|rs)\.\.", r"\1.", collapsed, flags=re.IGNORECASE)

        masked = collapsed
        for abbr in ABBREVIATIONS:
            masked = re.sub(
                rf"(?<![A-Za-z]){re.escape(abbr)}\.",
                lambda m: m.group(0).replace(".", "<DOT>"),
                masked,
                flags=re.IGNORECASE,
            )
        # Mask compact multi-initials like "M.M." / "S.K." / "P.V." / "w.e.f."
        masked = re.sub(
            r"(?<![A-Za-z])(?:[A-Za-z]\.){2,}",
            lambda m: m.group(0).replace(".", "<DOT>"),
            masked,
        )
        # Mask spaced single-letter initials like "C. J. Mathew" or "P. V. Subba Rao"
        while True:
            updated = re.sub(r"(?<![A-Za-z])([A-Z])\.(?=\s+[A-Z])", r"\1<DOT>", masked)
            if updated == masked:
                break
            masked = updated

        # Mask decimals/dates/rule numbers like 04.11.2024, 1.3.2008, 2.1
        masked = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", masked)
        # Mask leading paragraph/sub-clause number like "2. Extended..." or "10. In..."
        masked = re.sub(r"^(\d{1,3}(?:\.\d{1,2})?)\.\s+", lambda m: m.group(1) + "<DOT> ", masked)

        raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[]|\d{1,3}\.\s)", masked)
        for s in raw_sentences:
            restored = s.replace("<DOT>", ".").strip()
            # Clean leading paragraph numbers like "14. " or "2.1. " or "a) "
            restored = re.sub(r"^(?:\d{1,3}(?:\.\d{1,2})?\.|[a-z]\))\s+", "", restored).strip()
            # Strip leftover author-name / date / PER prefixes if any remained
            restored = re.sub(
                r"^(?:\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}\s+)?(?:PER\s*:\s*|[A-Z][A-Z.\s]{2,35}:\s+)",
                "",
                restored,
                flags=re.IGNORECASE,
            ).strip()
            if len(restored) >= 25:
                sentences.append(restored)
    return sentences


def _is_operative_sentence(sentence: str) -> bool:
    s = sentence.lower()
    return bool(
        re.search(
            r"\b(?:appeal[s]?\s+(?:is|are|stands?|stand)[,\s]+(?:accordingly[,\s]+)?(?:allowed|dismissed|remanded|disposed|withdrawn)|"
            r"(?:we|to)\s+(?:allow|dismiss)\s+the\s+appeal|"
            r"allowed\s+by\s+way\s+of\s+remand|"
            r"disposed\s+of)\b",
            s,
        )
    )


def _strip_quoted_blocks(text: str) -> str:
    """Remove quoted precedent passages so disposition inside quotes is ignored."""
    cleaned = re.sub(r'"[^"]*"', " ", text)
    cleaned = re.sub(r"\u201c[^\u201d]*\u201d", " ", cleaned)
    cleaned = re.sub(r"'[^']{18,}'", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_cover_order_target(body_text: str) -> tuple[bool, str]:
    """Detect 'For order, see order of date in <Type> Appeal No. <Num> of <Year>' cover orders."""
    m = re.search(
        r"\bFor\s+order\s*,\s*see\s+(?:order\s+of\s+date\s+in\s+)?"
        r"(CUSTOMS?|CENTRAL\s+EXCISE|EXCISE|SERVICE\s+TAX|ANTI-?DUMPING|CST)\s+"
        r"APPEAL\s+NO\.?\s*[:\-]?\s*(\d{1,7})\s+OF\s+(\d{4})\b",
        body_text,
        re.IGNORECASE,
    )
    if not m:
        return False, ""
    kind_raw = re.sub(r"\s+", " ", m.group(1).upper())
    if kind_raw == "CUSTOM":
        kind_raw = "CUSTOMS"
    prefix = APPEAL_PREFIX_MAP.get(kind_raw, "O")
    return True, f"{prefix}/{m.group(2)}/{m.group(3)}"


def _extract_final_operative_paragraph(body_text: str) -> str:
    """Return the final operative paragraph for the main appeal (including preceding context when ending with bare 'disposed off')."""
    if not body_text or not body_text.strip():
        return ""
    para_text = re.sub(r"\n(?=(?:\d{1,3}(?:\.\d{1,2})?\.|[a-z]\))\s+[A-Z])", "\n\n", body_text.strip())
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", para_text) if p.strip()]
    if not paragraphs:
        return ""

    misc_only_pat = re.compile(
        r"\b(?:misc(?:ellaneous)?\.?\s*application[s]?|stay\s+(?:petition|application)[s]?|"
        r"cross[\-\s]?objection[s]?|early\s+hearing|condonation\s+of\s+delay|\bM\.?A\.?\b|\bC\.?O\.?D\.?\b)\b",
        re.IGNORECASE,
    )
    liberty_only_pat = re.compile(
        r"\bliberty\s+to\s+approach\b.*\brestoration\b",
        re.IGNORECASE,
    )

    chosen_idx = len(paragraphs) - 1
    for idx in range(len(paragraphs) - 1, -1, -1):
        para = paragraphs[idx]
        if liberty_only_pat.search(para) and not re.search(r"\b(?:dismissed|allowed|remanded|withdrawn)\b", para, re.IGNORECASE):
            continue
        if misc_only_pat.search(para) and not re.search(r"\bappeal[s]?\b", para, re.IGNORECASE):
            continue
        chosen_idx = idx
        break

    final_para = paragraphs[chosen_idx]
    # If the final paragraph is a bare "The appeal is disposed of/off" wrapper, include the preceding paragraph
    # so partial allowance, modification, or remand right before it is never hidden.
    if chosen_idx > 0 and len(final_para) < 160 and re.search(r"\bdisposed\s+off?\b", final_para, re.IGNORECASE):
        if not re.search(r"\b(?:allowed|dismissed|remand|withdrawn|modification|partly)\b", final_para, re.IGNORECASE):
            return f"{paragraphs[chosen_idx - 1]} {final_para}"
    return final_para


def _classify_disposition(body_text: str, sentences: list[str] | None = None) -> str:
    """Classify disposition from ONLY the final operative paragraph, ignoring quoted cases."""
    final_para = _extract_final_operative_paragraph(body_text)
    if not final_para:
        return "Unknown"

    zone = _strip_quoted_blocks(final_para).lower()
    if not zone:
        return "Unknown"

    # Negation patterns (e.g., "no reason to allow", "not inclined to allow") -> Dismissed
    if re.search(
        r"\b(?:no\s+reason\s+to\s+allow|not\s+inclined\s+to\s+allow|cannot\s+be\s+allowed|"
        r"unable\s+to\s+allow|decline\s+to\s+allow|no\s+merit\s+in\s+(?:the\s+)?appeal)\b",
        zone,
    ):
        return "Dismissed"
    if re.search(
        r"\b(?:appeal[s]?\s+(?:is|are|stands?|stand)[,\s]+(?:(?:accordingly|therefore)[,\s]+)?(?:partly\s+allowed|allowed\s+in\s+part|partially\s+allowed)|"
        r"partly\s+allowed|allowed\s+in\s+part|partially\s+allowed)\b",
        zone,
    ):
        return "Partly Allowed"
    if re.search(
        r"\bdismissed\s+as\s+(?:deemed\s+)?withdraw(?:n|al)\b|"
        r"\bappeal[s]?\s+(?:is|are)[,\s]+(?:(?:accordingly|therefore)[,\s]+)?withdrawn\b|"
        r"\bpermitted\s+to\s+be\s+withdrawn\b",
        zone,
    ):
        return "Withdrawn"
    if re.search(
        r"\bby\s+way\s+of\s+remand\b|"
        r"\ballowing\s+the\s+remand\b|"
        r"\bmatter\s+is\s+remanded\b|"
        r"\bremand(?:ed)?\s+(?:back|the\s+matter|to\s+the|for\s+(?:fresh|de\s*novo|re-?adjudication|adjudicating))|"
        r"\b(?:check\s+the\s+veracity|requantif(?:y|ication))\b",
        zone,
    ):
        return "Remanded"
    # Modification / partial relief in the same operative paragraph (not hidden by trailing "disposed off")
    if re.search(r"\bwith\s+(?:the\s+)?modification\b", zone) or (
        re.search(r"\bupheld\b", zone) and re.search(r"\b(?:set\s+aside|dropped|limited\s+to|reduced\s+to)\b", zone)
    ):
        return "Partly Allowed"
    if re.search(
        r"\bappeal[s]?\s+(?:filed\s+by\s+(?:the\s+)?(?:appellant|revenue|department|assessee)[s]?\s+)?(?:is|are|stands?|stand)(?:[,\s]+(?:accordingly|therefore|hereby))?[,\s]+(?:dismissed|rejected)\b|"
        r"\b(?:we|to)\s+dismiss\s+the\s+appeal[s]?\b|"
        r"\bdismiss\s+the\s+appeal[s]?\b|"
        r"\bappeal[s]?\s+(?:dismissed|fails?)\b|"
        r"\bdismissed\s+for\s+non[\-\s]?prosecution\b",
        zone,
    ):
        return "Dismissed"
    if re.search(
        r"\bappeal[s]?\s+(?:filed\s+by\s+(?:the\s+)?(?:appellant|revenue|department|assessee)[s]?\s+)?(?:is|are|stands?|stand)(?:[,\s]+(?:accordingly|therefore|hereby))?[,\s]+allowed\b|"
        r"\b(?:we|to|by)\s+(?:allow|allowing)\s+(?:(?:all\s+)?(?:the\s+)?)?appeal[s]?\b|"
        r"\ballow\s+(?:(?:all\s+)?(?:the\s+)?)?appeal[s]?\b|"
        r"\bappeal[s]?\s+(?:allowed|succeed[s]?)\b",
        zone,
    ):
        return "Allowed"
    if re.search(r"\bdisposed\s+off?\b", zone):
        return "Disposed"
    return "Unknown"


def _detect_governing_statutes(text: str, case_no: str = "") -> tuple[str, str, str]:
    """Infer default Act, Rules, and Regulations from case prefix and order text."""
    found_acts: list[str] = []
    for pat, label in ACT_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            found_acts.append(label)

    appeal_type = infer_appeal_type(case_no)
    default_act = {
        "Customs": "Customs Act, 1962",
        "Excise": "Central Excise Act, 1944",
        "Service Tax": "Finance Act, 1994",
    }.get(appeal_type, "")
    if not default_act:
        for candidate in ("Customs Act, 1962", "Central Excise Act, 1944", "Finance Act, 1994", "CGST Act, 2017"):
            if candidate in found_acts:
                default_act = candidate
                break

    default_reg = ""
    if "CBLR, 2018" in found_acts or re.search(r"\bcustoms\s+broker\b", text, re.IGNORECASE):
        default_reg = "CBLR, 2018"
    elif "CHALR, 1984" in found_acts or re.search(r"\bcustoms\s+house\s+agent\b", text, re.IGNORECASE):
        default_reg = "CHALR, 1984"

    default_rule = ""
    for candidate in (
        "Customs Valuation Rules, 2007",
        "Cenvat Credit Rules, 2004",
        "Central Excise Rules, 2002",
        "Central Excise Rules, 1944",
        "Service Tax Rules, 1994",
        "Service Tax (Determination of Value) Rules, 2006",
    ):
        if candidate in found_acts:
            default_rule = candidate
            break
    if not default_rule and appeal_type == "Excise":
        default_rule = "Central Excise Rules, 2002"

    return default_act, default_rule, default_reg


def _normalize_statute_tail(tail: str, kind: str, default_act: str, default_rule: str, default_reg: str) -> str:
    """Resolve 'the Act', 'ibid', 'the 2018 Regulations', or empty statute tail to canonical name."""
    t = re.sub(r"\s+", " ", (tail or "")).strip(" .,:;")
    for pat, label in ACT_PATTERNS:
        if t and re.search(pat, t, re.IGNORECASE):
            return label

    lower = t.lower()
    if kind == "Regulation":
        if not t or lower in ("ibid", "the said regulation", "the said regulations", "the regulations", "the 2018 regulations"):
            return default_reg
        return t
    if kind == "Rule":
        if not t or lower in ("ibid", "the rules", "the said rules"):
            return default_rule
        return t
    # Section
    if not t or lower in ("ibid", "the act", "act", "the said act"):
        return default_act
    return t


def _extract_sections_cited(text: str, case_no: str = "") -> list[str]:
    """Extract, expand compound lists, attach Act/Regulation names, and strictly deduplicate."""
    flat = re.sub(r"\s+", " ", text)
    default_act, default_rule, default_reg = _detect_governing_statutes(flat, case_no=case_no)

    statute_tail_pat = (
        r"(?:"
        r"Customs\s+Brokers\s+Licensing\s+Regulations(?:\s*\(CBLR\))?(?:,\s*|\s+)?\d{0,4}|"
        r"CBLR(?:,\s*|\s+)?\d{0,4}|"
        r"2018\s+Regulations|"
        r"Customs\s+House\s+Agents\s+Licensing\s+Regulations(?:\s*\(CHALR\))?(?:,\s*|\s+)?\d{0,4}|CHALR|"
        r"[A-Z][A-Za-z\s(),\-]{3,65}?Regulations(?:,\s*|\s+)\d{4}|"
        r"Customs\s+Valuation\s*\([^)]+\)\s*Rules(?:,\s*|\s+)?\d{0,4}|"
        r"Customs\s+Valuation\s+Rules(?:,\s*|\s+)?\d{0,4}|"
        r"Cenvat\s+Credit\s+Rules(?:,\s*|\s+)?\d{0,4}|"
        r"Central\s+Excise\s+Rules(?:,\s*|\s+)?\d{0,4}|"
        r"Service\s+Tax\s+Rules(?:,\s*|\s+)?\d{0,4}|"
        r"Finance\s+Act(?:,\s*|\s+)?\d{0,4}|"
        r"Central\s+Excise\s+Act(?:,\s*|\s+)?\d{0,4}|"
        r"Customs\s+Act(?:,\s*|\s+)?\d{0,4}|"
        r"CGST\s+Act(?:,\s*|\s+)?\d{0,4}|"
        r"the\s+said\s+(?:Act|Rules|Regulations?)|"
        r"the\s+(?:Act|Rules|Regulations?)|"
        r"Act|ibid"
        r")"
    )

    items_pat = r"\d+[A-Z]?(?:\s*\([a-zA-Z0-9]+\))*"
    compound_pat = re.compile(
        rf"\b(Sections?|Rules?|Regulations?)\s+"
        rf"({items_pat}(?:\s*(?:,|and|&)\s*(?:(?:Sections?|Rules?|Regulations?)\s+)?{items_pat})*)"
        rf"(?:\s+(?:of\s+(?:the\s+)?|under\s+)?({statute_tail_pat}))?",
        re.IGNORECASE,
    )

    # Track citations keyed by (kind, num_norm, statute_norm) so distinct Acts never merge.
    merged: dict[tuple[str, str, str], tuple[str, str]] = {}

    for m in compound_pat.finditer(flat):
        raw_kind = m.group(1).lower()
        kind = "Regulation" if raw_kind.startswith("reg") else ("Rule" if raw_kind.startswith("rul") else "Section")
        raw_nums = m.group(2)
        raw_tail = m.group(3) or ""
        statute = _normalize_statute_tail(raw_tail, kind, default_act, default_rule, default_reg)

        nums = re.findall(items_pat, raw_nums)
        for num in nums:
            clean_num = re.sub(r"\s+", "", num)
            # Normalize "66(E)" -> "66E", "66(E)(e)" -> "66E(e)"
            clean_num = re.sub(r"^(\d+)\(([A-Z])\)", r"\1\2", clean_num)
            if not re.match(r"^\d+", clean_num):
                continue
            # Ignore obvious year/currency false hits
            if len(clean_num) == 4 and clean_num.startswith(("19", "20")):
                continue
            key = (kind, clean_num.lower(), statute.lower())
            merged.setdefault(key, (clean_num, statute))

    # Extract quoted CBLR 2018 regulations like "13. Engagement or employment of persons.- ... (12) The Customs Broker..."
    if default_reg == "CBLR, 2018":
        for m in re.finditer(
            r"\b(10|13)\.\s+(?:Obligations\s+of\s+Customs\s+Broker|Engagement\s+or\s+employment\s+of\s+persons)[\s\S]{0,1200}?\(([a-z]|\d{1,2})\)\s*:",
            flat,
            re.IGNORECASE,
        ):
            reg_code = f"{m.group(1)}({m.group(2)})"
            merged.setdefault(("Regulation", reg_code.lower(), "cblr, 2018"), (reg_code, "CBLR, 2018"))
        for m in re.finditer(
            r"\b13\.\s+Engagement\s+or\s+employment\s+of\s+persons\b[\s\S]{0,160}?\((\d{1,2})\)\s+The\s+Customs\s+Broker",
            flat,
            re.IGNORECASE,
        ):
            reg_code = f"13({m.group(1)})"
            merged.setdefault(("Regulation", reg_code.lower(), "cblr, 2018"), (reg_code, "CBLR, 2018"))

    # Drop bare citations when a statute-qualified citation exists for the same (kind, num_norm)
    qualified_nums = {(k, n) for (k, n, s) in merged if s}
    filtered_entries = [
        ((k, n, s), val)
        for (k, n, s), val in merged.items()
        if s or (k, n) not in qualified_nums
    ]

    # Also capture Notification No. and Circular No. (keeping longest version when one prefixes another)
    raw_extras: list[str] = []
    for pat, prefix in (
        (r"\bNotification\s+No\.?\s*([0-9A-Za-z/\-]+(?:\s*\([A-Z0-9\-\s]+\))?(?:\s+dated\s+\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})?)", "Notification No."),
        (r"\bCircular\s+No\.?\s*([0-9A-Za-z/\-]+(?:\s+dated\s+\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})?)", "Circular No."),
    ):
        for m in re.finditer(pat, flat, re.IGNORECASE):
            code = re.sub(r"\s+", " ", m.group(1)).strip(" .,:;-")
            if len(code) < 2 or not re.search(r"\d", code):
                continue
            raw_extras.append(f"{prefix} {code}")

    extra_items: list[str] = []
    for cand in sorted(set(raw_extras), key=len, reverse=True):
        c_norm = cand.lower()
        if not any(existing.lower().startswith(c_norm) for existing in extra_items):
            extra_items.append(cand)

    # Deduplicate: if Section 111(m) exists with same statute, keep both only if distinct subsection;
    # ensure canonical formatting "<Kind> <Num> of <Statute>"
    results: list[str] = []
    seen_labels: set[str] = set()
    for (kind, _, _), (num, statute) in filtered_entries:
        label = f"{kind} {num} of {statute}" if statute else f"{kind} {num}"
        norm_key = label.lower()
        if norm_key not in seen_labels:
            seen_labels.add(norm_key)
            results.append(label)

    results.extend(extra_items[:4])
    return results[:12]


def _extract_cases_cited(text: str) -> list[str]:
    """Extract precedent citations and party vs party case references."""
    found: dict[str, str] = {}
    reporter_pat = re.compile(
        r"\b(?:19|20)\d{2}\s*\(\d+\)\s*(?:ELT|STR|GSTL|RLT|SCC|ECR|Taxmann)\s*\d+\s*(?:\([^)]+\))?",
        re.IGNORECASE,
    )
    for m in reporter_pat.finditer(text):
        val = re.sub(r"\s+", " ", m.group(0)).strip()
        found.setdefault(val.lower(), val)

    vs_pat = re.compile(
        r"\b([A-Z][A-Za-z0-9&.,\s]{3,45}?\s+(?:vs?\.?)\s+[A-Z][A-Za-z0-9&.,\s]{3,45}?)(?=\s+(?:reported|dated|\[\d{4}|\(\d{4}|\d{4}\s*\(|,|;|\.))",
    )
    for m in vs_pat.finditer(text):
        val = re.sub(r"\s+", " ", m.group(1)).strip(" ,;.")
        if 10 <= len(val) <= 95 and "APPELLANT" not in val.upper() and "RESPONDENT" not in val.upper():
            found.setdefault(val.lower(), val)
    return list(found.values())[:6]


def _extract_core_issue(sentences: list[str], related_appeals: list[str], all_appellants: list[str]) -> str:
    """Identify the primary legal issue cleanly, including common-order context."""
    issue_patterns = (
        r"\bthe\s+(?:short\s+)?(?:issue|question)\s+(?:involved|decided|that\s+arises|for\s+consideration|in\s+this\s+appeal)",
        r"\bissue\s+relates\s+to\b",
        r"\bwhether\b",
        r"\b(?:this|the\s+present)\s+appeal\b",
        r"\btwo\s+separate\s+appeals\b",
        r"\bis\s+before\s+us\s+challenging\b",
        r"\blies\s+against\b",
        r"\bassailed\s+in\s+this\s+appeal\b",
    )
    chosen = ""
    for sent in sentences[:12]:
        if re.match(r"^(?:[ivx]+\)|\([ivx]+\))\s+", sent, re.IGNORECASE):
            continue
        if any(re.search(p, sent, re.IGNORECASE) for p in issue_patterns):
            if len(sent) >= 35:
                chosen = sent
                break

    if not chosen:
        for sent in sentences[:8]:
            if re.match(r"^(?:[ivx]+\)|\([ivx]+\))\s+", sent, re.IGNORECASE):
                continue
            if len(sent) >= 40 and not _is_operative_sentence(sent):
                chosen = sent
                break

    if not chosen:
        chosen = "Final order adjudication on merits and statutory compliance."

    if len(related_appeals) > 1 or len(all_appellants) > 1:
        appeals_str = ", ".join(related_appeals)
        apps_str = "; ".join(all_appellants)
        prefix = f"Common Order ({appeals_str}" + (f" — {apps_str}" if apps_str else "") + "): "
        if appeals_str and related_appeals[1] not in chosen:
            chosen = prefix + chosen
    return chosen


def _score_key_point(sentence: str) -> int:
    s = sentence.lower()
    score = 0
    high_signals = (
        "we find",
        "we hold",
        "we therefore",
        "it is well settled",
        "settled principle",
        "no longer res integra",
        "no longer res-integra",
        "extended period of limitation",
        "suppression of facts",
        "not liable to pay",
        "liable to pay",
        "not liable to be confiscated",
        "absolute confiscation",
        "redemption",
        "cenvat credit",
        "input service",
        "unjust enrichment",
        "time barred",
        "not maintainable",
        "cannot be invoked",
        "cannot be held as proved",
        "unsustainable",
        "deserves to be set aside",
        "needs to be set aside",
        "set aside",
        "does not survive",
        "not applied his mind",
        "vague and does not even state",
        "larger bench",
        "cblr",
        "regulation 10",
        "regulation 14",
        "regulation 16",
        "regulation 17",
        "penalty",
        "interest",
        "exemption",
    )
    for kw in high_signals:
        if kw in s:
            score += 3
    if 55 <= len(sentence) <= 300:
        score += 2
    elif len(sentence) > 360:
        score -= 2
    if any(noise in s for noise in ("authorised representative", "authorized representative", "appeared for", "none appeared", "adjourned")):
        score -= 5
    return score


def _score_ratio_sentence(sentence: str) -> int:
    """Score sentences that articulate a general legal principle / tribunal reasoning."""
    s = sentence.lower()
    if _is_operative_sentence(sentence):
        return -10
    if len(sentence) < 45 or len(sentence) > 340:
        return -5
    # Avoid case-specific procedural narration ("Notice dated...", "Order dated...")
    if re.match(r"^(?:show cause notice|the appellant filed|in appeal no|briefly stated|para(?:graph)?\s+\d)", s):
        return -3

    score = 0
    principle_markers = (
        "settled principle",
        "well settled",
        "cannot be invoked unless",
        "cannot be presumed",
        "tantamount to",
        "contrary to the intent",
        "does not provide a method",
        "provides a mechanism",
        "only in appropriate cases where",
        "imperative for",
        "foundation of the order",
        "no longer res integra",
        "no longer res-integra",
        "not liable to be confiscated",
        "does not survive",
        "cannot be sustained",
        "we therefore hold",
        "we hold that",
        "principle of law",
        "is immaterial for",
        "not a ground for",
    )
    for kw in principle_markers:
        if kw in s:
            score += 4

    # Penalize pure procedural/concession facts
    if any(
        w in s
        for w in (
            "withdrawn",
            "monetary limit",
            "conceded",
            "cross appeal",
            "fairly agreed",
            "authorised representative",
            "authorized representative",
            "departmental representative",
            "counsel submitted",
            "for order, see",
        )
    ):
        score -= 10
    return score


def _token_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _extract_per_appellant_findings(
    sentences: list[str],
    appeal_appellant_pairs: list[tuple[str, str]],
    related_appeals: list[str],
    core_issue: str,
) -> list[tuple[int, str]]:
    """For common orders, gather at least one finding specific to each (appeal, appellant) pair."""
    if len(appeal_appellant_pairs) <= 1 and len(related_appeals) <= 1:
        return []

    findings: list[tuple[int, str]] = []
    used_indices: set[int] = set()

    for idx_pair, (ap_no, app_name) in enumerate(appeal_appellant_pairs):
        tokens = [
            t
            for t in re.findall(r"[A-Za-z]{4,}", app_name)
            if t.lower() not in {"india", "private", "limited", "exports", "travels", "shri"}
        ]
        appeal_num = ap_no.split("/")[1] if "/" in ap_no else ""
        matched = False
        for idx, sent in enumerate(sentences):
            if idx in used_indices or _is_operative_sentence(sent):
                continue
            if _token_overlap(sent, core_issue) > 0.85:
                continue
            hit_name = tokens and all(t.lower() in sent.lower() for t in tokens[:2])
            hit_appeal = appeal_num and appeal_num in sent
            if hit_name or hit_appeal:
                tag = f"[{app_name} ({ap_no})]" if ap_no else f"[{app_name}]"
                findings.append((idx, f"{tag} {sent}"))
                used_indices.add(idx)
                matched = True
                break
        if not matched and idx_pair == 0:
            for idx, sent in enumerate(sentences):
                if idx in used_indices or _is_operative_sentence(sent) or _token_overlap(sent, core_issue) > 0.8:
                    continue
                if re.search(r"\b(?:the\s+importer|the\s+first\s+appellant|redemption|confiscat)\b", sent, re.IGNORECASE):
                    tag = f"[{app_name} ({ap_no})]" if ap_no else f"[{app_name}]"
                    findings.append((idx, f"{tag} {sent}"))
                    used_indices.add(idx)
                    break

    for ap in related_appeals:
        mid = ap.split("/")[1] if "/" in ap else ap
        if any(ap in f[1] for f in findings):
            continue
        for idx, sent in enumerate(sentences):
            if idx in used_indices or sent == core_issue or _is_operative_sentence(sent):
                continue
            if mid in sent:
                findings.append((idx, f"[{ap}] {sent}"))
                used_indices.add(idx)
                break

    return findings


def _extract_key_points_and_ratio(
    sentences: list[str],
    core_issue: str,
    appeal_appellant_pairs: list[tuple[str, str]],
    related_appeals: list[str],
) -> tuple[list[str], str]:
    # 1. Pick distinct Ratio Decidendi FIRST from tribunal reasoning sentences (or empty if unsure).
    ratio_candidates: list[tuple[int, int, str]] = []
    for idx, sent in enumerate(sentences):
        if _token_overlap(sent, core_issue) > 0.75:
            continue
        r_score = _score_ratio_sentence(sent)
        if r_score >= 4:
            ratio_candidates.append((r_score, idx, sent))

    ratio_candidates.sort(key=lambda item: (-item[0], -item[1]))
    ratio = ratio_candidates[0][2] if ratio_candidates else ""

    # 2. Pick common-order per-appellant findings if applicable.
    common_findings = _extract_per_appellant_findings(sentences, appeal_appellant_pairs, related_appeals, core_issue)

    # 3. Pick top key points, strictly avoiding duplicating core_issue or ratio_decidendi.
    scored: list[tuple[int, int, str]] = []
    for idx, sent in enumerate(sentences):
        if sent.endswith(":") or sent.endswith("'") or len(sent) < 35 or len(sent) > 380:
            continue
        if re.search(r"['\"]\d{1,3}\.$", sent):
            continue
        if _token_overlap(sent, core_issue) > 0.75:
            continue
        if ratio and _token_overlap(sent, ratio) > 0.65:
            continue
        if any(cf_idx == idx for cf_idx, _ in common_findings):
            continue
        if any(sig in sent.upper() for sig in ("MEMBER (JUDICIAL)", "MEMBER (TECHNICAL)", "PRESIDENT", "DICTATED AND PRONOUNCED", "DICTATED IN THE OPEN")):
            continue
        sc = _score_key_point(sent)
        if sc >= 3:
            scored.append((sc, idx, sent))

    scored.sort(key=lambda item: (-item[0], item[1]))

    selected: list[tuple[int, str]] = list(common_findings)
    seen_sigs: set[str] = {s[:45].lower() for _, s in selected}

    for _, idx, sent in scored:
        sig = sent[:45].lower()
        if sig in seen_sigs:
            continue
        if any(_token_overlap(sent, prev) > 0.72 for _, prev in selected):
            continue
        seen_sigs.add(sig)
        selected.append((idx, sent))
        if len(selected) >= 5:
            break

    selected.sort(key=lambda item: item[0])
    key_points = [s for _, s in selected]

    if not key_points:
        fallback = [
            s for s in sentences[-5:]
            if 35 <= len(s) <= 320
            and _token_overlap(s, core_issue) < 0.75
            and (not ratio or _token_overlap(s, ratio) < 0.65)
        ]
        key_points = fallback[:4]

    return key_points, ratio


def extract_with_rules(text: str, case_no: str = "") -> ExtractedOrderInsights:
    """Deterministic, high-precision legal NLP extraction for CESTAT orders."""
    related_appeals, all_appellants, pairs = _extract_common_order_entities(text, primary_case_no=case_no)
    cleaned = _strip_headers_and_footnotes(text, case_no=case_no, related_appeals=related_appeals)
    final_order_no, coram, doh, dod = _extract_header_metadata(cleaned)
    body = _locate_body_text(cleaned)
    sentences = _split_sentences(body)
    is_cover_order, lead_case_no = _extract_cover_order_target(body)

    core_issue = _extract_core_issue(sentences, related_appeals, all_appellants)
    if is_cover_order and lead_case_no and f"Lead: {lead_case_no}" not in core_issue:
        core_issue = f"[Cover Order -> Lead: {lead_case_no}] {core_issue}"
    key_points, ratio = _extract_key_points_and_ratio(sentences, core_issue, pairs, related_appeals)
    disposition = _classify_disposition(body, sentences)
    sections_cited = _extract_sections_cited(cleaned, case_no=case_no)
    cases_cited = _extract_cases_cited(cleaned)

    return ExtractedOrderInsights(
        final_order_no=final_order_no,
        coram=coram,
        date_of_hearing=doh,
        date_of_decision=dod,
        related_appeals=related_appeals,
        all_appellants=all_appellants,
        appeal_appellant_pairs=pairs,
        is_cover_order=is_cover_order,
        lead_case_no=lead_case_no,
        core_issue=core_issue,
        key_points=key_points,
        ratio_decidendi=ratio,
        disposition=disposition,
        sections_cited=sections_cited,
        cases_cited=cases_cited,
        extractor_used="rules",
    )


def extract_with_gemini(
    text: str,
    case_no: str = "",
    api_key: str | None = None,
    limiter: GeminiRateLimiter | None = None,
    raise_on_quota: bool = False,
) -> ExtractedOrderInsights | None:
    """Use Gemini 2.5 Flash via REST API when GEMINI_API_KEY is configured."""
    load_dotenv()
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        return None

    model = (os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite").strip()
    active_limiter = limiter or DEFAULT_GEMINI_LIMITER
    if active_limiter.quota_exhausted:
        if raise_on_quota:
            raise GeminiQuotaExhausted("Gemini daily quota exhausted.")
        return None

    rule_baseline = extract_with_rules(text, case_no=case_no)
    cleaned = _strip_headers_and_footnotes(text, case_no=case_no, related_appeals=rule_baseline.related_appeals)
    body = _locate_body_text(cleaned)

    prompt = (
        "You are a senior Indian indirect tax legal analyst summarizing a CESTAT Final Order.\n"
        "Rules:\n"
        "1. Do NOT include page headers, case numbers, dates, 'PER:' lines, judge names, or footnotes.\n"
        "2. For disposition, read ONLY the final operative paragraph ('appeal is allowed' / 'to allow the appeal' -> 'Allowed'; "
        "'allowed by way of remand' -> 'Remanded'; 'non-prosecution' -> 'Dismissed'; if unclear return 'Unknown').\n"
        "3. ratio_decidendi MUST be the tribunal's underlying legal reasoning/principle, NEVER a copy or paraphrase of any bullet in key_points; "
        "leave empty string \"\" if unsure (e.g. withdrawals/concessions).\n"
        "4. For common orders involving multiple appeals/appellants, capture findings for each appellant.\n"
        "5. For sections_cited, deduplicate and attach the full Act or Regulation name (e.g., 'Regulation 10(n) of CBLR, 2018', 'Section 112 of Customs Act, 1962').\n\n"
        "Return ONLY valid JSON with keys:\n"
        '{"core_issue": string, "key_points": [3 to 5 complete sentences], '
        '"ratio_decidendi": string, "disposition": one of ["Allowed","Partly Allowed","Dismissed","Remanded","Withdrawn","Disposed","Unknown"], '
        '"sections_cited": [strings], "cases_cited": [strings]}\n\n'
        f"Appeals: {', '.join(rule_baseline.related_appeals) or case_no}\n"
        f"Appellants: {', '.join(rule_baseline.all_appellants)}\n"
        f"Full Order Text:\n{body}"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }

    for attempt in range(active_limiter.max_429_retries + 1):
        try:
            active_limiter.wait_slot()
            resp = httpx.post(url, json=payload, timeout=45.0)
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw_text)
            kps = [str(x).strip() for x in (parsed.get("key_points") or rule_baseline.key_points) if str(x).strip()][:6]
            ratio = str(parsed.get("ratio_decidendi") or "").strip()
            if ratio and any(_token_overlap(ratio, kp) > 0.7 for kp in kps):
                ratio = ""
            raw_disp = str(parsed.get("disposition") or "").strip()
            disp = _DISPOSITION_CANONICAL.get(raw_disp.lower(), "Unknown")
            core_issue = str(parsed.get("core_issue") or rule_baseline.core_issue).strip()
            if rule_baseline.is_cover_order and rule_baseline.lead_case_no and f"Lead: {rule_baseline.lead_case_no}" not in core_issue:
                core_issue = f"[Cover Order -> Lead: {rule_baseline.lead_case_no}] {core_issue}"

            return ExtractedOrderInsights(
                final_order_no=rule_baseline.final_order_no,
                coram=rule_baseline.coram,
                date_of_hearing=rule_baseline.date_of_hearing,
                date_of_decision=rule_baseline.date_of_decision,
                related_appeals=rule_baseline.related_appeals,
                all_appellants=rule_baseline.all_appellants,
                appeal_appellant_pairs=rule_baseline.appeal_appellant_pairs,
                is_cover_order=rule_baseline.is_cover_order,
                lead_case_no=rule_baseline.lead_case_no,
                core_issue=core_issue,
                key_points=kps,
                ratio_decidendi=ratio,
                disposition=disp,
                sections_cited=[str(x).strip() for x in (parsed.get("sections_cited") or rule_baseline.sections_cited) if str(x).strip()][:12],
                cases_cited=[str(x).strip() for x in (parsed.get("cases_cited") or rule_baseline.cases_cited) if str(x).strip()][:8],
                extractor_used=model,
            )
        except GeminiQuotaExhausted:
            if raise_on_quota:
                raise
            return None
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            body_err = exc.response.text[:300]
            if status in (401, 403, 404):
                active_limiter.mark_quota_exhausted()
                logger.warning("Gemini fatal HTTP %s (%s) for %s; stopping run: %s", status, model, case_no, body_err)
                if raise_on_quota:
                    raise GeminiQuotaExhausted(f"Gemini HTTP {status} ({model}) stopped run.") from exc
                return None
            if _is_daily_quota_error(status, exc.response.text):
                active_limiter.mark_quota_exhausted()
                logger.warning("Gemini daily quota exhausted for %s (HTTP %s).", case_no, status)
                if raise_on_quota:
                    raise GeminiQuotaExhausted("Gemini daily quota exhausted.") from exc
                return None
            if status in (429, 503) and attempt < active_limiter.max_429_retries:
                retry_after = exc.response.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else float(5 * (2 ** attempt))
                logger.warning("Gemini HTTP %s for %s; backing off %.1fs (attempt %d).", status, case_no, delay, attempt + 1)
                time.sleep(min(delay, 60.0))
                continue
            if status == 429:
                active_limiter.mark_quota_exhausted()
                logger.warning("Gemini HTTP 429 retries exhausted for %s; stopping Gemini for this run.", case_no)
                if raise_on_quota:
                    raise GeminiQuotaExhausted("Gemini 429 retries exhausted.") from exc
                return None
            logger.warning("Gemini extraction HTTP %s for %s: %s", status, case_no, body_err)
            return None
        except Exception as exc:
            logger.warning("Gemini extraction failed for %s: %s", case_no, exc)
            return None
    return None


def extract_key_points(
    text: str,
    case_no: str = "",
    use_gemini: bool = True,
    raise_on_quota: bool = False,
) -> ExtractedOrderInsights:
    """Extract structured legal key points using Gemini as primary, with rules only as fallback."""
    load_dotenv()
    if use_gemini and os.getenv("GEMINI_API_KEY", "").strip() and not DEFAULT_GEMINI_LIMITER.quota_exhausted:
        ai_result = extract_with_gemini(text, case_no=case_no, raise_on_quota=raise_on_quota)
        if ai_result is not None:
            return ai_result
    return extract_with_rules(text, case_no=case_no)
