"""Structured legal key-point extraction (Gemini 2.5 Flash + enhanced rule-based NLP)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import httpx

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
)


@dataclass(slots=True)
class ExtractedOrderInsights:
    """Structured legal features extracted from a CESTAT Final Order."""

    final_order_no: str = ""
    coram: str = ""
    date_of_hearing: str = ""
    date_of_decision: str = ""
    core_issue: str = ""
    key_points: list[str] = field(default_factory=list)
    ratio_decidendi: str = ""
    disposition: str = "Disposed"
    sections_cited: list[str] = field(default_factory=list)
    cases_cited: list[str] = field(default_factory=list)
    extractor_used: str = "rules"


def _strip_page_artifacts(text: str, case_no: str = "") -> str:
    """Remove standalone page numbers and repeated running headers without breaking mid-sentence pages."""
    lines = text.split("\n")
    cleaned: list[str] = []
    case_norm = re.sub(r"\s+", "", case_no).upper()
    for ln in lines:
        s = ln.strip()
        if not s:
            # Keep blank line only if previous kept line ended a sentence/heading.
            if cleaned and re.search(r"[.!?:\"'\])]$", cleaned[-1]):
                cleaned.append("")
            continue
        # Standalone page numbers like "2", "Page 3", "- 4 -"
        if re.fullmatch(r"(?:Page\s*)?\d{1,3}|-\s*\d{1,3}\s*-", s, re.IGNORECASE):
            continue
        # Repeated running case header like "ST/52273 / 2018"
        if case_norm and re.sub(r"\s+", "", s).upper() == case_norm:
            continue
        if re.fullmatch(r"(?:ST|C|E|AD|CST)/\s*\d+\s*/\s*\d{4}", s, re.IGNORECASE):
            continue
        cleaned.append(s)
    return "\n".join(cleaned)


def _split_sentences(text: str) -> list[str]:
    """Split legal prose into complete sentences while respecting legal abbreviations."""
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

        masked = collapsed
        for abbr in ABBREVIATIONS:
            masked = re.sub(
                rf"\b{re.escape(abbr)}\.",
                lambda m: m.group(0).replace(".", "<DOT>"),
                masked,
                flags=re.IGNORECASE,
            )
        # Mask initials like "P. V. Subba Rao"
        masked = re.sub(r"\b([A-Z])\.", r"\1<DOT>", masked)
        # Mask decimals/dates like 04.11.2024 or 1.3.2008
        masked = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", masked)
        # Mask leading paragraph/sub-clause number like "2. Extended..." or "a) ..."
        masked = re.sub(r"^(\d{1,3})\.\s+", r"\1<DOT> ", masked)

        raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[]|\d{1,3}\.\s)", masked)
        for s in raw_sentences:
            restored = s.replace("<DOT>", ".").strip()
            restored = re.sub(r"^(?:\d{1,3}\.|[a-z]\))\s+", "", restored).strip()
            # Strip stray author-name prefix like "P. V. SUBBA RAO: "
            restored = re.sub(r"^[A-Z][A-Z.\s]{2,35}:\s+", "", restored).strip()
            if len(restored) >= 25:
                sentences.append(restored)
    return sentences


def _extract_header_metadata(text: str) -> tuple[str, str, str, str]:
    """Extract Final Order No, Coram, Date of Hearing, and Date of Decision."""
    head = text[:3500]
    fo_match = re.search(
        r"FINAL\s+ORDER\s+NO\.?\s*[:\-]?\s*([A-Z0-9/\-\s]{4,35}?\d{4})",
        head,
        re.IGNORECASE,
    )
    final_order_no = re.sub(r"\s+", " ", fo_match.group(1)).strip() if fo_match else ""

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
        r"DATE\s+OF\s+HEARING(?:/DECISION)?\s*[:\-]?\s*(\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})",
        head,
        re.IGNORECASE,
    )
    dod_match = re.search(
        r"DATE\s+OF\s+(?:HEARING/)?DECISION\s*[:\-]?\s*(\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})",
        head,
        re.IGNORECASE,
    )
    return (
        final_order_no,
        coram,
        doh_match.group(1) if doh_match else "",
        dod_match.group(1) if dod_match else "",
    )


def _locate_body_text(text: str) -> str:
    """Return the main judicial reasoning section after CORAM / FINAL ORDER / DATE headers."""
    matches = list(
        re.finditer(
            r"(?:DATE\s+OF\s+(?:HEARING/)?DECISION[^\n]*\n|DATE\s+OF\s+HEARING[^\n]*\n|FINAL\s+ORDER\s+NO\.?[^\n]*\n)",
            text[:5000],
            re.IGNORECASE,
        )
    )
    body = text[matches[-1].end() :] if matches else text
    # Strip trailing signature/pronouncement block (parentheses or brackets)
    body = re.sub(
        r"[\[(](?:Dictated|Order|Pronounced)[^\n]*[\s\S]{0,600}$",
        "",
        body,
        flags=re.IGNORECASE,
    )
    body = re.sub(
        r"\n\([A-Z.\s]{3,40}\)\s*\n\s*(?:MEMBER|PRESIDENT)[\s\S]{0,300}$",
        "",
        body,
        flags=re.IGNORECASE,
    )
    return body.strip()


def _classify_disposition(text: str) -> str:
    """Classify order outcome from the operative concluding portion."""
    tail = re.sub(r"\s+", " ", text[-1800:]).lower()

    if re.search(r"\bpartly\s+allowed\b|\ballowed\s+in\s+part\b", tail):
        return "Partly Allowed"
    if re.search(r"\bdismissed\s+as\s+(?:deemed\s+)?withdrawn\b|\bappeal[s]?\s+(?:is|are)\s+withdrawn\b", tail):
        return "Withdrawn"
    if re.search(r"\bremand(?:ed)?\s+(?:back|to\s+the|the\s+matter)\b|\bby\s+way\s+of\s+remand\b", tail):
        return "Remanded"
    if re.search(
        r"\b(?:we\s+dismiss|appeal[s]?\s+(?:is|are|stands?)\s+(?:,?\s*accordingly\s*,?\s*)?dismissed)\b",
        tail,
    ):
        return "Dismissed"
    if re.search(
        r"\b(?:appeal[s]?\s+(?:is|are|stands?)\s+(?:,?\s*accordingly\s*,?\s*)?allowed|we\s+allow\s+the\s+appeal)\b",
        tail,
    ):
        return "Allowed"
    if re.search(r"\bdisposed\s+of\b", tail):
        return "Disposed"
    return "Disposed"


def _extract_sections_cited(text: str) -> list[str]:
    """Extract clean, deduplicated statutory sections, rules, and notifications."""
    patterns = [
        r"\bSections?\s+\d+[A-Z]?(?:\s*\(\d+[A-Za-z]?\))*(?:\s+of\s+(?:the\s+)?(?:Finance\s+Act(?:,\s*\d{4})?|Central\s+Excise\s+Act(?:,\s*\d{4})?|Customs\s+Act(?:,\s*\d{4})?|CGST\s+Act(?:,\s*\d{4})?|Act))?",
        r"\bRules?\s+\d+[A-Z]?(?:\s*\([a-zA-Z0-9]+\))*(?:\s+of\s+(?:the\s+)?(?:Cenvat\s+Credit\s+Rules(?:,\s*\d{4})?|Service\s+Tax\s+Rules(?:,\s*\d{4})?|Customs\s+Valuation\s+Rules(?:,\s*\d{4})?|Rules))?",
        r"\bNotification\s+No\.?\s*\d+[A-Za-z0-9/\-]*(?:\s+dated\s+\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})?",
        r"\bCircular\s+No\.?\s*\d+[A-Za-z0-9/\-]*(?:\s+dated\s+\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})?",
    ]
    seen: dict[str, str] = {}
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            val = re.sub(r"\s+", " ", m.group(0)).strip(" .,:;-")
            val = re.sub(r"\s*\(", "(", val)
            key = re.sub(r"\s+", "", val).lower()
            if len(val) < 7 or len(val) > 85:
                continue
            if key not in seen:
                val = val[0].upper() + val[1:]
                seen[key] = val
    return list(seen.values())[:10]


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


def _extract_core_issue(sentences: list[str]) -> str:
    """Identify the primary legal question/issue from the opening paragraphs."""
    issue_patterns = (
        r"\bthe\s+(?:short\s+)?(?:issue|question)\s+(?:involved|decided|that\s+arises|for\s+consideration|in\s+this\s+appeal)",
        r"\bissue\s+relates\s+to\b",
        r"\bwhether\b",
        r"\bthe\s+present\s+appeal\s+has\s+been\s+filed\b",
        r"\bchallenge[sd]?\s+(?:in\s+this\s+appeal|the\s+impugned\s+order)\b",
    )
    for sent in sentences[:15]:
        if any(re.search(p, sent, re.IGNORECASE) for p in issue_patterns):
            if 35 <= len(sent) <= 420:
                return sent
            if len(sent) > 420:
                # Truncate cleanly at clause/word boundary, never mid-word
                clipped = sent[:380].rsplit(" ", 1)[0].rstrip(",;:") + "."
                return clipped

    for sent in sentences[:8]:
        if len(sent) >= 40:
            return sent if len(sent) <= 380 else sent[:370].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return "Final order adjudication on merits and statutory compliance."


def _score_key_point(sentence: str) -> int:
    s = sentence.lower()
    score = 0
    high_signals = (
        "we find",
        "we hold",
        "we therefore hold",
        "it is well settled",
        "no longer res-integra",
        "extended period of limitation",
        "suppression of facts",
        "not liable to pay",
        "liable to pay",
        "credit of service tax",
        "input service",
        "cenvat credit",
        "unjust enrichment",
        "time barred",
        "not maintainable",
        "cannot be invoked",
        "unsustainable",
        "needs to be set aside",
        "dismiss the appeal",
        "appeal is allowed",
        "appeal is, accordingly, allowed",
        "larger bench",
        "penalty",
        "interest",
        "exemption",
    )
    for kw in high_signals:
        if kw in s:
            score += 3
    if 50 <= len(sentence) <= 280:
        score += 2
    elif len(sentence) > 360:
        score -= 2
    # Penalize pure procedural / appearance lines
    if any(noise in s for noise in ("authorised representative", "appeared for", "none appeared", "adjourned")):
        score -= 5
    return score


def _extract_key_points_and_ratio(sentences: list[str], core_issue: str) -> tuple[list[str], str]:
    scored: list[tuple[int, int, str]] = []
    for idx, sent in enumerate(sentences):
        if sent == core_issue:
            continue
        if sent.endswith(":") or len(sent) < 35 or len(sent) > 380:
            continue
        if any(sig in sent.upper() for sig in ("MEMBER (JUDICIAL)", "MEMBER (TECHNICAL)", "MEMBER ( JUDICIAL )", "DICTATED AND PRONOUNCED")):
            continue
        sc = _score_key_point(sent)
        if sc >= 3:
            scored.append((sc, idx, sent))

    scored.sort(key=lambda item: (-item[0], item[1]))

    selected: list[tuple[int, str]] = []
    seen_prefixes: set[str] = set()
    for _, idx, sent in scored:
        sig = sent[:45].lower()
        if sig in seen_prefixes:
            continue
        seen_prefixes.add(sig)
        selected.append((idx, sent))
        if len(selected) >= 5:
            break

    # Sort selected points in natural order of appearance in the order
    selected.sort(key=lambda item: item[0])
    key_points = [s for _, s in selected]

    if not key_points:
        fallback = [s for s in sentences[-5:] if 35 <= len(s) <= 320 and s != core_issue]
        key_points = fallback[:4]

    ratio = ""
    ratio_candidates = [
        s for _, _, s in scored
        if any(
            k in s.lower()
            for k in ("hold that", "cannot be", "settled", "not liable", "liable to", "unsustainable", "no longer res-integra")
        )
    ]
    if ratio_candidates:
        ratio = ratio_candidates[0]
    elif key_points:
        ratio = key_points[-1]
    else:
        ratio = core_issue

    return key_points, ratio


def extract_with_rules(text: str, case_no: str = "") -> ExtractedOrderInsights:
    """Deterministic, high-precision legal NLP extraction for CESTAT orders."""
    cleaned = _strip_page_artifacts(text, case_no=case_no)
    final_order_no, coram, doh, dod = _extract_header_metadata(cleaned)
    body = _locate_body_text(cleaned)
    sentences = _split_sentences(body)

    core_issue = _extract_core_issue(sentences)
    key_points, ratio = _extract_key_points_and_ratio(sentences, core_issue)
    disposition = _classify_disposition(cleaned)
    sections_cited = _extract_sections_cited(cleaned)
    cases_cited = _extract_cases_cited(cleaned)

    return ExtractedOrderInsights(
        final_order_no=final_order_no,
        coram=coram,
        date_of_hearing=doh,
        date_of_decision=dod,
        core_issue=core_issue,
        key_points=key_points,
        ratio_decidendi=ratio,
        disposition=disposition,
        sections_cited=sections_cited,
        cases_cited=cases_cited,
        extractor_used="rules",
    )


def extract_with_gemini(text: str, case_no: str = "", api_key: str | None = None) -> ExtractedOrderInsights | None:
    """Use Gemini 2.5 Flash via REST API when GEMINI_API_KEY is configured."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        return None

    rule_baseline = extract_with_rules(text, case_no=case_no)
    excerpt = text[:18000]
    if len(text) > 18000:
        excerpt = text[:9000] + "\n...\n" + text[-9000:]

    prompt = (
        "You are a senior Indian indirect tax legal analyst summarizing a CESTAT Final Order.\n"
        "Return ONLY valid JSON with these exact keys:\n"
        '{"core_issue": string, "key_points": [3 to 5 concise complete sentences], '
        '"ratio_decidendi": string, "disposition": one of ["Allowed","Partly Allowed","Dismissed","Remanded","Withdrawn","Disposed"], '
        '"sections_cited": [strings], "cases_cited": [strings]}\n\n'
        f"Case No: {case_no}\n"
        f"Order Text:\n{excerpt}"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }

    try:
        resp = httpx.post(url, json=payload, timeout=30.0)
        resp.raise_for_status()
        data = resp.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        return ExtractedOrderInsights(
            final_order_no=rule_baseline.final_order_no,
            coram=rule_baseline.coram,
            date_of_hearing=rule_baseline.date_of_hearing,
            date_of_decision=rule_baseline.date_of_decision,
            core_issue=str(parsed.get("core_issue") or rule_baseline.core_issue).strip(),
            key_points=[str(x).strip() for x in (parsed.get("key_points") or rule_baseline.key_points) if str(x).strip()][:6],
            ratio_decidendi=str(parsed.get("ratio_decidendi") or rule_baseline.ratio_decidendi).strip(),
            disposition=str(parsed.get("disposition") or rule_baseline.disposition).strip(),
            sections_cited=[str(x).strip() for x in (parsed.get("sections_cited") or rule_baseline.sections_cited) if str(x).strip()][:12],
            cases_cited=[str(x).strip() for x in (parsed.get("cases_cited") or rule_baseline.cases_cited) if str(x).strip()][:8],
            extractor_used="gemini-2.5-flash",
        )
    except Exception:
        return None


def extract_key_points(text: str, case_no: str = "", use_gemini: bool = True) -> ExtractedOrderInsights:
    """Extract structured legal key points using Gemini if configured, else rule-based NLP."""
    if use_gemini and os.getenv("GEMINI_API_KEY", "").strip():
        ai_result = extract_with_gemini(text, case_no=case_no)
        if ai_result is not None:
            return ai_result
    return extract_with_rules(text, case_no=case_no)
