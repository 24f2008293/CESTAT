"""Tests for PDF text normalization and legal key-point extraction."""

from extractor.key_points_extractor import extract_with_rules
from extractor.text_parser import normalize_pdf_text


SAMPLE_ORDER_TEXT = """
CUSTOMS, EXCISE & SERVICE TAX APPELLATE TRIBUNAL
NEW DELHI
PRINCIPAL BENCH, COURT NO. 1

SERVICE TAX APPEAL NO. 52273 OF 2018

CORAM:
HON'BLE MR. JUSTICE DILIP GUPTA, PRESIDENT
HON'BLE MR. P. V. SUBBA RAO, MEMBER (TECHNICAL)

FINAL ORDER NO. 59411/2024
DATE OF HEARING: 09.10.2024
DATE OF DECISION: 04.11.2024

P. V. SUBBA RAO:
1. The issue involved in this appeal relates to whether transfer of development rights is liable to service tax under Section 65B(44) of the Finance Act, 1994.
2. Extended period of limitation under Section 73(1) of the Finance Act, 1994 cannot be invoked unless there is evidence of fraud or collusion or wilful suppression of facts.
3. Intentional and wilful suppression of facts cannot be presumed merely because the appellant operated under self-assessment.
4. Relying on Kafila Hospitality & Travels Pvt. Ltd. vs. Commissioner of Service Tax reported in 2021 (47) GSTL 140 (Tri.-LB), we find in favour of the respondent on limitation.
5. We dismiss the appeal filed by the Revenue and uphold the impugned order. The Cross-Objections also stand disposed of.
"""


def test_normalize_pdf_text_cleans_smart_quotes() -> None:
    raw = "Section\u00a065B \u201cservice\u201d\r\n\r\n\r\nline 2"
    cleaned = normalize_pdf_text(raw)
    assert '"service"' in cleaned
    assert "\r" not in cleaned


def test_extract_with_rules_structured_fields() -> None:
    insights = extract_with_rules(SAMPLE_ORDER_TEXT, case_no="ST/52273/2018")
    assert "59411/2024" in insights.final_order_no
    assert "DILIP GUPTA" in insights.coram
    assert insights.disposition == "Dismissed"
    assert "transfer of development rights" in insights.core_issue.lower()
    assert len(insights.key_points) >= 2
    assert any("65B(44)" in s for s in insights.sections_cited)
    assert any("2021 (47) GSTL 140" in c for c in insights.cases_cited)
