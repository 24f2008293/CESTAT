"""Regression tests for extraction quality on the 5 benchmark cases and core NLP rules."""

from __future__ import annotations

import logging
import re

import httpx

from extractor.key_points_extractor import (
    DEFAULT_GEMINI_LIMITER,
    GeminiQuotaExhausted,
    GeminiRateLimiter,
    _locate_body_text,
    extract_with_gemini,
    extract_with_rules,
)


CASE_C_51996_2024 = """
CUSTOMS, EXCISE & SERVICE TAX APPELLATE TRIBUNAL
NEW DELHI
PRINCIPAL BENCH- COURT NO. I
Customs Appeal No. 51996 of 2024
(Arising out of Order-in-Appeal No. 57/VPS/POLICY/2024 dated 12.09.2024 passed
by the Commissioner of Customs (Airport & General), New Delhi.)
M/s Dehasu Logistics India Pvt Ltd.,
….Appellant
Versus
Commissioner of Customs
….Respondent
APPEARANCE:
Shri Salil Arora, Advocate for the Appellant
CORAM:
HON'BLE MR. JUSTICE DILIP GUPTA, PRESIDENT
HON'BLE MR. P.V. SUBBA RAO, MEMBER (TECHNICAL)
DATE OF HEARING/ DECISION: November 04, 2024
FINAL ORDER NO. 59432/2024

JUSTICE DILIP GUPTA

The order dated 12.09.2024 passed by the Commissioner of Customs (Airport & General), New Delhi1 revoking the Customs Broker License issued to the appellant and directing forfeiture of the security deposit and also imposing penalty of Rs. 50,000/- has been assailed in this appeal that has been filed by M/s. Dehasu Logistics India Pvt Ltd, New Delhi2.

1 the Commissioner of Customs
2 the appellant

2
C/51996/2024
4. Paragraph 3 of the show cause notice is followed by paragraph 4:
"4. Whereas from the above, it appears that the CB, M/s Dehasu Logistics India Pvt. Ltd. has violated the following regulations of CBLR 2018:
10. Obligations of Customs Broker.-A Customs Broker shall-
(d): advise his client to comply with the provisions of the Act;
(e): exercise due diligence to ascertain the correctness of any information;
(q): co-operate with the Customs authorities.
13. Engagement or employment of persons.-
(12) The Customs Broker shall exercise such supervision as may be necessary."
5. Paragraph 5 states the appellant contravened regulations 10(d), 10(e) and 10(q) of the Customs Brokers Licensing Regulations 20183.
6. It clearly transpires that the show cause notice does not even make an attempt to state the allegations concerning the four regulations.
7. It was imperative for the officer issuing the show cause notice to precisely spell out the allegations pertaining to the regulations of which violation has been alleged.
9. It is, therefore, not necessary to examine this order impugned because the order deserves to be set aside for the sole reason that the show cause notice, which is the foundation of the order, is absolutely vague.
3 the 2018 Regulations
10. In such circumstances, the impugned order dated 12.09.2024 passed by the Commissioner of Customs deserves to be set aside and is set aside. The appeal is, accordingly, allowed.
(Order dictated in the Open Court)
(JUSTICE DILIP GUPTA)
PRESIDENT
"""


CASE_C_85112_2024 = """
CUSTOMS, EXCISE AND SERVICE TAX APPELLATE TRIBUNAL
MUMBAI
WEST ZONAL BENCH
CUSTOMS APPEAL NO: 85112 OF 2024
[Arising out of Order-in-Original No: 67/CAC/PCC(G)/SJ/CBS-Adj dated 17th January 2023]
Quick Clearing Agency
… Appellant
versus
Principal Commissioner of Customs (General)
…Respondent
CORAM:
HON'BLE MR C J MATHEW, MEMBER (TECHNICAL)
HON'BLE MR AJAY SHARMA, MEMBER (JUDICIAL)
FINAL ORDER NO: 86678/2024
DATE OF HEARING: 06/05/2024
DATE OF DECISION: 05/11/2024

PER: C J MATHEW
M/s Quick Clearing Agency, holding customs broker licence1,

1 [customs broker licence no. 11/145]

2
C/85112/2024
is before us challenging order2 of Principal Commissioner of Customs (General), Mumbai that revoked the said licence under regulation 14 of Customs Brokers Licensing Regulations, 2018 as well as forfeited the entire amount of security deposit besides imposing penalty of ₹ 50,000 under regulation 18 of Customs Brokers Licensing Regulations, 2018.
2. Proceedings were initiated under the Customs Brokers Licensing Regulations, 2018 for breach of obligation in regulation 10(a), 10(d), 10(e), 10(i) and 10(n) of Customs Brokers Licensing Regulations, 2018.

2 [order-in-original no.67/CAC/PCC(G)/SJ/CBS Adj dated 17th January 2023]

6. We find it odd that the requirement of obtaining authorisation had been confused with being in contact with particular person in the company.
7. Regulation 10(n) requires the customs broker to verify the correctness of particulars specified therein. The upholding of the charge on such flimsy presumptions is contrary to the intent of the said regulation.
8. In view of the above the revocation of licence, forfeiture of security deposit and imposition of penalty have no basis and are set aside to allow the appeal
(Order pronounced in the open court on 05/11/2024)
"""


CASE_C_85142_85144_2024 = """
CUSTOMS, EXCISE AND SERVICE TAX APPELLATE TRIBUNAL
MUMBAI
WEST ZONAL BENCH
CUSTOMS APPEAL NO: 85142 OF 2024
[Arising out of Order-in-Appeal No: MUM-CUSTM-APSC-APP-871 to 874/2021-22]
Jalak Exports
14, Shakti Chambers, Raghunathapura, Surat
… Appellant
versus
Commissioner of Customs (APSC)
…Respondent
WITH
CUSTOMS APPEAL NO: 85144 OF 2024
[Arising out of Order-in-Appeal No: MUM-CUSTM-APSC-APP-871 to 874/2021-22]
Manoj Kumar Jain
2-A, Megh Surmeon Appartment, Surat
… Appellant
versus
Commissioner of Customs (APSC)
…Respondent
CORAM:
HON'BLE MR C J MATHEW, MEMBER (TECHNICAL)
HON'BLE MR AJAY SHARMA, MEMBER (JUDICIAL)
FINAL ORDER NO: 86679-86680/2024
DATE OF DECISION: 05/11/2024

PER: C J MATHEW
This appeal of M/s Jalak Exports lies against additional detriment of absolute confiscation arising from alleged overinvoicing of three lots of 'rough diamonds' imported against bill of entry no.. 2441859/15.03.2019 valued at Rs. 3,52,77,021.42 under section 111(m) of Customs Act, 1962.

1 [order-in-appeal no. MUM-CUSTM-APSC-APP-871 to 874/2021-22]

4
C/85142 & 85144/2024
The appeal of the importer was prompted by confiscation of goods that could be re-exported only by redemption on payment of ₹ 10,00,000 along with penalty of ₹ 20,00,000 under section 112 of Customs Act, 1962. Shri Manoj Kumar Jain is before us challenging the rejection of appeal by the first appellate authority.
6. The Customs Act, 1962 does not prescribe destruction of confiscated goods which is an executive decision.
7. In any case, the lack of match in the certificate is not a ground for absolute confiscation of the impugned goods. The absolute confiscation is, therefore, set aside.
8. Valuation of imported goods in accordance with section 14 of Customs Act, 1962 and rule 3(4) of Customs Valuation (Determination of Value of Imported Goods) Rules, 2007 must follow sequential rules 4 to 9 under rule 12 of Customs Valuation (Determination of Value of Imported Goods) Rules, 2007.
9. The goods are not liable to be confiscated absolutely and even such confiscation should limit itself to that portion of the goods that were misdeclared.
10. The appeals are allowed by way of remand on the terms supra.
"""


CASE_C_85726_2024 = """
CUSTOMS, EXCISE & SERVICE TAX APPELLATE TRIBUNAL
MUMBAI
Customs Appeal No. 85726 of 2024
AMC Logistics (India) Private Limited
…..Appellants
VERSUS
Principal Commissioner of Customs (General), Mumbai
…..Respondent
CORAM:
HON'BLE MR. S.K. MOHANTY, MEMBER (JUDICIAL)
HON'BLE MR. M.M. PARTHIBAN, MEMBER (TECHNICAL)
FINAL ORDER NO. A/86674/2024
Date of Decision: 04.11.2024

PER : M.M. PARTHIBAN
This appeal has been filed by M/s AMC Logistics (India) Private Limited assailing Order-in-Original No. 40/2023-24 dated 11.01.2024 passed by Principal Commissioner of Customs (General), Mumbai.
2. The Department concluded that the appellants violated Regulations 10(d), 10(e), 10(m) and 10(n) of CBLR, 2018 and immediately suspended the CB license under Regulation 16(1) of ibid and initiated inquiry under Regulation 17 ibid.
9. It is well settled principle of law that only in appropriate cases where immediate action is necessary, suspension is required to be adhered to.
10. We find that in the present order, the Commissioner has not applied his mind on whether immediate action was necessary and thus the continuation of suspension fails.
12. Therefore, by partly setting aside the impugned order, we allow the appeal in favour of the appellants.
"""


def _assert_no_header_or_footnote_noise(insights) -> None:
    joined = " ".join([insights.core_issue, insights.ratio_decidendi, *insights.key_points])
    assert not re.search(r"\bPER\s*:", joined, re.IGNORECASE)
    assert "JUSTICE DILIP GUPTA" not in joined
    assert "C J MATHEW" not in joined
    assert "M.M. PARTHIBAN" not in joined
    assert "[customs broker licence no." not in joined.lower()
    assert "[order-in-original" not in joined.lower()


def test_regression_c_51996_2024() -> None:
    ins = extract_with_rules(CASE_C_51996_2024, case_no="C/51996/2024")
    _assert_no_header_or_footnote_noise(ins)
    assert ins.disposition == "Allowed"
    assert "M/s. Dehasu Logistics India Pvt Ltd" in ins.core_issue
    assert "Regulation 10(d) of CBLR, 2018" in ins.sections_cited
    assert "Regulation 10(e) of CBLR, 2018" in ins.sections_cited
    assert "Regulation 10(q) of CBLR, 2018" in ins.sections_cited
    assert "Regulation 13(12) of CBLR, 2018" in ins.sections_cited
    assert ins.ratio_decidendi not in ins.key_points


def test_regression_c_85112_2024() -> None:
    ins = extract_with_rules(CASE_C_85112_2024, case_no="C/85112/2024")
    _assert_no_header_or_footnote_noise(ins)
    assert ins.disposition == "Allowed"
    # Footnote 1 must not break the opening sentence about M/s Quick Clearing Agency
    assert "challenging order" in ins.core_issue.lower()
    for reg in ("14", "18", "10(a)", "10(d)", "10(e)", "10(i)", "10(n)"):
        assert f"Regulation {reg} of CBLR, 2018" in ins.sections_cited
    assert ins.ratio_decidendi not in ins.key_points


def test_regression_common_order_c_85142_and_c_85144_2024() -> None:
    for primary in ("C/85142/2024", "C/85144/2024"):
        ins = extract_with_rules(CASE_C_85142_85144_2024, case_no=primary)
        _assert_no_header_or_footnote_noise(ins)
        assert ins.disposition == "Remanded"
        assert "C/85142/2024" in ins.related_appeals
        assert "C/85144/2024" in ins.related_appeals
        assert "Jalak Exports" in ins.all_appellants
        assert "Manoj Kumar Jain" in ins.all_appellants
        # Must not split on "no.." or "Rs." inside core_issue
        assert "2441859/15.03.2019" in ins.core_issue
        # Each appellant should have a distinct finding in key_points
        kp_blob = " ".join(ins.key_points)
        assert "Jalak Exports" in kp_blob
        assert "Manoj Kumar Jain" in kp_blob
        # Sections deduplicated & Act-attached
        assert "Section 111(m) of Customs Act, 1962" in ins.sections_cited
        assert "Section 112 of Customs Act, 1962" in ins.sections_cited
        assert "Section 111" not in ins.sections_cited
        assert ins.ratio_decidendi not in ins.key_points


def test_regression_c_85726_2024() -> None:
    ins = extract_with_rules(CASE_C_85726_2024, case_no="C/85726/2024")
    _assert_no_header_or_footnote_noise(ins)
    assert ins.disposition == "Allowed"
    assert "Regulation 10(d) of CBLR, 2018" in ins.sections_cited
    assert "Regulation 16(1) of CBLR, 2018" in ins.sections_cited
    assert "Regulation 17 of CBLR, 2018" in ins.sections_cited
    assert ins.ratio_decidendi
    assert ins.ratio_decidendi not in ins.key_points


def test_ratio_empty_when_order_is_pure_withdrawal() -> None:
    withdrawal_text = """
    DATE OF DECISION: 04.11.2024
    DR. RACHNA GUPTA
    Counsel submitted that the appellant has settled the matter under SVLDRS 2019.
    Authorized Representative confirmed the same.
    Accordingly, the appeal is dismissed as deemed withdrawn.
    """
    ins = extract_with_rules(withdrawal_text, case_no="ST/51442/2019")
    assert ins.disposition == "Withdrawn"
    assert ins.ratio_decidendi == ""


def test_disposition_final_operative_paragraph_only_and_unknown_default() -> None:
    quoted_earlier_text = """
    DATE OF DECISION: 04.11.2024
    1. In an earlier precedent, the Tribunal had held: "Hence, the appeal is dismissed."
    2. Another cited decision also observed that the appeal is allowed in those facts.
    3. We have examined the submissions and the statutory provisions on record.
    4. Accordingly, the appeal is, therefore, dismissed.
    """
    assert extract_with_rules(quoted_earlier_text, case_no="C/100/2024").disposition == "Dismissed"

    quoted_in_final_para = """
    DATE OF DECISION: 04.11.2024
    5. Relying on ABC Ltd. ("the appeal is dismissed"), the appeal is, accordingly, allowed.
    """
    assert extract_with_rules(quoted_in_final_para, case_no="C/101/2024").disposition == "Allowed"

    no_operative_disposal = """
    DATE OF DECISION: 04.11.2024
    1. The matter was heard at length and documents were placed on record.
    2. Written submissions are taken on record for further consideration.
    """
    assert extract_with_rules(no_operative_disposal, case_no="C/102/2024").disposition == "Unknown"


def test_core_issue_is_not_clipped_mid_sentence() -> None:
    long_issue = (
        "The short issue that arises for consideration in this appeal is whether the appellant "
        "is entitled to Cenvat credit of service tax paid on outward Goods Transport Agency services "
        "availed for transportation of finished excisable goods from the factory gate to the buyer's "
        "premises on Free on Road destination basis where the ownership of goods, risk of loss or damage "
        "during transit, and freight charges formed an integral part of the assessable transaction value "
        "under Section 4 of the Central Excise Act, 1944 and Rule 2(l) of the Cenvat Credit Rules, 2004."
    )
    text = f"DATE OF DECISION: 04.11.2024\n1. {long_issue}\n2. The appeal is allowed."
    ins = extract_with_rules(text, case_no="E/52718/2019")
    assert ins.core_issue == long_issue
    assert ins.core_issue.endswith("Cenvat Credit Rules, 2004.")


def test_final_order_no_captures_ranges() -> None:
    text = """
    FINAL ORDER NO: 86679-86680/2024
    DATE OF DECISION: 05/11/2024
    PER: C J MATHEW
    1. The appeals are allowed by way of remand.
    """
    ins = extract_with_rules(text, case_no="C/85142/2024")
    assert ins.final_order_no == "86679-86680/2024"

    text_prefixed = """
    FINAL ORDER NOs. A/86679 - 86680 / 2024
    DATE OF DECISION: 05/11/2024
    1. The appeals are allowed.
    """
    ins2 = extract_with_rules(text_prefixed, case_no="C/85142/2024")
    assert ins2.final_order_no == "A/86679-86680/2024"


def test_gemini_failure_is_logged(monkeypatch, caplog) -> None:
    def _boom(*args, **kwargs):
        raise httpx.ConnectError("simulated network outage")

    monkeypatch.setattr(httpx, "post", _boom)
    with caplog.at_level(logging.WARNING):
        res = extract_with_gemini("1. The appeal is allowed.", case_no="C/999/2024", api_key="fake-key")
    assert res is None
    assert any("Gemini extraction failed" in rec.message for rec in caplog.records)


def test_locate_body_text_preserves_short_opening_sentence() -> None:
    text = (
        "FINAL ORDER NO. 59999/2024\n"
        "DATE OF DECISION: 04.11.2024\n"
        "We find no merit in this appeal.\n"
        "The appellant claimed exemption under Notification No. 12/2012-CE.\n"
        "The appeal is dismissed.\n"
    )
    body = _locate_body_text(text)
    assert body.startswith("We find no merit in this appeal.")


def test_common_order_pairs_each_appeal_with_its_own_appellant_block() -> None:
    text = """
    CUSTOMS APPEAL NO: 85142 OF 2024
    Jalak Exports
    … Appellant
    versus
    Commissioner of Customs
    …Respondent
    WITH
    CUSTOMS APPEAL NO: 85144 OF 2024
    WITH
    CUSTOMS APPEAL NO: 85145 OF 2024
    Manoj Kumar Jain
    … Appellant
    versus
    Commissioner of Customs
    …Respondent
    APPEARANCE:
    Shri A for Appellant
    CORAM:
    HON'BLE MR C J MATHEW, MEMBER (TECHNICAL)
    FINAL ORDER NO: 86679-86681/2024
    DATE OF DECISION: 05/11/2024
    1. Jalak Exports imported rough diamonds and Manoj Kumar Jain is the partner.
    2. The appeals are allowed by way of remand.
    """
    ins = extract_with_rules(text, case_no="C/85142/2024")
    # 85144 has no separate appellant block before the next WITH; 85145 belongs to Manoj Kumar Jain
    assert ("C/85142/2024", "Jalak Exports") in ins.appeal_appellant_pairs
    assert ("C/85145/2024", "Manoj Kumar Jain") in ins.appeal_appellant_pairs
    assert ("C/85144/2024", "Manoj Kumar Jain") not in ins.appeal_appellant_pairs


def test_disposition_negation_misc_disposal_pronounced_and_fails_rejected() -> None:
    negated = """
    DATE OF DECISION: 04.11.2024
    1. We find no reason to allow the appeal on merits.
    """
    assert extract_with_rules(negated, case_no="C/201/2024").disposition == "Dismissed"

    misc_after_dismissal = """
    DATE OF DECISION: 04.11.2024
    25. We dismiss the appeal filed by the Revenue. The Cross-Objections and Misc. Application also stand disposed of.
    (Pronounced on 04.11.2024)
    """
    assert extract_with_rules(misc_after_dismissal, case_no="ST/202/2024").disposition == "Dismissed"

    fails_text = """
    DATE OF DECISION: 04.11.2024
    9. Consequently, the appeal fails.
    (Pronounced on 04.11.2024)
    """
    assert extract_with_rules(fails_text, case_no="E/203/2024").disposition == "Dismissed"

    rejected_text = """
    DATE OF DECISION: 04.11.2024
    9. The appeal is rejected.
    (Pronounced on 04.11.2024)
    """
    assert extract_with_rules(rejected_text, case_no="C/204/2024").disposition == "Dismissed"


def test_sections_no_cblr_default_for_non_broker_and_keep_same_section_across_acts() -> None:
    text = """
    DATE OF DECISION: 04.11.2024
    1. The appellant contravened Regulation 5 of the Import Regulations in a non-broker valuation dispute.
    2. Demand was raised under Section 11A of Central Excise Act, 1944 and compared with Section 11A of Customs Act, 1962.
    3. The appeal is dismissed.
    """
    ins = extract_with_rules(text, case_no="E/301/2024")
    assert not any("CBLR, 2018" in s for s in ins.sections_cited)
    assert "Section 11A of Central Excise Act, 1944" in ins.sections_cited
    assert "Section 11A of Customs Act, 1962" in ins.sections_cited


def test_numbered_misc_application_paragraph_does_not_override_appeal_allowed() -> None:
    text = """
    DATE OF DECISION: 04.11.2024
    10. In view of the foregoing discussion, the appeal is allowed with consequential relief.
    11. Miscellaneous Application is also disposed of accordingly.
    (Pronounced in the open court on 04.11.2024)
    """
    ins = extract_with_rules(text, case_no="C/401/2024")
    assert ins.disposition == "Allowed"


def test_cover_order_allowed_and_allow_all_the_appeals() -> None:
    cover_allowed = """
    DATE OF DECISION: 27.06.2022
    ORDER
    ANIL CHOUDHARY:
    The appeal is allowed. For order, see order of date in Excise Appeal No. 50931 of 2020.
    (C. J. Mathew)
    (Anil Choudhary)
    Member (Technical)
    Member (Judicial)
    Pant
    """
    ins1 = extract_with_rules(cover_allowed, case_no="E/50933/2020")
    assert ins1.disposition == "Allowed"
    assert ins1.is_cover_order is True
    assert ins1.lead_case_no == "E/50931/2020"

    allow_all = """
    DATE OF DECISION: 27.06.2022
    34. In view of our observation and findings, we do not find any justification to sustain the demands raised in the impugned order. We, therefore, set aside the impugned order and allow all the appeals filed by the appellants with consequential relief, if any.
    (Pronounced on 27.06.2022).
    (C. J. Mathew)
    Member (Technical)
    """
    ins2 = extract_with_rules(allow_all, case_no="E/50931/2020")
    assert ins2.disposition == "Allowed"


def test_cover_order_allowed_by_way_of_remand() -> None:
    text = """
    DATE OF DECISION: 27 March, 2024
    The Appeal is allowed by way of remand. For order, see order of date in Service Tax Appeal No.70376 of 2020.
    Sd/-
    (SANJIV SRIVASTAVA)
    MEMBER (TECHNICAL)
    akp
    HON'BLE MR. SANJIV SRIVASTAVA, MEMBER (TECHNICAL)
    """
    ins = extract_with_rules(text, case_no="ST/70380/2020")
    assert ins.disposition == "Remanded"
    assert ins.is_cover_order is True
    assert ins.lead_case_no == "ST/70376/2020"


def test_disposed_off_does_not_hide_partial_allowance_modification_or_remand() -> None:
    mod_text = """
    DATE OF DECISION: 28.03.2024
    15. Having regards to the discussions, the impugned order is upheld including the denial of the claim for exemption from duty but with the modification that the demand is limited to the normal period along with applicable interest. The fine and penalty imposed are set aside. The appeal is disposed off accordingly.
    (Pronounced in open court on 28.3.2024)
    """
    assert extract_with_rules(mod_text, case_no="C/40483/2023").disposition == "Partly Allowed"

    remand_text = """
    DATE OF DECISION: 28.03.2024
    8. Having regard to the facts as discussed above while allowing the remand, the invocation of the extended period and the imposition of penalty in the impugned order is set aside. The appeal is disposed off accordingly.
    (Order pronounced in open court on 28.03.2024)
    """
    assert extract_with_rules(remand_text, case_no="ST/40159/2023").disposition == "Remanded"


def test_dismissal_for_non_prosecution_with_restoration_liberty() -> None:
    text = """
    DATE OF DECISION: 30.04.2024
    1. Accordingly, the appeals are dismissed for non-prosecution in terms of Rule 20 of CESTAT procedure Rules, 1982.
    2. Appellant are at liberty to approach this Tribunal if they wish to pursue the appeals by filing an application for restoration of appeals.
    (Dictated and pronounced in the open court)
    """
    assert extract_with_rules(text, case_no="C/10911/2021").disposition == "Dismissed"


def test_cover_order_links_and_copies_lead_issue_and_ratio(tmp_path) -> None:
    from scraper.db import Database

    db = Database(tmp_path / "cover.db")
    lead_id, _ = db.upsert_order_metadata(
        bench="DELHI",
        bench_id="107079",
        case_no="E/50931/2020",
        appellant="LEAD CO",
        respondent="COMMISSIONER",
        order_date="27/06/2022",
        order_date_iso="2022-06-27",
        pdf_rel_url="./weborders/file/delhi/1",
        pdf_full_url="https://cestat.gov.in/weborders/file/delhi/1",
    )
    db.update_order_extraction(
        lead_id,
        core_issue="Whether clandestine removal demand is sustainable without corroborative evidence.",
        ratio_decidendi="Clandestine removal cannot be sustained solely on uncorroborated third-party records.",
        disposition="Allowed",
        status="processed",
    )

    cov_id, _ = db.upsert_order_metadata(
        bench="DELHI",
        bench_id="107079",
        case_no="E/50933/2020",
        appellant="COVER CO",
        respondent="COMMISSIONER",
        order_date="27/06/2022",
        order_date_iso="2022-06-27",
        pdf_rel_url="./weborders/file/delhi/2",
        pdf_full_url="https://cestat.gov.in/weborders/file/delhi/2",
    )
    db.update_order_extraction(
        cov_id,
        core_issue="For order, see order of date in Excise Appeal No. 50931 of 2020.",
        ratio_decidendi="",
        disposition="Allowed",
        is_cover_order=True,
        lead_case_no="E/50931/2020",
        status="processed",
    )

    linked = db.link_cover_orders()
    assert linked == 1
    cov = db.get_order_by_id(cov_id)
    assert cov is not None
    assert cov["is_cover_order"] is True
    assert cov["lead_case_no"] == "E/50931/2020"
    assert "clandestine removal" in cov["core_issue"].lower()
    assert "uncorroborated third-party records" in cov["ratio_decidendi"].lower()


def test_gemini_full_text_unknown_disposition_and_429_backoff(monkeypatch) -> None:
    captured_prompts: list[str] = []
    calls = {"n": 0}
    long_body = "1. " + ("Customs valuation dispute on imported machinery. " * 450) + "\n2. Submissions heard."
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent")

    class _FakeResp:
        def __init__(self, status_code: int, body: dict | str, headers: dict | None = None) -> None:
            self.status_code = status_code
            self._body = body
            self.headers = headers or {}
            self.text = json.dumps(body) if isinstance(body, dict) else body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=req, response=self)  # type: ignore[arg-type]

        def json(self) -> dict:
            return self._body  # type: ignore[return-value]

    import json
    import time as time_mod

    monkeypatch.setattr(time_mod, "sleep", lambda _: None)

    def _fake_post(url, json=None, timeout=None):
        calls["n"] += 1
        captured_prompts.append(json["contents"][0]["parts"][0]["text"])
        if calls["n"] == 1:
            return _FakeResp(429, "Rate limit RPM exceeded", headers={"Retry-After": "1"})
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"core_issue":"Valuation issue","key_points":["Point 1."],"ratio_decidendi":"","disposition":"Unknown","sections_cited":[],"cases_cited":[]}'
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", _fake_post)
    limiter = GeminiRateLimiter(min_interval_sec=0.0, max_429_retries=2)
    res = extract_with_gemini(long_body, case_no="C/777/2024", api_key="fake-key", limiter=limiter)
    assert res is not None
    assert calls["n"] == 2
    assert res.disposition == "Unknown"
    assert len(captured_prompts[0]) > 20000  # Full text sent without 18k truncation


def test_gemini_daily_quota_stops_cleanly_and_marks_fallback(tmp_path, monkeypatch) -> None:
    from scraper.db import Database
    from scraper.orchestrator import reextract_stored_orders

    DEFAULT_GEMINI_LIMITER.reset()
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent")

    class _QuotaResp:
        status_code = 429
        headers: dict = {}
        text = '{"error":{"message":"Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel"}}'

        def raise_for_status(self) -> None:
            raise httpx.HTTPStatusError("quota", request=req, response=self)  # type: ignore[arg-type]

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _QuotaResp())

    db = Database(tmp_path / "quota.db")
    for idx in (1, 2):
        oid, _ = db.upsert_order_metadata(
            bench="DELHI",
            bench_id="107079",
            case_no=f"C/80{idx}/2024",
            appellant=f"APP {idx}",
            respondent="COMM",
            order_date="04/11/2024",
            order_date_iso="2024-11-04",
            pdf_rel_url=f"./weborders/file/delhi/{idx}",
            pdf_full_url=f"https://cestat.gov.in/weborders/file/delhi/{idx}",
        )
        db.update_order_extraction(
            oid,
            extraction_method="rules+pymupdf",
            full_text="1. The appeal is allowed.",
            status="processed",
        )

    updated = reextract_stored_orders(db=db, use_gemini=True, only_needs_gemini=True, stop_on_quota=True)
    assert updated == 0
    assert DEFAULT_GEMINI_LIMITER.quota_exhausted is True
    assert len(db.get_orders_for_reextract(only_needs_gemini=True)) == 2
    DEFAULT_GEMINI_LIMITER.reset()


def test_gemini_fatal_404_stops_whole_run_after_one_call(tmp_path, monkeypatch) -> None:
    from scraper.db import Database
    from scraper.orchestrator import reextract_stored_orders

    DEFAULT_GEMINI_LIMITER.reset()
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent")
    calls = {"n": 0, "url": ""}

    class _Resp404:
        status_code = 404
        headers: dict = {}
        text = '{"error":{"code":404,"message":"model not found"}}'

        def raise_for_status(self) -> None:
            raise httpx.HTTPStatusError("404", request=req, response=self)  # type: ignore[arg-type]

    def _fake_post(url, json=None, timeout=None):
        calls["n"] += 1
        calls["url"] = url
        return _Resp404()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(httpx, "post", _fake_post)

    db = Database(tmp_path / "fatal404.db")
    for idx in (1, 2, 3):
        oid, _ = db.upsert_order_metadata(
            bench="DELHI",
            bench_id="107079",
            case_no=f"C/90{idx}/2024",
            appellant=f"APP {idx}",
            respondent="COMM",
            order_date="04/11/2024",
            order_date_iso="2024-11-04",
            pdf_rel_url=f"./weborders/file/delhi/{idx}",
            pdf_full_url=f"https://cestat.gov.in/weborders/file/delhi/{idx}",
        )
        db.update_order_extraction(oid, extraction_method="rules+pymupdf", full_text="1. The appeal is allowed.", status="processed")

    updated = reextract_stored_orders(db=db, use_gemini=True, only_needs_gemini=True, stop_on_quota=True)
    assert updated == 0
    assert calls["n"] == 1
    assert "models/gemini-3.5-flash-lite:generateContent" in calls["url"]
    DEFAULT_GEMINI_LIMITER.reset()

