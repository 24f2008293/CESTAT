"""Mapping of all 9 CESTAT regional benches and appeal type prefixes."""

from __future__ import annotations

BENCHES: dict[str, str] = {
    "DELHI": "107079",
    "MUMBAI": "127482",
    "KOLKATA": "119315",
    "CHENNAI": "133568",
    "BANGALORE": "129525",
    "AHMEDABAD": "124438",
    "ALLAHABAD": "109120",
    "CHANDIGARH": "104044",
    "HYDERABAD": "136507",
}

BENCH_ID_TO_NAME: dict[str, str] = {v: k for k, v in BENCHES.items()}

APPEAL_TYPE_MAP: dict[str, str] = {
    "ST": "Service Tax",
    "C": "Customs",
    "E": "Excise",
    "AD": "Anti-Dumping",
    "CST": "Central Sales Tax",
    "FO": "Final Order",
    "MISC": "Miscellaneous",
}


def normalize_bench(bench: str) -> tuple[str, str]:
    """Return canonical (BENCH_NAME, bench_id) for a bench name or numeric ID."""
    key = bench.strip().upper()
    if key in BENCHES:
        return key, BENCHES[key]
    if key in BENCH_ID_TO_NAME:
        return BENCH_ID_TO_NAME[key], key
    raise ValueError(
        f"Unknown bench '{bench}'. Valid benches: {', '.join(sorted(BENCHES))}"
    )


def infer_appeal_type(case_no: str) -> str:
    """Infer appeal category from case number prefix (e.g., ST/52273/2018 -> Service Tax)."""
    if not case_no:
        return "Other"
    prefix = case_no.strip().split("/", 1)[0].upper()
    return APPEAL_TYPE_MAP.get(prefix, "Other")
