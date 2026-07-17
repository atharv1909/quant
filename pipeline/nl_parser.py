"""Natural-language investment goal parser.

Turns a free-text goal ("I want 15% returns over 1 year with moderate risk,
excluding PSU banks") into a structured InvestmentGoal. Uses simple regex /
keyword heuristics so the pipeline has no hard dependency on an external LLM
API; if ANTHROPIC_API_KEY (or similar) is configured, callers may swap this
out for an LLM-backed parser without changing the InvestmentGoal contract.
"""
from __future__ import annotations
import re

from quantis.api.schemas import InvestmentGoal, RiskTolerance

_SECTOR_KEYWORDS = {
    "bank": "Banking", "banking": "Banking", "psu bank": "Banking",
    "it": "IT", "tech": "IT", "software": "IT",
    "pharma": "Pharma", "pharmaceutical": "Pharma",
    "auto": "Auto", "automobile": "Auto",
    "energy": "Energy", "oil": "Energy",
    "metal": "Metals", "steel": "Metals",
    "fmcg": "FMCG", "consumer": "Consumer",
    "cement": "Cement", "telecom": "Telecom",
    "nbfc": "NBFC", "finance": "NBFC",
    "healthcare": "Healthcare", "utilities": "Utilities", "utility": "Utilities",
}

_RISK_KEYWORDS = {
    "aggressive": RiskTolerance.aggressive, "high risk": RiskTolerance.aggressive,
    "risky": RiskTolerance.aggressive,
    "conservative": RiskTolerance.conservative, "low risk": RiskTolerance.conservative,
    "safe": RiskTolerance.conservative, "cautious": RiskTolerance.conservative,
    "moderate": RiskTolerance.moderate, "balanced": RiskTolerance.moderate,
}


def parse_nl_goal(text: str) -> InvestmentGoal:
    t = text.lower()

    # Return target: "15%", "15 percent"
    return_target = 0.15
    m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%|\b(\d{1,3}(?:\.\d+)?)\s*percent", t)
    if m:
        val = float(m.group(1) or m.group(2))
        return_target = min(val / 100.0, 5.0)

    # Max drawdown: "max drawdown 10%", "not lose more than 10%"
    max_dd = 0.10
    m_dd = re.search(r"draw\s*down\D{0,15}(\d{1,3}(?:\.\d+)?)\s*%", t)
    if m_dd:
        max_dd = min(float(m_dd.group(1)) / 100.0, 1.0)

    # Capital: "5 lakh", "10,00,000", "500000 rupees", "10L", "1 crore"
    capital = 500000.0
    m_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|l\b)", t)
    m_crore = re.search(r"(\d+(?:\.\d+)?)\s*(?:crore|cr\b)", t)
    m_num = re.search(r"(?:rs\.?|inr|₹)\s*([\d,]+)", t)
    if m_crore:
        capital = float(m_crore.group(1)) * 1e7
    elif m_lakh:
        capital = float(m_lakh.group(1)) * 1e5
    elif m_num:
        capital = float(m_num.group(1).replace(",", ""))

    # Horizon: "1 year", "6 months", "3 yrs"
    horizon_days = 252
    m_yr = re.search(r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)", t)
    m_mo = re.search(r"(\d+(?:\.\d+)?)\s*(?:months?|mos?)", t)
    if m_yr:
        horizon_days = int(float(m_yr.group(1)) * 252)
    elif m_mo:
        horizon_days = int(float(m_mo.group(1)) * 21)
    horizon_days = max(1, min(horizon_days, 3650))

    # Risk tolerance
    risk = RiskTolerance.moderate
    for kw, rt in _RISK_KEYWORDS.items():
        if kw in t:
            risk = rt
            break

    # Excluded sectors: "excluding PSU banks", "no exposure to pharma"
    excluded = set()
    excl_match = re.findall(r"(?:exclud\w*|avoid|no exposure to|without)\s+([a-z, &-]+?)(?:\.|,|$| and )", t)
    for chunk in excl_match:
        for kw, sector in _SECTOR_KEYWORDS.items():
            if kw in chunk:
                excluded.add(sector)

    return InvestmentGoal(
        return_target=return_target,
        max_drawdown=max_dd,
        sectors_excluded=sorted(excluded),
        capital_inr=capital,
        horizon_days=horizon_days,
        risk_tolerance=risk,
    )
