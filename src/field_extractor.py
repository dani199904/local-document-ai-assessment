"""
src/field_extractor.py
───────────────────────
Extracts structured fields from document text based on its classification.

Invoice      → invoice_number, date, company, total_amount
Resume       → name, email, phone, experience_years
Utility Bill → account_number, date, usage_kwh, amount_due
Other / Unclassifiable → {} (no extraction)
"""

import re
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def extract_fields(text: str, doc_class: str) -> dict[str, Any]:
    """
    Return a dict of extracted fields for the given document class.
    Returns an empty dict for Other / Unclassifiable.
    """
    if doc_class == "Invoice":
        return _extract_invoice(text)
    elif doc_class == "Resume":
        return _extract_resume(text)
    elif doc_class == "Utility Bill":
        return _extract_utility_bill(text)
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Invoice
# ─────────────────────────────────────────────────────────────────────────────

def _extract_invoice(text: str) -> dict[str, Any]:
    return {
        "invoice_number": _find_invoice_number(text),
        "date":           _find_date(text),
        "company":        _find_company(text),
        "total_amount":   _find_total_amount(text),
    }


def _find_invoice_number(text: str) -> str | None:
    patterns = [
        r"invoice\s*(?:number|no\.?|#)[\s:]*([A-Z0-9\-/]+)",
        r"inv[.\-\s]*(?:no\.?|#)?[\s:]*([A-Z0-9\-/]+)",
        r"#\s*([A-Z0-9\-]{4,})",
    ]
    return _first_match(patterns, text, flags=re.IGNORECASE)


def _find_date(text: str) -> str | None:
    patterns = [
        # Labelled dates
        r"(?:invoice\s+date|date\s+issued|date|issued\s+on|bill\s+date)[\s:]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})",
        r"(?:invoice\s+date|date\s+issued|date|issued\s+on|bill\s+date)[\s:]*(\w+\s+\d{1,2},?\s+\d{4})",
        # Generic ISO / common formats
        r"(\d{4}[\/\-\.]\d{2}[\/\-\.]\d{2})",
        r"(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{4})",
        r"(\w{3,9}\s+\d{1,2},?\s+\d{4})",
    ]
    return _first_match(patterns, text, flags=re.IGNORECASE)


def _find_company(text: str) -> str | None:
    """
    Heuristic: the company is usually in the first 10 lines before
    address / contact details appear. We look for lines that look like
    a proper-noun company name (title-case, possibly ending in Ltd/Inc/LLC…).
    """
    patterns = [
        r"(?:from|bill\s+from|company|vendor|seller)[\s:]+([A-Z][A-Za-z0-9&.\-, ]{2,50})",
        r"([A-Z][A-Za-z0-9 &.\-]{2,40}(?:\s+(?:Ltd\.?|LLC|Inc\.?|Corp\.?|Co\.?|GmbH|PLC)))",
    ]
    result = _first_match(patterns, text, flags=re.IGNORECASE)
    if result:
        return result.strip()

    # Fallback: first non-empty line that is mostly title-case
    for line in text.splitlines()[:15]:
        line = line.strip()
        if 3 < len(line) < 60 and _looks_like_name(line):
            return line
    return None


def _find_total_amount(text: str) -> float | None:
    patterns = [
        r"(?:total\s+(?:amount|due|payable)|grand\s+total|amount\s+due|balance\s+due)[\s:$€£]*([0-9,]+(?:\.[0-9]{2})?)",
        r"(?:total)[\s:$€£]*([0-9,]+\.[0-9]{2})",
    ]
    raw = _first_match(patterns, text, flags=re.IGNORECASE)
    return _to_float(raw)


# ─────────────────────────────────────────────────────────────────────────────
# Resume
# ─────────────────────────────────────────────────────────────────────────────

def _extract_resume(text: str) -> dict[str, Any]:
    return {
        "name":             _find_name(text),
        "email":            _find_email(text),
        "phone":            _find_phone(text),
        "experience_years": _find_experience_years(text),
    }


def _find_name(text: str) -> str | None:
    """
    The candidate name is almost always in the first 5 non-empty lines,
    often the very first line.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()][:8]
    for line in lines:
        # Skip lines that look like section headers, URLs, emails, phones
        if re.search(r"[@:/\\]|\d{5,}", line):
            continue
        # Must look like "Firstname Lastname" — 2-4 words, mostly alpha
        words = line.split()
        if 2 <= len(words) <= 4 and all(re.match(r"[A-Z][a-z\-']+", w) for w in words):
            return line
    return None


def _find_email(text: str) -> str | None:
    m = re.search(r"[a-zA-Z0-9_.+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    return m.group(0) if m else None


def _find_phone(text: str) -> str | None:
    patterns = [
        r"(?:\+?\d[\d\s\-().]{7,}\d)",
    ]
    m = re.search(patterns[0], text)
    if m:
        phone = re.sub(r"\s+", " ", m.group(0)).strip()
        return phone
    return None


def _find_experience_years(text: str) -> int | None:
    """
    Strategy 1 — explicit statement ("5 years of experience").
    Strategy 2 — count unique years in work-history section.
    """
    explicit = re.search(
        r"(\d+)\s*\+?\s*years?\s*(?:of\s+)?(?:professional\s+)?experience",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        return int(explicit.group(1))

    # Try to count years spanning from earliest to latest in employment section
    years = [int(y) for y in re.findall(r"\b(19[89]\d|20[012]\d)\b", text)]
    if len(years) >= 2:
        span = max(years) - min(years)
        if 0 < span <= 50:
            return span
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Utility Bill
# ─────────────────────────────────────────────────────────────────────────────

def _extract_utility_bill(text: str) -> dict[str, Any]:
    return {
        "account_number": _find_account_number(text),
        "date":           _find_date(text),
        "usage_kwh":      _find_usage_kwh(text),
        "amount_due":     _find_amount_due(text),
    }


def _find_account_number(text: str) -> str | None:
    patterns = [
        r"account\s*(?:number|no\.?|#)[\s:]*([A-Z0-9\-]{4,})",
        r"(?:customer|client)\s*(?:id|number|no\.?)[\s:]*([A-Z0-9\-]{4,})",
    ]
    return _first_match(patterns, text, flags=re.IGNORECASE)


def _find_usage_kwh(text: str) -> float | None:
    # Ordered from most specific to least specific
    patterns = [
        r"usage\s+this\s+period[\s:]*([0-9,]+(?:\.[0-9]+)?)\s*kwh",
        r"(?:consumption|consumed|used)[\s:]*([0-9,]+(?:\.[0-9]+)?)\s*kwh",
        r"(?:total\s+)?(?:energy|electricity)\s+(?:used|consumed|usage)[\s:]*([0-9,]+(?:\.[0-9]+)?)\s*kwh",
        r"units?\s+consumed[\s:]*([0-9,]+(?:\.[0-9]+)?)\s*kwh",
        # Generic fallback — matches the FIRST occurrence of "NNN kWh" in the doc
        r"([0-9,]+(?:\.[0-9]+)?)\s*kwh",
    ]
    raw = _first_match(patterns, text, flags=re.IGNORECASE)
    return _to_float(raw)


def _find_amount_due(text: str) -> float | None:
    patterns = [
        r"(?:total\s+)?amount\s+due[\s:$€£]*([0-9,]+(?:\.[0-9]{2})?)",
        r"(?:balance\s+due|payment\s+due|total\s+due)[\s:$€£]*([0-9,]+(?:\.[0-9]{2})?)",
        r"(?:please\s+pay)[\s:$€£]*([0-9,]+(?:\.[0-9]{2})?)",
    ]
    raw = _first_match(patterns, text, flags=re.IGNORECASE)
    return _to_float(raw)


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _first_match(patterns: list[str], text: str, **kwargs) -> str | None:
    for pat in patterns:
        m = re.search(pat, text, **kwargs)
        if m:
            return m.group(1).strip()
    return None


def _to_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def _looks_like_name(line: str) -> bool:
    """True if ≥60 % of characters are alphabetic."""
    alpha = sum(c.isalpha() or c.isspace() for c in line)
    return alpha / max(len(line), 1) > 0.6
