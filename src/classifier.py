"""
src/classifier.py
─────────────────
Classifies document text into one of five categories using a
weighted keyword scoring approach — no hosted AI required.

Categories
──────────
  Invoice       — billing documents, receipts
  Resume        — CVs, job applications
  Utility Bill  — electricity, gas, water, telecom bills
  Other         — identifiable but not in the above three
  Unclassifiable — too little text or contradictory signals
"""

import re
from dataclasses import dataclass

CLASSES = ("Invoice", "Resume", "Utility Bill", "Other", "Unclassifiable")

# Each entry: (regex_pattern, weight)
# Patterns are matched case-insensitively against the full document text.
_SIGNALS: dict[str, list[tuple[str, float]]] = {
    "Invoice": [
        (r"\binvoice\b", 3.0),
        (r"\binv[-\s]?\d+", 3.0),
        (r"\bbill\s+to\b", 2.0),
        (r"\bpayment\s+due\b", 2.0),
        (r"\btotal\s+(amount|due|payable)\b", 2.0),
        (r"\bsubtotal\b", 1.5),
        (r"\btax\s+(amount|rate|id)\b", 1.5),
        (r"\bpurchase\s+order\b", 1.5),
        (r"\bremit\s+to\b", 1.5),
        (r"\bquantity\b", 1.0),
        (r"\bunit\s+price\b", 1.0),
        (r"\bitem(s)?\s+description\b", 1.0),
    ],
    "Resume": [
        (r"\bresume\b", 3.0),
        (r"\bcurriculum\s+vitae\b", 3.0),
        (r"\bcv\b", 1.5),
        (r"\bwork\s+experience\b", 2.5),
        (r"\bprofessional\s+(summary|profile|experience)\b", 2.5),
        (r"\bskills?\b", 1.5),
        (r"\beducation\b", 1.5),
        (r"\bcertification(s)?\b", 1.0),
        (r"\breferences?\b", 1.0),
        (r"\bemployment\s+history\b", 2.0),
        (r"\bobjective\b", 1.0),
        (r"\blinkedin\.com\b", 1.5),
        (r"\bgithub\.com\b", 1.0),
    ],
    "Utility Bill": [
        (r"\butility\s+bill\b", 3.0),
        (r"\belectric(ity)?\s+(bill|usage|service)\b", 2.5),
        (r"\bgas\s+bill\b", 2.5),
        (r"\bwater\s+bill\b", 2.5),
        (r"\binternet\s+bill\b", 2.0),
        (r"\btelecom\b", 1.5),
        (r"\baccount\s+(number|no\.?)\b", 2.0),
        (r"\bmeter\s+(reading|number|id)\b", 2.5),
        (r"\bkwh\b", 3.0),
        (r"\bcubic\s+(meters?|feet)\b", 2.0),
        (r"\bservice\s+address\b", 1.5),
        (r"\bbilling\s+(period|cycle|date)\b", 2.0),
        (r"\bdue\s+date\b", 1.0),
        (r"\bcurrent\s+(charges?|balance)\b", 1.5),
    ],
}

_MIN_TEXT_LENGTH = 50   # chars — below this → Unclassifiable
_MIN_WIN_MARGIN  = 1.0  # score gap between top-2 classes to avoid "Other"


@dataclass
class ClassificationResult:
    label: str
    scores: dict[str, float]


def classify(text: str) -> ClassificationResult:
    """
    Score each class and return the winner.

    Falls back to:
      • "Unclassifiable" if text is too short
      • "Other"          if no class exceeds a minimum threshold
    """
    if len(text.strip()) < _MIN_TEXT_LENGTH:
        return ClassificationResult(
            label="Unclassifiable",
            scores={c: 0.0 for c in CLASSES},
        )

    lower_text = text.lower()
    scores: dict[str, float] = {c: 0.0 for c in CLASSES}

    for label, signals in _SIGNALS.items():
        for pattern, weight in signals:
            hits = len(re.findall(pattern, lower_text))
            scores[label] += hits * weight

    # Sort descending by score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_label, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if top_score == 0.0:
        label = "Other"
    elif (top_score - second_score) < _MIN_WIN_MARGIN and top_score < 3.0:
        label = "Other"
    else:
        label = top_label

    return ClassificationResult(label=label, scores=scores)
