"""
src/extractor.py
────────────────
Reads PDF and TXT files and returns clean plain text.
Supports:
  • PDF  — via pdfminer.six (layout-aware, no external deps)
  • TXT  — direct UTF-8 read with fallback encoding
"""

import re
from pathlib import Path

from pdfminer.high_level import extract_text as _pdf_extract_text
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfparser import PDFParser


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def extract_text(file_path: Path) -> str:
    """
    Extract and clean text from a PDF or TXT file.

    Returns an empty string if extraction fails.
    """
    suffix = file_path.suffix.lower()
    try:
        if suffix == ".pdf":
            raw = _extract_pdf(file_path)
        elif suffix == ".txt":
            raw = _extract_txt(file_path)
        else:
            return ""
        return _clean(raw)
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] Could not extract text from {file_path.name}: {exc}")
        return ""


def collect_files(input_dir: Path) -> list[Path]:
    """Return all supported files inside *input_dir* (non-recursive)."""
    files = [
        p
        for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_pdf(path: Path) -> str:
    """Use pdfminer.six to pull text from a PDF."""
    return _pdf_extract_text(str(path))


def _extract_txt(path: Path) -> str:
    """Read a plain-text file, trying UTF-8 then latin-1."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _clean(text: str) -> str:
    """
    Normalise whitespace and remove junk characters while
    preserving enough structure for regex-based field extraction.
    """
    # Replace form-feed / carriage-return with newline
    text = text.replace("\f", "\n").replace("\r", "\n")
    # Collapse runs of blank lines to a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse mid-line whitespace runs
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()
