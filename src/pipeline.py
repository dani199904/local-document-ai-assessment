"""
src/pipeline.py
───────────────
Orchestrates the full document-processing pipeline:

  1. Collect files from input_dir
  2. Extract text (PDF / TXT)
  3. Classify each document
  4. Extract structured fields
  5. Write output.json
  6. Build FAISS semantic-search index (optional)
"""

import json
from pathlib import Path
from typing import Any

from src.extractor      import collect_files, extract_text
from src.classifier     import classify
from src.field_extractor import extract_fields
from src.search         import build_index


def run_pipeline(
    input_dir:   Path,
    output_path: Path,
    index_dir:   Path | None,
) -> None:
    """
    End-to-end pipeline entry point.

    Parameters
    ----------
    input_dir   : folder containing PDF / TXT documents
    output_path : destination path for output.json
    index_dir   : where to save the FAISS index  (None → skip indexing)
    """
    # ── 0. Validate ──────────────────────────────────────────────────────────
    if not input_dir.is_dir():
        print(f"[Error] Input directory not found: {input_dir}")
        return

    files = collect_files(input_dir)
    if not files:
        print(f"[Error] No PDF or TXT files found in '{input_dir}'.")
        return

    print(f"\n{'='*60}")
    print(f" doc_ai pipeline")
    print(f"{'='*60}")
    print(f" Input  : {input_dir.resolve()}")
    print(f" Output : {output_path.resolve()}")
    print(f" Files  : {len(files)}")
    print(f"{'='*60}\n")

    results: dict[str, Any] = {}
    extracted_texts: dict[str, str] = {}

    # ── 1–4. Per-document processing ─────────────────────────────────────────
    for file_path in files:
        filename = file_path.name
        print(f"Processing  →  {filename}")

        # 1. Extract text
        text = extract_text(file_path)
        extracted_texts[filename] = text

        if not text:
            results[filename] = {"class": "Unclassifiable"}
            print(f"           [!] Empty / unreadable — marked Unclassifiable")
            continue

        # 2. Classify
        clf = classify(text)
        label = clf.label

        # 3. Extract fields
        fields = extract_fields(text, label)

        # 4. Assemble result
        record: dict[str, Any] = {"class": label}
        record.update(fields)
        results[filename] = record

        score_str = "  ".join(
            f"{k}={v:.1f}" for k, v in clf.scores.items() if v > 0
        )
        print(f"           class={label}   scores: {score_str or '—'}")

    # ── 5. Write output.json ─────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[Done] output.json written → {output_path}")

    _print_summary(results)

    # ── 6. Build search index (optional) ─────────────────────────────────────
    if index_dir is not None:
        build_index(extracted_texts, index_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Summary printer
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary(results: dict[str, Any]) -> None:
    from collections import Counter
    counts = Counter(r["class"] for r in results.values())
    print("\n── Classification summary ──────────────────────────────────")
    for label, count in sorted(counts.items()):
        bar = "█" * count
        print(f"  {label:<20} {count:>3}  {bar}")
    print(f"  {'TOTAL':<20} {sum(counts.values()):>3}")
    print("────────────────────────────────────────────────────────────\n")


# ─────────────────────────────────────────────────────────────────────────────
# Programmatic API — used by app.py (UI layer). CLI is unaffected.
# ─────────────────────────────────────────────────────────────────────────────

def process_documents(
    input_dir: Path,
    index_dir: Path,
) -> "dict[str, Any]":
    """
    Run the pipeline programmatically and return the results dict directly
    instead of writing to disk. Also builds the search index.

    Used by the Streamlit UI. The CLI entry point (run_pipeline) is unchanged.
    """
    files = collect_files(input_dir)
    if not files:
        return {}

    results: dict[str, Any] = {}
    extracted_texts: dict[str, str] = {}

    for file_path in files:
        filename = file_path.name
        text = extract_text(file_path)
        extracted_texts[filename] = text

        if not text:
            results[filename] = {"class": "Unclassifiable"}
            continue

        clf    = classify(text)
        fields = extract_fields(text, clf.label)
        record: dict[str, Any] = {"class": clf.label}
        record.update(fields)
        results[filename] = record

    build_index(extracted_texts, index_dir)
    return results
