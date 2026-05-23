#!/usr/bin/env python3
"""
doc_ai — Local Document Classification, Extraction & Semantic Search
Usage:
    python main.py process --input ./input_docs --output ./output/output.json
    python main.py search  --index  ./output/search_index --query "payments due in January"
"""

import argparse
import sys
from pathlib import Path

from src.pipeline import run_pipeline
from src.search import run_search


def main():
    parser = argparse.ArgumentParser(
        prog="doc_ai",
        description="Local AI document processing: classify, extract, and search.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── process ──────────────────────────────────────────────────────────────
    proc = sub.add_parser("process", help="Ingest, classify, extract → output.json")
    proc.add_argument(
        "--input",
        type=Path,
        default=Path("input_docs"),
        help="Folder containing PDF / TXT files (default: ./input_docs)",
    )
    proc.add_argument(
        "--output",
        type=Path,
        default=Path("output/output.json"),
        help="Path for the result JSON (default: ./output/output.json)",
    )
    proc.add_argument(
        "--index",
        type=Path,
        default=Path("output/search_index"),
        help="Directory to save the FAISS search index (default: ./output/search_index)",
    )
    proc.add_argument(
        "--no-index",
        action="store_true",
        help="Skip building the semantic search index",
    )

    # ── search ───────────────────────────────────────────────────────────────
    srch = sub.add_parser("search", help="Semantic search over processed documents")
    srch.add_argument(
        "--index",
        type=Path,
        default=Path("output/search_index"),
        help="Directory of the FAISS search index (default: ./output/search_index)",
    )
    srch.add_argument("--query", type=str, required=True, help="Natural-language query")
    srch.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return (default: 5)",
    )

    args = parser.parse_args()

    if args.command == "process":
        run_pipeline(
            input_dir=args.input,
            output_path=args.output,
            index_dir=None if args.no_index else args.index,
        )
    elif args.command == "search":
        run_search(index_dir=args.index, query=args.query, top_k=args.top_k)


if __name__ == "__main__":
    main()
