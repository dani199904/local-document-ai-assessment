"""
src/search.py
─────────────
Builds and queries a local semantic search index.

Primary:  SentenceTransformers + FAISS (dense embeddings)
Fallback: TF-IDF + scikit-learn cosine similarity (pure offline, no model download)

The fallback is used automatically when the embedding model cannot be loaded
(e.g. first run offline without a cached model).  Both modes produce the same
interface; results quality improves with the dense-embedding path.

Public functions
────────────────
  build_index(docs, index_dir)           — encode docs and save index to disk
  run_search(index_dir, query, top_k)    — load index, print top-k results
"""

import json
import pickle
import textwrap
from pathlib import Path

import numpy as np

_MODEL_NAME    = "sentence-transformers/all-MiniLM-L6-v2"
_FAISS_FILE    = "faiss.index"
_TFIDF_FILE    = "tfidf.pkl"
_META_FILE     = "metadata.json"
_CHUNK_SIZE    = 400
_CHUNK_OVERLAP = 80


# ─────────────────────────────────────────────────────────────────────────────
# Build
# ─────────────────────────────────────────────────────────────────────────────

def build_index(docs: dict[str, str], index_dir: Path) -> None:
    """Encode *docs* (filename → text) and persist an index."""
    index_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[str] = []
    metadata: list[dict] = []

    for filename, text in docs.items():
        if not text.strip():
            continue
        for chunk, start, end in _chunk_text(text):
            chunks.append(chunk)
            metadata.append({"filename": filename, "start": start, "end": end})

    if not chunks:
        print("[Search] No text to index — skipping.")
        return

    meta_payload = {"chunks": chunks, "metadata": metadata}
    (index_dir / _META_FILE).write_text(
        json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Try dense embeddings first
    if _try_build_faiss(chunks, index_dir):
        return

    # Fallback: TF-IDF
    print("[Search] Using TF-IDF fallback (no model download required).")
    _build_tfidf(chunks, index_dir)


def _try_build_faiss(chunks: list[str], index_dir: Path) -> bool:
    try:
        import faiss
        from sentence_transformers import SentenceTransformer

        print(f"[Search] Loading embedding model '{_MODEL_NAME}' …")
        model = SentenceTransformer(_MODEL_NAME)
        print(f"[Search] Encoding {len(chunks)} chunks …")
        embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
        embeddings = embeddings.astype("float32")
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        faiss.write_index(index, str(index_dir / _FAISS_FILE))

        print(f"[Search] FAISS index saved → {index_dir}  ({index.ntotal} vectors, dim={dim})")
        return True
    except Exception as exc:
        print(f"[Search] Dense embeddings unavailable ({type(exc).__name__}): {exc}")
        return False


def _build_tfidf(chunks: list[str], index_dir: Path) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    matrix = vectorizer.fit_transform(chunks)

    with open(index_dir / _TFIDF_FILE, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix}, f)

    print(f"[Search] TF-IDF index saved → {index_dir}  ({len(chunks)} chunks)")


# ─────────────────────────────────────────────────────────────────────────────
# Query
# ─────────────────────────────────────────────────────────────────────────────

def run_search(index_dir: Path, query: str, top_k: int = 5) -> None:
    """Load the persisted index and print the top-k results for *query*."""
    meta_path = index_dir / _META_FILE
    if not meta_path.exists():
        print(
            f"[Error] Search index not found in '{index_dir}'.\n"
            "Run  'python main.py process'  first to build the index."
        )
        return

    meta   = json.loads(meta_path.read_text(encoding="utf-8"))
    chunks = meta["chunks"]
    mdata  = meta["metadata"]

    faiss_path = index_dir / _FAISS_FILE
    tfidf_path = index_dir / _TFIDF_FILE

    # Fetch more raw candidates than top_k so deduplication still yields top_k unique files
    fetch_k = top_k * 4

    if faiss_path.exists():
        distances, indices = _query_faiss(query, faiss_path, len(chunks), fetch_k)
        mode = "dense"
    elif tfidf_path.exists():
        distances, indices = _query_tfidf(query, tfidf_path, fetch_k)
        mode = "tfidf"
    else:
        print("[Error] No index files found. Re-run 'python main.py process'.")
        return

    _print_results(query, chunks, mdata, distances, indices, top_k, mode)


def _query_faiss(query: str, index_path: Path, n_chunks: int, fetch_k: int):
    import faiss
    from sentence_transformers import SentenceTransformer

    print(f"[Search] Loading model for query …")
    model  = SentenceTransformer(_MODEL_NAME)
    index  = faiss.read_index(str(index_path))
    q_vec  = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_vec)
    k = min(fetch_k, index.ntotal)
    distances, indices = index.search(q_vec, k)
    return distances[0], indices[0]


def _query_tfidf(query: str, tfidf_path: Path, fetch_k: int):
    from sklearn.metrics.pairwise import cosine_similarity

    with open(tfidf_path, "rb") as f:
        obj = pickle.load(f)
    vectorizer = obj["vectorizer"]
    matrix     = obj["matrix"]

    q_vec        = vectorizer.transform([query])
    similarities = cosine_similarity(q_vec, matrix).flatten()
    top_indices  = np.argsort(similarities)[::-1][:fetch_k]
    top_scores   = 1.0 - similarities[top_indices]   # convert to "distance" for uniform display
    return top_scores, top_indices


def _print_results(query, chunks, metadata, distances, indices, top_k, mode):
    """
    Display top-k results, keeping only the highest-scoring chunk per file.
    This avoids the same document flooding the result list.
    """
    # ── Deduplicate: best chunk per filename ──────────────────────────────────
    best: dict[str, tuple[float, int]] = {}   # filename → (score, chunk_idx)
    for dist, idx in zip(distances, indices):
        if idx < 0:
            continue
        file  = metadata[idx]["filename"]
        score = max(0.0, 1.0 - float(dist) / 2)
        if file not in best or score > best[file][0]:
            best[file] = (score, idx)

    # Sort by score descending, honour top_k
    ranked = sorted(best.values(), key=lambda x: x[0], reverse=True)[:top_k]

    print(f"\n{'─'*60}")
    print(f" Query  : {query}")
    print(f" Mode   : {mode}")
    print(f"{'─'*60}")

    for rank, (score, idx) in enumerate(ranked, start=1):
        file    = metadata[idx]["filename"]
        snippet = textwrap.shorten(chunks[idx].replace("\n", " "), width=160, placeholder="…")
        print(f"\n{rank}.  File      : {file}")
        print(f"    Relevance : {score:.3f}")
        print(f"    Passage   : {snippet}")

    print(f"\n{'─'*60}")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _chunk_text(text: str) -> list[tuple[str, int, int]]:
    results = []
    start   = 0
    length  = len(text)
    while start < length:
        end = min(start + _CHUNK_SIZE, length)
        results.append((text[start:end], start, end))
        if end == length:
            break
        start += _CHUNK_SIZE - _CHUNK_OVERLAP
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Programmatic query API — used by app.py (UI layer). CLI is unaffected.
# ─────────────────────────────────────────────────────────────────────────────

def query_index(
    index_dir: Path,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Query the search index and return structured results as a list of dicts:
      [{"filename": str, "score": float, "snippet": str, "mode": str}, ...]

    Used by the Streamlit UI. The CLI entry point (run_search) is unchanged.
    Returns an empty list if the index does not exist.
    """
    import textwrap

    meta_path  = index_dir / _META_FILE
    faiss_path = index_dir / _FAISS_FILE
    tfidf_path = index_dir / _TFIDF_FILE

    if not meta_path.exists():
        return []

    meta   = json.loads(meta_path.read_text(encoding="utf-8"))
    chunks = meta["chunks"]
    mdata  = meta["metadata"]

    fetch_k = top_k * 4

    if faiss_path.exists():
        distances, indices = _query_faiss(query, faiss_path, len(chunks), fetch_k)
        mode = "dense"
    elif tfidf_path.exists():
        distances, indices = _query_tfidf(query, tfidf_path, fetch_k)
        mode = "tfidf"
    else:
        return []

    # Deduplicate to best chunk per file
    best: dict[str, tuple[float, int]] = {}
    for dist, idx in zip(distances, indices):
        if idx < 0:
            continue
        file  = mdata[idx]["filename"]
        score = max(0.0, 1.0 - float(dist) / 2)
        if file not in best or score > best[file][0]:
            best[file] = (score, idx)

    ranked = sorted(best.values(), key=lambda x: x[0], reverse=True)[:top_k]

    results = []
    for score, idx in ranked:
        file    = mdata[idx]["filename"]
        snippet = textwrap.shorten(
            chunks[idx].replace("\n", " "), width=200, placeholder="…"
        )
        results.append({"filename": file, "score": round(score, 3), "snippet": snippet, "mode": mode})

    return results
