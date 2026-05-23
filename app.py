"""
app.py — Optional Streamlit UI for doc_ai
──────────────────────────────────────────
Thin presentation layer that calls the existing src/ pipeline and search
modules.  The CLI (main.py) is unchanged and remains the primary interface.

Run:
    streamlit run app.py
"""

import json
import shutil
import sys
from pathlib import Path

import streamlit as st

# ── Path setup (works whether launched from project root or elsewhere) ────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.pipeline import process_documents   # programmatic API added for UI
from src.search   import query_index         # programmatic API added for UI

# ── Working dirs ──────────────────────────────────────────────────────────────
UI_UPLOADS  = ROOT / "ui_uploads"
UI_INDEX    = ROOT / "ui_index"
UI_OUTPUT   = ROOT / "ui_output" / "output.json"

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="doc_ai",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
  }
  h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }

  /* Header bar */
  .doc-header {
    background: #0f1117;
    border-left: 4px solid #00d4aa;
    padding: 1.2rem 1.6rem;
    border-radius: 4px;
    margin-bottom: 1.4rem;
  }
  .doc-header h1 {
    color: #00d4aa;
    font-size: 1.45rem;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
  }
  .doc-header p  { color: #9ca3af; margin: 0; font-size: 0.88rem; }

  /* Compliance badges */
  .badge-row { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1rem; }
  .badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    padding: 3px 10px;
    border-radius: 20px;
    font-weight: 600;
    letter-spacing: 0.3px;
  }
  .badge-green { background: #052e16; color: #4ade80; border: 1px solid #166534; }
  .badge-blue  { background: #0c1a2e; color: #60a5fa; border: 1px solid #1d4ed8; }
  .badge-gray  { background: #1f2937; color: #9ca3af; border: 1px solid #374151; }

  /* Class pills */
  .pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'IBM Plex Mono', monospace;
  }
  .pill-invoice  { background:#1e3a5f; color:#93c5fd; }
  .pill-resume   { background:#1a3a2a; color:#6ee7b7; }
  .pill-utility  { background:#3b2500; color:#fcd34d; }
  .pill-other    { background:#2d2d2d; color:#d1d5db; }
  .pill-unclass  { background:#2d1515; color:#fca5a5; }

  /* Result card */
  .result-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.65rem;
  }
  .result-card .rc-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem; }
  .result-card .rc-file   { font-family:'IBM Plex Mono',monospace; font-size:0.85rem; color:#e6edf3; font-weight:600; }
  .result-card .rc-score  { font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:#00d4aa; }
  .result-card .rc-snippet{ font-size:0.82rem; color:#8b949e; line-height:1.5; }
  .result-card .rc-mode   { font-size:0.72rem; color:#484f58; margin-top:0.3rem; }

  /* Section divider */
  .section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #484f58;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin: 1.6rem 0 0.6rem 0;
    border-bottom: 1px solid #21262d;
    padding-bottom: 0.3rem;
  }

  /* Streamlit overrides */
  div[data-testid="stFileUploader"] { border: 1px dashed #30363d; border-radius:6px; padding:0.5rem; }
  div[data-testid="stDataFrame"]    { border: 1px solid #21262d; border-radius:4px; }
  .stButton > button {
    background:#00d4aa; color:#0f1117; font-weight:600;
    font-family:'IBM Plex Mono',monospace; border:none; border-radius:4px;
    padding:0.45rem 1.1rem;
  }
  .stButton > button:hover { background:#00b894; }
  .stTextInput > div > input {
    background:#161b22; border:1px solid #30363d; color:#e6edf3;
    font-family:'IBM Plex Mono',monospace;
  }
  textarea { background:#161b22 !important; color:#e6edf3 !important; font-family:'IBM Plex Mono',monospace !important; font-size:0.78rem !important; }
  .stAlert { border-radius:4px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pill(label: str) -> str:
    cls_map = {
        "Invoice":        "pill-invoice",
        "Resume":         "pill-resume",
        "Utility Bill":   "pill-utility",
        "Other":          "pill-other",
        "Unclassifiable": "pill-unclass",
    }
    css = cls_map.get(label, "pill-other")
    return f'<span class="pill {css}">{label}</span>'


def _save_uploads(uploaded_files) -> int:
    """Save Streamlit UploadedFile objects to UI_UPLOADS. Returns count."""
    if UI_UPLOADS.exists():
        shutil.rmtree(UI_UPLOADS)
    UI_UPLOADS.mkdir(parents=True)
    for uf in uploaded_files:
        (UI_UPLOADS / uf.name).write_bytes(uf.getbuffer())
    return len(uploaded_files)


def _fields_str(record: dict) -> str:
    """Render non-class fields as a compact key:value string."""
    pairs = [f"{k}: {v}" for k, v in record.items() if k != "class" and v is not None]
    return "  |  ".join(pairs) if pairs else "—"


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🗂️ doc_ai")
    st.markdown(
        "**Optional UI demo** — all heavy lifting is done by the "
        "existing `src/` modules.\n\n"
        "The CLI remains the primary interface for offline / batch usage."
    )
    st.divider()
    st.markdown("**CLI commands**")
    st.code(
        "python main.py process \\\n"
        "  --input  ./input_docs \\\n"
        "  --output ./output/output.json \\\n"
        "  --index  ./output/search_index\n\n"
        "python main.py search \\\n"
        '  --query "payments due in January" \\\n'
        "  --top-k 5",
        language="bash",
    )
    st.divider()
    st.caption("All processing runs locally.  \nNo hosted AI APIs are used.")


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="doc-header">
  <h1>🗂️ Local Document AI System</h1>
  <p>Classification, Extraction, and Retrieval — open-source, fully offline</p>
</div>
<div class="badge-row">
  <span class="badge badge-green">✓ All processing runs locally</span>
  <span class="badge badge-green">✓ No hosted AI APIs are used</span>
  <span class="badge badge-blue">ℹ CLI available for offline/batch usage</span>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — Upload
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">01 — Upload Documents</div>', unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True,
    help="Select one or more PDF / TXT files. Files are saved locally to ./ui_uploads/",
)

run_btn = st.button("⚙️  Run Pipeline", disabled=not uploaded_files)

# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — Process
# ─────────────────────────────────────────────────────────────────────────────
if run_btn and uploaded_files:
    n = _save_uploads(uploaded_files)
    st.info(f"Saved {n} file(s) to `{UI_UPLOADS}/` — running pipeline…")

    with st.spinner("Classifying and extracting fields…"):
        try:
            results = process_documents(
                input_dir=UI_UPLOADS,
                index_dir=UI_INDEX,
            )
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
            st.stop()

    # Persist to session so search tab can use it
    st.session_state["results"]   = results
    st.session_state["index_dir"] = UI_INDEX

    # Write output.json
    UI_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    UI_OUTPUT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    st.success(f"✓ Processed {len(results)} document(s).")


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Results table
# ─────────────────────────────────────────────────────────────────────────────
if "results" in st.session_state:
    results = st.session_state["results"]

    st.markdown('<div class="section-label">02 — Classification & Extraction Results</div>', unsafe_allow_html=True)

    # Build display table
    rows = []
    for fname, rec in results.items():
        rows.append({
            "Filename":         fname,
            "Class":            rec.get("class", "—"),
            "Extracted Fields": _fields_str(rec),
        })

    # Render with class pills via HTML table
    header_cols = ["Filename", "Class", "Extracted Fields"]
    html_rows = ""
    for r in rows:
        pill_html = _pill(r["Class"])
        html_rows += (
            f"<tr>"
            f"<td style='font-family:IBM Plex Mono,monospace;font-size:0.82rem;padding:6px 10px;'>{r['Filename']}</td>"
            f"<td style='padding:6px 10px;'>{pill_html}</td>"
            f"<td style='font-size:0.8rem;color:#8b949e;padding:6px 10px;'>{r['Extracted Fields']}</td>"
            f"</tr>"
        )

    st.markdown(f"""
    <table style='width:100%;border-collapse:collapse;background:#0d1117;border:1px solid #21262d;border-radius:6px;overflow:hidden;'>
      <thead>
        <tr style='background:#161b22;'>
          {''.join(f"<th style='text-align:left;padding:8px 10px;font-family:IBM Plex Mono,monospace;font-size:0.75rem;color:#8b949e;letter-spacing:0.5px;text-transform:uppercase;border-bottom:1px solid #21262d;'>{h}</th>" for h in header_cols)}
        </tr>
      </thead>
      <tbody>{html_rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

    # ── output.json viewer + download ─────────────────────────────────────────
    st.markdown('<div class="section-label">03 — output.json</div>', unsafe_allow_html=True)

    json_str = json.dumps(results, indent=2, ensure_ascii=False)
    st.text_area("output.json", value=json_str, height=320, label_visibility="collapsed")

    st.download_button(
        label="⬇️  Download output.json",
        data=json_str.encode("utf-8"),
        file_name="output.json",
        mime="application/json",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Semantic Search
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">04 — Semantic Search</div>', unsafe_allow_html=True)

if "results" not in st.session_state:
    st.caption("Upload and process documents first to enable search.")
else:
    col_q, col_k = st.columns([5, 1])
    with col_q:
        query = st.text_input(
            "Search query",
            placeholder='e.g. "payments due in January"',
            label_visibility="collapsed",
        )
    with col_k:
        top_k = st.selectbox("Top K", [3, 5, 10], index=1, label_visibility="collapsed")

    search_btn = st.button("🔍  Search", disabled=not query)

    if search_btn and query:
        index_dir = st.session_state.get("index_dir", UI_INDEX)
        with st.spinner("Searching…"):
            hits = query_index(index_dir=index_dir, query=query, top_k=top_k)

        if not hits:
            st.warning("No results found, or the search index is not ready.")
        else:
            mode_label = "dense embeddings (FAISS)" if hits[0]["mode"] == "dense" else "TF-IDF (offline fallback)"
            st.caption(f"Retrieval mode: **{mode_label}**  ·  {len(hits)} result(s)")

            # Lookup class for each hit
            res_map = st.session_state.get("results", {})
            for rank, hit in enumerate(hits, 1):
                doc_class = res_map.get(hit["filename"], {}).get("class", "—")
                pill_html = _pill(doc_class)
                st.markdown(f"""
                <div class="result-card">
                  <div class="rc-header">
                    <span class="rc-file">#{rank} &nbsp; {hit['filename']}</span>
                    <span class="rc-score">score {hit['score']:.3f}</span>
                  </div>
                  <div style="margin-bottom:0.35rem;">{pill_html}</div>
                  <div class="rc-snippet">{hit['snippet']}</div>
                  <div class="rc-mode">retrieval: {hit['mode']}</div>
                </div>
                """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "doc_ai — local document intelligence · "
    "pdfminer · sentence-transformers · FAISS · scikit-learn · "
    "No hosted AI APIs · CLI: `python main.py --help`"
)
