# demo_video_script.md — doc_ai Assessment Demo

## Duration target: ~5 minutes

---

### [0:00 – 0:30] Introduction

> "This is my submission for the AI Engineer technical assessment.
> The project is called **doc_ai** — a fully local document intelligence CLI
> built entirely with open-source Python libraries.
> No OpenAI, no Claude, no Gemini, no hosted API of any kind.
> Everything runs on your machine."

Show the project folder structure in the terminal:

```bash
ls doc_ai/
# main.py  requirements.txt  README.md  demo_video_script.md  input_docs/  output/  src/
```

---

### [0:30 – 1:00] Approach Overview

> "The pipeline has four stages:
>
> 1. **Ingestion** — read PDF and TXT files, extract and clean text with pdfminer.six
> 2. **Classification** — score each document against weighted regex patterns to
>    identify Invoice, Resume, Utility Bill, Other, or Unclassifiable
> 3. **Field extraction** — pull structured fields with type-specific regex patterns
> 4. **Semantic search** — build a FAISS vector index using SentenceTransformers;
>    fall back automatically to TF-IDF if the model isn't cached locally
>
> Let me walk through each one live."

---

### [1:00 – 1:30] Local-only / Open-source Compliance

> "Before running anything, let me confirm there's no hosted API in the code."

```bash
grep -r "openai\|anthropic\|gemini\|cohere\|api_key" src/ main.py
# (no output — clean)
```

> "The only outbound network call that ever happens is the one-time download of
> the all-MiniLM-L6-v2 embedding model from HuggingFace. Once it's cached,
> the whole system runs offline. If it's never been downloaded, the TF-IDF
> fallback takes over automatically — I'll show that in a moment."

---

### [1:30 – 2:00] Document Ingestion

> "The input folder has ten documents covering every category."

```bash
ls input_docs/
# invoice_1.txt  invoice_2.txt  invoice_3.txt
# resume_1.txt   resume_2.txt
# utility_bill_1.txt  utility_bill_2.txt
# other_1.txt    other_2.txt
# unclassifiable_1.txt
```

> "The extractor handles both PDF and TXT. For PDFs it uses pdfminer.six —
> no subprocess calls, no external binaries. Text is cleaned: form feeds
> collapsed, whitespace normalised, junk characters stripped."

---

### [2:00 – 2:45] Classification + Field Extraction → output.json

> "Now I'll run the full pipeline."

```bash
python main.py process \
    --input  ./input_docs \
    --output ./output/output.json \
    --index  ./output/search_index
```

> "Watch the per-file scores — the classifier assigns weights to pattern matches
> and picks the highest-scoring class. The summary at the end confirms all ten
> documents were classified correctly."

Show the classification summary printed to the terminal.

> "Let's look at the extracted fields in output.json."

```bash
cat output/output.json
```

> "Every Invoice got invoice_number, date, company, and total_amount.
> Resumes have name, email, phone, and experience_years inferred from
> the employment history date span.
> Utility Bills have account_number, date, usage_kwh, and amount_due.
> Other and Unclassifiable documents have no extraction — as required."

---

### [3:00 – 3:45] Semantic Search

> "The search index was built at the same time. Let me run a few queries."

```bash
python main.py search --query "payments due in January"
```

> "The top result is the electricity bill — it contains the January due date
> and an amount due. Each file appears only once; the system deduplicates
> to the best-matching passage per document."

```bash
python main.py search --query "software engineer Python cloud experience"
```

> "Both resumes surface, ranked by relevance. Sarah Johnson scores higher
> because her resume explicitly mentions Software Engineer and Python."

```bash
python main.py search --query "electricity meter kWh usage"
```

> "Both utility bills are returned, ranked by how closely their content
> matches the query semantics."

---

### [3:45 – 4:15] TF-IDF Offline Fallback

> "The search output showed 'Mode: tfidf' — that's the automatic fallback
> because this demo environment can't reach huggingface.co.
>
> In a normal setup, if you run the pipeline once online, the model is cached
> and all future runs use FAISS dense embeddings with no internet access.
> The fallback is there so the CLI never breaks in an air-gapped environment.
> No configuration change is needed — it's automatic."

Show the relevant section in `src/search.py`:

```bash
grep -n "fallback\|tfidf\|TF-IDF\|_try_build_faiss" src/search.py | head -10
```

---

### [4:15 – 4:45] How to Run It Yourself

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your PDF / TXT files in input_docs/

# 3. Run the full pipeline
python main.py process \
    --input  ./input_docs \
    --output ./output/output.json \
    --index  ./output/search_index

# 4. Search
python main.py search --query "your query here" --top-k 5

# Skip the search index if you only need output.json
python main.py process --no-index
```

---

### [4:45 – 5:00] Closing

> "To summarise:
>
> - Fully local, zero paid APIs
> - Classifies five document types with a weighted keyword scorer
> - Extracts structured fields using type-specific regex patterns
> - Semantic search with FAISS dense embeddings, TF-IDF fallback when offline
> - Clean output.json matching the assessment spec exactly
>
> Thank you."
