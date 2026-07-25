# Thinkstruct Patent Search

A semantic search engine over USPTO vehicle patent claims, built as a take-home challenge for Thinkstruct's Software Engineering Co-op.

---

## Problem Statement

Patents are legally structured documents. The **claims** (not the abstract) are the enforceable unit: they define exactly what is and isn't protected. For Thinkstruct's core use case (claim mapping and prior-art search), searching over abstracts alone would miss the precision that practitioners need. This project indexes and ranks every individual claim across 640 patents, so a query like "braking force distribution and wheel locking prevention" surfaces the specific claim language that matters, not just a patent's general description.

---

## Approach

### Data Loading
64 weekly JSON files are loaded from `patent_data_small/`, covering USPTO vehicle patent applications from February 2024 through May 2025. Patents missing both claims and an abstract are excluded from the index; in this dataset, 0 patents were excluded. The exclusion counts are logged on startup so data quality is always visible.

### Core Search
All claims across all patents are flattened into a single list (10,578 claims from 640 patents). Each claim is encoded into a 768-dimensional vector using [`sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), a strong general-purpose sentence embedding model, and stored as a NumPy array. At query time, the query is embedded with the same model and ranked against all claims by cosine similarity (implemented as a dot product over L2-normalized vectors).

Embeddings are cached to `.cache/` on first run as a `.npy` file and JSON metadata (~36 MB total). Subsequent runs load the cache instantly.

### Patent ID Lookup
The engine detects 11-digit USPTO publication numbers (e.g. `20240075768`) automatically. Searching by ID returns the full patent record (title, abstract, all claims) plus an optional collapsed "Show similar patents" expander. The similar-patents view is collapsed by default: someone searching a known ID is usually confirming a specific result, not browsing.

If active filters (classification or keyword) don't match the found patent, the engine shows a distinct amber warning ("Patent X found, but doesn't match your active filter") rather than silently hiding or surfacing the result. This makes the filter state explicit.

### Part 2 Enhancement: Hybrid Search

Hybrid search was chosen over the other Part 2 options because it mirrors how patent practitioners actually work: attorneys and engineers constrain searches by CPC/IPC classification code (e.g. `B60B` for wheel/axle assemblies, `B60T` for brakes) or by keyword before doing any similarity ranking. Pure vector search doesn't expose this control.

**How it works:** filters are applied at the candidate-selection stage, before any embedding comparison. `get_filtered_indices()` returns the subset of claim indices whose parent patent passes all active filters (classification prefix via `startswith`, keyword via case-insensitive substring match in title or abstract, AND logic when both are set). `_rank_by_embedding()` then runs only over that subset.

**Benchmark (100-run average, `classification_prefix='B60B'`):**

| | Candidates | Speedup |
|---|---|---|
| Without filter | 10,578 | - |
| With filter | 4,847 | 2.6× faster |

Candidate reduction: **54.2%**. Top-1 result is identical with and without the filter, confirming correctness. The speedup compounds at scale: at 10M+ claims, pre-filtering avoids loading and scoring millions of irrelevant embeddings.

### Smart Result Capping

Filtered searches use a threshold-aware display strategy rather than always applying the Results dropdown cap:

- **Filter produces ≤ 200 matches:** show all of them, ranked by similarity. An arbitrary cap would hide relevant results that the user's filter already narrowed to. Labeled *"Showing all N filtered matches."*
- **Filter produces > 200 matches:** fall back to the Results dropdown cap with a message: *"N claims match your filter; showing top {cap} by relevance. Narrow your filter for a complete view."*
- **No filter active:** respects the Results dropdown as normal.

### Part 2 Enhancement: Interfaces and Users

This section fulfills the core Part 2 requirement: a graphical interface for interacting with the search engine. The optional stretch features (session/search history support and concurrent multi-user simulation) were consciously not implemented to keep scope focused on search quality and correctness rather than infrastructure concerns.

The web interface is built with **Streamlit** (`streamlit run src/app.py`). Thinkstruct's production stack uses Flask; Streamlit was a deliberate scope trade-off for a take-home artifact: it delivers a clean, interactive UI in a fraction of the implementation time, keeping the engineering effort focused on the search logic rather than boilerplate routes and templates.

---

## How to Run

**Prerequisites:** Python 3.13, Git

```bash
# 1. Clone
git clone https://github.com/Preshit13/thinkstruct-patent-search.git
cd thinkstruct-patent-search

# 2. Create and activate virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4a. Run the CLI demo (search engine + benchmark, prints results to terminal)
python src/search_engine.py

# 4b. Run the web interface
streamlit run src/app.py
```

> **First run:** building the embedding index takes ~10–15 minutes (one-time). The result is cached to `.cache/` and all subsequent runs load instantly.

---

## Project Structure

```
thinkstruct-patent-search/
├── src/
│   ├── search_engine.py   # Core engine: data loading, embedding, indexing, search logic, CLI demo
│   └── app.py             # Streamlit web UI (imports from search_engine, no search logic here)
├── patent_data_small/     # 64 weekly USPTO JSON files (640 vehicle patent applications, Feb 2024–May 2025)
├── .cache/                # Embedding cache - gitignored, auto-generated on first run (~36 MB)
├── requirements.txt       # Python dependencies
└── .gitignore
```
