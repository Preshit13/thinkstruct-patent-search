"""
Thinkstruct Patent Search — Streamlit UI
Reuses search() and all helpers from search_engine.py; no search logic here.
"""
import html
import sys
from pathlib import Path

import streamlit as st

# Allow importing search_engine from the same src/ directory
sys.path.insert(0, str(Path(__file__).parent))

from search_engine import (
    DATA_DIR,
    MODEL_NAME,
    build_index,
    get_filtered_indices,
    load_patents,
    search,
)
from sentence_transformers import SentenceTransformer

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Patent Search · Thinkstruct",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Tighten default page padding */
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 960px; }

/* ── Header ── */
.app-title { font-size: 1.85rem; font-weight: 700; margin: 0; line-height: 1.2; }
.app-sub   { font-size: 0.95rem; opacity: 0.65; margin: 0.3rem 0 0; }
.app-divider { border: none; border-top: 1px solid #e5e7eb; margin: 1.25rem 0 1.5rem; }

/* ── Result cards (semantic / similar) ── */
.result-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 1rem 1.35rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.result-card:hover { box-shadow: 0 3px 10px rgba(0,0,0,0.09); border-color: #d1d5db; }

/* ── Patent detail card ── */
.patent-card {
    background: #f0f9ff;
    border: 1.5px solid #bae6fd;
    border-radius: 10px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1rem;
}
.patent-card-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #0c4a6e;
    margin: 0.4rem 0 0.6rem;
    line-height: 1.3;
}

/* ── Meta row inside any card ── */
.card-meta { display: flex; align-items: center; gap: 0.55rem; flex-wrap: wrap; margin-bottom: 0.5rem; }

/* ── Rank number ── */
.rank-num { font-size: 0.78rem; font-weight: 700; color: #9ca3af; min-width: 1.6rem; }

/* ── Score badge ── */
.score-badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.01em;
}
.score-high { background: #dcfce7; color: #15803d; }
.score-mid  { background: #dbeafe; color: #1d4ed8; }
.score-low  { background: #f3f4f6; color: #6b7280; }

/* ── Classification + doc tags ── */
.class-tag {
    display: inline-block;
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    padding: 1px 8px;
    border-radius: 4px;
    font-family: 'Fira Code', 'Cascadia Code', monospace;
    font-size: 0.75rem;
    font-weight: 500;
}
.doc-tag {
    display: inline-block;
    background: #f9fafb;
    color: #6b7280;
    border: 1px solid #e5e7eb;
    padding: 1px 8px;
    border-radius: 4px;
    font-family: monospace;
    font-size: 0.75rem;
}

/* ── Card body text ── */
.card-title    { font-size: 0.95rem; font-weight: 600; color: #111827; margin-bottom: 0.3rem; }
.card-claim    { font-size: 0.855rem; color: #4b5563; line-height: 1.6; }
.card-abstract { font-size: 0.875rem; color: #374151; line-height: 1.65; margin-top: 0.5rem; }
.card-label    {
    font-size: 0.7rem;
    font-weight: 700;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin: 0.9rem 0 0.2rem;
}

/* ── Section subheadings ── */
.section-head {
    font-size: 0.75rem;
    font-weight: 700;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 1.4rem 0 0.7rem;
}

/* ── Empty / not-found state ── */
.empty-state {
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 2.5rem 2rem;
    text-align: center;
}
.empty-icon  { font-size: 1.8rem; margin-bottom: 0.5rem; }
.empty-title { font-size: 0.95rem; font-weight: 600; color: #374151; margin-bottom: 0.3rem; }
.empty-body  { font-size: 0.875rem; color: #6b7280; }

/* ── Found-but-filtered-out state (amber, distinct from not-found gray) ── */
.filtered-out-state {
    background: #fffbeb;
    border: 1.5px solid #fcd34d;
    border-radius: 10px;
    padding: 1.25rem 1.6rem;
}
.filtered-out-title { font-size: 0.95rem; font-weight: 600; color: #92400e; margin-bottom: 0.4rem; }
.filtered-out-body  { font-size: 0.875rem; color: #78350f; line-height: 1.6; }

/* Hide the repetitive "Press Enter to submit" hint on filter inputs inside the expander */
details [data-testid="InputInstructions"] { display: none; }

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Cached resource loader ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model and building index…")
def load_resources():
    patents, _ = load_patents(DATA_DIR)
    model = SentenceTransformer(MODEL_NAME)
    index = build_index(patents, model)
    return patents, model, index


# ── HTML helpers ──────────────────────────────────────────────────────────────

def _score_badge(score: float) -> str:
    pct = int(score * 100)
    cls = "score-high" if score >= 0.70 else "score-mid" if score >= 0.50 else "score-low"
    return f'<span class="score-badge {cls}">{pct}%</span>'

def _class_tag(code: str) -> str:
    return f'<span class="class-tag">{html.escape(code)}</span>'

def _doc_tag(doc: str) -> str:
    return f'<span class="doc-tag">{html.escape(doc)}</span>'


# ── Component renderers ────────────────────────────────────────────────────────

def render_claim_card(r: dict) -> None:
    title = html.escape(r["title"])
    claim = html.escape(r["claim_text"])
    if len(claim) > 480:
        claim = claim[:480] + "…"

    st.markdown(f"""
    <div class="result-card">
        <div class="card-meta">
            <span class="rank-num">#{r['rank']}</span>
            {_score_badge(r['score'])}
            {_class_tag(r['classification'])}
            {_doc_tag(r['doc_number'])}
        </div>
        <div class="card-title">{title}</div>
        <div class="card-claim">{claim}</div>
    </div>
    """, unsafe_allow_html=True)


def render_patent_detail_card(p: dict) -> None:
    title    = html.escape(p.get("title", ""))
    abstract = html.escape(str(p.get("abstract", "")))
    if len(abstract) > 600:
        abstract = abstract[:600] + "…"
    claims = p.get("claims", [])

    st.markdown(f"""
    <div class="patent-card">
        <div class="card-meta">
            {_class_tag(p.get('classification', ''))}
            {_doc_tag(p.get('doc_number', ''))}
        </div>
        <div class="patent-card-title">{title}</div>
        <div class="card-label">Abstract</div>
        <div class="card-abstract">{abstract}</div>
        <div class="card-label">Claims &nbsp;·&nbsp; {len(claims)} total</div>
    </div>
    """, unsafe_allow_html=True)

    for i, c in enumerate(claims, 1):
        with st.expander(f"Claim {i}", expanded=(i == 1)):
            st.caption(c)


def render_empty(icon: str, title: str, body: str) -> None:
    st.markdown(f"""
    <div class="empty-state">
        <div class="empty-icon">{icon}</div>
        <div class="empty-title">{html.escape(title)}</div>
        <div class="empty-body">{html.escape(body)}</div>
    </div>
    """, unsafe_allow_html=True)


def render_results(results, index: dict) -> None:
    if isinstance(results, dict):
        rtype = results["type"]

        if rtype == "not_found":
            render_empty(
                "🔎",
                "Patent not found",
                f"No patent with ID {results['id']} exists in this dataset.",
            )

        elif rtype == "patent_filtered_out":
            parts = []
            if results.get("classification_prefix"):
                parts.append(f"classification <b>{html.escape(results['classification_prefix'])}</b>")
            if results.get("keyword"):
                parts.append(f"keyword <b>{html.escape(results['keyword'])}</b>")
            filter_desc = " + ".join(parts)
            p = results["patent"]
            st.markdown(f"""
            <div class="filtered-out-state">
                <div class="filtered-out-title">&#9888;&#65039; Patent {html.escape(results['id'])} found, but doesn't match active filter</div>
                <div class="filtered-out-body">
                    <b>{html.escape(p.get('title', results['id']))}</b> exists in this dataset
                    (classification <b>{html.escape(p.get('classification', ''))}</b>),
                    but it doesn't match your active filter: {filter_desc}.
                    Clear the filter to view this patent.
                </div>
            </div>
            """, unsafe_allow_html=True)

        elif rtype == "patent_found":
            st.markdown('<div class="section-head">Patent details</div>', unsafe_allow_html=True)
            render_patent_detail_card(results["patent"])

            similar = results["similar"]
            if similar:
                with st.expander(
                    f"Show {len(similar)} similar patents · by claim embedding similarity",
                    expanded=False,
                ):
                    for r in similar:
                        render_claim_card(r)

        elif rtype == "exact_title_filtered_out":
            parts = []
            if results.get("classification_prefix"):
                parts.append(f"classification <b>{html.escape(results['classification_prefix'])}</b>")
            if results.get("keyword"):
                parts.append(f"keyword <b>{html.escape(results['keyword'])}</b>")
            filter_desc = " + ".join(parts)
            count = len(results["patents"])
            noun = "patents" if count > 1 else "patent"
            pronoun = "they don't" if count > 1 else "it doesn't"
            st.markdown(f"""
            <div class="filtered-out-state">
                <div class="filtered-out-title">&#9888;&#65039; {count} {noun} found, but {pronoun} match active filter</div>
                <div class="filtered-out-body">
                    A patent titled <b>{html.escape(results['title'])}</b> exists in this dataset,
                    but {pronoun} match your active filter: {filter_desc}.
                    Clear the filter to view {'them' if count > 1 else 'it'}.
                </div>
            </div>
            """, unsafe_allow_html=True)

        elif rtype == "exact_title":
            matches = results["matches"]
            if not matches:
                render_empty("🔎", "No exact match", "No patent with that exact title exists in this dataset.")
            else:
                st.markdown(
                    f'<div class="section-head">Exact title match · {len(matches)} patent(s) found</div>',
                    unsafe_allow_html=True,
                )
                for p in matches:
                    render_patent_detail_card(p)

        elif rtype == "filtered_results":
            items = results["results"]
            if not items:
                render_empty("🔎", "No results", "No patents matched the current query and filters.")
                return
            if results["show_all"]:
                st.markdown(
                    f'<div class="section-head">Showing all {results["total_filtered"]:,} filtered matches · ranked by similarity</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="section-head">Top {results["top_n"]} results · {results["total_filtered"]:,} claims match your filter</div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"{results['total_filtered']:,} claims match your filter — showing top {results['top_n']} by relevance. "
                    "Narrow your filter for a complete view."
                )
            for r in items:
                render_claim_card(r)

    else:
        # Unfiltered semantic list
        if not results:
            render_empty("🔎", "No results", "No patents matched the current query and filters.")
            return

        n_results = len(results)
        n_total   = len(index["claims"])
        st.markdown(
            f'<div class="section-head">Top {n_results} results · {n_total:,} claims searched</div>',
            unsafe_allow_html=True,
        )
        for r in results:
            render_claim_card(r)


# ── Layout ─────────────────────────────────────────────────────────────────────

patents, model, index = load_resources()

n_patents = len(patents)
n_claims  = len(index["claims"])

# Header
st.markdown(f"""
<div>
    <p class="app-title">🔍 Patent Search</p>
    <p class="app-sub">
        Semantic search over USPTO vehicle patent claims &nbsp;·&nbsp;
        {n_patents:,} patents &nbsp;·&nbsp; {n_claims:,} claims
    </p>
    <hr class="app-divider"/>
</div>
""", unsafe_allow_html=True)

# Main search input
with st.form("search_form"):
    query = st.text_input(
        "query",
        placeholder="Describe an invention, paste a patent claim, or enter an 11-digit patent ID…",
        label_visibility="collapsed",
    )

    # Advanced filters (collapsed by default)
    with st.expander("⚙️  Advanced filters", expanded=False):
        st.caption("All filters are optional. Active filters are applied before similarity ranking.")
        fc1, fc2, fc3, fc4 = st.columns([1, 1, 2, 0.6])

        with fc1:
            classification_prefix = st.text_input(
                "Classification prefix",
                placeholder="e.g. B60B",
                help="Restrict to patents whose CPC code starts with this prefix.\n"
                     "B60B = wheels & axles · B60C = tires · B60T = brakes",
            )
        with fc2:
            keyword = st.text_input(
                "Keyword",
                placeholder="e.g. brake",
                help="Only search patents whose title or abstract contains this word (case-insensitive).",
            )
        with fc3:
            exact_title = st.text_input(
                "Exact title",
                placeholder="e.g. SPINDLE REPAIR APPARATUS AND METHOD",
                help="Return the patent(s) with exactly this title. Bypasses semantic search entirely.",
            )
        with fc4:
            top_n = st.selectbox("Results", options=[5, 10, 20, 50, 100], index=0, label_visibility="visible")

    btn_col, _ = st.columns([1, 6])
    with btn_col:
        run_search = st.form_submit_button("Search", type="primary", use_container_width=True)

st.markdown("<hr style='border:none;border-top:1px solid #e5e7eb;margin:1.25rem 0 1rem;'/>",
            unsafe_allow_html=True)

# Execute search
if run_search:
    _q  = query.strip()
    _cp = classification_prefix.strip() or None
    _kw = keyword.strip() or None
    _et = exact_title.strip() or None
    if not _q and not _et:
        st.session_state.pop("results", None)
        st.warning("Please enter an invention description, a patent claim, or an 11-digit patent ID above — or use the Exact title filter below.")
    else:
        with st.spinner("Searching…"):
            results = search(
                _q,
                index,
                model,
                patents,
                top_n=top_n,
                classification_prefix=_cp,
                keyword=_kw,
                exact_title=_et,
            )
        st.session_state["results"] = results
        st.session_state["last_query"] = _q

# Display persisted results
if "results" in st.session_state:
    render_results(st.session_state["results"], index)
