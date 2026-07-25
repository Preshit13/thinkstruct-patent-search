import json
import time
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent.parent / "patent_data_small"
CACHE_DIR = Path(__file__).parent.parent / ".cache"
MODEL_NAME = "all-mpnet-base-v2"


def load_patents(data_dir: Path) -> tuple[list[dict], dict]:
    """Load all patent JSON files, return valid patents and exclusion counts."""
    all_patents = []
    for path in sorted(data_dir.glob("patents_ipa*.json")):
        with open(path, encoding="utf-8") as f:
            all_patents.extend(json.load(f))

    valid = []
    excluded = {"missing_both": 0, "missing_claims": 0, "missing_abstract": 0}

    for patent in all_patents:
        has_claims = bool(patent.get("claims"))
        has_abstract = bool(str(patent.get("abstract", "")).strip())

        if not has_claims and not has_abstract:
            excluded["missing_both"] += 1
        elif not has_claims:
            excluded["missing_claims"] += 1
        elif not has_abstract:
            excluded["missing_abstract"] += 1
        else:
            valid.append(patent)

    return valid, excluded


def build_index(patents: list[dict], model: SentenceTransformer,
                cache_dir: Path = CACHE_DIR) -> dict:
    """Flatten all claims, encode with sentence-transformer, cache to disk."""
    claims = []
    for patent in patents:
        for i, text in enumerate(patent["claims"]):
            text = text.strip()
            if text:
                claims.append({
                    "claim_text": text,
                    "title": patent.get("title", ""),
                    "doc_number": patent.get("doc_number", ""),
                    "classification": patent.get("classification", ""),
                    "claim_idx": i,
                })

    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_path = cache_dir / "claim_embeddings.npy"
    meta_path = cache_dir / "claim_metadata.json"

    if emb_path.exists() and meta_path.exists():
        print("Loading cached embeddings from .cache/ ...")
        embeddings = np.load(emb_path)
        with open(meta_path, encoding="utf-8") as f:
            claims = json.load(f)
        print(f"Cache hit — {len(claims):,} claims loaded instantly.")
    else:
        print(f"Encoding {len(claims):,} claims with '{MODEL_NAME}' (one-time, caching result)...")
        embeddings = model.encode(
            [c["claim_text"] for c in claims],
            normalize_embeddings=True,
            batch_size=8,
            show_progress_bar=True,
        )
        embeddings = np.array(embeddings)
        np.save(emb_path, embeddings)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(claims, f)
        print(f"Embeddings cached to {cache_dir}/")

    return {"claims": claims, "embeddings": embeddings}


def is_patent_id(query: str) -> bool:
    """True if query matches USPTO publication number format: exactly 11 digits."""
    return query.isdigit() and len(query) == 11


def lookup_patent(doc_number: str, patents: list[dict]) -> dict | None:
    """Return the patent matching doc_number, or None if not found."""
    for p in patents:
        if p.get("doc_number") == doc_number:
            return p
    return None


def get_filtered_indices(
    index: dict,
    patents: list[dict],
    classification_prefix: str = None,
    keyword: str = None,
) -> np.ndarray:
    """Return claim indices whose parent patent passes all active filters.

    Filters at the patent level first (cheap), then maps to claim indices.
    classification_prefix — patent's classification must start with this string.
    keyword              — patent's title or abstract must contain this string (case-insensitive).
    """
    if not classification_prefix and not keyword:
        return np.arange(len(index["claims"]))

    kw = keyword.lower() if keyword else None
    matching_docs: set[str] = set()
    for patent in patents:
        if classification_prefix and not patent.get("classification", "").startswith(classification_prefix):
            continue
        if kw:
            in_title = kw in patent.get("title", "").lower()
            in_abstract = kw in str(patent.get("abstract", "")).lower()
            if not in_title and not in_abstract:
                continue
        matching_docs.add(patent["doc_number"])

    return np.array([i for i, c in enumerate(index["claims"]) if c["doc_number"] in matching_docs])


def exact_title_lookup(title: str, patents: list[dict]) -> list[dict]:
    """Return all patents whose title matches exactly (case-insensitive)."""
    t = title.lower()
    return [p for p in patents if p.get("title", "").lower() == t]


def patent_matches_filters(patent: dict, classification_prefix: str = None, keyword: str = None) -> bool:
    """True if patent passes all active filters — identical logic to get_filtered_indices."""
    if classification_prefix and not patent.get("classification", "").startswith(classification_prefix):
        return False
    if keyword:
        kw = keyword.lower()
        if kw not in patent.get("title", "").lower() and kw not in str(patent.get("abstract", "")).lower():
            return False
    return True


def _rank_by_embedding(
    q_emb: np.ndarray,
    index: dict,
    top_n: int = 5,
    candidate_indices: np.ndarray = None,
    exclude_doc: str = None,
) -> list[dict]:
    """Return top-N claims by cosine similarity to q_emb."""
    if candidate_indices is None:
        candidate_indices = np.arange(len(index["claims"]))
    if exclude_doc:
        candidate_indices = np.array(
            [i for i in candidate_indices if index["claims"][i]["doc_number"] != exclude_doc]
        )
    if len(candidate_indices) == 0:
        return []

    scores = index["embeddings"][candidate_indices] @ q_emb
    top_local = np.argsort(scores)[::-1][:top_n]
    top_global = candidate_indices[top_local]

    return [
        {
            "rank": rank,
            "score": float(scores[top_local[rank - 1]]),
            "title": index["claims"][i]["title"],
            "doc_number": index["claims"][i]["doc_number"],
            "classification": index["claims"][i]["classification"],
            "claim_text": index["claims"][i]["claim_text"],
        }
        for rank, i in enumerate(top_global, 1)
    ]


def search(
    query: str,
    index: dict,
    model: SentenceTransformer,
    patents: list[dict],
    top_n: int = 5,
    classification_prefix: str = None,
    keyword: str = None,
    exact_title: str = None,
) -> list[dict] | dict:
    """Route query: exact_title → title lookup, patent ID → ID lookup, else semantic search.

    Hybrid filters (classification_prefix, keyword) are applied before similarity ranking,
    so scoring only runs over the matching subset — more efficient at scale.

    Returns:
      list[dict]                                                   — semantic results
      {"type": "patent_found", "patent": ..., "similar": [...]}   — patent ID hit
      {"type": "not_found", "id": ...}                            — unknown patent ID
      {"type": "exact_title", "title": ..., "matches": [...]}     — exact title results
    """
    if exact_title:
        matches = exact_title_lookup(exact_title, patents)
        if matches and (classification_prefix or keyword):
            passing = [p for p in matches if patent_matches_filters(p, classification_prefix, keyword)]
            filtered_out = [p for p in matches if not patent_matches_filters(p, classification_prefix, keyword)]
            if filtered_out and not passing:
                return {
                    "type": "exact_title_filtered_out",
                    "title": exact_title,
                    "patents": filtered_out,
                    "classification_prefix": classification_prefix,
                    "keyword": keyword,
                }
            matches = passing
        return {"type": "exact_title", "title": exact_title, "matches": matches}

    if is_patent_id(query):
        patent = lookup_patent(query, patents)
        if patent is None:
            return {"type": "not_found", "id": query}
        if (classification_prefix or keyword) and not patent_matches_filters(patent, classification_prefix, keyword):
            return {
                "type": "patent_filtered_out",
                "id": query,
                "patent": patent,
                "classification_prefix": classification_prefix,
                "keyword": keyword,
            }
        candidates = get_filtered_indices(index, patents, classification_prefix, keyword)
        idxs = [i for i, c in enumerate(index["claims"]) if c["doc_number"] == query]
        avg_emb = index["embeddings"][idxs].mean(axis=0)
        avg_emb /= np.linalg.norm(avg_emb)
        similar = _rank_by_embedding(avg_emb, index, top_n=top_n, candidate_indices=candidates, exclude_doc=query)
        return {"type": "patent_found", "patent": patent, "similar": similar}

    candidates = get_filtered_indices(index, patents, classification_prefix, keyword)
    q_emb = model.encode([query], normalize_embeddings=True)[0]

    if not (classification_prefix or keyword):
        return _rank_by_embedding(q_emb, index, top_n=top_n, candidate_indices=candidates)

    n_filtered = len(candidates)
    if n_filtered <= 200:
        ranked = _rank_by_embedding(q_emb, index, top_n=n_filtered, candidate_indices=candidates)
        return {"type": "filtered_results", "results": ranked, "show_all": True, "total_filtered": n_filtered}
    else:
        ranked = _rank_by_embedding(q_emb, index, top_n=top_n, candidate_indices=candidates)
        return {"type": "filtered_results", "results": ranked, "show_all": False, "total_filtered": n_filtered, "top_n": top_n}


def benchmark_filter(
    query: str,
    index: dict,
    model: SentenceTransformer,
    patents: list[dict],
    classification_prefix: str,
    top_n: int = 5,
    reps: int = 100,
) -> None:
    """Time the same query with and without a classification_prefix filter (averaged over reps)."""
    q_emb = model.encode([query], normalize_embeddings=True)[0]
    _rank_by_embedding(q_emb, index, top_n=1)  # warm up

    # Without filter — rank all claims
    t0 = time.perf_counter()
    for _ in range(reps):
        r_all = _rank_by_embedding(q_emb, index, top_n=top_n)
    t_all = (time.perf_counter() - t0) / reps

    # With filter — build candidate set once, then rank the subset
    candidates = get_filtered_indices(index, patents, classification_prefix=classification_prefix)
    t0 = time.perf_counter()
    for _ in range(reps):
        r_filt = _rank_by_embedding(q_emb, index, top_n=top_n, candidate_indices=candidates)
    t_filt = (time.perf_counter() - t0) / reps

    speedup = t_all / t_filt if t_filt > 0 else float("inf")
    n_all = len(index["claims"])
    n_filt = len(candidates)

    bar = "=" * 72
    print(f"\n{bar}")
    print(f"  Benchmark: '{query}'")
    print(f"  Filter applied: classification_prefix='{classification_prefix}'  (avg over {reps} runs)")
    print(bar)
    print(f"  Without filter : {n_all:>6,} candidates  {t_all * 1000:.3f} ms/query")
    print(f"  With filter    : {n_filt:>6,} candidates  {t_filt * 1000:.3f} ms/query")
    print(f"  Candidate reduction : {100 * (1 - n_filt / n_all):.1f}%   Speedup: {speedup:.1f}x")
    print(f"\n  Note: at this dataset size (~10K claims) the numpy matmul is already")
    print(f"  near-instantaneous; the real benefit emerges at 10M+ claims where")
    print(f"  filtering avoids loading and scoring millions of irrelevant embeddings.")
    print(f"\n  Top-1 without filter : score={r_all[0]['score']:.4f}  [{r_all[0]['classification']}]  {r_all[0]['title'][:50]}")
    print(f"  Top-1 with filter    : score={r_filt[0]['score']:.4f}  [{r_filt[0]['classification']}]  {r_filt[0]['title'][:50]}")


def print_results(query: str, results, label: str = None) -> None:
    bar = "=" * 72
    header = f"  {label}" if label else f"  Query: {query}"

    if isinstance(results, dict) and results["type"] == "not_found":
        print(f"\n{bar}")
        print(f"  Patent ID lookup: {results['id']}")
        print(bar)
        print(f"\n  No patent found with ID {results['id']} in this dataset.")
        return

    if isinstance(results, dict) and results["type"] == "patent_found":
        p = results["patent"]
        print(f"\n{bar}")
        print(f"  Patent ID lookup: {query}")
        print(bar)
        print(f"\n  Title          : {p.get('title', '')}")
        print(f"  Doc #          : {p.get('doc_number', '')}")
        print(f"  Classification : {p.get('classification', '')}")
        abstract = str(p.get("abstract", ""))
        print(f"  Abstract       : {abstract[:300]}{'...' if len(abstract) > 300 else ''}")
        claims = p.get("claims", [])
        print(f"  Claims ({len(claims)} total, first 3 shown):")
        for j, c in enumerate(claims[:3], 1):
            print(f"    [{j}] {c[:150]}{'...' if len(c) > 150 else ''}")
        print(f"\n  --- Top-{len(results['similar'])} similar patents (averaged claim embedding, self excluded) ---")
        for r in results["similar"]:
            snippet = r["claim_text"][:220] + ("..." if len(r["claim_text"]) > 220 else "")
            print(f"\n  #{r['rank']}  score={r['score']:.4f}  [{r['classification']}]")
            print(f"      Title : {r['title']}")
            print(f"      Doc # : {r['doc_number']}")
            print(f"      Claim : {snippet}")
        return

    if isinstance(results, dict) and results["type"] == "exact_title":
        print(f"\n{bar}")
        print(f"  Exact title lookup: \"{results['title']}\"")
        print(bar)
        matches = results["matches"]
        if not matches:
            print(f"\n  No patents found with that exact title.")
        else:
            print(f"\n  Found {len(matches)} patent(s):")
            for p in matches:
                print(f"\n    Doc #          : {p['doc_number']}")
                print(f"    Classification : {p['classification']}")
                abstract = str(p.get("abstract", ""))
                print(f"    Abstract       : {abstract[:200]}{'...' if len(abstract) > 200 else ''}")
        return

    # Semantic / hybrid search results (list)
    print(f"\n{bar}")
    print(header)
    print(bar)
    for r in results:
        snippet = r["claim_text"]
        if len(snippet) > 280:
            snippet = snippet[:280] + "..."
        print(f"\n  #{r['rank']}  score={r['score']:.4f}  [{r['classification']}]")
        print(f"      Title : {r['title']}")
        print(f"      Doc # : {r['doc_number']}")
        print(f"      Claim : {snippet}")


if __name__ == "__main__":
    print("Loading patents from patent_data_small/ ...")
    patents, excluded = load_patents(DATA_DIR)

    total_excluded = sum(excluded.values())
    print(f"\nExclusion summary:")
    print(f"  Missing claims AND abstract : {excluded['missing_both']}")
    print(f"  Missing claims only         : {excluded['missing_claims']}")
    print(f"  Missing abstract only       : {excluded['missing_abstract']}")
    print(f"  Total excluded              : {total_excluded}")
    print(f"  Valid patents in index      : {len(patents)}")

    print(f"\nLoading sentence-transformer model '{MODEL_NAME}' ...")
    model = SentenceTransformer(MODEL_NAME)

    index = build_index(patents, model)
    print(f"\nIndex ready — {len(index['claims']):,} claim embeddings, "
          f"shape {index['embeddings'].shape}.")

    # ── Demo 1: pure semantic search ─────────────────────────────────────────
    q = "method for repairing a damaged vehicle wheel spindle"
    print_results(q, search(q, index, model, patents, top_n=5))

    # ── Demo 2: patent ID lookup — found ─────────────────────────────────────
    print_results("20240075768", search("20240075768", index, model, patents, top_n=5))

    # ── Demo 3: patent ID lookup — not found ─────────────────────────────────
    print_results("99999999999", search("99999999999", index, model, patents, top_n=5))

    # ── Demo 4: hybrid — classification_prefix filter ────────────────────────
    q4 = "hub assembly with tapered roller bearings and axle shaft"
    candidates4 = get_filtered_indices(index, patents, classification_prefix="B60B")
    print(f"\n  [hybrid] classification_prefix='B60B': {len(candidates4):,} / "
          f"{len(index['claims']):,} claims in candidate set")
    print_results(
        q4,
        search(q4, index, model, patents, top_n=5, classification_prefix="B60B"),
        label=f"[hybrid] classification_prefix='B60B'  |  query: {q4}",
    )

    # ── Demo 5a: hybrid — keyword filter ─────────────────────────────────────
    q5 = "braking force distribution and wheel locking prevention"
    candidates5 = get_filtered_indices(index, patents, keyword="brake")
    print(f"\n  [hybrid] keyword='brake': {len(candidates5):,} / "
          f"{len(index['claims']):,} claims in candidate set")
    print_results(
        q5,
        search(q5, index, model, patents, top_n=5, keyword="brake"),
        label=f"[hybrid] keyword='brake'  |  query: {q5}",
    )

    # ── Demo 5b: exact title lookup ───────────────────────────────────────────
    print_results(
        "SPINDLE REPAIR APPARATUS AND METHOD",
        search("", index, model, patents, exact_title="SPINDLE REPAIR APPARATUS AND METHOD"),
    )

    # ── Demo 6: benchmark ────────────────────────────────────────────────────
    benchmark_filter(
        "wheel hub bearing assembly with axle shaft",
        index, model, patents,
        classification_prefix="B60B",
        top_n=5,
        reps=100,
    )
