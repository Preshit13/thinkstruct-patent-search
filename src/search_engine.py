import json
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
) -> list[dict] | dict:
    """Route query: patent ID lookup if 11-digit number, else semantic search.

    Returns:
      list[dict]                                       — semantic search results
      {"type": "patent_found", "patent": ..., "similar": [...]}  — patent ID hit
      {"type": "not_found", "id": ...}                           — unknown patent ID
    """
    if is_patent_id(query):
        patent = lookup_patent(query, patents)
        if patent is None:
            return {"type": "not_found", "id": query}
        # Average all this patent's claim embeddings, re-normalise, search excluding self
        idxs = [i for i, c in enumerate(index["claims"]) if c["doc_number"] == query]
        avg_emb = index["embeddings"][idxs].mean(axis=0)
        avg_emb /= np.linalg.norm(avg_emb)
        similar = _rank_by_embedding(avg_emb, index, top_n=top_n, exclude_doc=query)
        return {"type": "patent_found", "patent": patent, "similar": similar}

    q_emb = model.encode([query], normalize_embeddings=True)[0]
    return _rank_by_embedding(q_emb, index, top_n=top_n)


def print_results(query: str, results) -> None:
    bar = "=" * 72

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

    # Semantic search list
    print(f"\n{bar}")
    print(f"  Query: {query}")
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

    # Demo 1: pure semantic search
    q = "method for repairing a damaged vehicle wheel spindle"
    print_results(q, search(q, index, model, patents, top_n=5))

    # Demo 2: patent ID lookup — found
    print_results("20240075768", search("20240075768", index, model, patents, top_n=5))

    # Demo 3: patent ID lookup — not found
    print_results("99999999999", search("99999999999", index, model, patents, top_n=5))
