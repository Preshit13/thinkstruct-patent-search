import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent.parent / "patent_data_small"
CACHE_DIR = Path(__file__).parent.parent / ".cache"
MODEL_NAME = "all-mpnet-base-v2"


def load_patents(data_dir: Path) -> tuple[list[dict], dict]:
    """Load all patent JSON files from data_dir, return valid patents and exclusion counts."""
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
    """Flatten all claims across patents, encode them, return index dict.

    Embeddings are cached to disk so subsequent runs skip re-encoding.
    """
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


def search(query: str, index: dict, model: SentenceTransformer, top_n: int = 5) -> list[dict]:
    """Embed query and return top-N claims by cosine similarity."""
    q_emb = model.encode([query], normalize_embeddings=True)[0]
    scores = index["embeddings"] @ q_emb  # dot product of L2-normalized vecs = cosine sim
    top_idxs = np.argsort(scores)[::-1][:top_n]

    return [
        {
            "rank": rank,
            "score": float(scores[i]),
            "title": index["claims"][i]["title"],
            "doc_number": index["claims"][i]["doc_number"],
            "classification": index["claims"][i]["classification"],
            "claim_text": index["claims"][i]["claim_text"],
        }
        for rank, i in enumerate(top_idxs, 1)
    ]


def print_results(query: str, results: list[dict]) -> None:
    bar = "=" * 72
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

    queries = [
        "method for repairing a damaged vehicle wheel spindle",
        "electric vehicle battery thermal management and cooling system",
        "autonomous driving sensor fusion for lane keeping and obstacle detection",
    ]

    for q in queries:
        results = search(q, index, model, top_n=5)
        print_results(q, results)
