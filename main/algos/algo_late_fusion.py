import pandas as pd

from main.algos.multimodal_utils import (
    cosine_similarity_score,
    get_candidate_catalog,
)


def late_fusion_search(
    catalog: pd.DataFrame,
    query_id: str,
    top_n: int,
    feature_columns: list[str],
    weights: dict[str, float] | None = None,
) -> pd.DataFrame | None:
    """Rank candidate tracks by combining per-modality cosine similarities."""
    if top_n <= 0 or catalog.empty:
        return None

    query_matches = catalog[catalog["id"].astype(str) == str(query_id)]
    if query_matches.empty:
        return None

    query_row = query_matches.iloc[0]
    candidates = get_candidate_catalog(catalog, query_id)
    if candidates.empty:
        return candidates.assign(similarity=pd.Series(dtype="float64"))

    active_cols = [
        col for col in feature_columns
        if col in catalog.columns and query_row[col] is not None
    ]
    if not active_cols:
        return None

    fused_scores: list[float] = []
    for _, cand_row in candidates.iterrows():
        total_score = 0.0
        for col in active_cols:
            cand_vec = cand_row[col]
            if cand_vec is None:
                continue
            sim = cosine_similarity_score(query_row[col], cand_vec)
            weight = 1.0 if weights is None else float(weights.get(col, 1.0))
            total_score += weight * sim
        fused_scores.append(total_score)

    scored = candidates.copy()
    scored["similarity"] = fused_scores
    scored = scored.sort_values(by="similarity", ascending=False, kind="mergesort")

    k = min(top_n, len(scored))
    return scored.head(k).reset_index(drop=True)