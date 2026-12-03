import numpy as np
import pandas as pd

from main.algos.multimodal_utils import (
    cosine_similarity_score,
    get_candidate_catalog,
    l2_normalize_vector,
)


def build_early_fusion_vector(
    row: pd.Series,
    feature_columns: list[str],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Normalize each available modality vector and concatenate them into one vector."""
    parts: list[np.ndarray] = []

    for col in feature_columns:
        if col not in row or row[col] is None:
            continue

        norm_vec = l2_normalize_vector(row[col])
        if norm_vec.size == 0:
            continue

        weight = 1.0 if weights is None else float(weights.get(col, 1.0))
        parts.append(weight * norm_vec)

    if not parts:
        return np.array([], dtype=np.float64)

    return np.concatenate(parts)


def early_fusion_search(
    catalog: pd.DataFrame,
    query_id: str,
    top_n: int,
    feature_columns: list[str],
    weights: dict[str, float] | None = None,
) -> pd.DataFrame | None:
    """Rank candidate tracks using cosine similarity on concatenated normalized features."""
    if top_n <= 0 or catalog.empty:
        return None

    query_matches = catalog[catalog["id"].astype(str) == str(query_id)]
    if query_matches.empty:
        return None

    query_row = query_matches.iloc[0]
    query_fused_vec = build_early_fusion_vector(query_row, feature_columns, weights)
    if query_fused_vec.size == 0:
        return None

    candidates = get_candidate_catalog(catalog, query_id)
    if candidates.empty:
        return candidates.assign(similarity=pd.Series(dtype="float64"))

    similarities: list[float] = []
    for _, cand_row in candidates.iterrows():
        cand_fused_vec = build_early_fusion_vector(cand_row, feature_columns, weights)
        similarities.append(cosine_similarity_score(query_fused_vec, cand_fused_vec))

    scored = candidates.copy()
    scored["similarity"] = similarities
    scored = scored.sort_values(by="similarity", ascending=False, kind="mergesort")

    k = min(top_n, len(scored))
    return scored.head(k).reset_index(drop=True)