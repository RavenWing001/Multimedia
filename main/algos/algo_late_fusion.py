import numpy as np
import pandas as pd

from main.algos.multimodal_utils import (
    cosine_similarity_score,
    extract_group_vector,
    get_candidate_catalog,
    get_modality_weight,
    resolve_modality_groups,
)


def late_fusion_search(
    catalog: pd.DataFrame,
    query_id: str,
    top_n: int,
    feature_columns: list[str] | None = None,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame | None:
    """Rank candidate tracks by combining per-modality cosine similarities."""
    if top_n <= 0 or catalog.empty:
        return None

    query_matches = catalog[catalog["id"].astype(str) == str(query_id)]
    if query_matches.empty:
        return None

    modality_groups = resolve_modality_groups(catalog, feature_columns)
    if not modality_groups:
        return None

    query_row = query_matches.iloc[0]
    query_vecs: dict[str, np.ndarray] = {}
    active_groups: list[tuple[str, list[str]]] = []

    for mod_key, cols in modality_groups:
        q_vec = extract_group_vector(query_row, cols)
        if q_vec.size > 0 and np.any(q_vec != 0):
            query_vecs[mod_key] = q_vec
            active_groups.append((mod_key, cols))

    if not active_groups:
        return None

    candidates = get_candidate_catalog(catalog, query_id)
    if candidates.empty:
        return candidates.assign(similarity=pd.Series(dtype="float64"))

    fused_scores: list[float] = []
    for _, cand_row in candidates.iterrows():
        weighted_sum = 0.0
        weight_sum = 0.0

        for mod_key, cols in active_groups:
            cand_vec = extract_group_vector(cand_row, cols)
            if cand_vec.size == 0 or not np.any(cand_vec != 0):
                continue

            sim = cosine_similarity_score(query_vecs[mod_key], cand_vec)
            weight = get_modality_weight(mod_key, weights)
            weighted_sum += weight * sim
            weight_sum += weight

        score = (weighted_sum / weight_sum) if weight_sum > 0 else 0.0
        fused_scores.append(score)

    scored = candidates.copy()
    scored["similarity"] = fused_scores
    scored = scored.sort_values(by="similarity", ascending=False, kind="mergesort")

    k = min(top_n, len(scored))
    return scored.head(k).reset_index(drop=True)
