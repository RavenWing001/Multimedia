import numpy as np
import pandas as pd

from main.algos.multimodal_utils import (
    cosine_similarity_score,
    extract_group_vector,
    get_candidate_catalog,
    get_modality_weight,
    l2_normalize_vector,
    resolve_modality_groups,
)


def build_early_fusion_vector(
    row: pd.Series,
    modality_groups: list[tuple[str, list[str]]],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Normalize each available modality vector and concatenate them into one vector."""
    parts: list[np.ndarray] = []

    for mod_key, cols in modality_groups:
        raw_vec = extract_group_vector(row, cols)
        if raw_vec.size == 0:
            continue

        norm_vec = l2_normalize_vector(raw_vec)
        if norm_vec.size == 0:
            continue

        weight = get_modality_weight(mod_key, weights)
        parts.append(weight * norm_vec)

    if not parts:
        return np.array([], dtype=np.float64)

    return np.concatenate(parts)


def early_fusion_search(
    catalog: pd.DataFrame,
    query_id: str,
    top_n: int,
    feature_columns: list[str] | None = None,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame | None:
    """Rank candidate tracks using cosine similarity on concatenated normalized features."""
    if top_n <= 0 or catalog.empty:
        return None

    query_matches = catalog[catalog["id"].astype(str) == str(query_id)]
    if query_matches.empty:
        return None

    modality_groups = resolve_modality_groups(catalog, feature_columns)
    if not modality_groups:
        return None

    query_row = query_matches.iloc[0]
    query_fused_vec = build_early_fusion_vector(query_row, modality_groups, weights)
    if query_fused_vec.size == 0:
        return None

    candidates = get_candidate_catalog(catalog, query_id)
    if candidates.empty:
        return candidates.assign(similarity=pd.Series(dtype="float64"))

    similarities: list[float] = []
    for _, cand_row in candidates.iterrows():
        cand_fused_vec = build_early_fusion_vector(cand_row, modality_groups, weights)
        similarities.append(cosine_similarity_score(query_fused_vec, cand_fused_vec))

    scored = candidates.copy()
    scored["similarity"] = similarities
    scored = scored.sort_values(by="similarity", ascending=False, kind="mergesort")

    k = min(top_n, len(scored))
    return scored.head(k).reset_index(drop=True)
