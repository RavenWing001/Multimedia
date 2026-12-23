import numpy as np
import pandas as pd

from main.algos.multimodal_utils import (
    cosine_similarity_score,
    get_candidate_catalog,
)

NEURAL_AUDIO_COLUMNS = [f"{i}_best_fc2_mfcc_bow_mfcc_bow_padding_model" for i in range(128)]
NEURAL_LYRICS_COLUMNS = [f"{i}_best_fc2_lyrics_bert_lyrics_bert_padding_model" for i in range(128)]
NEURAL_VIDEO_COLUMNS = [f"{i}_best_fc2_vgg19_vgg19_padding_model" for i in range(128)]


def _extract_vector(row: pd.Series, feature_columns: list[str]) -> np.ndarray | None:
    if not feature_columns:
        return None
    if not set(feature_columns).issubset(row.index):
        return None
    vals = pd.to_numeric(row[feature_columns], errors="coerce").to_numpy(dtype=np.float64)
    if vals.size == 0 or np.isnan(vals).all():
        return None
    return np.nan_to_num(vals, nan=0.0)


def unimodal_search(
    catalog: pd.DataFrame,
    query_id: str,
    top_n: int,
    feature_columns: list[str],
) -> pd.DataFrame | None:
    """Rank candidate tracks by cosine similarity using a single modality's feature columns."""
    if top_n <= 0 or catalog.empty or not feature_columns:
        return None

    if not set(feature_columns).issubset(catalog.columns):
        return None

    query_matches = catalog[catalog["id"].astype(str) == str(query_id)]
    if query_matches.empty:
        return None

    query_vec = _extract_vector(query_matches.iloc[0], feature_columns)
    if query_vec is None:
        return None

    candidates = get_candidate_catalog(catalog, query_id)
    if candidates.empty:
        return candidates.assign(similarity=pd.Series(dtype="float64"))

    similarities: list[float] = []
    for _, cand_row in candidates.iterrows():
        cand_vec = _extract_vector(cand_row, feature_columns)
        if cand_vec is None:
            similarities.append(0.0)
        else:
            similarities.append(cosine_similarity_score(query_vec, cand_vec))

    scored = candidates.copy()
    scored["similarity"] = similarities
    scored = scored.sort_values(by="similarity", ascending=False, kind="mergesort")

    k = min(top_n, len(scored))
    return scored.head(k).reset_index(drop=True)


def neural_audio_search(catalog: pd.DataFrame, query_id: str, top_n: int) -> pd.DataFrame | None:
    return unimodal_search(catalog, query_id, top_n, NEURAL_AUDIO_COLUMNS)


def neural_lyrics_search(catalog: pd.DataFrame, query_id: str, top_n: int) -> pd.DataFrame | None:
    return unimodal_search(catalog, query_id, top_n, NEURAL_LYRICS_COLUMNS)


def neural_video_search(catalog: pd.DataFrame, query_id: str, top_n: int) -> pd.DataFrame | None:
    return unimodal_search(catalog, query_id, top_n, NEURAL_VIDEO_COLUMNS)
