import numpy as np
import pandas as pd


def get_candidate_catalog(catalog: pd.DataFrame, query_id: str) -> pd.DataFrame:
    """Return all catalog tracks except the query track itself."""
    if catalog.empty:
        return catalog.copy()
    return catalog[catalog["id"].astype(str) != str(query_id)].copy()


def l2_normalize_vector(vec) -> np.ndarray:
    """Return an L2-normalized 1D float64 vector (safe against zero-norm vectors)."""
    arr = np.asarray(vec, dtype=np.float64).ravel()
    norm = np.linalg.norm(arr)
    if norm == 0.0 or np.isnan(norm):
        return np.zeros_like(arr, dtype=np.float64)
    return arr / norm


def cosine_similarity_score(vec_q, vec_t) -> float:
    """Compute cosine similarity between two feature vectors."""
    q_norm = l2_normalize_vector(vec_q)
    t_norm = l2_normalize_vector(vec_t)

    if q_norm.size == 0 or t_norm.size == 0 or q_norm.shape != t_norm.shape:
        return 0.0

    score = float(np.dot(q_norm, t_norm))
    if np.isnan(score):
        return 0.0
    return score