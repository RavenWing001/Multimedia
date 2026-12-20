import numpy as np
import pandas as pd


def get_candidate_catalog(catalog: pd.DataFrame, query_id: str) -> pd.DataFrame:
    """Return all catalog tracks except the query track itself."""
    if catalog.empty:
        return catalog.copy()
    return catalog[catalog["id"].astype(str) != str(query_id)].copy()


def l2_normalize_vector(vec) -> np.ndarray:
    """Return an L2-normalized 1D float64 vector (safe against zero-norm vectors)."""
    try:
        arr = np.asarray(vec, dtype=np.float64).ravel()
    except (TypeError, ValueError, OverflowError):
        return np.array([], dtype=np.float64)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    scale = float(np.max(np.abs(arr))) if arr.size else 0.0
    if scale == 0.0:
        return np.zeros_like(arr, dtype=np.float64)

    scaled = arr / scale
    norm = float(np.linalg.norm(scaled))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float64)

    return scaled / norm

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


def resolve_modality_groups(
    catalog: pd.DataFrame,
    feature_columns: list[str] | None,
) -> list[tuple[str, list[str]]]:
    """Resolve modality names ('audio', 'lyrics', 'video') or direct column names."""
    cols_set = set(catalog.columns)
    audio_cols = [c for c in catalog.columns if str(c).startswith("mfccB")]

    lyrics_cols: list[str] = []
    for i in range(768):
        col_y = f"{i}_y"
        col_plain = str(i)
        if col_y in cols_set:
            lyrics_cols.append(col_y)
        elif col_plain in cols_set:
            lyrics_cols.append(col_plain)


    video_cols = [
        c for c in catalog.columns
        if str(c).startswith(("vgg", "video_", "max", "mean"))
    ]


    modality_map = {
        "audio": audio_cols,
        "lyrics": lyrics_cols,
        "video": video_cols,
    }

    requested = feature_columns if feature_columns else ["audio", "lyrics", "video"]
    groups: list[tuple[str, list[str]]] = []

    for item in requested:
        key = str(item).lower()
        if key in modality_map:
            if modality_map[key]:
                groups.append((key, modality_map[key]))
        elif item in cols_set:
            groups.append((str(item), [item]))

    return groups


def extract_group_vector(row: pd.Series, cols: list[str]) -> np.ndarray:
    """Extract a clean 1D float64 feature vector from one or multiple columns."""
    if not cols:
        return np.array([], dtype=np.float64)

    if len(cols) == 1:
        val = row[cols[0]]
        if val is None:
            return np.array([], dtype=np.float64)
        if isinstance(val, (list, tuple, np.ndarray, pd.Series)):
            numeric = pd.to_numeric(pd.Series(np.asarray(val).ravel()), errors="coerce").to_numpy(dtype=np.float64)
            return np.nan_to_num(numeric, nan=0.0, posinf=0.0, neginf=0.0)
        num_val = pd.to_numeric(val, errors="coerce")
        if pd.isna(num_val):
            return np.array([0.0], dtype=np.float64)
        return np.array([float(num_val)], dtype=np.float64)

    vals = pd.to_numeric(row[cols], errors="coerce").to_numpy(dtype=np.float64)
    return np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)


def get_modality_weight(key: str, weights: dict[str, float] | None) -> float:
    """Return the configured weight for a modality or column key (default 1.0)."""
    if not weights:
        return 1.0
    if key in weights:
        return float(weights[key])
    if key.lower() in weights:
        return float(weights[key.lower()])
    return 1.0

