from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd

from data import data_retrieval
from main.algos.algo_crossmodal import CROSS_MODAL_COLUMNS, cross_modal_scores
from main.algos.algo_unimodal import NEURAL_AUDIO_COLUMNS, NEURAL_LYRICS_COLUMNS, NEURAL_VIDEO_COLUMNS
from main.algos.multimodal_utils import resolve_modality_groups

K_VALUES = [5, 10, 20, 50, 100, 200]
MAX_K = max(K_VALUES)
EPS = 1e-12
RANDOM_SEED = 42


def parse_genres(val) -> set[str]:
    if isinstance(val, (list, set, tuple)):
        return {str(g) for g in val}
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            try:
                parsed = ast.literal_eval(val)
                if isinstance(parsed, (list, set, tuple)):
                    return {str(g) for g in parsed}
            except (ValueError, SyntaxError):
                pass
        return {val} if val else set()
    return set()


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / (norms + EPS)


def build_similarity_matrices(catalog: pd.DataFrame) -> dict[str, np.ndarray]:
    groups = dict(resolve_modality_groups(catalog, ["audio", "lyrics", "video"]))
    norm_mats: dict[str, np.ndarray] = {}
    sim_mats: dict[str, np.ndarray] = {}

    # 1. Unimodal similarity matrices: S_m = X_norm @ X_norm.T
    for mod in ["audio", "lyrics", "video"]:
        cols = groups.get(mod, [])
        if not cols:
            continue
        mat = catalog[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        mat_norm = l2_normalize_rows(mat)
        norm_mats[mod] = mat_norm
        sim_mats[f"Unimodal_{mod.capitalize()}"] = mat_norm @ mat_norm.T

    # 2. Early Fusion: concatenate L2-normalized modalities (uniform weights), L2-normalize, cosine
    if norm_mats:
        concat = np.hstack([norm_mats[m] for m in ["audio", "lyrics", "video"] if m in norm_mats])
        concat_norm = l2_normalize_rows(concat)
        sim_mats["Early_Fusion"] = concat_norm @ concat_norm.T

    # 3. Late Fusion: average of per-modality cosine similarities (uniform weights)
    unimodal_keys = [k for k in ["Unimodal_Audio", "Unimodal_Lyrics", "Unimodal_Video"] if k in sim_mats]
    if unimodal_keys:
        sim_mats["Late_Fusion"] = sum(sim_mats[k] for k in unimodal_keys) / float(len(unimodal_keys))

    for name, cols in (
        ("Neural_Audio", NEURAL_AUDIO_COLUMNS),
        ("Neural_Lyrics", NEURAL_LYRICS_COLUMNS),
        ("Neural_Video", NEURAL_VIDEO_COLUMNS),
    ):
        if set(cols).issubset(catalog.columns):
            features = catalog[cols].fillna(0.0).to_numpy(dtype=np.float32)
            normalized = l2_normalize_rows(features)
            sim_mats[name] = normalized @ normalized.T

    for name in CROSS_MODAL_COLUMNS:
        scores = cross_modal_scores(catalog, catalog, name)
        if scores is not None:
            sim_mats[name.title()] = scores

    return sim_mats


def precompute_ground_truth(genres_list: list[set[str]]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Precomputes total relevant tracks and IDCG@k for every query (excluding itself)."""
    n = len(genres_list)
    discounts = np.array([1.0 / math.log2(i + 2) for i in range(MAX_K)], dtype=np.float64)

    # Map each genre to the array of track indices that have it
    genre_to_indices: dict[str, list[int]] = {}
    for idx, gset in enumerate(genres_list):
        for g in gset:
            genre_to_indices.setdefault(g, []).append(idx)

    total_relevant = np.zeros(n, dtype=np.int32)
    idcg_by_k = {k: np.zeros(n, dtype=np.float64) for k in K_VALUES}

    for q in range(n):
        q_genres = genres_list[q]
        if not q_genres:
            continue

        # Count how many query genres each candidate shares
        overlap_counts = np.zeros(n, dtype=np.int32)
        for g in q_genres:
            overlap_counts[genre_to_indices[g]] += 1
        overlap_counts[q] = 0  # Exclude query itself

        nonzero = overlap_counts[overlap_counts > 0]
        total_relevant[q] = len(nonzero)

        if len(nonzero) > 0:
            # Top MAX_K ideal grades sorted descending
            top_ideal = np.sort(nonzero)[::-1][:MAX_K] / float(len(q_genres))
            for k in K_VALUES:
                m = min(k, len(top_ideal))
                idcg_by_k[k][q] = float(np.dot(top_ideal[:m], discounts[:m]))

    return total_relevant, idcg_by_k


def top_k_from_similarity(sim_matrix: np.ndarray, max_k: int) -> np.ndarray:
    """Returns (N, max_k) array of top candidate indices per query, excluding self."""
    n = sim_matrix.shape[0]
    sim = sim_matrix.copy()
    np.fill_diagonal(sim, -np.inf)

    top_indices = np.empty((n, max_k), dtype=np.int32)
    for q in range(n):
        # Deterministic descending sort (matches mergesort tie-breaking)
        top_indices[q] = np.argsort(-sim[q], kind="mergesort")[:max_k]
    return top_indices


def top_k_random(n: int, max_k: int, seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    top_indices = np.empty((n, max_k), dtype=np.int32)
    all_idx = np.arange(n, dtype=np.int32)
    for q in range(n):
        # Sample max_k distinct indices excluding q
        candidates = rng.choice(n - 1, size=max_k, replace=False)
        candidates[candidates >= q] += 1
        top_indices[q] = all_idx[candidates]
    return top_indices


def evaluate_rankings(
    model_name: str,
    top_indices: np.ndarray | list[np.ndarray],
    genres_list: list[set[str]],
    popularity: np.ndarray,
    total_relevant: np.ndarray,
    idcg_by_k: dict[int, np.ndarray],
) -> list[dict]:
    n = len(genres_list)
    discounts = np.array([1.0 / math.log2(i + 2) for i in range(MAX_K)], dtype=np.float64)

    # Accumulators per k
    sum_prec = {k: 0.0 for k in K_VALUES}
    sum_rec = {k: 0.0 for k in K_VALUES}
    sum_mrr = {k: 0.0 for k in K_VALUES}
    sum_ndcg = {k: 0.0 for k in K_VALUES}
    sum_pop = {k: 0.0 for k in K_VALUES}
    cov_sets = {k: set() for k in K_VALUES}
    answered = 0

    for q in range(n):
        q_genres = genres_list[q]
        q_len = len(q_genres)
        ranked = top_indices[q]
        # Empty searches score zero for accuracy and have no popularity to average.
        if ranked.size == 0:
            continue
        answered += 1

        # Compute binary match and graded relevance for top MAX_K once
        if q_len > 0:
            overlaps = np.array([len(q_genres & genres_list[c]) for c in ranked], dtype=np.float64)
            matches = overlaps > 0
            grades = overlaps / float(q_len)
        else:
            matches = np.zeros(ranked.size, dtype=bool)
            grades = np.zeros(ranked.size, dtype=np.float64)

        pops = popularity[ranked]
        tot_rel = total_relevant[q]

        for k in K_VALUES:
            m_k = matches[:k]
            match_count = int(m_k.sum())

            sum_prec[k] += match_count / float(k)
            if tot_rel > 0:
                sum_rec[k] += match_count / float(tot_rel)

            if match_count > 0:
                first_pos = int(np.argmax(m_k)) + 1
                sum_mrr[k] += 1.0 / float(first_pos)

            idcg = idcg_by_k[k][q]
            if idcg > 0.0:
                dcg = float(np.dot(grades[:k], discounts[:min(k, ranked.size)]))
                sum_ndcg[k] += dcg / idcg

            sum_pop[k] += float(pops[:k].mean())
            cov_sets[k].update(ranked[:k].tolist())

    rows = []
    for k in K_VALUES:
        rows.append(
            {
                "Model": model_name,
                "k": k,
                "Precision@k": sum_prec[k] / n,
                "Recall@k": sum_rec[k] / n,
                "MRR@k": sum_mrr[k] / n,
                "nDCG@k": sum_ndcg[k] / n,
                "Coverage@k": len(cov_sets[k]) / float(n),
                "Pop@k": sum_pop[k] / answered if answered else 0.0,
            }
        )
    return rows


def main() -> None:
    print("Loading catalog...")
    catalog = data_retrieval._load_catalog()
    n = len(catalog)
    print(f"Catalog loaded: {n:,} tracks.")

    genres_list = [parse_genres(g) for g in catalog["genre"].tolist()]
    popularity = pd.to_numeric(catalog["popularity"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    print("Precomputing ground truth (total relevant & IDCG@k)...")
    total_relevant, idcg_by_k = precompute_ground_truth(genres_list)

    print("Building similarity matrices...")
    sim_mats = build_similarity_matrices(catalog)

    all_rows: list[dict] = []

    print("Evaluating Random baseline...")
    rand_top = top_k_random(n, MAX_K, seed=RANDOM_SEED)
    all_rows.extend(evaluate_rankings("Random", rand_top, genres_list, popularity, total_relevant, idcg_by_k))

    for model_name, sim_mat in sim_mats.items():
        print(f"Evaluating {model_name}...")
        top_idx = top_k_from_similarity(sim_mat, MAX_K)
        if model_name.upper() in CROSS_MODAL_COLUMNS:
            top_idx = [row[sim_mat[q, row] > 0] for q, row in enumerate(top_idx)]
            print(f"  Queries with matches: {sum(row.size > 0 for row in top_idx)}/{n}")
        all_rows.extend(evaluate_rankings(model_name, top_idx, genres_list, popularity, total_relevant, idcg_by_k))

    results_df = pd.DataFrame(all_rows)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "rq1_results.csv"
    results_df.to_csv(out_path, index=False)

    print(f"\nSaved full results to {out_path}\n")
    print("=== Summary at k=10 ===")
    print(results_df[results_df["k"] == 10].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
