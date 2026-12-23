import math
import pandas as pd

# Helper
def has_genre_overlap(genres, query_genres: set) -> bool:
    return bool(set(genres) & query_genres)

# Precision@k
def precision_k(results: pd.DataFrame, query, k: int) -> float:
    query_genres = set(query["genre"].iloc[0])
    top_k_matches = results.head(k)["genre"].apply(lambda g: has_genre_overlap(g, query_genres))
    match_count = int(top_k_matches.sum())
    return match_count / k

# Recall@k
def recall_k(results: pd.DataFrame, query, catalog: pd.DataFrame, k: int) -> float:
    query_genres = set(query["genre"].iloc[0])
    top_k_matches = results.head(k)["genre"].apply(lambda g: has_genre_overlap(g, query_genres))
    match_count = int(top_k_matches.sum())

    catalog_matches = catalog["genre"].apply(lambda g: has_genre_overlap(g, query_genres))
    match_count_top = int(catalog_matches.sum())

    return match_count / match_count_top if match_count_top else 0

# MRR@k
def mrr_k(results: pd.DataFrame, query, k: int) -> float:
    query_genres = set(query["genre"].iloc[0])

    matches = results.head(k)["genre"].apply(lambda g: has_genre_overlap(g, query_genres))
    if matches.any():
        pos = int(matches.to_numpy().argmax()) + 1
        return 1 / pos
    return 0

# dcg helper
def _dcg_k(grades: list[float], k: int) -> float:
    dcg = 0.0
    for i, rel in enumerate(grades[:k]):
        # rank = i+1, so denominator is log2(rank+1)
        dcg += rel / math.log2(i+2)
    return dcg

# overlap helper
def _genre_overlap_helper(track_genres, query_genres: set) -> float:
    # Relevance based on nr. of overlapping genres with the query
    return len(query_genres & set(track_genres)) / len(query_genres)

# nDCG@k
def ndcg_k(results: pd.DataFrame, query: pd.DataFrame, catalog: pd.DataFrame, k: int) -> float:
    query_genres = set(query["genre"].iloc[0])

    # Relevance grades for top-k in returned order
    result_grades = [_genre_overlap_helper(g, query_genres) for g in results.head(k)["genre"]]
    dcg = _dcg_k(result_grades, k)

    # Ideal relevance grades
    ideal_grades = sorted(
        (_genre_overlap_helper(g, query_genres) for g in catalog["genre"]),
        reverse=True,
    )
    idcg = _dcg_k(ideal_grades, k)

    return dcg / idcg if idcg else 0


