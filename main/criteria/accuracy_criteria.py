# Comparing genre of query and retrieved tracks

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

    return match_count / match_count_top

# MRR@k
def mrr_k(results: pd.DataFrame, query, k: int) -> float:
    query_genres = set(query["genre"].iloc[0])

    matches = results.head(k)["genre"].apply(lambda g: has_genre_overlap(g, query_genres))
    if matches.any():
        pos = int(matches.to_numpy().argmax()) + 1
        return 1 / pos
    return 0

# nDCG@k
def ndcg_k():
    return 0
    # TODO: I need the actual relevance grades for this.
