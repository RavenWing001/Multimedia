# Comparing genre of query and retrieved tracks

import pandas as pd

# Precision@k
def precision_k(results: pd.DataFrame, query, k: int) -> float:
    query_genre = query["genre"].iloc[0]
    top_k_matches = results.head(k)["genre"] == query_genre
    match_count = int(top_k_matches.sum())
    return match_count / k

# Recall@k
def recall_k(results: pd.DataFrame, query, catalog: pd.DataFrame, k: int) -> float:
    query_genre = query["genre"].iloc[0]
    top_k_matches = results.head(k)["genre"] == query_genre
    match_count = int(top_k_matches.sum())

    top_matches = catalog["genre"] == query_genre
    match_count_top = int(top_matches.sum())

    return match_count / match_count_top

# MRR@k
def mrr_k(results: pd.DataFrame, query, k: int) -> float:
    query_genre = query["genre"].iloc[0]

    matches = results.head(k)["genre"] == query_genre
    if matches.any():
        pos = int(matches.argmax()) + 1
    else:
        pos = 0

    if pos == 0:
        return 0
    else:
        return 1 / pos

# nDCG@k
def ndcg_k():
    return 0
    # TODO: I need the actual relevance grades for this.
