import numpy as np
import pandas as pd

from main.algos.multimodal_utils import get_candidate_catalog

# Pick completely randomly.
def random_search(catalog: pd.DataFrame, query_id: str, top_n: int) -> pd.DataFrame:
    if top_n <= 0 or catalog.empty:
        return None

    candidates = get_candidate_catalog(catalog, query_id)

    if candidates.empty:
        return candidates.assign(similarity=pd.Series(dtype="float64"))

    k = min(top_n, len(candidates))
    sampled = candidates.sample(n=k, replace=False).copy()

    return sampled.reset_index(drop=True)