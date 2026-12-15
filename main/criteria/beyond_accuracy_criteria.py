import pandas as pd
import math

# Aggregate Pop@k
POP_AGGREGATE: float = 0.0
POP_QUERY_COUNT: int = 0

# Aggregate Coverage@k
COV_AGGREGATE: float = 0.0
COV_IDS: set = set()

# Resets aggregates
def reset_aggregates() -> None:
    global POP_AGGREGATE, POP_QUERY_COUNT, COV_IDS, COV_AGGREGATE
    POP_AGGREGATE = 0
    POP_QUERY_COUNT = 0
    COV_AGGREGATE = 0
    COV_IDS = set()

# Coverage@k
def coverage_k(results: pd.DataFrame, data: pd.DataFrame, k: int):
    global COV_AGGREGATE, COV_IDS

    top_k_ids = results.head(k)["id"]
    COV_IDS.update(top_k_ids)

    COV_AGGREGATE = len(COV_IDS) / len(data)
    return COV_AGGREGATE

# Pop@k
def pop_k(results: pd.DataFrame, k: int) -> float:
    global POP_QUERY_COUNT, POP_AGGREGATE

    top_k_pop = results.head(k)["popularity"]
    per_query_pop = float(top_k_pop.mean())

    POP_QUERY_COUNT += 1
    POP_AGGREGATE += (per_query_pop - POP_AGGREGATE) / POP_QUERY_COUNT

    return POP_AGGREGATE