import pandas as pd
import streamlit as st

from main.algos.algo_early_fusion import early_fusion_search
from main.algos.algo_late_fusion import late_fusion_search
from main.algos.algo_random import random_search
from main.ui.algos_enums import Algorithm
from main.criteria.accuracy_criteria import *
from main.criteria.beyond_accuracy_criteria import *

DEFAULT_MODALITY_COLUMNS = ["audio", "lyrics", "video"]
st.set_page_config(page_title="Multimedia Search", layout="wide")

@st.cache_data
def load_catalog() -> pd.DataFrame:
    """Placeholder till I get it hooked up"""
    return pd.DataFrame(
        [
            {"id": "t1", "artist": "Daft Punk", "track": "Harder, Better, Faster, Stronger", "album": "Discovery", "genre": "Electronic"},
            {"id": "t2", "artist": "Justice", "track": "D.A.N.C.E.", "album": "Cross", "genre": "Electronic"},
            {"id": "t3", "artist": "Tame Impala", "track": "The Less I Know The Better", "album": "Currents", "genre": "Indie Pop"},
            {"id": "t4", "artist": "Gorillaz", "track": "Feel Good Inc.", "album": "Demon Days", "genre": "Alternative"},
            {"id": "t5", "artist": "M83", "track": "Midnight City", "album": "Hurry Up, We're Dreaming", "genre": "Synth-pop"},
        ]
    )

# Execute Search. For new algos, please add the enum in algos_enums and then plug it in here.
def search(catalog: pd.DataFrame, query_id: str, algorithm: Algorithm, top_n: int, feature_columns: list[str] | None = None,
    weights: dict[str, float] | None = None,) -> pd.DataFrame:
    cols = feature_columns if feature_columns is not None else DEFAULT_MODALITY_COLUMNS
    match algorithm:
        case Algorithm.RANDOM:
            return random_search(catalog, query_id=query_id, top_n=top_n)
        case Algorithm.EARLY_FUSION:
            return early_fusion_search(
                catalog,
                query_id=query_id,
                top_n=top_n,
                feature_columns=cols,
                weights=weights,
            )
        case Algorithm.LATE_FUSION:
            return late_fusion_search(
                catalog,
                query_id=query_id,
                top_n=top_n,
                feature_columns=cols,
                weights=weights,
            )
        case _:
            raise ValueError(f"Algorithm selection not found.")

catalog = load_catalog()

# Sidebar
with st.sidebar:
    st.header("Search Settings")
    algorithm = st.selectbox(
    "Algorithm", list(Algorithm)
    )
    top_n = int(st.number_input("How many tracks?", min_value=1, max_value=50, value=5, step=1))
    k = int(st.number_input("What should k be?", min_value=4, value=4, step=1))

    st.divider()
    st.header("Performance")
    _precision_k = st.empty()
    _recall_k = st.empty()
    _mrr_k = st.empty()
    _ndcg_k = st.empty()
    _coverage_k = st.empty()
    _pop_k = st.empty()

    st.metric("Catalog Size", f"{len(catalog):,}")

# Main Area
st.title("Multimedia Music Search")
option_ids = catalog["id"].tolist()
labels_by_id = {
    row["id"]: f"{row['artist']} — {row['track']} ({row['album']})"
    for _, row in catalog.iterrows()
}

selected_id = st.selectbox(
    "Search Query Track (by artist, track, or album)",
    options=option_ids,
    index=None,
    placeholder="Type an artist, song name, or album...",
    format_func=lambda tid: labels_by_id[tid],
    filter_mode="contains",
)

if selected_id:
    results_df = search(catalog, selected_id, algorithm, top_n)
    query_df = catalog[catalog["id"] == selected_id]
    if results_df is None or results_df.empty:
        st.warning("No results available for this algorithm with the current catalog columns.")
    else:
        # Setting Metrics
        _precision_k.metric("Precision@k", precision_k(results_df, query_df, k))
        _recall_k.metric("Recall@k", recall_k(results_df, query_df, catalog, k))
        _mrr_k.metric("MRR@k", mrr_k(results_df, query_df, k))
        _ndcg_k.metric("nDCG@k", ndcg_k())
        _coverage_k.metric("Coverage@k", coverage_k())
        _pop_k.metric("Pop@k", pop_k())

        st.subheader("Query Track")

        st.dataframe(query_df, width="stretch", hide_index=True)
        st.subheader(f"Top {len(results_df)} Similar Tracks: {algorithm}")
        st.dataframe(results_df, width="stretch", hide_index=True)
else:
    _precision_k.metric("Precision@k", 0)
    _recall_k.metric("Recall@k", 0)
    _mrr_k.metric("MRR@k", 0)
    _ndcg_k.metric("nDCG@k", 0)
    _coverage_k.metric("Coverage@k", 0)
    _pop_k.metric("Pop@k", 0)