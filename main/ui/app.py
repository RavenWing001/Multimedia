import pandas as pd
import streamlit as st

from data import data_retrieval
from main.algos.algo_crossmodal import CROSS_MODAL_COLUMNS, cross_modal_search
from main.algos.algo_early_fusion import early_fusion_search
from main.algos.algo_late_fusion import late_fusion_search
from main.algos.algo_random import random_search
from main.algos.algo_unimodal import (
    neural_audio_search,
    neural_lyrics_search,
    neural_video_search,
    unimodal_search,
)
from main.ui.algos_enums import Algorithm
from main.criteria.accuracy_criteria import *
from main.criteria.beyond_accuracy_criteria import *

from main.algos.multimodal_utils import get_candidate_catalog


DEFAULT_MODALITY_COLUMNS = ["audio", "lyrics", "video"]
st.set_page_config(page_title="Multimedia Search", layout="wide")

# What to display
DISPLAY_COLS = {"id", "artist", "song", "album_name", "genre"}


@st.cache_data
def load_catalog() -> pd.DataFrame:
    return data_retrieval._load_catalog()


def get_modality_feature_columns(catalog: pd.DataFrame, modality: str) -> list[str]:
    if modality == "audio":
        return [c for c in catalog.columns if str(c).startswith("mfccB")]

    if modality == "lyrics":
        cols: list[str] = []
        for i in range(768):
            s = str(i)
            if f"{s}_y" in catalog.columns:
                cols.append(f"{s}_y")
            elif s in catalog.columns:
                cols.append(s)
        return cols

    if modality == "video":
        max_cols = [c for c in catalog.columns if str(c).startswith("max")]
        mean_cols = [c for c in catalog.columns if str(c).startswith("mean")]
        return max_cols + mean_cols

    return []


# Execute Search. For new algos, please add the enum in algos_enums and then plug it in here.
def search(
        catalog: pd.DataFrame,
        query_id: str,
        algorithm: Algorithm,
        top_n: int,
        feature_columns: list[str] | None = None,
        weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    cols = feature_columns if feature_columns is not None else DEFAULT_MODALITY_COLUMNS
    if "last_algorithm" not in st.session_state or st.session_state.last_algorithm != algorithm:
        reset_aggregates()
    st.session_state.last_algorithm = algorithm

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
        case Algorithm.UNIMODAL_AUDIO:
            return unimodal_search(
                catalog,
                query_id=query_id,
                top_n=top_n,
                feature_columns=get_modality_feature_columns(catalog, "audio"),
            )
        case Algorithm.UNIMODAL_LYRICS:
            return unimodal_search(
                catalog,
                query_id=query_id,
                top_n=top_n,
                feature_columns=get_modality_feature_columns(catalog, "lyrics"),
            )
        case Algorithm.UNIMODAL_VIDEO:
            return unimodal_search(
                catalog,
                query_id=query_id,
                top_n=top_n,
                feature_columns=get_modality_feature_columns(catalog, "video"),
            )
        case Algorithm.NEURAL_AUDIO:
            return neural_audio_search(catalog, query_id, top_n)
        case Algorithm.NEURAL_LYRICS:
            return neural_lyrics_search(catalog, query_id, top_n)
        case Algorithm.NEURAL_VIDEO:
            return neural_video_search(catalog, query_id, top_n)
        case _ if algorithm.name in CROSS_MODAL_COLUMNS:
            return cross_modal_search(catalog, query_id, top_n, algorithm.name)
        case _:
            raise ValueError("Algorithm selection not found.")


def format_track_label(row: pd.Series) -> str:
    artist = row["artist"]
    song = row["song"]
    album = row["album_name"]
    return f"{artist} - {song} ({album})"


def format_display(df: pd.DataFrame, cols: list[str] = DISPLAY_COLS) -> pd.DataFrame:
    present = [c for c in cols if c in df.columns]
    return df[present]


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
    row["id"]: format_track_label(row)
    for _, row in catalog[["id", "artist", "song", "album_name"]].iterrows()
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

    catalog_no_query = get_candidate_catalog(catalog, selected_id)

    if results_df is not None and results_df.empty and algorithm.name in CROSS_MODAL_COLUMNS:
        st.warning("No positive similarity scores for this track. Try another track or direction.")
    elif results_df is None or results_df.empty:
        st.warning("No results available for this algorithm with the current catalog columns.")
    else:
        # Setting Metrics
        _precision_k.metric("Precision@k", precision_k(results_df, query_df, k))
        _recall_k.metric("Recall@k", recall_k(results_df, query_df, catalog_no_query, k))
        _mrr_k.metric("MRR@k", mrr_k(results_df, query_df, k))
        _ndcg_k.metric("nDCG@k", ndcg_k(results_df, query_df, catalog_no_query, k))
        _coverage_k.metric("Coverage@k", coverage_k(results_df, catalog_no_query, k))
        _pop_k.metric("Pop@k", pop_k(results_df, k))

        st.subheader("Query Track")

        st.dataframe(format_display(query_df), width="stretch", hide_index=True)
        st.subheader(f"Top {len(results_df)} Similar Tracks: {algorithm}")
        st.dataframe(format_display(results_df), width="stretch", hide_index=True)
else:
    _precision_k.metric("Precision@k", 0)
    _recall_k.metric("Recall@k", 0)
    _mrr_k.metric("MRR@k", 0)
    _ndcg_k.metric("nDCG@k", 0)
    _coverage_k.metric("Coverage@k", 0)
    _pop_k.metric("Pop@k", 0)