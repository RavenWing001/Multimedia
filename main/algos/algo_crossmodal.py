import numpy as np
import pandas as pd


# Each pair has identical headers. The catalog merge adds _x to f1 and _y to f2.
CROSS_MODAL_COLUMNS = {}
for first, second, model in (
    ("LYRICS", "AUDIO", "lyrics_bert_mfcc_bow"),
    ("VIDEO", "AUDIO", "vgg19_mfcc_bow"),
    ("VIDEO", "LYRICS", "vgg19_lyrics_bert"),
):
    f1 = [f"{i}_best_fc2_{model}_padding_model_x" for i in range(128)]
    f2 = [f"{i}_best_fc2_{model}_padding_model_y" for i in range(128)]
    CROSS_MODAL_COLUMNS[f"NEURAL_{first}_TO_{second}"] = (f1, f2)
    CROSS_MODAL_COLUMNS[f"NEURAL_{second}_TO_{first}"] = (f2, f1)


def cross_modal_scores(queries: pd.DataFrame, catalog: pd.DataFrame, name: str) -> np.ndarray | None:
    query_cols, target_cols = CROSS_MODAL_COLUMNS[name]
    if not set(query_cols + target_cols).issubset(catalog.columns):
        return None

    def normalize(frame):
        vectors = frame.to_numpy(dtype=np.float64)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    return normalize(queries[query_cols]) @ normalize(catalog[target_cols]).T


def cross_modal_search(catalog: pd.DataFrame, query_id: str, top_n: int, name: str) -> pd.DataFrame | None:
    is_query = catalog["id"] == query_id
    if not is_query.any() or top_n <= 0:
        return None
    scores = cross_modal_scores(catalog[is_query], catalog, name)
    if scores is None:
        return None

    # These embeddings are nonnegative. Zero scores give no evidence of a match.
    similarity = pd.Series(scores[0], index=catalog.index)
    best = similarity[~is_query & (similarity > 0)].nlargest(top_n)
    return catalog.loc[best.index].assign(similarity=best).reset_index(drop=True)
