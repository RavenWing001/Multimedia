import ast
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_DIRECTORY = Path(__file__).resolve().parent

TSV_FILES = [
    "raw/metadata/id_gems_mmsr.tsv",
    "raw/metadata/id_genres_mmsr.tsv",
    "raw/metadata/id_metadata_mmsr.tsv",
    "raw/metadata/id_total_listens.tsv",
    "raw/video/id_vgg19_mmsr.tsv",
    "raw/youtube/id_url_mmsr.tsv",
    "raw/lyrics/id_lyrics_bert_mmsr.tsv",
    "raw/info/id_information_mmsr.tsv",
    "raw/audio/id_mfcc_bow_mmsr.tsv",
    "raw/neural/mfcc_bow_mfcc_bow_padding/f1_mfcc_bow_f2_mfcc_bow_padding/f1_mfcc_bow.tsv",
    "raw/neural/lyrics_bert_lyrics_bert_padding/f1_lyrics_bert_f2_lyrics_bert_padding/f1_lyrics_bert.tsv",
    "raw/neural/vgg19_vgg19_padding/f1_vgg19_f2_vgg19_padding/f1_vgg19.tsv",
    "raw/neural/lyrics_bert_mfcc_bow_padding/f1_lyrics_bert_f2_mfcc_bow_padding/f1_lyrics_bert.tsv",
    "raw/neural/lyrics_bert_mfcc_bow_padding/f1_lyrics_bert_f2_mfcc_bow_padding/f2_lyrics_bert.tsv",
    "raw/neural/vgg19_mfcc_bow_padding/f1_vgg19_f2_mfcc_bow_padding/f1_vgg19.tsv",
    "raw/neural/vgg19_mfcc_bow_padding/f1_vgg19_f2_mfcc_bow_padding/f2_vgg19.tsv",
    "raw/neural/vgg19_lyrics_bert_padding/f1_vgg19_f2_lyrics_bert_padding/f1_vgg19.tsv",
    "raw/neural/vgg19_lyrics_bert_padding/f1_vgg19_f2_lyrics_bert_padding/f2_vgg19.tsv",
]

def parse_genres(value) -> list[str]:
    if isinstance(value, list):
        return [str(g).strip() for g in value if str(g).strip()]

    if value is None or pd.isna(value):
        return []

    text = str(value).strip()
    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple, set)):
                return [str(g).strip() for g in parsed if str(g).strip()]
        except (ValueError, SyntaxError):
            pass

def read_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype={"id": str})
    df["id"] = df["id"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["id"])

    if "genre" in df.columns:
        df["genre"] = df["genre"].apply(parse_genres)

    return df

def _load_catalog(directory: str | Path = DEFAULT_DIRECTORY, files: Iterable[str] = TSV_FILES) -> pd.DataFrame:
    base_path = Path(directory)
    dfs = [read_tsv(base_path / filename) for filename in files if (base_path / filename).exists()]

    if not dfs:
        raise FileNotFoundError(f"Couldn't find the file {base_path.resolve()}")

    catalog = dfs[0]
    for df in dfs[1:]:
        catalog = catalog.merge(df, on="id")

    return catalog

# Return all songs with all columns (if columns=None) or only id + requested column name(s)
def get_song_data(catalog: pd.DataFrame, columns: str | Iterable[str] | None = None) -> pd.DataFrame:
    if columns is None:
        return catalog.copy()

    reqs = [columns] if isinstance(columns, str) else list(columns)

    ordered_columns = ["id"] + [col for col in reqs if col != "id"]

    missing = [col for col in ordered_columns if col not in catalog.columns]
    if missing:
        raise KeyError(f"Columns not found in catalog: {missing}!")

    return catalog[ordered_columns].copy()