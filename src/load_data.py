"""Load and parse the CMU Book Summary dataset."""

import json
import os

import pandas as pd


COLUMNS = [
    "wiki_id",
    "freebase_id",
    "title",
    "author",
    "pub_date",
    "genres_raw",
    "summary",
]


def parse_genres(raw):
    """Parse the freebase-style genre dict string into a list of genre names."""
    if not raw or not isinstance(raw, str):
        return []
    try:
        d = json.loads(raw)
    except ValueError:
        return []
    return list(d.values())


def load_raw(path):
    """Load the raw booksummaries.txt as a DataFrame."""
    df = pd.read_csv(path, sep="\t", header=None, names=COLUMNS, quoting=3)
    return df


def pick_dominant_genre(genres):
    """Take the first genre in the list as the label.

    The dataset's genre lists are often messy (multiple labels) but the first
    one is usually the most representative. This is a simplification.
    """
    if not genres:
        return None
    return genres[0]


def filter_by_top_genres(df, max_genres=8, min_count=200):
    """Keep only rows whose genre is in the top-N most frequent genres."""
    counts = df["genre"].value_counts()
    eligible = counts[counts >= min_count].head(max_genres).index.tolist()
    return df[df["genre"].isin(eligible)].reset_index(drop=True)
