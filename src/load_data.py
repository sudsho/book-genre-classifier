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
    """Parse the freebase-style genre dict string into a list of genre names.

    The raw field can be empty / nan / a JSON dict string. Some rows have
    surrounding double quotes from the tab-separated dump and those need to
    be stripped before json.loads can parse them.
    """
    if raw is None or not isinstance(raw, str):
        return []
    raw = raw.strip()
    if not raw:
        return []
    if raw.startswith('"') and raw.endswith('"'):
        raw = raw[1:-1]
    try:
        d = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(d, dict):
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
    """Keep only rows whose genre is in the top-N most frequent genres.

    Bug: previously called .head(max_genres) on the post-min_count series, which
    silently kept genres in alphabetical order rather than count order. Now we
    explicitly sort by count first.
    """
    counts = df["genre"].value_counts().sort_values(ascending=False)
    eligible = counts[counts >= min_count].head(max_genres).index.tolist()
    return df[df["genre"].isin(eligible)].reset_index(drop=True)
