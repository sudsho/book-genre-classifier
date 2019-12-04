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
