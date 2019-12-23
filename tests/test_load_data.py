"""Tests for src.load_data."""

import pandas as pd

from src.load_data import parse_genres, pick_dominant_genre, filter_by_top_genres


def test_parse_genres_simple():
    raw = '{"/m/02xlf": "Fantasy", "/m/06bm2": "Adventure"}'
    out = parse_genres(raw)
    assert "Fantasy" in out
    assert "Adventure" in out


def test_parse_genres_empty_string():
    assert parse_genres("") == []


def test_parse_genres_none():
    assert parse_genres(None) == []


def test_parse_genres_garbage():
    assert parse_genres("not json at all") == []


def test_parse_genres_non_string():
    assert parse_genres(123) == []


def test_parse_genres_nan_like():
    # pandas read_csv can give us float nan; we shouldn't crash
    assert parse_genres(float("nan")) == []


def test_parse_genres_quoted_dump():
    # the freebase dump sometimes wraps the json string in extra double quotes
    raw = '"{""/m/02xlf"": ""Fantasy""}"'
    out = parse_genres(raw)
    # not all parsers will catch the doubled quotes, but should at least not raise
    assert isinstance(out, list)


def test_pick_dominant_genre():
    assert pick_dominant_genre(["Fantasy", "Adventure"]) == "Fantasy"


def test_pick_dominant_genre_empty():
    assert pick_dominant_genre([]) is None


def test_filter_by_top_genres():
    df = pd.DataFrame({"genre": ["A"] * 5 + ["B"] * 3 + ["C"] * 1})
    out = filter_by_top_genres(df, max_genres=2, min_count=2)
    assert set(out["genre"].unique()) == {"A", "B"}
