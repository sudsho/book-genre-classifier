"""Tests for src.preprocess."""

from src.preprocess import basic_clean, clean_text, drop_short


def test_basic_clean_lowercases():
    assert basic_clean("Hello WORLD") == "hello world"


def test_basic_clean_strips_punct():
    assert basic_clean("Hello, world!!") == "hello world"


def test_basic_clean_strips_html():
    assert "br" not in basic_clean("hello<br>world")


def test_basic_clean_drops_digits():
    out = basic_clean("hello 1234 world")
    assert "1234" not in out
    assert "hello" in out and "world" in out


def test_basic_clean_handles_none():
    assert basic_clean(None) == ""


def test_basic_clean_handles_non_string():
    assert basic_clean(42) == ""


def test_clean_text_removes_stopwords():
    out = clean_text("the quick brown fox", do_stopwords=True, do_lemma=False)
    assert "the" not in out.split()


def test_clean_text_lemmatizes():
    out = clean_text("dogs running", do_stopwords=False, do_lemma=True)
    assert "dog" in out


def test_drop_short():
    assert drop_short(["a", "ab", "abc", "abcd"], min_len=2) == ["abc", "abcd"]
