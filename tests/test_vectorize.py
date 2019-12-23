"""Tests for src.vectorize and src.model."""

import pytest

from src.vectorize import make_vectorizer
from src.model import make_model


def test_make_vectorizer_defaults():
    vec = make_vectorizer({})
    assert vec.ngram_range == (1, 2)
    assert vec.sublinear_tf is True


def test_make_vectorizer_custom():
    vec = make_vectorizer({"ngram_range": [1, 3], "min_df": 5, "max_features": 1000})
    assert vec.ngram_range == (1, 3)
    assert vec.min_df == 5
    assert vec.max_features == 1000


def test_make_vectorizer_fit_transform():
    vec = make_vectorizer({"min_df": 1, "ngram_range": [1, 1]})
    docs = ["the quick brown fox", "the lazy dog", "fox dog cat"]
    X = vec.fit_transform(docs)
    assert X.shape[0] == 3


def test_make_model_linear_svc():
    m = make_model({"type": "linear_svc", "C": 0.7})
    assert m.C == 0.7


def test_make_model_logreg():
    m = make_model({"type": "logreg_ovr", "C": 1.5})
    assert m.C == 1.5


def test_make_model_unknown_raises():
    with pytest.raises(ValueError):
        make_model({"type": "neural_net_42"})
