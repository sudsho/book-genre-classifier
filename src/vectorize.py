"""TF-IDF vectorizer factory."""

from sklearn.feature_extraction.text import TfidfVectorizer


def make_vectorizer(cfg):
    """Build a TfidfVectorizer from a config dict."""
    return TfidfVectorizer(
        ngram_range=tuple(cfg.get("ngram_range", [1, 2])),
        min_df=cfg.get("min_df", 3),
        max_df=cfg.get("max_df", 0.9),
        max_features=cfg.get("max_features", 50000),
        sublinear_tf=cfg.get("sublinear_tf", True),
    )
