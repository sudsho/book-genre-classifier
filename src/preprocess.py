"""Text cleaning and preprocessing for book descriptions."""

import re
import string

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


PUNCT_TABLE = str.maketrans("", "", string.punctuation)

_STOPWORDS = None
_LEMMATIZER = None


def _get_stopwords():
    global _STOPWORDS
    if _STOPWORDS is None:
        _STOPWORDS = set(stopwords.words("english"))
    return _STOPWORDS


def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None:
        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


_HTML_RE = re.compile(r"<[^>]+>")


def basic_clean(text):
    """Lowercase, strip html, strip punctuation, collapse whitespace, drop digits."""
    if not isinstance(text, str):
        return ""
    text = _HTML_RE.sub(" ", text)
    text = text.lower()
    text = text.translate(PUNCT_TABLE)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(tokens):
    sw = _get_stopwords()
    return [t for t in tokens if t not in sw]


def lemmatize(tokens):
    lem = _get_lemmatizer()
    return [lem.lemmatize(t) for t in tokens]


def drop_short(tokens, min_len=2):
    return [t for t in tokens if len(t) > min_len]


def tokenize(text, do_stopwords=True, do_lemma=True, min_token_len=2):
    """Lower-level: returns a list of tokens after the full cleaning pipeline."""
    text = basic_clean(text)
    tokens = text.split()
    if do_stopwords:
        tokens = remove_stopwords(tokens)
    if do_lemma:
        tokens = lemmatize(tokens)
    tokens = drop_short(tokens, min_len=min_token_len)
    return tokens


def clean_text(text, do_stopwords=True, do_lemma=True, min_token_len=2):
    """Full pipeline. Returns a cleaned string ready for the vectorizer."""
    return " ".join(tokenize(text, do_stopwords, do_lemma, min_token_len))
