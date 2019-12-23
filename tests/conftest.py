"""pytest fixtures - make sure nltk corpora are available before tests run."""

import nltk


def _ensure(resource, path):
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)


_ensure("stopwords", "corpora/stopwords")
_ensure("wordnet", "corpora/wordnet")
