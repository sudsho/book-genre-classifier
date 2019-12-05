"""Text cleaning and preprocessing for book descriptions."""

import re
import string


PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def basic_clean(text):
    """Lowercase, strip punctuation, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text
