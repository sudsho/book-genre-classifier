"""Inference helper. Loads the saved pipeline and predicts a genre."""

import joblib

from src.preprocess import clean_text


class GenrePredictor(object):
    """Wrap the saved TF-IDF + classifier pipeline for single-string prediction."""

    def __init__(self, model_path, vectorizer_path=None):
        # model_path holds the full sklearn Pipeline (tfidf + classifier), so it
        # vectorizes internally. The separate vectorizer_path is kept for
        # backward compatibility but is not used for prediction: applying the
        # tfidf a second time here would double-vectorize and error.
        self.model = joblib.load(model_path)

    def predict(self, text):
        cleaned = clean_text(text)
        return self.model.predict([cleaned])[0]
