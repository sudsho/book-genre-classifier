"""Inference helper. Loads the saved model + vectorizer and predicts a genre."""

import joblib

from src.preprocess import clean_text


class GenrePredictor(object):
    """Wrap the saved vectorizer and classifier for single-string prediction."""

    def __init__(self, model_path, vectorizer_path):
        self.model = joblib.load(model_path)
        self.vec = joblib.load(vectorizer_path)

    def predict(self, text):
        cleaned = clean_text(text)
        X = self.vec.transform([cleaned])
        return self.model.predict(X)[0]
