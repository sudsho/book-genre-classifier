"""Train the book genre classifier."""

import argparse
import os

import joblib
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import load_config
from src.preprocess import clean_text
from src.vectorize import make_vectorizer
from src.model import make_model


def build_pipeline(cfg):
    """Wrap vectorizer + model in a single sklearn Pipeline."""
    return Pipeline([
        ("tfidf", make_vectorizer(cfg["vectorizer"])),
        ("clf", make_model(cfg["model"])),
    ])


def main(config_path):
    cfg = load_config(config_path)

    df = pd.read_csv(cfg["data"]["csv_path"])
    print("loaded", len(df), "rows")

    df["clean"] = df["description"].apply(clean_text)

    X = df["clean"].values
    y = df["genre"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        stratify=y,
    )

    pipe = build_pipeline(cfg)

    cv_folds = cfg["train"].get("cv_folds", 5)
    scoring = cfg["train"].get("scoring", "f1_macro")
    print("running %d-fold CV (%s)..." % (cv_folds, scoring))
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv_folds, scoring=scoring)
    print("CV %s: mean=%.4f std=%.4f" % (scoring, cv_scores.mean(), cv_scores.std()))

    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(classification_report(y_test, pred))

    os.makedirs(os.path.dirname(cfg["train"]["model_path"]), exist_ok=True)
    joblib.dump(pipe, cfg["train"]["model_path"])
    # keep the vectorizer path for back-compat with predict.py
    joblib.dump(pipe.named_steps["tfidf"], cfg["train"]["vectorizer_path"])
    print("saved pipeline")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    main(args.config)
