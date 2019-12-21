"""Train the book genre classifier."""

import argparse
import logging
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def build_pipeline(cfg):
    """Wrap vectorizer + model in a single sklearn Pipeline."""
    return Pipeline([
        ("tfidf", make_vectorizer(cfg["vectorizer"])),
        ("clf", make_model(cfg["model"])),
    ])


def load_dataset(cfg):
    df = pd.read_csv(cfg["data"]["csv_path"])
    log.info("loaded %d rows", len(df))
    df["clean"] = df["description"].apply(clean_text)
    return df["clean"].values, df["genre"].values


def main(config_path, no_cv=False):
    cfg = load_config(config_path)
    X, y = load_dataset(cfg)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        stratify=y,
    )

    pipe = build_pipeline(cfg)

    if not no_cv:
        cv_folds = cfg["train"].get("cv_folds", 5)
        scoring = cfg["train"].get("scoring", "f1_macro")
        log.info("running %d-fold CV (%s)...", cv_folds, scoring)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv_folds, scoring=scoring)
        log.info("CV %s: mean=%.4f std=%.4f", scoring, cv_scores.mean(), cv_scores.std())

    log.info("fitting on full training split...")
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(classification_report(y_test, pred))

    os.makedirs(os.path.dirname(cfg["train"]["model_path"]), exist_ok=True)
    joblib.dump(pipe, cfg["train"]["model_path"])
    joblib.dump(pipe.named_steps["tfidf"], cfg["train"]["vectorizer_path"])
    log.info("saved pipeline to %s", cfg["train"]["model_path"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--no-cv", action="store_true", help="skip cross validation")
    args = p.parse_args()
    main(args.config, no_cv=args.no_cv)
