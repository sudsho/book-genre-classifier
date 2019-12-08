"""Train the book genre classifier."""

import argparse
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.preprocess import clean_text
from src.vectorize import make_vectorizer
from src.model import make_model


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

    vec = make_vectorizer(cfg["vectorizer"])
    model = make_model(cfg["model"])

    Xtr = vec.fit_transform(X_train)
    model.fit(Xtr, y_train)

    Xte = vec.transform(X_test)
    pred = model.predict(Xte)

    from sklearn.metrics import classification_report
    print(classification_report(y_test, pred))

    os.makedirs(os.path.dirname(cfg["train"]["model_path"]), exist_ok=True)
    joblib.dump(model, cfg["train"]["model_path"])
    joblib.dump(vec, cfg["train"]["vectorizer_path"])
    print("saved model and vectorizer")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    main(args.config)
