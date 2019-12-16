"""Evaluate a saved pipeline on the held-out test split."""

import argparse

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.preprocess import clean_text


def main(config_path):
    cfg = load_config(config_path)

    df = pd.read_csv(cfg["data"]["csv_path"])
    df["clean"] = df["description"].apply(clean_text)
    X = df["clean"].values
    y = df["genre"].values

    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        stratify=y,
    )

    pipe = joblib.load(cfg["train"]["model_path"])
    pred = pipe.predict(X_test)

    print(classification_report(y_test, pred))
    print()
    print("confusion matrix:")
    print(confusion_matrix(y_test, pred))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    main(args.config)
