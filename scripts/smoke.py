"""Offline smoke for book-genre-classifier.

Trains the TF-IDF + linear model pipeline on the bundled data/books.csv (no
download), saves it, then boots the Flask app in-process and POSTs a sample
book description to /predict, asserting a valid genre comes back. Runs on CPU
with no network.

    python scripts/smoke.py
"""

import os
import sys

# run from the repo root regardless of where this is invoked from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.config import load_config
from src import train


def main():
    cfg = load_config("configs/default.yaml")

    print("[1/3] training TF-IDF + linear model on bundled data/books.csv (no download)")
    # no_cv keeps the smoke fast; train prints a classification report and saves
    # the pipeline + vectorizer to the model paths in the config.
    train.main("configs/default.yaml", no_cv=True)

    print("[2/3] booting Flask app in-process (test client)")
    import app as flask_app

    client = flask_app.app.test_client()
    health = client.get("/health")
    assert health.status_code == 200, health.status_code
    print("      GET /health -> %s %s" % (health.status_code, health.get_json()))

    print("[3/3] POST /predict with a sample book description")
    sample = (
        "A young wizard discovers he has magical powers and is sent to a school "
        "of witchcraft, where he battles a dark sorcerer and uncovers secrets "
        "about his past with the help of loyal friends."
    )
    resp = client.post("/predict", json={"description": sample})
    assert resp.status_code == 200, (resp.status_code, resp.get_data(as_text=True))
    body = resp.get_json()
    genre = body.get("genre")
    assert genre, "no genre in response: %r" % body
    print("      request  = %r" % sample[:60] + "...")
    print("      response = %r" % body)

    print()
    print("SMOKE OK: trained on bundled data, served /predict -> %s" % genre)


if __name__ == "__main__":
    main()
