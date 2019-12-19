"""Flask app for the book genre classifier."""

import os

from flask import Flask, render_template, request, jsonify

from src.config import load_config
from src.predict import GenrePredictor

app = Flask(__name__)

CFG_PATH = os.environ.get("APP_CONFIG", "configs/default.yaml")
cfg = load_config(CFG_PATH)

# load model lazily on first request to keep boot fast in dev
_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        mp = cfg["train"]["model_path"]
        vp = cfg["train"]["vectorizer_path"]
        if not os.path.exists(mp) or not os.path.exists(vp):
            raise RuntimeError(
                "model artifacts not found. run: python -m src.train --config %s" % CFG_PATH
            )
        _predictor = GenrePredictor(mp, vp)
    return _predictor


@app.route("/", methods=["GET"])
def home():
    return render_template("form.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    text = payload.get("description", "")
    if not text:
        return jsonify({"error": "description is required"}), 400
    label = get_predictor().predict(text)
    return jsonify({"genre": str(label)})


@app.route("/predict_form", methods=["POST"])
def predict_form():
    text = request.form.get("description", "")
    label = None
    if text:
        label = get_predictor().predict(text)
    return render_template("form.html", prediction=label)


if __name__ == "__main__":
    app.run(
        host=cfg["app"].get("host", "0.0.0.0"),
        port=int(cfg["app"].get("port", 5000)),
        debug=bool(cfg["app"].get("debug", False)),
    )
