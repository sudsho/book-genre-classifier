"""Flask app for the book genre classifier."""

import os

from flask import Flask, render_template, request, jsonify

from src.config import load_config

app = Flask(__name__)

CFG_PATH = os.environ.get("APP_CONFIG", "configs/default.yaml")
cfg = load_config(CFG_PATH)


@app.route("/", methods=["GET"])
def home():
    return render_template("form.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(
        host=cfg["app"].get("host", "0.0.0.0"),
        port=int(cfg["app"].get("port", 5000)),
        debug=bool(cfg["app"].get("debug", False)),
    )
