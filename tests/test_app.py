"""Smoke tests for the flask app routes."""

import json

import pytest

from app import app as flask_app


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


def test_home_renders(client):
    r = client.get("/")
    assert r.status_code == 200
    # form template should at least mention "genre" somewhere
    assert b"genre" in r.data.lower()


def test_predict_requires_description(client):
    r = client.post("/predict", data=json.dumps({}), content_type="application/json")
    assert r.status_code == 400
    assert "error" in r.get_json()
