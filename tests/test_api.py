"""The FastAPI app (app/main.py), called in-process with TestClient (no real server)."""
import importlib
import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(bundle_path):
    os.environ["MODEL_PATH"] = str(bundle_path)       # main.py loads the bundle on import
    import app.main
    importlib.reload(app.main)                        # pick up MODEL_PATH even if imported before
    yield TestClient(app.main.app)
    del os.environ["MODEL_PATH"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_page_renders(client):
    r = client.get("/")
    assert r.status_code == 200 and "Developer Salary Estimator" in r.text
    assert "OpSys" not in r.text


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["model"] == "LightGBM plain" and "versions" in info


def test_predict_full_profile(client, full_form):
    r = client.post("/predict", json=full_form)
    assert r.status_code == 200
    d = r.json()
    assert d["low"] <= d["salary"] <= d["high"]


@pytest.mark.parametrize("body", [
    {},                                                  # everything skipped
    {"Country_grouped": "Germany", "Age": "", "WorkExp": "5"},   # blank age: crashed in part 3
    {"Age": "", "YearsCode": "", "OrgSize": "", "Country_grouped": ""},
])
def test_blanks_are_fine(client, body):
    assert client.post("/predict", json=body).status_code == 200


@pytest.mark.parametrize("body, word", [
    ({"Age": 200}, "less than or equal to 90"),
    ({"Age": "abc"}, "valid number"),
    ({"Country_grouped": "Atlantis"}, "Atlantis"),
    ({"OrgSize": "42"}, "OrgSize"),
    ({"LanguageHaveWorkedWith": ["Klingon"]}, "Klingon"),
])
def test_bad_input_gets_a_clear_422(client, body, word):
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert word in str(r.json()["detail"])
