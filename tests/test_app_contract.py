"""Contract tests for the FastAPI recipe retrieval web service.

Guards the HTTP interface consumed by ``ui/static/index.html`` without requiring
GPU weights or the 2M recipe index.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

REQUIRED_KEYS = {"rank", "recipe_name", "ingredients", "instructions", "score"}


def _fake_image() -> dict[str, tuple[str, bytes, str]]:
    return {"image": ("test.jpg", b"\xff\xd8\xff\xe0", "image/jpeg")}


def test_app_imports() -> None:
    assert isinstance(app, FastAPI)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_index_serves_html() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Dish to Recipe" in response.text


def test_retrieve_endpoint_exists() -> None:
    response = client.post("/retrieve", files=_fake_image())
    assert response.status_code == 200


def test_retrieve_requires_image() -> None:
    response = client.post("/retrieve")
    assert response.status_code == 422


def test_retrieve_rejects_empty_file() -> None:
    response = client.post("/retrieve", files={"image": ("empty.jpg", b"", "image/jpeg")})
    assert response.status_code == 400


def test_retrieve_returns_ranked_schema() -> None:
    payload = client.post("/retrieve", files=_fake_image()).json()
    assert isinstance(payload, list) and len(payload) >= 1
    for expected_rank, item in enumerate(payload, start=1):
        assert REQUIRED_KEYS <= item.keys()
        assert item["rank"] == expected_rank
        assert isinstance(item["ingredients"], list)
        assert isinstance(item["score"], (int, float))
