from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app
from src.catalog import load_demo_sats

client = TestClient(app)


def test_health_and_stations() -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_stations = client.get("/stations")
    assert r_stations.status_code == 200
    names = [s["name"] for s in r_stations.json()]
    assert "Canakkale GS" in names
    assert "Ankara GS" in names


def test_windows_endpoint_filters_and_404() -> None:
    expected_count = len(load_demo_sats(synthetic_count=30))
    res = client.get("/windows?synthetic_count=30&steps=180&top_n=10&station_name=Canakkale%20GS")
    assert res.status_code == 200
    body = res.json()
    assert body["summary"]["sat_count"] == expected_count
    assert all(w["station_name"] == "Canakkale GS" for w in body["windows"])

    bad = client.get("/windows?station_name=NonExistentGS")
    assert bad.status_code == 404
