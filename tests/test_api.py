from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app
from src.catalog import load_demo_sats

client = TestClient(app)

SAMPLE_TLE = """ISS (ZARYA)
1 25544U 98067A   26341.50000000  .00016717  00000-0  10270-3 0  9993
2 25544  51.6400 120.1234 0007417  85.1234 275.0123 15.50123456123456
NOAA 19
1 33591U 09005A   26341.50000000  .00000123  00000-0  91234-4 0  9991
2 33591  99.1200  45.6789 0014567 110.2345 250.1111 14.12345678987654
"""


def test_index_health_and_stations() -> None:
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "OrbitSync-CARA" in r_index.text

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
    assert "conjunctions" in body
    assert all(w["station_name"] == "Canakkale GS" for w in body["windows"])
    if body["windows"]:
        assert "closest_sat_idx" in body["windows"][0]
        assert "aos_utc" in body["windows"][0]
        assert "has_station_conflict" in body["windows"][0]

    bad = client.get("/windows?station_name=NonExistentGS")
    assert bad.status_code == 404


def test_post_analyze_tle_with_extra_station() -> None:
    res = client.post(
        "/analyze-tle",
        json={
            "tle_text": SAMPLE_TLE,
            "steps": 180,
            "top_n": 15,
            "extra_station": {
                "name": "Istanbul GS",
                "lat_deg": 41.01,
                "lon_deg": 28.97,
                "min_elevation_deg": 10.0,
            },
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["summary"]["sat_count"] == 2
    assert "Istanbul GS" in body["summary"]["stations"]
    assert "conjunctions" in body
