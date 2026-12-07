from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from fastapi import FastAPI

from src.catalog import load_demo_sats
from src.engine import (
    GroundStation,
    compute_closest_approaches,
    compute_prioritized_windows,
    filter_apsis_pairs,
    propagate_sats,
)

app = FastAPI(title="OrbitSync-CARA API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/windows")
def get_windows(
    synthetic_count: int = 100,
    steps: int = 720,
    top_n: int = 20,
) -> dict:
    sats = load_demo_sats(synthetic_count=synthetic_count)
    n_sat = len(sats)
    cand_i, cand_j = filter_apsis_pairs(sats, margin_km=25.0)

    start_dt = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
    r_arr, jd_mid = propagate_sats(sats, start_dt=start_dt, steps=steps, step_seconds=60.0)
    _min_d, _min_s, best_min_dist, best_tca_step = compute_closest_approaches(
        r_arr, cand_i, cand_j, n_sat
    )

    stations = [
        GroundStation(name="Canakkale GS", lat_deg=40.15, lon_deg=26.40, min_elevation_deg=10.0),
        GroundStation(name="Ankara GS", lat_deg=39.93, lon_deg=32.85, min_elevation_deg=10.0),
    ]
    windows = compute_prioritized_windows(r_arr, jd_mid, stations, best_min_dist, best_tca_step)

    return {
        "sat_count": n_sat,
        "candidate_pairs": int(len(cand_i)),
        "total_windows": len(windows),
        "windows": [asdict(w) for w in windows[:top_n]],
    }
