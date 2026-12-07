from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.catalog import load_demo_sats
from src.engine import GroundStation, run_conjunction_link_analysis

RiskFilter = Literal["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

app = FastAPI(
    title="OrbitSync-CARA API",
    version="0.2.0",
    description="Orbital propagation, apsis conjunction screening, CARA risk scoring, and multi-station pass prioritization.",
)

DEFAULT_STATIONS = [
    GroundStation(name="Canakkale GS", lat_deg=40.15, lon_deg=26.40, min_elevation_deg=10.0),
    GroundStation(name="Ankara GS", lat_deg=39.93, lon_deg=32.85, min_elevation_deg=10.0),
]


class WindowItem(BaseModel):
    sat_idx: int
    station_name: str
    aos_min: int
    los_min: int
    duration_min: int
    peak_elevation_deg: float
    closest_approach_km: float
    tca_min: int
    priority_score: float
    collision_probability: float
    risk_level: str
    is_pre_tca_critical: bool


class WindowsResponse(BaseModel):
    summary: dict[str, object]
    filtered_windows: int
    windows: list[WindowItem]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "OrbitSync-CARA"}


@app.get("/stations")
def list_stations() -> list[dict[str, object]]:
    return [asdict(st) for st in DEFAULT_STATIONS]


@app.get("/windows", response_model=WindowsResponse)
def get_windows(
    synthetic_count: int = Query(default=150, ge=2, le=1000),
    steps: int = Query(default=720, ge=10, le=2880),
    margin_km: float = Query(default=25.0, ge=0.0, le=500.0),
    top_n: int = Query(default=25, ge=1, le=200),
    risk_level: RiskFilter = Query(default="ALL"),
    station_name: str | None = Query(default=None),
) -> WindowsResponse:
    sats = load_demo_sats(synthetic_count=synthetic_count)
    selected_stations = DEFAULT_STATIONS

    if station_name is not None:
        selected_stations = [s for s in DEFAULT_STATIONS if s.name.lower() == station_name.strip().lower()]
        if not selected_stations:
            valid_names = [s.name for s in DEFAULT_STATIONS]
            raise HTTPException(
                status_code=404,
                detail=f"Unknown station '{station_name}'. Available stations: {valid_names}",
            )

    summary, windows = run_conjunction_link_analysis(
        sats=sats,
        stations=selected_stations,
        steps=steps,
        margin_km=margin_km,
    )

    filtered = windows
    if risk_level != "ALL":
        filtered = [w for w in filtered if w.risk_level == risk_level]

    items = [
        WindowItem(
            **asdict(w),
            is_pre_tca_critical=w.is_pre_tca_critical,
        )
        for w in filtered[:top_n]
    ]

    return WindowsResponse(
        summary=summary,
        filtered_windows=len(filtered),
        windows=items,
    )
