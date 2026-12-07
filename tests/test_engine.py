from __future__ import annotations

from datetime import datetime, timezone

from src.catalog import load_demo_sats
from src.engine import (
    GroundStation,
    classify_risk_level,
    compute_closest_approaches,
    compute_prioritized_windows,
    estimate_collision_probability,
    filter_apsis_pairs,
    propagate_sats,
)
from src.exporter import export_report_json


def test_apsis_filter_reduces_pairs() -> None:
    sats = load_demo_sats(synthetic_count=50)
    total_pairs = len(sats) * (len(sats) - 1) // 2
    cand_i, cand_j = filter_apsis_pairs(sats, margin_km=25.0)

    assert len(cand_i) == len(cand_j)
    assert len(cand_i) < total_pairs


def test_propagation_and_windows_pipeline() -> None:
    sats = load_demo_sats(synthetic_count=20)
    start_dt = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
    r_arr, jd_mid = propagate_sats(sats, start_dt=start_dt, steps=120, step_seconds=60.0)

    assert r_arr.shape == (len(sats), 120, 3)
    assert jd_mid.shape == (120,)

    cand_i, cand_j = filter_apsis_pairs(sats, margin_km=25.0)
    _min_d, _min_s, best_min_dist, best_tca_step, best_partner = compute_closest_approaches(
        r_arr, cand_i, cand_j, len(sats)
    )

    assert best_min_dist.shape == (len(sats),)
    assert best_tca_step.shape == (len(sats),)
    assert best_partner.shape == (len(sats),)

    station = GroundStation(name="Test GS", lat_deg=40.15, lon_deg=26.40, min_elevation_deg=10.0)
    windows = compute_prioritized_windows(
        r_arr, jd_mid, station, best_min_dist, best_tca_step, best_partner
    )

    scores = [w.priority_score for w in windows]
    assert scores == sorted(scores, reverse=True)


def test_multi_station_and_json_export(tmp_path) -> None:
    sats = load_demo_sats(synthetic_count=15)
    start_dt = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
    r_arr, jd_mid = propagate_sats(sats, start_dt=start_dt, steps=180, step_seconds=60.0)
    cand_i, cand_j = filter_apsis_pairs(sats, margin_km=25.0)
    _min_d, _min_s, best_min_dist, best_tca_step, best_partner = compute_closest_approaches(
        r_arr, cand_i, cand_j, len(sats)
    )

    stations = [
        GroundStation(name="GS-1", lat_deg=40.15, lon_deg=26.40, min_elevation_deg=10.0),
        GroundStation(name="GS-2", lat_deg=39.93, lon_deg=32.85, min_elevation_deg=10.0),
    ]
    windows = compute_prioritized_windows(
        r_arr, jd_mid, stations, best_min_dist, best_tca_step, best_partner
    )
    out_file = export_report_json(tmp_path / "report.json", {"count": len(sats)}, windows, top_n=10)

    assert out_file.exists()


def test_collision_probability_and_risk_classification() -> None:
    pc_close = estimate_collision_probability(0.5)
    pc_far = estimate_collision_probability(200.0)

    assert 0.0 <= pc_far < pc_close <= 1.0
    assert classify_risk_level(1e-3, 1.0) == "CRITICAL"
    assert classify_risk_level(0.0, 999.0) == "LOW"
