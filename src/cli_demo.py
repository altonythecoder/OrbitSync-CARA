from __future__ import annotations

import time
from datetime import datetime, timezone

from src.catalog import load_demo_sats
from src.engine import (
    GroundStation,
    compute_closest_approaches,
    compute_prioritized_windows,
    filter_apsis_pairs,
    propagate_sats,
)
from src.exporter import export_report_json


def main() -> None:
    sats = load_demo_sats(synthetic_count=300)
    n_sat = len(sats)
    total_pairs = n_sat * (n_sat - 1) // 2

    t0 = time.perf_counter()
    cand_i, cand_j = filter_apsis_pairs(sats, margin_km=25.0)
    dt_filter = (time.perf_counter() - t0) * 1000

    start_dt = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
    steps = 1440

    t1 = time.perf_counter()
    r_arr, jd_mid = propagate_sats(sats, start_dt=start_dt, steps=steps, step_seconds=60.0)
    dt_prop = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    _min_dists, _min_steps, best_min_dist, best_tca_step = compute_closest_approaches(
        r_arr, cand_i, cand_j, n_sat
    )
    dt_close = (time.perf_counter() - t2) * 1000

    stations = [
        GroundStation(name="Canakkale GS", lat_deg=40.15, lon_deg=26.40, min_elevation_deg=10.0),
        GroundStation(name="Ankara GS", lat_deg=39.93, lon_deg=32.85, min_elevation_deg=10.0),
    ]
    windows = compute_prioritized_windows(r_arr, jd_mid, stations, best_min_dist, best_tca_step)

    summary = {
        "sat_count": n_sat,
        "total_pairs": total_pairs,
        "apsis_candidate_pairs": int(len(cand_i)),
        "filter_ms": round(dt_filter, 2),
        "propagate_ms": round(dt_prop, 2),
        "closest_ms": round(dt_close, 2),
        "stations": [s.name for s in stations],
        "total_windows": len(windows),
    }
    out_file = export_report_json("outputs/report.json", summary, windows, top_n=50)

    print(f"Uydu: {n_sat} | Cift: {total_pairs} -> Apsis sonrasi: {len(cand_i)} ({dt_filter:.2f} ms)")
    print(f"24 saatlik (1440 adim) SGP4: {dt_prop:.2f} ms | Mesafe analizi: {dt_close:.2f} ms")
    print(f"Toplam iletisim penceresi ({', '.join(s.name for s in stations)}): {len(windows)}")
    print(f"Rapor kaydedildi: {out_file}\n")

    for w in windows[:10]:
        tag = " [TCA ONCESI KRITIK]" if w.is_pre_tca_critical else ""
        print(
            f"Skor: {w.priority_score:6.2f} | [{w.station_name:12s}] | Uydu #{w.sat_idx:3d} | "
            f"AOS: +{w.aos_min:4d} dk -> LOS: +{w.los_min:4d} dk ({w.duration_min:3d} dk) | "
            f"Max El: {w.peak_elevation_deg:5.1f} deg | Min Yaklasma: {w.closest_approach_km:6.1f} km "
            f"(TCA: +{w.tca_min:4d} dk) | Risk: {w.risk_level:6s} (Pc={w.collision_probability:.2e}){tag}"
        )


if __name__ == "__main__":
    main()
