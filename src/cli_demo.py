from __future__ import annotations

from datetime import datetime, timezone

from src.catalog import load_demo_sats
from src.engine import GroundStation, run_conjunction_link_analysis
from src.exporter import export_report_json


def main() -> None:
    sats = load_demo_sats(synthetic_count=300)
    stations = [
        GroundStation(name="Canakkale GS", lat_deg=40.15, lon_deg=26.40, min_elevation_deg=10.0),
        GroundStation(name="Ankara GS", lat_deg=39.93, lon_deg=32.85, min_elevation_deg=10.0),
    ]
    start_dt = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)

    summary, windows, conjunctions = run_conjunction_link_analysis(
        sats=sats,
        stations=stations,
        start_dt=start_dt,
        steps=1440,
        step_seconds=60.0,
        margin_km=25.0,
    )
    out_file = export_report_json("outputs/report.json", summary, windows, top_n=50)

    print(
        f"Uydu: {summary['sat_count']} | Cift: {summary['total_pairs']} -> "
        f"Apsis sonrasi: {summary['apsis_candidate_pairs']} ({summary['filter_ms']} ms)"
    )
    print(
        f"24 saatlik (1440 adim) SGP4: {summary['propagate_ms']} ms | "
        f"Mesafe analizi: {summary['closest_ms']} ms | Conjunction (<500km): {len(conjunctions)}"
    )
    print(f"Toplam iletisim penceresi ({', '.join(s.name for s in stations)}): {summary['total_windows']}")
    print(f"Rapor kaydedildi: {out_file}\n")

    for w in windows[:10]:
        tag = " [TCA ONCESI KRITIK]" if w.is_pre_tca_critical else ""
        conflict = " [CAKISMA]" if w.has_station_conflict else ""
        print(
            f"Skor: {w.priority_score:6.2f} | [{w.station_name:12s}] | Uydu #{w.sat_idx:3d} (Hedef #{w.closest_sat_idx:3d}) | "
            f"AOS: +{w.aos_min:4d} dk -> LOS: +{w.los_min:4d} dk ({w.duration_min:3d} dk) | "
            f"Max El: {w.peak_elevation_deg:5.1f} deg | Min Yaklasma: {w.closest_approach_km:6.1f} km "
            f"(TCA: +{w.tca_min:4d} dk) | Risk: {w.risk_level:6s} (Pc={w.collision_probability:.2e}){tag}{conflict}"
        )


if __name__ == "__main__":
    main()
