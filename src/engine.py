from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import numpy as np
from sgp4.api import Satrec, SatrecArray, jday

MU_EARTH_KM3_S2 = 398600.4418
R_EARTH_KM = 6378.137
MAX_SINGLE_PASS_MIN = 59


@dataclass
class GroundStation:
    name: str
    lat_deg: float
    lon_deg: float
    min_elevation_deg: float = 10.0

    def __post_init__(self) -> None:
        if not (-90.0 <= self.lat_deg <= 90.0):
            raise ValueError("lat_deg must be between -90 and 90")
        if not (-180.0 <= self.lon_deg <= 180.0):
            raise ValueError("lon_deg must be between -180 and 180")
        if not (0.0 <= self.min_elevation_deg < 90.0):
            raise ValueError("min_elevation_deg must be in [0, 90)")


@dataclass
class ConjunctionEvent:
    sat_i: int
    sat_j: int
    tca_min: int
    tca_utc: str
    miss_distance_km: float
    collision_probability: float
    risk_level: str


@dataclass
class LinkWindow:
    sat_idx: int
    station_name: str
    aos_min: int
    los_min: int
    duration_min: int
    peak_elevation_deg: float
    closest_approach_km: float
    tca_min: int
    priority_score: float
    collision_probability: float = 0.0
    risk_level: str = "LOW"
    closest_sat_idx: int = -1
    aos_utc: str = ""
    los_utc: str = ""
    tca_utc: str = ""
    has_station_conflict: bool = False

    @property
    def is_pre_tca_critical(self) -> bool:
        return self.closest_approach_km < 500.0 and self.tca_min >= 0 and self.los_min < self.tca_min


def estimate_collision_probability(
    miss_distance_km: float,
    combined_radius_km: float = 0.02,
    sigma_km: float = 1.5,
) -> float:
    """
    2D dairesel kesit (hard-body radius R) ve izotropik pozisyon belirsizligi (sigma)
    varsayimiyla yaklasik carpisma olasiligi (Pc) hesaplar.
    """
    d = max(0.0, float(miss_distance_km))
    r_hb = max(1e-6, float(combined_radius_km))
    sig = max(1e-3, float(sigma_km))
    var = sig**2
    pc = (r_hb**2 / (2.0 * var)) * math.exp(-(d**2) / (2.0 * var))
    return float(min(1.0, max(0.0, pc)))


def classify_risk_level(pc: float, miss_distance_km: float) -> str:
    if pc >= 1e-4 or miss_distance_km < 5.0:
        return "CRITICAL"
    if pc >= 1e-5 or miss_distance_km < 25.0:
        return "HIGH"
    if pc >= 1e-7 or miss_distance_km < 100.0:
        return "MEDIUM"
    return "LOW"


def compute_apogee_perigee_km(satrec: Satrec) -> tuple[float, float]:
    n_rad_s = satrec.no_kozai / 60.0
    if n_rad_s <= 0.0:
        raise ValueError("Invalid mean motion in Satrec")
    a_km = (MU_EARTH_KM3_S2 / (n_rad_s**2)) ** (1.0 / 3.0)
    rp_km = a_km * (1.0 - satrec.ecco)
    ra_km = a_km * (1.0 + satrec.ecco)
    return float(rp_km), float(ra_km)


def filter_apsis_pairs(
    sats: list[Satrec],
    margin_km: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    if margin_km < 0.0:
        raise ValueError("margin_km must be non-negative")
    n_sat = len(sats)
    if n_sat < 2:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    rp = np.empty(n_sat, dtype=np.float64)
    ra = np.empty(n_sat, dtype=np.float64)
    for idx, sat in enumerate(sats):
        rp[idx], ra[idx] = compute_apogee_perigee_km(sat)

    idx_i, idx_j = np.triu_indices(n_sat, k=1)
    overlap = (ra[idx_i] + margin_km >= rp[idx_j]) & (ra[idx_j] + margin_km >= rp[idx_i])
    return idx_i[overlap].astype(np.int32), idx_j[overlap].astype(np.int32)


def propagate_sats(
    sats: list[Satrec],
    start_dt: datetime,
    steps: int = 1440,
    step_seconds: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if step_seconds <= 0.0:
        raise ValueError("step_seconds must be positive")

    jd0, fr0 = jday(
        start_dt.year,
        start_dt.month,
        start_dt.day,
        start_dt.hour,
        start_dt.minute,
        start_dt.second + start_dt.microsecond / 1e6,
    )
    jd_arr = np.full(steps, jd0, dtype=np.float64)
    fr_arr = fr0 + (np.arange(steps, dtype=np.float64) * step_seconds) / 86400.0

    if not sats:
        return np.empty((0, steps, 3), dtype=np.float64), jd_arr + fr_arr

    sat_array = SatrecArray(sats)
    err, r, _v = sat_array.sgp4(jd_arr, fr_arr)
    r_arr = np.asarray(r, dtype=np.float64)
    err_arr = np.asarray(err)

    invalid = ~np.isfinite(r_arr).all(axis=2)
    if err_arr.shape == r_arr.shape[:2]:
        invalid = invalid | (err_arr != 0)
    r_arr[invalid] = np.nan
    return r_arr, jd_arr + fr_arr


def compute_closest_approaches(
    r_arr: np.ndarray,
    cand_i: np.ndarray,
    cand_j: np.ndarray,
    n_sat: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(cand_i) == 0 or n_sat == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.full(n_sat, 999999.0, dtype=np.float64),
            np.full(n_sat, -1, dtype=np.int64),
            np.full(n_sat, -1, dtype=np.int64),
        )

    diff_vec = r_arr[cand_i] - r_arr[cand_j]
    valid_step = np.isfinite(diff_vec).all(axis=2)
    dists = np.where(valid_step, np.linalg.norm(diff_vec, axis=2), np.inf)

    min_dists = np.min(dists, axis=1)
    min_steps = np.argmin(dists, axis=1)

    best_min_dist = np.full(n_sat, 999999.0, dtype=np.float64)
    best_tca_step = np.full(n_sat, -1, dtype=np.int64)
    best_partner = np.full(n_sat, -1, dtype=np.int64)

    for idx in range(len(cand_i)):
        d = float(min_dists[idx])
        if not math.isfinite(d):
            continue
        i = int(cand_i[idx])
        j = int(cand_j[idx])
        st = int(min_steps[idx])
        if d < best_min_dist[i]:
            best_min_dist[i], best_tca_step[i], best_partner[i] = d, st, j
        if d < best_min_dist[j]:
            best_min_dist[j], best_tca_step[j], best_partner[j] = d, st, i

    min_dists = np.where(np.isfinite(min_dists), min_dists, 999999.0)
    min_steps = np.where(np.isfinite(np.min(dists, axis=1)), min_steps, -1)
    return min_dists, min_steps, best_min_dist, best_tca_step, best_partner


def build_conjunction_events(
    cand_i: np.ndarray,
    cand_j: np.ndarray,
    min_dists: np.ndarray,
    min_steps: np.ndarray,
    start_dt: datetime,
    step_seconds: float = 60.0,
    max_distance_km: float = 500.0,
    limit: int = 100,
) -> list[ConjunctionEvent]:
    epoch = start_dt if start_dt.tzinfo else start_dt.replace(tzinfo=timezone.utc)
    events: list[ConjunctionEvent] = []
    for idx in range(len(cand_i)):
        d = float(min_dists[idx])
        st = int(min_steps[idx])
        if st < 0 or d > max_distance_km:
            continue
        pc = estimate_collision_probability(d)
        risk = classify_risk_level(pc, d)
        tca_dt = epoch + timedelta(seconds=st * step_seconds)
        events.append(
            ConjunctionEvent(
                sat_i=int(cand_i[idx]),
                sat_j=int(cand_j[idx]),
                tca_min=st,
                tca_utc=tca_dt.strftime("%Y-%m-%d %H:%M UTC"),
                miss_distance_km=d,
                collision_probability=pc,
                risk_level=risk,
            )
        )
    events.sort(key=lambda e: (-e.collision_probability, e.miss_distance_km))
    return events[:limit]


def _annotate_station_conflicts(windows: list[LinkWindow]) -> None:
    by_station: dict[str, list[LinkWindow]] = {}
    for w in windows:
        by_station.setdefault(w.station_name, []).append(w)

    for st_windows in by_station.values():
        n = len(st_windows)
        for i in range(n):
            a = st_windows[i]
            for j in range(i + 1, n):
                b = st_windows[j]
                if max(a.aos_min, b.aos_min) <= min(a.los_min, b.los_min):
                    a.has_station_conflict = True
                    b.has_station_conflict = True


def compute_station_windows(
    r_arr: np.ndarray,
    jd_mid: np.ndarray,
    station: GroundStation,
    best_min_dist: np.ndarray,
    best_tca_step: np.ndarray,
    best_partner: np.ndarray | None = None,
    start_dt: datetime | None = None,
    step_seconds: float = 60.0,
) -> list[LinkWindow]:
    n_sat, steps, _ = r_arr.shape
    if n_sat == 0 or steps == 0:
        return []

    epoch = (
        start_dt.astimezone(timezone.utc)
        if (start_dt is not None and start_dt.tzinfo is not None)
        else (start_dt or datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc))
    )

    lat_rad = math.radians(station.lat_deg)
    lon_rad = math.radians(station.lon_deg)

    up_ecef = np.array(
        [
            math.cos(lat_rad) * math.cos(lon_rad),
            math.cos(lat_rad) * math.sin(lon_rad),
            math.sin(lat_rad),
        ],
        dtype=np.float64,
    )

    gmst_rad = np.radians((280.46061837 + 360.98564736629 * (jd_mid - 2451545.0)) % 360.0)
    cos_g = np.cos(gmst_rad)
    sin_g = np.sin(gmst_rad)

    up_eci = np.column_stack(
        [
            cos_g * up_ecef[0] - sin_g * up_ecef[1],
            sin_g * up_ecef[0] + cos_g * up_ecef[1],
            np.full(steps, up_ecef[2], dtype=np.float64),
        ]
    )
    r_gs_eci = R_EARTH_KM * up_eci

    windows: list[LinkWindow] = []
    for sat_idx in range(n_sat):
        r_sat = r_arr[sat_idx]
        r_sat_norm = np.linalg.norm(r_sat, axis=1)
        valid_pos = np.isfinite(r_sat).all(axis=1) & np.isfinite(r_sat_norm) & (r_sat_norm > R_EARTH_KM)
        if not np.any(valid_pos):
            continue

        rho = r_sat - r_gs_eci
        rho_norm = np.linalg.norm(rho, axis=1)
        safe_norm = np.where(rho_norm > 1e-6, rho_norm, 1e-6)
        dot_up = np.sum(rho * up_eci, axis=1)
        sin_el = np.clip(dot_up / safe_norm, -1.0, 1.0)
        el_deg = np.degrees(np.arcsin(sin_el))

        horizon_km = np.sqrt(np.maximum(0.0, r_sat_norm**2 - R_EARTH_KM**2))
        vis = (
            valid_pos
            & (dot_up > 0.0)
            & (el_deg >= station.min_elevation_deg)
            & (rho_norm <= horizon_km)
        )
        if not np.any(vis):
            continue

        padded = np.concatenate(([False], vis, [False]))
        diffs = np.diff(padded.astype(int))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0] - 1

        closest_km = float(best_min_dist[sat_idx])
        tca_step = int(best_tca_step[sat_idx])
        partner_idx = int(best_partner[sat_idx]) if best_partner is not None else -1
        pc = estimate_collision_probability(closest_km)
        risk = classify_risk_level(pc, closest_km)
        risk_bonus = max(0.0, (500.0 - closest_km) / 5.0)
        tca_str = (
            (epoch + timedelta(seconds=tca_step * step_seconds)).strftime("%Y-%m-%d %H:%M UTC")
            if tca_step >= 0
            else "N/A"
        )

        for s_step, e_step in zip(starts, ends):
            s_i = int(s_step)
            e_i = int(e_step)
            duration_min = e_i - s_i + 1
            if duration_min < 1 or duration_min > MAX_SINGLE_PASS_MIN:
                continue

            peak_el = float(np.nanmax(el_deg[s_i : e_i + 1]))
            pre_tca_bonus = 25.0 if (risk_bonus > 0.0 and tca_step >= 0 and e_i < tca_step) else 0.0
            score = peak_el + (duration_min * 0.5) + risk_bonus + pre_tca_bonus

            aos_str = (epoch + timedelta(seconds=s_i * step_seconds)).strftime("%Y-%m-%d %H:%M UTC")
            los_str = (epoch + timedelta(seconds=e_i * step_seconds)).strftime("%Y-%m-%d %H:%M UTC")

            windows.append(
                LinkWindow(
                    sat_idx=sat_idx,
                    station_name=station.name,
                    aos_min=s_i,
                    los_min=e_i,
                    duration_min=duration_min,
                    peak_elevation_deg=peak_el,
                    closest_approach_km=closest_km,
                    tca_min=tca_step,
                    priority_score=score,
                    collision_probability=pc,
                    risk_level=risk,
                    closest_sat_idx=partner_idx,
                    aos_utc=aos_str,
                    los_utc=los_str,
                    tca_utc=tca_str,
                )
            )

    return windows


def compute_prioritized_windows(
    r_arr: np.ndarray,
    jd_mid: np.ndarray,
    stations: GroundStation | list[GroundStation],
    best_min_dist: np.ndarray,
    best_tca_step: np.ndarray,
    best_partner: np.ndarray | None = None,
    start_dt: datetime | None = None,
    step_seconds: float = 60.0,
) -> list[LinkWindow]:
    station_list = [stations] if isinstance(stations, GroundStation) else list(stations)
    all_windows: list[LinkWindow] = []
    for st in station_list:
        all_windows.extend(
            compute_station_windows(
                r_arr,
                jd_mid,
                st,
                best_min_dist,
                best_tca_step,
                best_partner,
                start_dt=start_dt,
                step_seconds=step_seconds,
            )
        )
    _annotate_station_conflicts(all_windows)
    all_windows.sort(key=lambda w: w.priority_score, reverse=True)
    return all_windows


def run_conjunction_link_analysis(
    sats: list[Satrec],
    stations: list[GroundStation],
    start_dt: datetime | None = None,
    steps: int = 1440,
    step_seconds: float = 60.0,
    margin_km: float = 25.0,
) -> tuple[dict[str, object], list[LinkWindow], list[ConjunctionEvent]]:
    epoch = (
        start_dt.astimezone(timezone.utc)
        if (start_dt is not None and start_dt.tzinfo is not None)
        else (start_dt or datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc))
    )
    n_sat = len(sats)
    total_pairs = n_sat * (n_sat - 1) // 2

    t0 = time.perf_counter()
    cand_i, cand_j = filter_apsis_pairs(sats, margin_km=margin_km)
    dt_filter = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    r_arr, jd_mid = propagate_sats(sats, start_dt=epoch, steps=steps, step_seconds=step_seconds)
    dt_prop = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    min_dists, min_steps, best_min_dist, best_tca_step, best_partner = compute_closest_approaches(
        r_arr, cand_i, cand_j, n_sat
    )
    dt_close = (time.perf_counter() - t2) * 1000.0

    conjunctions = build_conjunction_events(
        cand_i=cand_i,
        cand_j=cand_j,
        min_dists=min_dists,
        min_steps=min_steps,
        start_dt=epoch,
        step_seconds=step_seconds,
    )

    windows = compute_prioritized_windows(
        r_arr,
        jd_mid,
        stations,
        best_min_dist,
        best_tca_step,
        best_partner,
        start_dt=epoch,
        step_seconds=step_seconds,
    )

    risk_counts: dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for w in windows:
        risk_counts[w.risk_level] = risk_counts.get(w.risk_level, 0) + 1

    summary: dict[str, object] = {
        "epoch_utc": epoch.strftime("%Y-%m-%d %H:%M UTC"),
        "sat_count": n_sat,
        "total_pairs": total_pairs,
        "apsis_candidate_pairs": int(len(cand_i)),
        "conjunction_events_500km": len(conjunctions),
        "filter_ms": round(dt_filter, 2),
        "propagate_ms": round(dt_prop, 2),
        "closest_ms": round(dt_close, 2),
        "stations": [s.name for s in stations],
        "total_windows": len(windows),
        "pre_tca_critical_windows": sum(1 for w in windows if w.is_pre_tca_critical),
        "conflicting_windows": sum(1 for w in windows if w.has_station_conflict),
        "risk_breakdown": risk_counts,
    }
    return summary, windows, conjunctions
