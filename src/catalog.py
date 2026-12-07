from __future__ import annotations

import math
from datetime import datetime, timezone
from sgp4.api import Satrec, WGS72, jday

MU_EARTH_KM3_S2 = 398600.4418
DEFAULT_EPOCH = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)


def _epoch_days_since_1950(dt: datetime) -> float:
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    jd, fr = jday(
        utc_dt.year,
        utc_dt.month,
        utc_dt.day,
        utc_dt.hour,
        utc_dt.minute,
        utc_dt.second + utc_dt.microsecond / 1e6,
    )
    # SGP4 epoch: days since 1949 Dec 31 00:00 UT (JD 2433281.5)
    return float((jd + fr) - 2433281.5)


def _make_synthetic_sat(
    idx: int,
    alt_km: float = 550.0,
    inc_deg: float = 53.0,
    raan_deg: float = 0.0,
    argp_deg: float = 0.0,
    m0_deg: float = 0.0,
    ecc: float = 0.0005,
    epoch_days: float | None = None,
) -> Satrec:
    a_km = 6378.137 + alt_km
    n_rad_s = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))
    ndot_rev_day2 = 1e-6 * ((idx % 5) + 1)
    ep_days = _epoch_days_since_1950(DEFAULT_EPOCH) if epoch_days is None else epoch_days

    sat = Satrec()
    sat.sgp4init(
        WGS72,
        "i",
        90000 + idx,
        ep_days,
        ndot_rev_day2,
        0.0,
        1e-5,
        ecc,
        math.radians(argp_deg),
        math.radians(inc_deg),
        math.radians(m0_deg),
        n_rad_s,
        math.radians(raan_deg),
    )
    return sat


def load_demo_sats(synthetic_count: int = 300) -> list[Satrec]:
    ep_days = _epoch_days_since_1950(DEFAULT_EPOCH)
    sats: list[Satrec] = [
        _make_synthetic_sat(0, alt_km=540.0, inc_deg=51.6, raan_deg=15.0, m0_deg=10.0, epoch_days=ep_days),
        _make_synthetic_sat(1, alt_km=560.0, inc_deg=53.2, raan_deg=45.0, m0_deg=80.0, epoch_days=ep_days),
    ]
    for i in range(synthetic_count):
        alt = 480.0 + ((i * 37) % 320)
        inc = 42.0 + ((i * 13) % 55)
        raan = (i * 53.0) % 360.0
        argp = (i * 29.0) % 360.0
        m0 = (i * 89.0) % 360.0
        ecc = 0.0002 + ((i % 10) * 0.0002)
        sats.append(
            _make_synthetic_sat(
                idx=2 + i,
                alt_km=alt,
                inc_deg=inc,
                raan_deg=raan,
                argp_deg=argp,
                m0_deg=m0,
                ecc=ecc,
                epoch_days=ep_days,
            )
        )
    return sats


def parse_tle_catalog(tle_text: str) -> list[Satrec]:
    """
    2 satirlik (Line 1 + Line 2) veya 3 satirlik (Name + Line 1 + Line 2)
    TLE metinlerinden Satrec listesi uretir.
    """
    lines = [ln.strip() for ln in tle_text.splitlines() if ln.strip()]
    sats: list[Satrec] = []
    idx = 0

    while idx < len(lines):
        if lines[idx].startswith("1 ") and idx + 1 < len(lines) and lines[idx + 1].startswith("2 "):
            line1, line2 = lines[idx], lines[idx + 1]
            sats.append(Satrec.twoline2rv(line1, line2))
            idx += 2
        elif (
            idx + 2 < len(lines)
            and lines[idx + 1].startswith("1 ")
            and lines[idx + 2].startswith("2 ")
        ):
            line1, line2 = lines[idx + 1], lines[idx + 2]
            sats.append(Satrec.twoline2rv(line1, line2))
            idx += 3
        else:
            raise ValueError(f"Malformed TLE block near line {idx + 1}: '{lines[idx]}'")

    if not sats:
        raise ValueError("No valid TLE entries found")
    return sats
