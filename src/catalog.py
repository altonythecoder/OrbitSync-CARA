from __future__ import annotations

import math
from sgp4.api import Satrec, WGS72

MU_EARTH_KM3_S2 = 398600.4418


def _make_synthetic_sat(
    idx: int,
    alt_km: float = 550.0,
    inc_deg: float = 53.0,
    raan_deg: float = 0.0,
    argp_deg: float = 0.0,
    m0_deg: float = 0.0,
    ecc: float = 0.0005,
) -> Satrec:
    a_km = 6378.137 + alt_km
    n_rad_s = math.sqrt(MU_EARTH_KM3_S2 / (a_km**3))
    n_rev_day = n_rad_s * 86400.0 / (2.0 * math.pi)
    ndot_rev_day2 = 1e-6 * ((idx % 5) + 1)

    sat = Satrec()
    sat.sgp4init(
        WGS72,
        "i",
        90000 + idx,
        27000.0 + (idx % 30) * 0.1,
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
    _ = n_rev_day
    return sat


def load_demo_sats(synthetic_count: int = 300) -> list[Satrec]:
    sats: list[Satrec] = [
        _make_synthetic_sat(0, alt_km=540.0, inc_deg=51.6, raan_deg=15.0, m0_deg=10.0),
        _make_synthetic_sat(1, alt_km=560.0, inc_deg=53.2, raan_deg=45.0, m0_deg=80.0),
    ]
    for i in range(synthetic_count):
        alt = 480.0 + ((i * 37) % 320)
        inc = 42.0 + ((i * 13) % 55)
        raan = (i * 29.0) % 360.0
        argp = (i * 17.0) % 360.0
        m0 = (i * 43.0) % 360.0
        ecc = 0.0002 + ((i % 10) * 0.0003)
        sats.append(
            _make_synthetic_sat(
                idx=2 + i,
                alt_km=alt,
                inc_deg=inc,
                raan_deg=raan,
                argp_deg=argp,
                m0_deg=m0,
                ecc=ecc,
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
