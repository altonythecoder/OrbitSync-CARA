from __future__ import annotations

from pathlib import Path
from sgp4.api import Satrec, WGS72

SAMPLE_TLE = """ISS (ZARYA)
1 25544U 98067A   26340.50000000  .00016717  00000-0  10270-3 0  9005
2 25544  51.6400 200.0000 0007000 120.0000 240.0000 15.50000000400001
STARLINK-1007
1 44713U 19074A   26340.50000000  .00001500  00000-0  11000-3 0  9991
2 44713  53.0500 205.0000 0001500  90.0000 270.0000 15.06400000300002
"""


def _fix_checksum(line: str) -> str:
    total = sum(int(ch) for ch in line[:68] if ch.isdigit()) + line[:68].count("-")
    return f"{line[:68]}{total % 10}"


def parse_tle_records(tle_text: str) -> list[tuple[str, Satrec]]:
    """2 veya 3 satirlik TLE metninden (uydu_adi, Satrec) listesi dondurur."""
    lines = [line.strip() for line in tle_text.strip().splitlines() if line.strip()]
    records: list[tuple[str, Satrec]] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            name = f"SAT-{lines[i][2:7].strip()}"
            records.append((name, Satrec.twoline2rv(lines[i], lines[i + 1], WGS72)))
            i += 2
        elif (
            i + 2 < len(lines)
            and not lines[i].startswith("1 ")
            and lines[i + 1].startswith("1 ")
            and lines[i + 2].startswith("2 ")
        ):
            name = lines[i]
            records.append((name, Satrec.twoline2rv(lines[i + 1], lines[i + 2], WGS72)))
            i += 3
        else:
            i += 1
    return records


def load_demo_sats(synthetic_count: int = 300, tle_file: str | Path | None = None) -> list[Satrec]:
    if tle_file is not None:
        path = Path(tle_file)
        if path.exists():
            parsed = parse_tle_records(path.read_text(encoding="utf-8"))
            if parsed:
                return [sat for _name, sat in parsed]

    sats: list[Satrec] = [sat for _name, sat in parse_tle_records(SAMPLE_TLE)]

    for k in range(synthetic_count):
        norad = f"{70000 + k:05d}"
        inc = 40.0 + (k % 50) * 1.0
        raan = (k * 17.3) % 360.0
        ecc_str = f"{500 + (k % 20) * 100:07d}"
        argp = (k * 23.1) % 360.0
        ma = (k * 31.7) % 360.0
        mm = 1.0 + (k % 15) * 1.0
        l1 = _fix_checksum(f"1 {norad}U 26001A   26340.50000000  .00001000  00000-0  10000-3 0  9000")
        l2 = _fix_checksum(f"2 {norad} {inc:8.4f} {raan:8.4f} {ecc_str} {argp:8.4f} {ma:8.4f} {mm:11.8f}00001")
        sats.append(Satrec.twoline2rv(l1, l2, WGS72))

    return sats
