import time
from datetime import datetime, timezone
import numpy as np
from sgp4.api import Satrec, SatrecArray, WGS72, jday

MU_EARTH = 398600.4418
R_EARTH = 6378.137

TLE_TEXT = """ISS (ZARYA)
1 25544U 98067A   26340.50000000  .00016717  00000-0  10270-3 0  9005
2 25544  51.6400 200.0000 0007000 120.0000 240.0000 15.50000000400001
STARLINK-1007
1 44713U 19074A   26340.50000000  .00001500  00000-0  11000-3 0  9991
2 44713  53.0500 205.0000 0001500  90.0000 270.0000 15.06400000300002
"""

def fix_checksum(line: str) -> str:
    total = sum(int(ch) for ch in line[:68] if ch.isdigit()) + line[:68].count("-")
    return f"{line[:68]}{total % 10}"

lines = [l.strip() for l in TLE_TEXT.strip().splitlines() if l.strip()]
sats = []
for i in range(0, len(lines), 3):
    sats.append(Satrec.twoline2rv(lines[i + 1], lines[i + 2], WGS72))

# 300 örnek uydu üretelim
for k in range(300):
    norad = f"{70000 + k:05d}"
    inc = 40.0 + (k % 50) * 1.0
    raan = (k * 17.3) % 360.0
    ecc_str = f"{500 + (k % 20) * 100:07d}"
    argp = (k * 23.1) % 360.0
    ma = (k * 31.7) % 360.0
    mm = 1.0 + (k % 15) * 1.0
    l1 = fix_checksum(f"1 {norad}U 26001A   26340.50000000  .00001000  00000-0  10000-3 0  9000")
    l2 = fix_checksum(f"2 {norad} {inc:8.4f} {raan:8.4f} {ecc_str} {argp:8.4f} {ma:8.4f} {mm:11.8f}00001")
    sats.append(Satrec.twoline2rv(l1, l2, WGS72))

n_sat = len(sats)
total_pairs = n_sat * (n_sat - 1) // 2

# 1. Apsis Filtresi
t0 = time.perf_counter()
rp = np.empty(n_sat, dtype=np.float64)
ra = np.empty(n_sat, dtype=np.float64)
for idx, s in enumerate(sats):
    n_rad_s = s.no_kozai / 60.0
    a_km = (MU_EARTH / (n_rad_s ** 2)) ** (1.0 / 3.0)
    rp[idx] = a_km * (1.0 - s.ecco)
    ra[idx] = a_km * (1.0 + s.ecco)

idx_i, idx_j = np.triu_indices(n_sat, k=1)
overlap = (ra[idx_i] + 25.0 >= rp[idx_j]) & (ra[idx_j] + 25.0 >= rp[idx_i])
cand_i = idx_i[overlap]
cand_j = idx_j[overlap]
dt_filter = (time.perf_counter() - t0) * 1000

# 2. 24 Saatlik (1440 dakika) SGP4 Yayılımı
sat_array = SatrecArray(sats)
start = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
jd0, fr0 = jday(start.year, start.month, start.day, start.hour, start.minute, 0.0)
steps = 1440
jd_arr = np.full(steps, jd0)
fr_arr = fr0 + (np.arange(steps) * 60.0) / 86400.0

t1 = time.perf_counter()
err, r, v = sat_array.sgp4(jd_arr, fr_arr)
r_arr = np.asarray(r, dtype=np.float64)
dt_prop = (time.perf_counter() - t1) * 1000

# 3. Aday Çiftler Arası En Yakın Yaklaşma
t2 = time.perf_counter()
dists = np.linalg.norm(r_arr[cand_i] - r_arr[cand_j], axis=2)
min_dists = np.min(dists, axis=1)
min_steps = np.argmin(dists, axis=1)
dt_close = (time.perf_counter() - t2) * 1000

print(f"Uydu: {n_sat} | Çift: {total_pairs} -> Apsis sonrası: {len(cand_i)} ({dt_filter:.2f} ms)")
print(f"24 saatlik (1440 adım) SGP4: {dt_prop:.2f} ms | Mesafe analizi: {dt_close:.2f} ms")

# 4. Yer İstasyonu (Çanakkale: 40.15K, 26.40D) ECI Konumu
lat_rad = np.radians(40.15)
lon_rad = np.radians(26.40)
up_ecef = np.array([
    np.cos(lat_rad) * np.cos(lon_rad),
    np.cos(lat_rad) * np.sin(lon_rad),
    np.sin(lat_rad),
])
r_gs_ecef = R_EARTH * up_ecef

jd_mid = jd_arr + fr_arr
gmst_rad = np.radians((280.46061837 + 360.98564736629 * (jd_mid - 2451545.0)) % 360.0)
cos_g, sin_g = np.cos(gmst_rad), np.sin(gmst_rad)

up_eci = np.column_stack([
    cos_g * up_ecef[0] - sin_g * up_ecef[1],
    sin_g * up_ecef[0] + cos_g * up_ecef[1],
    np.full(steps, up_ecef[2]),
])
r_gs_eci = R_EARTH * up_eci

# 5. Her uydu için en yakın yaklaşma mesafesi ve TCA adımını bulalım
best_min_dist = np.full(n_sat, 999999.0)
best_tca_step = np.full(n_sat, -1, dtype=int)
for idx in range(len(cand_i)):
    i, j = int(cand_i[idx]), int(cand_j[idx])
    d, st = float(min_dists[idx]), int(min_steps[idx])
    if d < best_min_dist[i]:
        best_min_dist[i], best_tca_step[i] = d, st
    if d < best_min_dist[j]:
        best_min_dist[j], best_tca_step[j] = d, st

# 6. Görünür geçiş pencerelerini (AOS-LOS) çıkar ve riskle birlikte önceliklendir
min_el_deg = 10.0
windows = []

for sat_idx in range(n_sat):
    rho = r_arr[sat_idx] - r_gs_eci
    rho_norm = np.linalg.norm(rho, axis=1)
    el_deg = np.degrees(np.arcsin(np.clip(np.sum(rho * up_eci, axis=1) / rho_norm, -1.0, 1.0)))

    vis = el_deg >= min_el_deg
    if not np.any(vis):
        continue

    # Sürekli görünür blokları (AOS -> LOS) bul
    padded = np.concatenate(([False], vis, [False]))
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1

    closest_km = float(best_min_dist[sat_idx])
    tca_step = int(best_tca_step[sat_idx])
    risk_bonus = max(0.0, (500.0 - closest_km) / 5.0)  # 500 km altı yakınlaşmalara bonus

    for s_step, e_step in zip(starts, ends):
        peak_el = float(np.max(el_deg[s_step : e_step + 1]))
        duration_min = int(e_step - s_step + 1)
        # Eğer geçiş penceresi TCA'dan ÖNCE ise manevra komutu için ekstra kritik!
        pre_tca_bonus = 25.0 if (risk_bonus > 0 and e_step < tca_step) else 0.0
        score = peak_el + (duration_min * 0.5) + risk_bonus + pre_tca_bonus

        windows.append({
            "sat_idx": sat_idx,
            "aos_min": int(s_step),
            "los_min": int(e_step),
            "duration": duration_min,
            "peak_el": peak_el,
            "closest_km": closest_km,
            "tca_min": tca_step,
            "score": score,
        })

windows.sort(key=lambda w: w["score"], reverse=True)

print(f"\nToplam bulunan iletişim penceresi: {len(windows)}")
print("--- En Yüksek Öncelikli İlk 10 İletişim Penceresi (Çanakkale GS) ---")
for w in windows[:10]:
    tag = " [TCA ÖNCESİ KRİTİK]" if (w["closest_km"] < 500.0 and w["los_min"] < w["tca_min"]) else ""
    print(
        f"Skor: {w['score']:6.2f} | Uydu #{w['sat_idx']:3d} | "
        f"AOS: +{w['aos_min']:4d} dk -> LOS: +{w['los_min']:4d} dk ({w['duration']:2d} dk) | "
        f"Max El: {w['peak_el']:5.1f}° | Min Yakınlaşma: {w['closest_km']:6.1f} km (TCA: +{w['tca_min']} dk){tag}"
    )
