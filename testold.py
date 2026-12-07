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

# 300 tane farklı irtifada/parametrelerde örnek uydu üretelim
for k in range(300):
    norad = f"{70000 + k:05d}"
    inc = 40.0 + (k % 50) * 1.0
    raan = (k * 17.3) % 360.0
    ecc_str = f"{500 + (k % 20) * 100:07d}"
    argp = (k * 23.1) % 360.0
    ma = (k * 31.7) % 360.0
    mm = 1.0 + (k % 15) * 1.0  # GEO'dan LEO'ya farklı periyotlar
    l1 = fix_checksum(f"1 {norad}U 26001A   26340.50000000  .00001000  00000-0  10000-3 0  9000")
    l2 = fix_checksum(f"2 {norad} {inc:8.4f} {raan:8.4f} {ecc_str} {argp:8.4f} {ma:8.4f} {mm:11.8f}00001")
    sats.append(Satrec.twoline2rv(l1, l2, WGS72))

n_sat = len(sats)
total_pairs = n_sat * (n_sat - 1) // 2

# Her uydunun yer merkezli en yakın ve en uzak noktasını (perigee/apogee radius) bulalım
t0 = time.perf_counter()
rp = np.empty(n_sat, dtype=np.float64)
ra = np.empty(n_sat, dtype=np.float64)

for idx, s in enumerate(sats):
    n_rad_s = s.no_kozai / 60.0
    a_km = (MU_EARTH / (n_rad_s ** 2)) ** (1.0 / 3.0)
    rp[idx] = a_km * (1.0 - s.ecco)
    ra[idx] = a_km * (1.0 + s.ecco)

# Tüm ikili çiftler içinde yörünge irtifa bandı kesişenleri seçelim
idx_i, idx_j = np.triu_indices(n_sat, k=1)
margin_km = 25.0
overlap = (ra[idx_i] + margin_km >= rp[idx_j]) & (ra[idx_j] + margin_km >= rp[idx_i])
cand_i = idx_i[overlap]
cand_j = idx_j[overlap]
dt_filter = (time.perf_counter() - t0) * 1000

print(f"Toplam uydu: {n_sat} | Toplam ikili çift: {total_pairs}")
print(f"Apsis filtresi sonrası kalan aday çift: {len(cand_i)} ({dt_filter:.3f} ms)")

# Sadece kalan aday çiftler için 100 adımlık SGP4 yayılımı yapalım
sat_array = SatrecArray(sats)
start = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
jd0, fr0 = jday(start.year, start.month, start.day, start.hour, start.minute, 0.0)
steps = 100
jd_arr = np.full(steps, jd0)
fr_arr = fr0 + np.arange(steps) / 86400.0

t1 = time.perf_counter()
err, r, v = sat_array.sgp4(jd_arr, fr_arr)
r_arr = np.asarray(r, dtype=np.float64)
dt_prop = (time.perf_counter() - t1) * 1000

print(f"Tüm {n_sat} uydunun {steps} adımlık yayılımı: {dt_prop:.3f} ms | r şekli: {r_arr.shape}")

# Sadece apsis filtresinden geçen aday çiftlerin mesafelerini ölçelim
t2 = time.perf_counter()
pos_i = r_arr[cand_i]  # (M, steps, 3)
pos_j = r_arr[cand_j]  # (M, steps, 3)
dists = np.linalg.norm(pos_i - pos_j, axis=2)  # (M, steps)
min_dists = np.min(dists, axis=1)              # (M,)
min_steps = np.argmin(dists, axis=1)             # (M,)
dt_close = (time.perf_counter() - t2) * 1000

close_mask = min_dists < 500.0  # 500 km altı yakınlaşmaları gösterelim
close_indices = np.where(close_mask)[0]

print(f"2870 aday çiftin 100 adımlık mesafe analizi: {dt_close:.3f} ms")
print(f"500 km altına inen çift sayısı: {len(close_indices)}")

for idx in close_indices[:10]:
    i = int(cand_i[idx])
    j = int(cand_j[idx])
    print(f"  Uydu #{i} - Uydu #{j}: min mesafe = {min_dists[idx]:.2f} km (adım #{int(min_steps[idx])})")

# --- Basit Yer İstasyonu (Ground Station) Pencere Hesabı ---
# Örnek: Çanakkale civarı (40.15° K, 26.40° D, 0 km irtifa)
lat_rad = np.radians(40.15)
lon_rad = np.radians(26.40)
r_gs_ecef = R_EARTH * np.array([
    np.cos(lat_rad) * np.cos(lon_rad),
    np.cos(lat_rad) * np.sin(lon_rad),
    np.sin(lat_rad),
])

# Basit yaklaşım: Greenwich yıldız zamanı (GMST) ile ECEF -> ECI dönüşümü
jd_mid = jd_arr + fr_arr
gmst_rad = np.radians((280.46061837 + 360.98564736629 * (jd_mid - 2451545.0)) % 360.0)

cos_g = np.cos(gmst_rad)
sin_g = np.sin(gmst_rad)

# r_gs_eci şekli: (steps, 3)
r_gs_eci = np.zeros((steps, 3), dtype=np.float64)
r_gs_eci[:, 0] = cos_g * r_gs_ecef[0] - sin_g * r_gs_ecef[1]
r_gs_eci[:, 1] = sin_g * r_gs_ecef[0] + cos_g * r_gs_ecef[1]
r_gs_eci[:, 2] = r_gs_ecef[2]

# Örnek olarak Uydu #0 (ISS) için yer istasyonundan uyduya vektör: (steps, 3)
rho = r_arr[0] - r_gs_eci
rho_norm = np.linalg.norm(rho, axis=1)

# Yer istasyonu "yukarı" (zenith) birim vektörü ECI'da
up_ecef = np.array([
    np.cos(lat_rad) * np.cos(lon_rad),
    np.cos(lat_rad) * np.sin(lon_rad),
    np.sin(lat_rad),
])
up_eci = np.zeros((steps, 3), dtype=np.float64)
up_eci[:, 0] = cos_g * up_ecef[0] - sin_g * up_ecef[1]
up_eci[:, 1] = sin_g * up_ecef[0] + cos_g * up_ecef[1]
up_eci[:, 2] = up_ecef[2]

# Elevation açısı (derece): sin(el) = (rho . up) / |rho|
sin_el = np.sum(rho * up_eci, axis=1) / rho_norm
el_deg = np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0)))

min_el_deg = 10.0  # 10 derece üzeri iletişim penceresi sayalım
visible_steps = np.where(el_deg >= min_el_deg)[0]

print(f"\nYer İstasyonu (40.15K, 26.40D) için Uydu #0 görünürlük (>= {min_el_deg}°):")
print(f"Maksimum yükseklik açısı: {np.max(el_deg):.2f}°")
print(f"Görünür zaman adımı sayısı: {len(visible_steps)} adım")
if len(visible_steps) > 0:
    print(f"İlk görünür adım: #{int(visible_steps[0])}, son görünür adım: #{int(visible_steps[-1])}")

# --- Yakınlaşma Riski + Geçiş Penceresi Önceliklendirme ---
# 1. Her uydu için en küçük yakınlaşma mesafesini (varsayılan büyük sayı) bulalım
best_min_dist_per_sat = np.full(n_sat, 999999.0, dtype=np.float64)
for idx in range(len(cand_i)):
    i = int(cand_i[idx])
    j = int(cand_j[idx])
    d = float(min_dists[idx])
    if d < best_min_dist_per_sat[i]:
        best_min_dist_per_sat[i] = d
    if d < best_min_dist_per_sat[j]:
        best_min_dist_per_sat[j] = d

# 2. En çok yaklaşan ilk 5 uydunun geçiş pencerelerini öncelik puanıyla puanlayalım
top_risk_sats = np.argsort(best_min_dist_per_sat)[:5]

print("\n--- Risk + Geçiş Penceresi Öncelik Özeti ---")
for sat_idx in top_risk_sats:
    sat_idx = int(sat_idx)
    # Bu uydu için yer istasyonu yükseklik açısını hesapla
    rho_s = r_arr[sat_idx] - r_gs_eci
    rho_s_norm = np.linalg.norm(rho_s, axis=1)
    sin_el_s = np.sum(rho_s * up_eci, axis=1) / rho_s_norm
    el_s_deg = np.degrees(np.arcsin(np.clip(sin_el_s, -1.0, 1.0)))

    max_el = float(np.max(el_s_deg))
    vis_count = int(np.sum(el_s_deg >= min_el_deg))
    closest_km = float(best_min_dist_per_sat[sat_idx])

    # Basit öncelik skoru: yakınlaşma ne kadar yakınsa ve max elevation ne kadar yüksekse o kadar yüksek puan
    proximity_bonus = max(0.0, (1000.0 - closest_km) / 10.0)
    priority_score = max(0.0, max_el) + proximity_bonus

    print(
        f"Uydu #{sat_idx:3d} | En yakın komşu: {closest_km:7.2f} km | "
        f"Max El: {max_el:6.2f}° ({vis_count:2d} adım) | Öncelik Skoru: {priority_score:6.2f}"
    )
