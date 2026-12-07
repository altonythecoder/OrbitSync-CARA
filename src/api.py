from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.catalog import load_demo_sats, parse_tle_catalog
from src.engine import GroundStation, run_conjunction_link_analysis

RiskFilter = Literal["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

app = FastAPI(
    title="OrbitSync-CARA API",
    version="1.0.1",
    description="Orbital propagation, apsis conjunction screening, CARA risk scoring, TLE analysis, and multi-station pass prioritization.",
)

DEFAULT_STATIONS = [
    GroundStation(name="Canakkale GS", lat_deg=40.15, lon_deg=26.40, min_elevation_deg=10.0),
    GroundStation(name="Ankara GS", lat_deg=39.93, lon_deg=32.85, min_elevation_deg=10.0),
]


class StationInput(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    lat_deg: float = Field(ge=-90.0, le=90.0)
    lon_deg: float = Field(ge=-180.0, le=180.0)
    min_elevation_deg: float = Field(default=10.0, ge=0.0, lt=90.0)


class TleAnalysisRequest(BaseModel):
    tle_text: str = Field(min_length=130)
    steps: int = Field(default=720, ge=10, le=2880)
    margin_km: float = Field(default=25.0, ge=0.0, le=500.0)
    top_n: int = Field(default=25, ge=1, le=200)
    risk_level: RiskFilter = "ALL"
    extra_station: StationInput | None = None


class WindowItem(BaseModel):
    sat_idx: int
    closest_sat_idx: int
    station_name: str
    aos_min: int
    los_min: int
    aos_utc: str
    los_utc: str
    tca_utc: str
    duration_min: int
    peak_elevation_deg: float
    closest_approach_km: float
    tca_min: int
    priority_score: float
    collision_probability: float
    risk_level: str
    is_pre_tca_critical: bool
    has_station_conflict: bool


class ConjunctionItem(BaseModel):
    sat_i: int
    sat_j: int
    tca_min: int
    tca_utc: str
    miss_distance_km: float
    collision_probability: float
    risk_level: str


class WindowsResponse(BaseModel):
    summary: dict[str, object]
    filtered_windows: int
    windows: list[WindowItem]
    conjunctions: list[ConjunctionItem]


HTML_UI = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>OrbitSync-CARA | Mission & Conjunction Console</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131b31;
      --border: #243154;
      --text: #e6ecf8;
      --muted: #95a4c3;
      --accent: #4ea8de;
      --secondary: #1e2a4a;
      --err: #fca5a5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 24px;
    }
    .container { max-width: 1320px; margin: 0 auto; }
    .top-bar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 18px; }
    h1 { margin: 0 0 4px; font-size: 1.55rem; }
    .sub { color: var(--muted); margin: 0; font-size: 0.9rem; }
    .perf { font-size: 0.8rem; color: var(--muted); background: var(--panel); border: 1px solid var(--border); padding: 6px 12px; border-radius: 999px; }
    .controls {
      display: flex; flex-wrap: wrap; gap: 12px; align-items: end;
      background: var(--panel); border: 1px solid var(--border);
      padding: 16px; border-radius: 10px; margin-bottom: 14px;
    }
    .subpanel {
      background: var(--panel); border: 1px solid var(--border);
      padding: 14px 16px; border-radius: 10px; margin-bottom: 16px;
    }
    .subpanel-grid {
      display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; margin-top: 8px;
    }
    @media (max-width: 860px) { .subpanel-grid { grid-template-columns: 1fr; } }
    textarea {
      width: 100%; min-height: 92px; background: #0d1426; color: var(--text);
      border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem;
    }
    .station-row { display: flex; flex-wrap: wrap; gap: 8px; }
    .field { display: flex; flex-direction: column; gap: 6px; }
    label { font-size: 0.8rem; color: var(--muted); }
    select, input, button {
      background: #0d1426; color: var(--text); border: 1px solid var(--border);
      border-radius: 7px; padding: 8px 11px; font-size: 0.9rem;
    }
    button.primary {
      background: var(--accent); color: #06101e; font-weight: 600;
      border: none; cursor: pointer; padding: 9px 16px;
    }
    button.secondary {
      background: var(--secondary); color: var(--text); font-weight: 600;
      border: 1px solid var(--border); cursor: pointer; padding: 9px 14px;
    }
    button:hover { filter: brightness(1.08); }
    .status-msg { font-size: 0.88rem; color: var(--err); margin-bottom: 12px; min-height: 20px; white-space: pre-wrap; }
    .cards {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px; margin-bottom: 14px;
    }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 14px;
    }
    .card .k { font-size: 0.78rem; color: var(--muted); }
    .card .v { font-size: 1.32rem; font-weight: 700; margin-top: 4px; }
    .risk-strip {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; font-size: 0.83rem;
    }
    .tabs { display: flex; gap: 8px; margin-bottom: 12px; }
    .tab-btn { padding: 8px 14px; border-radius: 8px; cursor: pointer; background: var(--panel); border: 1px solid var(--border); color: var(--muted); font-weight: 600; }
    .tab-btn.active { background: var(--secondary); color: var(--text); border-color: var(--accent); }
    .table-wrap {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; overflow-x: auto; padding-bottom: 4px;
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.87rem; min-width: 1040px; }
    th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
    th { color: var(--muted); font-weight: 600; font-size: 0.79rem; }
    .badge {
      padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 700;
      display: inline-block;
    }
    .CRITICAL { background: rgba(239,68,68,0.18); color: #fca5a5; }
    .HIGH { background: rgba(249,115,22,0.18); color: #fdba74; }
    .MEDIUM { background: rgba(234,179,8,0.18); color: #fde047; }
    .LOW { background: rgba(34,197,94,0.18); color: #86efac; }
    .tag { color: #fca5a5; font-weight: 600; margin-left: 6px; font-size: 0.74rem; }
    .conflict-tag { color: #fde047; font-weight: 600; margin-left: 6px; font-size: 0.74rem; }
    .muted-num { color: var(--muted); font-size: 0.8rem; margin-left: 4px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="top-bar">
      <div>
        <h1>OrbitSync-CARA</h1>
        <p class="sub">SGP4 yörünge yayılımı, apsis yakınlaşma taraması, CARA risk skoru ve çoklu istasyon geçiş penceresi konsolu</p>
      </div>
      <div class="perf" id="perfBadge">Epoch: - | SGP4: - ms</div>
    </div>

    <div class="controls">
      <div class="field">
        <label for="source">Katalog Kaynağı</label>
        <select id="source" onchange="toggleTlePanel()">
          <option value="synthetic">Sentetik Demo Katalog</option>
          <option value="tle">Özel TLE Metni (POST)</option>
        </select>
      </div>
      <div class="field" id="stationField">
        <label for="station">Yer İstasyonu</label>
        <select id="station">
          <option value="">Tümü</option>
          <option value="Canakkale GS">Canakkale GS</option>
          <option value="Ankara GS">Ankara GS</option>
        </select>
      </div>
      <div class="field">
        <label for="risk">Risk Seviyesi</label>
        <select id="risk">
          <option value="ALL">ALL</option>
          <option value="CRITICAL">CRITICAL</option>
          <option value="HIGH">HIGH</option>
          <option value="MEDIUM">MEDIUM</option>
          <option value="LOW">LOW</option>
        </select>
      </div>
      <div class="field" id="countField">
        <label for="count">Sentetik Uydu</label>
        <input id="count" type="number" value="150" min="2" max="1000" style="width: 95px;" />
      </div>
      <div class="field">
        <label for="steps">Adım (dk)</label>
        <input id="steps" type="number" value="720" min="10" max="2880" style="width: 95px;" />
      </div>
      <div class="field">
        <label for="topn">Gösterim</label>
        <input id="topn" type="number" value="25" min="1" max="200" style="width: 85px;" />
      </div>
      <button class="primary" id="runBtn" onclick="runAnalysis()">Analizi Çalıştır</button>
      <button class="secondary" onclick="downloadJson()">JSON İndir</button>
      <button class="secondary" onclick="downloadCsv()">CSV İndir</button>
    </div>

    <div class="subpanel" id="tlePanel" style="display: none;">
      <div class="subpanel-grid">
        <div class="field">
          <label for="tleText">TLE Blokları (2 veya 3 satırlı)</label>
          <textarea id="tleText" placeholder="ISS (ZARYA)
1 25544U 98067A   26341.50000000  .00016717  00000-0  10270-3 0  9993
2 25544  51.6400 120.1234 0007417  85.1234 275.0123 15.50123456123456"></textarea>
        </div>
        <div class="field">
          <label>Ek Yer İstasyonu (İsteğe Bağlı)</label>
          <div class="station-row">
            <input id="gsName" type="text" placeholder="Ad (ör. Istanbul GS)" style="width: 155px;" />
            <input id="gsLat" type="number" step="0.01" placeholder="Enlem (deg)" style="width: 120px;" />
            <input id="gsLon" type="number" step="0.01" placeholder="Boylam (deg)" style="width: 120px;" />
            <input id="gsEl" type="number" step="0.5" value="10.0" placeholder="Min El" style="width: 90px;" />
          </div>
        </div>
      </div>
    </div>

    <div class="status-msg" id="statusMsg"></div>
    <div class="cards" id="cards"></div>
    <div class="risk-strip" id="riskStrip"></div>

    <div class="tabs">
      <button class="tab-btn active" id="tabWindows" onclick="switchTab('windows')">İletişim Pencereleri</button>
      <button class="tab-btn" id="tabConj" onclick="switchTab('conjunctions')">Yakınlaşma Olayları (Conjunctions)</button>
    </div>

    <div class="table-wrap" id="windowsView">
      <table>
        <thead>
          <tr>
            <th>Skor</th>
            <th>İstasyon</th>
            <th>Uydu</th>
            <th>AOS → LOS (UTC)</th>
            <th>Süre</th>
            <th>Max El</th>
            <th>Min Yaklaşma (Hedef)</th>
            <th>TCA</th>
            <th>Risk</th>
            <th>Pc</th>
          </tr>
        </thead>
        <tbody id="rows"></tbody>
      </table>
    </div>

    <div class="table-wrap" id="conjView" style="display: none;">
      <table>
        <thead>
          <tr>
            <th>Uydu Çifti</th>
            <th>TCA (+dk)</th>
            <th>TCA (UTC)</th>
            <th>Minimum Mesafe</th>
            <th>Risk</th>
            <th>Pc</th>
          </tr>
        </thead>
        <tbody id="conjRows"></tbody>
      </table>
    </div>
  </div>

  <script>
    let lastPayload = null;

    function switchTab(tab) {
      document.getElementById("tabWindows").classList.toggle("active", tab === "windows");
      document.getElementById("tabConj").classList.toggle("active", tab === "conjunctions");
      document.getElementById("windowsView").style.display = tab === "windows" ? "block" : "none";
      document.getElementById("conjView").style.display = tab === "conjunctions" ? "block" : "none";
    }

    function toggleTlePanel() {
      const isTle = document.getElementById("source").value === "tle";
      document.getElementById("tlePanel").style.display = isTle ? "block" : "none";
      document.getElementById("countField").style.display = isTle ? "none" : "flex";
      document.getElementById("stationField").style.display = isTle ? "none" : "flex";
      document.getElementById("statusMsg").textContent = "";
    }

    function buildExtraStation() {
      const name = document.getElementById("gsName").value.trim();
      const latRaw = document.getElementById("gsLat").value;
      const lonRaw = document.getElementById("gsLon").value;
      const elRaw = document.getElementById("gsEl").value;
      if (!name && !latRaw && !lonRaw) return null;
      return {
        name: name || "Custom GS",
        lat_deg: parseFloat(latRaw),
        lon_deg: parseFloat(lonRaw),
        min_elevation_deg: parseFloat(elRaw || "10.0")
      };
    }

    async function runAnalysis() {
      const source = document.getElementById("source").value;
      const risk = document.getElementById("risk").value;
      const steps = parseInt(document.getElementById("steps").value, 10) || 720;
      const topn = parseInt(document.getElementById("topn").value, 10) || 25;
      const statusEl = document.getElementById("statusMsg");
      statusEl.textContent = "Analiz çalışıyor...";

      try {
        let res;
        if (source === "tle") {
          const tleText = document.getElementById("tleText").value;
          const extraStation = buildExtraStation();
          res = await fetch("/analyze-tle", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              tle_text: tleText,
              steps: steps,
              top_n: topn,
              risk_level: risk,
              extra_station: extraStation
            })
          });
        } else {
          const station = document.getElementById("station").value;
          const count = parseInt(document.getElementById("count").value, 10) || 150;
          const params = new URLSearchParams({
            synthetic_count: String(count),
            steps: String(steps),
            top_n: String(topn),
            risk_level: risk
          });
          if (station) params.set("station_name", station);
          res = await fetch("/windows?" + params.toString());
        }

        if (!res.ok) {
          const errBody = await res.json().catch(() => ({}));
          statusEl.textContent = errBody.detail ? JSON.stringify(errBody.detail) : ("HTTP hata kodu: " + res.status);
          return;
        }

        const data = await res.json();
        lastPayload = data;
        renderPayload(data);
        statusEl.textContent = "";
      } catch (err) {
        statusEl.textContent = "İstemci hatası: " + (err && err.stack ? err.stack : String(err));
      }
    }

    function renderPayload(data) {
      const s = data.summary || {};
      const rb = s.risk_breakdown || {};
      document.getElementById("perfBadge").textContent =
        `Epoch: ${s.epoch_utc ?? "-"} | Apsis: ${s.filter_ms ?? "-"} ms | SGP4: ${s.propagate_ms ?? "-"} ms | Mesafe: ${s.closest_ms ?? "-"} ms`;

      document.getElementById("cards").innerHTML = `
        <div class="card"><div class="k">Toplam Uydu</div><div class="v">${s.sat_count ?? "-"}</div></div>
        <div class="card"><div class="k">Apsis Aday Çifti</div><div class="v">${s.apsis_candidate_pairs ?? "-"}</div></div>
        <div class="card"><div class="k">Filtrelenen Pencere</div><div class="v">${data.filtered_windows ?? 0}</div></div>
        <div class="card"><div class="k">TCA Öncesi Kritik</div><div class="v">${s.pre_tca_critical_windows ?? 0}</div></div>
        <div class="card"><div class="k">İstasyon Çakışması</div><div class="v">${s.conflicting_windows ?? 0}</div></div>
      `;

      document.getElementById("riskStrip").innerHTML = `
        <span style="color: var(--muted); font-weight: 600;">Risk Dağılımı:</span>
        <span class="badge CRITICAL">CRITICAL: ${rb.CRITICAL ?? 0}</span>
        <span class="badge HIGH">HIGH: ${rb.HIGH ?? 0}</span>
        <span class="badge MEDIUM">MEDIUM: ${rb.MEDIUM ?? 0}</span>
        <span class="badge LOW">LOW: ${rb.LOW ?? 0}</span>
      `;

      const tbody = document.getElementById("rows");
      tbody.innerHTML = (data.windows || []).map(w => {
        const partnerText = w.closest_sat_idx >= 0 ? `<span class="muted-num">↔ #${w.closest_sat_idx}</span>` : "";
        return `
          <tr>
            <td><strong>${Number(w.priority_score).toFixed(2)}</strong></td>
            <td>${w.station_name}</td>
            <td>#${w.sat_idx}</td>
            <td>+${w.aos_min}m → +${w.los_min}m <span class="muted-num">(${w.aos_utc})</span></td>
            <td>${w.duration_min} dk</td>
            <td>${Number(w.peak_elevation_deg).toFixed(1)}°</td>
            <td>${Number(w.closest_approach_km).toFixed(1)} km${partnerText}${w.is_pre_tca_critical ? '<span class="tag">PRE-TCA</span>' : ''}${w.has_station_conflict ? '<span class="conflict-tag">CAKISMA</span>' : ''}</td>
            <td>+${w.tca_min}m</td>
            <td><span class="badge ${w.risk_level}">${w.risk_level}</span></td>
            <td>${Number(w.collision_probability).toExponential(2)}</td>
          </tr>
        `;
      }).join("");

      const cbody = document.getElementById("conjRows");
      cbody.innerHTML = (data.conjunctions || []).map(c => `
        <tr>
          <td><strong>#${c.sat_i} ↔ #${c.sat_j}</strong></td>
          <td>+${c.tca_min}m</td>
          <td>${c.tca_utc}</td>
          <td>${Number(c.miss_distance_km).toFixed(2)} km</td>
          <td><span class="badge ${c.risk_level}">${c.risk_level}</span></td>
          <td>${Number(c.collision_probability).toExponential(2)}</td>
        </tr>
      `).join("");
    }

    function downloadJson() {
      if (!lastPayload) return;
      const blob = new Blob([JSON.stringify(lastPayload, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "orbitsync_cara_report.json";
      a.click();
      URL.revokeObjectURL(url);
    }

    function downloadCsv() {
      if (!lastPayload || !lastPayload.windows) return;
      const headers = [
        "priority_score", "station_name", "sat_idx", "closest_sat_idx",
        "aos_min", "los_min", "aos_utc", "los_utc", "duration_min",
        "peak_elevation_deg", "closest_approach_km", "tca_min",
        "risk_level", "collision_probability", "is_pre_tca_critical", "has_station_conflict"
      ];
      const lines = [headers.join(",")];
      for (const w of lastPayload.windows) {
        lines.push(headers.map(h => JSON.stringify(w[h] ?? "")).join(","));
      }
      const blob = new Blob([lines.join(String.fromCharCode(10))], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "orbitsync_cara_windows.csv";
      a.click();
      URL.revokeObjectURL(url);
    }

    window.addEventListener("DOMContentLoaded", () => {
      runAnalysis();
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_UI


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

    start_dt = datetime.now(timezone.utc)
    summary, windows, conjunctions = run_conjunction_link_analysis(
        sats=sats,
        stations=selected_stations,
        start_dt=start_dt,
        steps=steps,
        margin_km=margin_km,
    )

    filtered = windows
    if risk_level != "ALL":
        filtered = [w for w in filtered if w.risk_level == risk_level]

    items = [WindowItem(**asdict(w), is_pre_tca_critical=w.is_pre_tca_critical) for w in filtered[:top_n]]
    conj_items = [ConjunctionItem(**asdict(c)) for c in conjunctions[:top_n]]

    return WindowsResponse(
        summary=summary,
        filtered_windows=len(filtered),
        windows=items,
        conjunctions=conj_items,
    )


@app.post("/analyze-tle", response_model=WindowsResponse)
def analyze_tle(payload: TleAnalysisRequest) -> WindowsResponse:
    try:
        sats = parse_tle_catalog(payload.tle_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    stations = list(DEFAULT_STATIONS)
    if payload.extra_station is not None:
        stations.append(
            GroundStation(
                name=payload.extra_station.name,
                lat_deg=payload.extra_station.lat_deg,
                lon_deg=payload.extra_station.lon_deg,
                min_elevation_deg=payload.extra_station.min_elevation_deg,
            )
        )

    start_dt = datetime.now(timezone.utc)
    summary, windows, conjunctions = run_conjunction_link_analysis(
        sats=sats,
        stations=stations,
        start_dt=start_dt,
        steps=payload.steps,
        margin_km=payload.margin_km,
    )

    filtered = windows
    if payload.risk_level != "ALL":
        filtered = [w for w in filtered if w.risk_level == payload.risk_level]

    items = [WindowItem(**asdict(w), is_pre_tca_critical=w.is_pre_tca_critical) for w in filtered[: payload.top_n]]
    conj_items = [ConjunctionItem(**asdict(c)) for c in conjunctions[: payload.top_n]]

    return WindowsResponse(
        summary=summary,
        filtered_windows=len(filtered),
        windows=items,
        conjunctions=conj_items,
    )


