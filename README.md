# OrbitSync-CARA

Modular satellite propagation, apsis conjunction filtering, multi-station link window calculation, and risk-aware pass prioritization built with Python, NumPy, and `sgp4`.

## Structure

- `src/catalog.py`: Two-line element (TLE) parsing and demo/synthetic catalog generation.
- `src/engine.py`: Apsis band filtering, vectorized SGP4 propagation, closest-approach (TCA) evaluation, and multi-station link window prioritization.
- `src/exporter.py`: JSON report export (`outputs/report.json`).
- `src/cli_demo.py`: End-to-end CLI demo runner.
- `tests/test_engine.py`: Automated `pytest` checks.

## Quick Start

```bash
python -m pytest -q
python -m src.cli_demo
