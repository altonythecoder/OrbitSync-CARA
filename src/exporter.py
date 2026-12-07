from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.engine import LinkWindow


def export_report_json(
    output_path: str | Path,
    summary: dict[str, Any],
    windows: list[LinkWindow],
    top_n: int = 50,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "summary": summary,
        "windows": [asdict(w) for w in windows[:top_n]],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
