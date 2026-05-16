from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any


def write_results(
    output_dir: str | Path,
    *,
    metrics: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Write compact JSON artifacts for simulation runs.

    The writer keeps metrics, run configuration, and optional summary metadata
    in separate files so examples and CLIs can report results consistently.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    written = {
        "metrics": output_path / "metrics.json",
    }
    _write_json(written["metrics"], metrics)

    if config is not None:
        written["config"] = output_path / "config.json"
        _write_json(written["config"], config)

    if summary is not None:
        written["summary"] = output_path / "summary.json"
        _write_json(written["summary"], summary)

    return written


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n")


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value
