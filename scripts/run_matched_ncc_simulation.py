from __future__ import annotations

from pathlib import Path
import runpy


if __name__ == "__main__":
    example = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "01_matched_ncc_target_only_simulation.py"
    )
    runpy.run_path(str(example), run_name="__main__")
