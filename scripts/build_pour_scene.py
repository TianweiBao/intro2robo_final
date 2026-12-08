"""Generate models/pour_scene_shared.xml for the single-tube #FC9A32 water pick-and-pour task."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pour_sim.scene_builder import write_shared_pour_scene  # noqa: E402


def main() -> None:
    out = write_shared_pour_scene()
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
