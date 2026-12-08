"""Collect the numbers the project website plots into website/assets/data/results.json,
and copy the printable STLs into the site.

Inputs : outputs/pour_rl_piperx_wrist/{teacher,dagger,asym_ppo}_history.json
         outputs/pour_rl_piperx_wrist/paper_evals/*.json   (scripts/paper_figs/paper_evals.py)
Usage  : python scripts/site/export_site_data.py   (any env with numpy)
"""
from __future__ import annotations

import json
import shutil
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "outputs" / "pour_rl_piperx_wrist"
SITE = ROOT / "website"


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def r4(x: float) -> float:
    return round(float(x), 4)


def main() -> None:
    teacher = json.loads((LOG / "teacher_history.json").read_text())
    dagger = json.loads((LOG / "dagger_history.json").read_text())
    ppo = json.loads((LOG / "asym_ppo_history.json").read_text())
    out = {
        "validation_episodes": 24,
        "teacher": [{"step": r["global_step"], "success": r4(r["success_rate"]), "poured": r4(r["mean_poured"]),
                     "spill": r4(r["mean_spill"])} for r in teacher],
        # the report numbers DAgger rounds from 1 (round 1 = behavior cloning on teacher episodes only)
        "dagger": [{"round": r["round"] + 1, "beta": r4(r["beta"]), "success": r4(r["eval_success_rate"]),
                    "poured": r4(r["eval_mean_poured"]), "spill": r4(r["eval_mean_spill"]),
                    "mem_mse": float(f"{r['eval_aux_pos_mse']:.3g}")} for r in dagger],
        "encoder_refresh_rounds": [4, 7],
        "ppo": [{"update": r["update"], "success": r4(r["success_rate"]), "poured": r4(r["mean_poured"]),
                 "spill": r4(r["mean_spill"])} for r in ppo],
        "evals": {},
    }
    for f in sorted((LOG / "paper_evals").glob("*.json")):
        d = json.loads(f.read_text())
        k, n = int(d["successes"]), int(d["episodes"])
        trials = d["trials"]
        out["evals"][f.stem] = {
            "k": k, "n": n, "ci": wilson(k, n),
            "poured": r4(d["mean_poured_fraction"]), "spill": r4(d["mean_spilled_fraction"]),
            "hold": r4(d["hold_rate"]), "collisions": int(d.get("collisions", 0)),
            "per_slot": {s: int(round(v * sum(t["active_slot"] == s for t in trials)))
                         for s, v in d["per_slot_success"].items()},
            "zero_spill": int(sum(t["spilled_fraction"] == 0.0 for t in trials)),
        }
    (SITE / "assets" / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "assets" / "data" / "results.json").write_text(json.dumps(out, separators=(",", ":")))

    stl = SITE / "assets" / "stl"
    stl.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "models" / "printable" / "tube_rack_65mm.stl", stl / "tube_rack_65mm.stl")
    shutil.copy2(ROOT / "models" / "printable" / "pour_dish_70mm.stl", stl / "pour_dish_70mm.stl")
    shutil.copy2(ROOT / "models" / "assets" / "piper_x" / "meshes" / "piper_x_gemini305_wrist_mount.stl",
                 stl / "gemini305_wrist_mount.stl")
    print("wrote", SITE / "assets" / "data" / "results.json")


if __name__ == "__main__":
    main()
