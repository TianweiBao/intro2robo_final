"""Measured fixture and explicit logical-tube to physical-slot mapping."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

LAYOUT_PATH = Path(__file__).resolve().parent.parent / "config" / "rack_layout.json"
LAYOUT = json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
if LAYOUT.get("schema_version") != 1:
    raise ValueError("Unsupported rack layout version")
LAYOUT_ID = hashlib.sha256(json.dumps(LAYOUT, sort_keys=True).encode()).hexdigest()[:12]
SLOT_NAMES = tuple(LAYOUT["slots"])
DEFAULT_ACTIVE_SLOTS = tuple(LAYOUT["default_active_slots"])


def validate_active_slots(slots) -> tuple[str, ...]:
    slots = tuple(slots)
    if len(slots) != 3 or len(set(slots)) != 3 or any(s not in SLOT_NAMES for s in slots):
        raise ValueError("Choose exactly three distinct physical slots from slot_1..slot_4")
    return slots


def slot_xy(slot: str) -> np.ndarray:
    return np.asarray(LAYOUT["slots"][slot], dtype=float)


def sample_active_slots(rng: np.random.Generator) -> tuple[str, ...]:
    """Random empty slot and logical tube assignment, reproducible from rng."""
    return tuple(str(s) for s in rng.choice(SLOT_NAMES, 3, replace=False))
