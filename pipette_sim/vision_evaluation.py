"""Reusable evaluation primitives for simulated RGB basin perception.

The evaluator uses simulator truth only after perception has produced its prediction. This makes
the same metrics useful for later regression checks without leaking privileged state into the
perception or control path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, TYPE_CHECKING

import numpy as np

from .basin_vision import BasinObservation
from .basin_vision import COLOR_ORDER
from .vision_config import SIM_CONFIG_PATH, VisionConfig, load_vision_config
from .tube_association import TubeAssociationResult, associate_tubes
from .vision_dataset import match_targets

COLORS = COLOR_ORDER
if TYPE_CHECKING:
    from .sim import PipetteSim


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy values and tuples into JSON-serializable built-ins."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


@dataclass(frozen=True)
class VisionEpisodeResult:
    episode_index: int
    episode_seed: int
    truth_tube_colors: dict[str, str]
    predicted_tube_colors: dict[str, str]
    association_valid: bool
    association_score: float | None
    detected_colors: tuple[str, ...]
    classification: str  # correct, safe_invalid, or wrong_valid
    failure_reason: str | None
    randomization_info: dict[str, Any]
    visible_rings: int = 0
    matched_rings: int = 0
    extra_color_regions: int = 0
    matched_ring_names: tuple[str, ...] = ()
    ring_truth_bboxes_px: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    association_supported: bool = True

    @property
    def correct(self) -> bool:
        return self.classification == "correct"

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


@dataclass(frozen=True)
class VisionEvaluationSummary:
    episodes: int
    correct: int
    safe_invalid: int
    wrong_valid: int
    all_colors_detected: int
    mean_association_score: float | None
    visible_rings: int = 0
    matched_rings: int = 0
    extra_color_regions: int = 0
    ring_labeled_episodes: int = 0
    all_visible_rings_detected: int = 0
    association_supported_episodes: int = 0

    @property
    def correct_rate(self) -> float:
        return self.correct / self.episodes if self.episodes else 0.0

    def as_markdown(self) -> str:
        score = "n/a" if self.mean_association_score is None else f"{self.mean_association_score:.3f}"
        percent = lambda count: f"{100 * count / self.episodes:.1f}%" if self.episodes else "n/a"
        ring_rate = f"{100 * self.matched_rings / self.visible_rings:.1f}%" if self.visible_rings else "n/a"
        lines = [
            "# Simulated RGB Vision Evaluation",
            "",
            f"Episodes: {self.episodes}",
            "",
            "## Ring detection (separate from tube assignment)",
            "",
            "| Metric | Result |",
            "|---|---:|",
            f"| Matched visible ring locations | {self.matched_rings} / {self.visible_rings} ({ring_rate}) |",
            f"| Frames with every visible ring matched | {self.all_visible_rings_detected} / {self.ring_labeled_episodes} |",
            f"| Extra color regions (liquid/clutter/noise) | {self.extra_color_regions} |",
            f"| All colors detected anywhere in image | {self.all_colors_detected} / {self.episodes} ({percent(self.all_colors_detected)}) |",
            "",
            "Ring matches use same-color, one-to-one bounding-box IoU >= 0.25 against visible",
            "MuJoCo ring labels. Labels are used only for scoring, never for perception or motion.",
            "A matched color region is not yet a verified ring or calibrated tube assignment.",
            "",
            "## Tube assignment",
            "",
        ]
        if self.association_supported_episodes == 0:
            lines += ["NOT AVAILABLE for the 2x2 rack: calibrated slot projection/ArUco is not implemented.",
                      "The mapping is deliberately withheld even when all three ring locations are detected.",
                      "CSV classifications remain safe_invalid with an explicit unsupported-layout reason.", ""]
        else:
            lines += ["| Metric | Result |", "|---|---:|",
                      f"| Complete correct mapping | {self.correct} / {self.episodes} ({percent(self.correct)}) |",
                      f"| Safe invalid result | {self.safe_invalid} / {self.episodes} ({percent(self.safe_invalid)}) |",
                      f"| Wrong valid mapping | {self.wrong_valid} / {self.episodes} ({percent(self.wrong_valid)}) |",
                      f"| Mean valid association score | {score} |", ""]
        lines += [
            "A safe invalid result is preferable to a wrong valid mapping: it lets a controller stop",
            "instead of selecting the wrong source tube.",
            "",
        ]
        return "\n".join(lines)


def summarize_results(results: list[VisionEpisodeResult]) -> VisionEvaluationSummary:
    """Aggregate episode outcomes while preserving safe rejection versus incorrect decisions."""
    valid_scores = [result.association_score for result in results if result.association_score is not None]
    return VisionEvaluationSummary(
        episodes=len(results),
        correct=sum(result.classification == "correct" for result in results),
        safe_invalid=sum(result.classification == "safe_invalid" for result in results),
        wrong_valid=sum(result.classification == "wrong_valid" for result in results),
        all_colors_detected=sum(set(COLORS).issubset(result.detected_colors) for result in results),
        mean_association_score=float(np.mean(valid_scores)) if valid_scores else None,
        visible_rings=sum(r.visible_rings for r in results),
        matched_rings=sum(r.matched_rings for r in results),
        extra_color_regions=sum(r.extra_color_regions for r in results),
        ring_labeled_episodes=sum(r.visible_rings > 0 for r in results),
        all_visible_rings_detected=sum(r.visible_rings > 0 and r.visible_rings == r.matched_rings for r in results),
        association_supported_episodes=sum(r.association_supported for r in results),
    )


def score_visible_rings(observations: list[BasinObservation], targets: list[dict], boxes: list[tuple]) -> dict:
    """Evaluation-only matching; color detection itself must never receive these labels."""
    pairs = match_targets(observations, targets, boxes, min_iou=0.25)
    return dict(visible_rings=len(targets), matched_rings=len(pairs),
                extra_color_regions=len(observations) - len(pairs),
                matched_ring_names=tuple(targets[j]["id"] for _, j in pairs),
                ring_truth_bboxes_px={target["id"]: tuple(int(v) for v in box)
                                     for target, box in zip(targets, boxes)})


def _ring_labels(sim: PipetteSim, width: int, height: int):
    """Render geometry labels only after the RGB detector has produced observations."""
    import cv2
    import mujoco
    labels = sim.render("side", width, height, segmentation=True)
    targets, boxes = [], []
    for tube, color in sim.tube_colors.items():
        gid = sim.model.geom(f"{tube}_target_ring").id
        mask = (labels[:, :, 0] == gid) & (labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        if mask.any():
            targets.append(dict(id=tube, color=color))
            boxes.append(cv2.boundingRect(mask.astype(np.uint8)))
    return targets, boxes


def evaluate_episode(sim: PipetteSim, episode_index: int, episode_seed: int,
                     width: int = 640, height: int = 360, min_area_px: float = 20.0,
                     config: VisionConfig | None = None
                     ) -> tuple[VisionEpisodeResult, np.ndarray, list[BasinObservation], TubeAssociationResult]:
    """Evaluate one independently seeded randomized scene using only side-camera perception."""
    from .randomization import randomize
    import cv2
    info = randomize(sim, np.random.default_rng(episode_seed))
    rgb = sim.render("side", width, height)
    config = config or load_vision_config(SIM_CONFIG_PATH, min_area_px)
    observations = config.observe(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "side", sim.data.time)
    association = associate_tubes(observations, rack_layout=sim.rack_layout)
    targets, boxes = _ring_labels(sim, width, height)
    ring_scores = score_visible_rings(observations, targets, boxes)
    truth = dict(sim.tube_colors)  # evaluation label only; never passed to perception
    predicted = association.tube_colors if association.valid else {}
    if not association.valid:
        classification, reason = "safe_invalid", association.reason
    elif predicted == truth:
        classification, reason = "correct", None
    else:
        classification, reason = "wrong_valid", "Predicted tube-to-color mapping differs from simulator truth"
    result = VisionEpisodeResult(
        episode_index=episode_index,
        episode_seed=episode_seed,
        truth_tube_colors=truth,
        predicted_tube_colors=predicted,
        association_valid=association.valid,
        association_score=association.score,
        detected_colors=tuple(sorted({observation.color for observation in observations})),
        classification=classification,
        failure_reason=reason,
        randomization_info=json_safe(info),
        association_supported=sim.rack_layout == "legacy_row",
        **ring_scores,
    )
    return result, rgb, observations, association
