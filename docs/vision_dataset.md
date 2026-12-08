# RGB ring dataset workflow

Current marker assignment: rack front 17 (replaces retired 10), back 11, left 12,
right 13; dish 14. Existing captures/reports with tag 10 are historical data, not
current marker-17 verification. Color-label semantics are unaffected by this ID change.

For physical whole-tube color/HSV calibration, use the combined
[CALIBRATION_INSTRUCTIONS.txt](../CALIBRATION_INSTRUCTIONS.txt). Profiled webcam capture now accepts
`--target-type tube_color_region --split development|validation|test`. These records label the
visible colored body and lip, have region IDs without tube identities/opening centers, and remain
separate from the ring-only workflow below. The editor switches automatically and supports polygon
filling (`g`, vertex clicks, Enter) as well as paint/erase. The HSV fitter adds `--interactive`
development-only raw/mask sliders; the evaluator adds `--compare-config` and F1/background false
positives. JSON keeps legacy ring-count keys for compatibility but declares the target type and
adds region aliases. Explicit session/scene splits and pixel-duplicate checks protect new captures;
near-duplicate scene independence still requires careful collection.

Current scene: the uploaded 2x2 rack replaces the earlier three-in-a-row rack. Three logical tubes
occupy three randomized physical slots. New target records include `slot_id`; capture metadata
includes `rack_layout: grid_2x2`, a layout identifier, `tube_slots`, and `empty_slots`. The old row
association is disabled for these records until calibrated slot projection is implemented. Historical
baseline results later in this guide refer to the earlier rack and remain historical comparisons.
For new side-camera lips use `--hsv-config config/hsv_thin_rings.json` when evaluating recorded
images: the historical 3x3 opening can erase their 1-2 pixel borders at 640x360. Simulation demos
and randomized evaluation select this 1x1 profile by default. HSV ranges have not been widened.

The immediate milestone is a reviewed pilot of roughly 30 varied images, then 200–300 images
across independent capture sessions. Include side views of the rack and wrist views at different
heights, offsets, and headings around all three tube positions. Include bright/dim lighting,
warm/cool illumination, shadows, glare, missing rings, colored clutter, and partial occlusion.
Choose distinct frames rather than adjacent frames from one nearly stationary recording.

## Dataset layout and provenance

```
dataset/
  manifest.json
  images/                 # original, unannotated PNGs
  masks/                  # one binary PNG per ring instance; optional ignore masks
  previews/               # generated capture review images, optional
  coverage.md             # simulation capture coverage, optional
```

Keep small configuration/schema examples in Git. Captures/reports under `outputs/` are ignored;
share a dataset directory through your chosen storage without editing its relative paths.
Capture and merge tools require a new directory to avoid overwriting existing datasets.

The manifest has `schema_version: 1`, an `images` list, and optional `capture_failures`.
This is an example record; replace the paths with real files before evaluating:

```json
{
  "schema_version": 1,
  "images": [{
    "id": "session_a_frame_00001",
    "image": "images/frame_00001.png",
    "image_size_px": [640, 360],
    "source": "physical",
    "camera": "wrist",
    "session_id": "session_a",
    "scene_id": "arrangement_a",
    "pose_id": "tube_1_offset_left",
    "split": "development",
    "annotation_status": "reviewed",
    "all_targets_labeled": true,
    "requested_color": "red",
    "rack_bbox_px": [120, 80, 300, 140],
    "ignore_mask": "masks/frame_00001_ignore.png",
    "targets": [{
      "id": "tube_1",
      "tube_name": "tube_1",
      "slot_id": "slot_1",
      "color": "red",
      "visibility": "partial",
      "mask": "masks/frame_00001_tube_1.png",
      "opening_center_px": [201.5, 143.0]
    }, {
      "id": "tube_2",
      "tube_name": "tube_2",
      "slot_id": "slot_2",
      "color": "blue",
      "visibility": "outside",
      "opening_center_px": null
    }, {
      "id": "tube_3",
      "tube_name": "tube_3",
      "slot_id": "slot_3",
      "color": "green",
      "visibility": "occluded",
      "opening_center_px": null
    }],
    "metadata": {
      "rack_layout": "grid_2x2",
      "lighting": "overhead",
      "arm_q_rad": null,
      "exposure": null,
      "auto_white_balance": null
    }
  }],
  "capture_failures": []
}
```

Image size uses `[width, height]`; points use `[x, y]` from the top-left; boxes use
`[x, y, width, height]`. Masks match the original image dimensions, with zero background and
nonzero foreground. `truth_tube_colors`, when known, is the complete mapping of `tube_1` through
`tube_3` to red/blue/green. Only side-camera frames with that complete truth receive mapping scores.
Rack boxes are labels for future localization work; no rack detector is implemented in this stage.

`pending` images are not scored or fitted. `generated` simulation labels can be scored but should
be visually inspected; `reviewed` means the labels have been checked. Never mark an automatically
predicted mask as reviewed without correcting it against the original image.

## Labeling rules

- Label the visible physical ring material, preserving the central hole. Liquid is a distractor.
- Include visible ring material affected by shadows or glare. Ignore genuinely ambiguous pixels
  rather than choosing labels according to the current HSV output.
- Give each ring its own instance mask, correct color, and logical tube identity. Record its physical
  `slot_id` separately; the slot is fixed in the rack frame while logical tubes may occupy different
  slots in different episodes. Do not infer identity from left/right order in wrist images.
- Mark the opening center independently of the segmented-color centroid. Use `null` if the center
  cannot be judged reliably. Do not guess hidden centers in physical images.
- `visible` and `partial` rings count toward recall. `outside`, `occluded` (no visible pixels), and
  `absent` rings do not. Record which expected tubes are unavailable so pose coverage is explicit.
- A negative frame can have an empty `targets` list, or all slots marked unavailable. Colored
  distractors remain background; optional descriptive metadata can explain them.
- Set `all_targets_labeled: true` only when every visible ring has been labeled. Do not label only
  the requested color: other rings would otherwise be counted as false positives.
- Label a visible rack box when its extent can be judged; otherwise use `null`.

The included OpenCV editor covers three logical tubes in the four-slot rack. Launch it with:

```bash
python scripts/annotate_vision_dataset.py outputs/datasets/session/manifest.json
```

| Control | Action |
|---|---|
| `1`, `2`, `3` | Select logical tube |
| `p` | Cycle the selected tube's physical slot ID (slot_1..4 or unknown) |
| `k` | Cycle selected slot's color; defaults must be checked |
| `m` | Paint ring mask |
| Left drag / right drag | Paint / erase, including ring holes |
| `[` / `]` | Decrease / increase brush radius |
| `c`, then left click | Set opening center |
| `u` | Clear opening center to unknown |
| `v` | Cycle selected slot's visibility, including absent/outside |
| `i` | Paint/erase shared ignore mask |
| `r`, then drag | Set rack box |
| `s` | Save masks and mark frame reviewed, then advance |
| `n` | Skip frame without saving edits |
| `q` | Quit; unsaved edits to current frame are discarded |

The editor starts unannotated slots as outside; painting sets a slot visible. For a partially
visible ring, paint first, then set its visibility to partial. Review all slots before saving.
Use `--include-labeled` to inspect/correct generated or previously reviewed labels. Images are
shown at original resolution; the editor is intended for modest capture resolutions such as
640×360. Other annotation tools may be used if exported masks follow this manifest contract.

## Capture sessions and splits

Use the same session ID across cameras recorded in one session and the same scene ID for repeated
views of the same arrangement. Split assignment is a deterministic hash of the session (simulation:
scene seed), approximately 60% development, 20% validation, 20% test over many groups. It is not an
exact quota; the pilot may not contain every split. The loader rejects sessions or scenes spanning
multiple splits within a manifest. Merge sessions before tuning/evaluation to check their grouping
together; include both cameras and all observation poses of a scene in the same split.

The merge tool preserves IDs for session/scene grouping while prefixing image IDs and paths.
If you need to rebalance a small dataset, assign entire connected session/scene groups together
before fitting settings, and preserve the resulting manifest. Do not move individual frames.

## Evaluate and fit

`evaluate_vision_dataset.py` accepts `--split`, `--source`, `--camera`, `--hsv-config`, and
`--min-area`. Use identical filters/settings for paired comparisons. A run with no labeled images
in the selected split/filter fails with an explanation rather than reporting a perfect empty score.

Matching uses same-color bounding-box IoU, default 0.25, with maximum-cardinality one-to-one
assignment; it does not choose detections by their ground-truth center error. Pixel metrics compare
the actual post-morphology color masks to the union of ring masks, preserving ring holes. They do
not fill contour holes as the existing contour detector does. All pixels outside ignore masks are
scored, including distractors. A detection entirely within an ignore region is excluded; partially
ignored detections remain subject to matching. Targets fully covered by ignore masks are unscored.

Keep pixel segmentation, object selection, and opening-center errors separate. A blue liquid region
may be correct as a color region but incorrect as a ring target. Missing centers are not assigned
zero error, and unavailable targets do not enter recall denominators. Center errors remain in
pixels until calibration establishes the image-to-robot relationship. The future wrist alignment
target is the calibrated projection of the pipette axis, which need not be the image center.

The HSV fitting command uses labeled development pixels only, filtered by camera and source. It
excludes very dark/achromatic samples, unwraps red hue at 0/179, and proposes 0.5th–99.5th percentile
intervals plus H=3/S,V=20 margins. It preserves the chosen base configuration's area/kernel settings.
This is a candidate generator, not proof that new ranges improve validation performance. It rejects
missing colors and never overwrites an existing configuration file. Avoid testing multiple candidates
on the held-out test set; reserve that split for the selected configuration.

## Next milestones

1. Review the simulation pilot masks, coverage, and known seed-26 association failure.
2. Capture and review physical pilot sessions with the intended side/wrist cameras and rings.
3. Expand to 200–300 images, fit camera-specific candidates, and compare validation outcomes.
4. Develop rack localization and ring-specific geometry using the same labels.
5. Calibrate cameras/tool, then add observation-pose selection and closed-loop wrist alignment
   before integrating aspiration.

## Initial execution results

The tooling was exercised with OpenCV 5.0.0, NumPy 2.x, and MuJoCo 3.17.0. A generated pilot over
scene seeds 0–3 contains 58 images: 30 development and 28 validation, including two missing-ring
challenge frames. No test split was evaluated. Labels remain `generated`; previews were spot-checked,
and a full human review plus physical-camera collection is still required.

Using the unchanged baseline on the 26 wrist validation images from seeds 0 and 2:

| Metric | Baseline | Development-fitted wrist candidate |
|---|---:|---:|
| Matched / visible rings | 62 / 75 | 62 / 75 |
| Extra detections | 29 | 55 |
| Requested rings matched / expected | 21 / 25 | 21 / 25 |
| Mean matched opening-center error | 4.733 px | 4.031 px |

The candidate was fitted on development seed 1 only. Its lower mean center error does not outweigh
the increased extra detections, so baseline defaults were retained. In particular, randomized blue
background pixels can merge with a blue ring into a large contour; adjusting HSV bounds alone does
not solve ring selection. Ready-pose coverage also includes an unavailable requested ring, reported
as requiring another observation pose. These are pipeline checks on a small synthetic dataset,
not estimates of physical-camera performance.

The original and updated randomized evaluators both returned 70 correct / 29 invalid / 1 wrong-valid
for seeds 0–99 on this environment, with the wrong-valid prediction at seed 26. The historical
70/30/0 result is retained in the roadmap with this reproduction note.
