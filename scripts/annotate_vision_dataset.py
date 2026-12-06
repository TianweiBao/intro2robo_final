"""Small OpenCV mask/center editor for physical captures and generated-label review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipette_sim.basin_vision import DRAW_BGR  # noqa: E402
from pipette_sim.vision_dataset import VISIBILITY, dataset_path, load_dataset, read_mask  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--include-labeled", action="store_true", help="also review generated/reviewed images")
    args = parser.parse_args()
    root, dataset = load_dataset(args.manifest)
    (root / "masks").mkdir(exist_ok=True)
    print("1/2/3 select logical tube; p cycles physical slot; k cycles color; v cycles visibility; m paint ring; i ignore; c center;")
    print("u clears center; r drag rack box; left paints/right erases; [/] brush size; s save reviewed; n skip; q quit.")
    print("Whole-tube color captures use region IDs, not tube identities/centers. X clears the active mask.")
    print('G: click polygon vertices, right click undoes a vertex, Enter fills; M returns to paint/erase.')
    print("Review all three regions. Mark absent targets outside/occluded; S can review a negative frame with all regions unavailable.")
    for index, item in enumerate(dataset["images"]):
        if item["annotation_status"] != "pending" and not args.include_labeled:
            continue
        bgr = cv2.imread(str(dataset_path(root, item["image"])))
        shape = bgr.shape[:2]
        whole_tube = item.get('target_type', 'ring') == 'tube_color_region'
        existing = {t.get("tube_name") or t["id"]: t for t in item.get("targets", [])}
        targets, masks = [], []
        for slot, color in enumerate(("red", "blue", "green"), 1):
            name = f"region_{slot}" if whole_tube else f"tube_{slot}"
            default = dict(id=name, color=color, visibility="outside", opening_center_px=None)
            if not whole_tube:
                default['tube_name'] = name
            target = dict(existing.get(name, default))
            mask = read_mask(root, target["mask"], shape).astype(np.uint8) * 255 if target.get("mask") else np.zeros(shape, np.uint8)
            targets.append(target)
            masks.append(mask)
        state = dict(slot=0, mode="mask", brush=4, drawing=False, erase=False, start=None, polygon=[],
                     rack=item.get("rack_bbox_px"), ignore=read_mask(root, item["ignore_mask"], shape).astype(np.uint8) * 255
                     if item.get("ignore_mask") else np.zeros(shape, np.uint8))
        window = "Whole-tube color labels" if whole_tube else "Ring labels (original resolution)"

        def mouse(event, x, y, flags, parameter):
            if state['mode'] == 'polygon':
                if event == cv2.EVENT_LBUTTONDOWN:
                    state['polygon'].append([x,y])
                elif event == cv2.EVENT_RBUTTONDOWN and state['polygon']:
                    state['polygon'].pop()
                return
            if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                if state["mode"] == "center":
                    if event == cv2.EVENT_LBUTTONDOWN:
                        targets[state["slot"]]["opening_center_px"] = [x, y]
                    return
                state.update(drawing=True, erase=event == cv2.EVENT_RBUTTONDOWN, start=(x, y))
            if state["drawing"] and state["mode"] in ("mask", "ignore"):
                selected = masks[state["slot"]] if state["mode"] == "mask" else state["ignore"]
                cv2.line(selected, state["start"], (x, y), 0 if state["erase"] else 255, 2 * state["brush"] + 1)
                state["start"] = (x, y)
                if state["mode"] == "mask" and not state["erase"]:
                    targets[state["slot"]]["visibility"] = "visible"
            if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                if state["drawing"] and state["mode"] == "rack":
                    sx, sy = state["start"]
                    state["rack"] = [min(x, sx), min(y, sy), abs(x - sx) + 1, abs(y - sy) + 1]
                state["drawing"] = False

        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, mouse)
        while True:
            overlay = bgr.copy()
            for target, mask in zip(targets, masks):
                overlay[mask > 0] = DRAW_BGR[target["color"]]
            overlay[state["ignore"] > 0] = (255, 255, 255)
            overlay = cv2.addWeighted(bgr, 0.55, overlay, 0.45, 0)
            for target in targets:
                if target.get("opening_center_px") is not None:
                    cv2.drawMarker(overlay, tuple(round(v) for v in target["opening_center_px"]), (255, 255, 255), cv2.MARKER_CROSS, 12)
            if state["rack"]:
                x, y, w, h = state["rack"]
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 255, 255), 1)
            active = targets[state["slot"]]
            if state['polygon']:
                cv2.polylines(overlay,[np.asarray(state['polygon'],np.int32)],False,DRAW_BGR[active['color']],1)
            text = f"{index + 1}/{len(dataset['images'])} {active['id']} {active.get('slot_id', '?')} {active['color']} {active['visibility']} {state['mode']} brush={state['brush']}"
            cv2.putText(overlay, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.imshow(window, overlay)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                return
            if key in (ord("1"), ord("2"), ord("3")):
                state["slot"] = key - ord("1")
                state['polygon'] = []
            elif key == ord('g'):
                state.update(mode='polygon',polygon=[],drawing=False)
            elif key in (10,13) and state['mode'] == 'polygon' and len(state['polygon']) >= 3:
                cv2.fillPoly(masks[state['slot']],[np.asarray(state['polygon'],np.int32)],255)
                active['visibility'] = 'visible'
                state['polygon'] = []
            elif key in (ord("m"), ord("i"), ord("c"), ord("r")) and not (whole_tube and key == ord('c')):
                state["mode"] = {ord("m"): "mask", ord("i"): "ignore", ord("c"): "center", ord("r"): "rack"}[key]
                state["drawing"] = False
            elif key == ord("u"):
                active["opening_center_px"] = None
            elif key == ord("k"):
                colors = list(DRAW_BGR)
                active["color"] = colors[(colors.index(active["color"]) + 1) % 3]
            elif key == ord("p") and not whole_tube:
                slots = [None, "slot_1", "slot_2", "slot_3", "slot_4"]
                active["slot_id"] = slots[(slots.index(active.get("slot_id")) + 1) % len(slots)]
            elif key == ord("v"):
                active["visibility"] = VISIBILITY[(VISIBILITY.index(active["visibility"]) + 1) % len(VISIBILITY)]
            elif key == ord('x'):
                masks[state['slot']][:] = 0
                active.update(visibility='outside', opening_center_px=None)
            elif key in (ord("["), ord("]")):
                state["brush"] = max(1, min(40, state["brush"] + (1 if key == ord("]") else -1)))
            elif key == ord("n"):
                break
            elif key == ord("s"):
                slots = [t["slot_id"] for t in targets if t.get("slot_id")]
                if len(slots) != len(set(slots)):
                    print("Each logical tube must use a different physical slot.")
                    continue
                if any(t["visibility"] in ("visible", "partial") and not (m.astype(bool) & ~(state["ignore"] > 0)).any()
                       for t, m in zip(targets, masks)):
                    print("Visible/partial targets require nonempty masks outside ignore areas.")
                    continue
                if whole_tube:
                    occupancy = sum((mask > 0) & (state['ignore'] == 0) for target, mask in zip(targets, masks)
                                    if target['visibility'] in ('visible', 'partial'))
                    if np.any(occupancy > 1):
                        print('Masks overlap: erase overlap or mark ambiguous pixels ignored before saving.')
                        continue
                for slot, (target, mask) in enumerate(zip(targets, masks), 1):
                    relative = f"masks/manual_{index:05d}_{'region' if whole_tube else 'tube'}_{slot}.png"
                    if not cv2.imwrite(str(root / relative), mask):
                        raise RuntimeError("Could not write ring mask")
                    target["mask"] = relative
                ignore_path = f"masks/manual_{index:05d}_ignore.png"
                if not cv2.imwrite(str(root / ignore_path), state["ignore"]):
                    raise RuntimeError("Could not write ignore mask")
                item.update(targets=targets, ignore_mask=ignore_path, rack_bbox_px=state["rack"],
                            annotation_status="reviewed", all_targets_labeled=True)
                # Complete visible side rows can supply association truth; otherwise leave truth unset.
                if not whole_tube:
                    colors = {t["tube_name"]: t["color"] for t in targets}
                    if len(set(colors.values())) == 3 and all(t["visibility"] in ("visible", "partial") for t in targets):
                        item["truth_tube_colors"] = colors
                args.manifest.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
                print(f"Reviewed {item['id']}")
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
