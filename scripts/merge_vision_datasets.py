"""Combine capture sessions into a portable dataset, preserving grouped splits."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipette_sim.vision_dataset import dataset_path, load_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    loaded = [load_dataset(path) for path in args.manifests]
    # Validate split groups before copying anything.
    groups = {}
    for _, data in loaded:
        for item in data["images"]:
            for field in ("session_id", "scene_id"):
                key = (item["source"], field, item[field])
                if key in groups and groups[key] != item["split"]:
                    parser.error(f"Split leakage: {field}={item[field]}")
                groups[key] = item["split"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    merged = dict(schema_version=1, images=[], capture_failures=[])
    seen_images = set()
    for index, (root, data) in enumerate(loaded):
        prefix = f"part_{index:03d}"

        def copy_path(relative):
            source = dataset_path(root, relative)
            destination = Path(prefix) / relative
            (args.output_dir / destination).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, args.output_dir / destination)
            return destination.as_posix()

        for original in data["images"]:
            item = copy.deepcopy(original)
            source_path = dataset_path(root, item["image"])
            if source_path in seen_images:
                parser.error(f"Same image supplied more than once: {source_path.name}")
            seen_images.add(source_path)
            item["id"] = prefix + "_" + item["id"]
            item["image"] = copy_path(item["image"])
            if item.get("ignore_mask"):
                item["ignore_mask"] = copy_path(item["ignore_mask"])
            for target in item.get("targets", []):
                if target.get("mask"):
                    target["mask"] = copy_path(target["mask"])
            merged["images"].append(item)
        merged["capture_failures"].extend(data.get("capture_failures", []))
    manifest = args.output_dir / "manifest.json"
    manifest.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    load_dataset(manifest)
    print(f"Merged {len(merged['images'])} images into {manifest}")


if __name__ == "__main__":
    main()
