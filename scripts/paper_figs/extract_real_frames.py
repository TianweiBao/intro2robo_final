"""Extract the real-robot stills used in the report (run in the `mujoco` conda env, which has imageio-ffmpeg).

Inputs : sim2real/IMG_3994.MOV   phone video of the middle-slot dry run
         sim2real/IMG_3986.JPG   setup photo
Writes : outputs/paper_figs_raw/real/frame_<t>.png and setup.png
         Frames are decoded to fresh PNGs and the photo is copied pixel-by-pixel into a new image,
         so no capture time, GPS location or other metadata reaches the figure.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "sim2real"
OUT = ROOT / "outputs" / "paper_figs_raw" / "real"
VIDEO = "IMG_3994.MOV"
TIMES = (7.0, 10.0, 19.0, 32.0)  # grasp, lift, carry, pour (seconds into the recording)
PHOTO = "IMG_3986.JPG"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    for t in TIMES:
        subprocess.run([ff, "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(SRC / VIDEO), "-frames:v", "1",
                        "-map_metadata", "-1", str(OUT / f"frame_{t:04.1f}.png")], check=True)
    im = ImageOps.exif_transpose(Image.open(SRC / PHOTO)).convert("RGB")
    im.thumbnail((2400, 2400), Image.LANCZOS)
    clean = Image.new("RGB", im.size)
    clean.paste(im)
    clean.save(OUT / "setup.png")
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
