"""Prepare the real-robot (sim-to-real) media for the project website (run in the `mujoco` conda env).

Inputs : sim2real/IMG_3993.MOV, IMG_3994.MOV, IMG_3995.MOV   phone videos of three closed-loop dry runs, one per rack slot
         sim2real/IMG_3986.JPG                                setup photo
Writes : website/assets/video/real_slot{1,2,3}.mp4, .webp    clips cut at the end of the pour, sped up, no audio
         website/assets/img/real_setup.webp                  16:9 crop of the setup photo

Each clip stops where the wrist starts rolling back after the pour; the scripted return of the tube to the rack
that follows is left out. All metadata (capture time, GPS location) and audio are dropped.

Usage  : python scripts/site/process_real_media.py
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "sim2real"
OUT = ROOT / "website" / "assets"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

SPEED = 4          # playback speed-up shown on the page as "4×"
FPS = 30
WIDTH = 1280
# clip name -> (source video, end of the pour in seconds of the source video)
CLIPS = {
    "real_slot1": ("IMG_3993.MOV", 31.5),   # slot nearest the dish (recording starts mid-approach)
    "real_slot2": ("IMG_3994.MOV", 33.5),   # middle slot
    "real_slot3": ("IMG_3995.MOV", 34.0),   # far slot
}
PHOTO = "IMG_3986.JPG"
PHOTO_CROP = (0.0945, 0.0545, 1.0, 0.7333)  # left, top, right, bottom as fractions of the upright photo (16:9)


def ff(*args: str) -> None:
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *args], check=True)


def main() -> None:
    (OUT / "video").mkdir(parents=True, exist_ok=True)
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    for name, (src, t_end) in CLIPS.items():
        mp4 = OUT / "video" / f"{name}.mp4"
        ff("-t", f"{t_end:.2f}", "-i", str(SRC / src), "-an", "-sn", "-dn",   # -t before -i: cut the source
           "-map_metadata", "-1", "-map_chapters", "-1",
           "-vf", f"setpts=PTS/{SPEED},fps={FPS},scale={WIDTH}:-2",
           "-c:v", "libx264", "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(mp4))
        png = OUT / "video" / f"{name}_poster.png"
        ff("-i", str(mp4), "-frames:v", "1", str(png))
        Image.open(png).convert("RGB").save(OUT / "video" / f"{name}.webp", quality=80, method=6)
        png.unlink()
        print(f"{name}: {t_end:.1f} s real time -> {t_end / SPEED:.1f} s, {mp4.stat().st_size / 1e6:.1f} MB")

    im = ImageOps.exif_transpose(Image.open(SRC / PHOTO)).convert("RGB")
    w, h = im.size
    l, t, r, b = PHOTO_CROP
    im = im.crop((round(l * w), round(t * h), round(r * w), round(b * h))).resize((1600, 900), Image.LANCZOS)
    clean = Image.new("RGB", im.size)          # fresh image: no EXIF or GPS carried over
    clean.paste(im)
    clean.save(OUT / "img" / "real_setup.webp", quality=82, method=6)
    print("real_setup.webp", clean.size)


if __name__ == "__main__":
    main()
