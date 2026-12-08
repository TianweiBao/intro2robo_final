"""Export a 3D-printable, watertight 2-manifold binary STL (in mm) for the 70 mm destination dish.

Matches `pour_sim/specs.py` & `pour_sim/scene_builder.py` (`DISH`, `DISH_WALL`, `DISH_FLOOR_Z`, `dish_trim`):
  - Units: millimeters (mm) — loads at exact 1:1 scale on https://duke.3dprinteros.com/.
  - Inner cavity: 66.0 mm ID (r = 33.0 mm) x 42.0 mm deep (~143 mL capacity, >4.5x the 30 mL pour).
  - Wall & floor: 2.0 mm cylindrical wall (70.0 mm OD, exact 5x multiple of 0.4 mm nozzle for leak-free
    concentric perimeters), 3.0 mm solid floor (z = 0..3.0 mm), plus a 15.0 mm perimeter circular
    tape-down base flange (100.0 mm OD: 3.0 mm thick flat pad, 1.5 mm x 45-deg reinforcing fillet into
    the 70.0 mm OD wall, and 3.0 mm smooth outer edge taper down to 1.8 mm rim) for easy taping to the
    workbench.
  - Internal 1.5 mm x 45 deg floor-corner fillet to eliminate perimeter/floor seam leaks, plus smooth
    0.5 mm chamfered top rim (z = 45.0 mm).
  - Zero overhangs (0.0 deg max overhang above z = 0 -> prints 100% support-free!).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from pour_sim import specs as S  # noqa: E402
from scripts.export_tube_rack_stl import audit_manifold_mesh, write_binary_stl  # noqa: E402


def build_dish_mesh_mm(n_seg: int = 128, flange_mm: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """Revolve exact (r, z) dish profile around Z to form a 100% watertight 2-manifold solid in mm."""
    r_in = S.DISH.radius * 1000.0                      # 33.0 mm (66.0 mm ID)
    wall = S.DISH_WALL * 1000.0                        # 2.0 mm
    r_out = r_in + wall                                # 35.0 mm (70.0 mm OD)
    floor_z = S.DISH_FLOOR_Z * 1000.0                  # 3.0 mm
    total_h = S.DISH_HEIGHT * 1000.0                   # 45.0 mm
    flange_mm = max(0.0, float(flange_mm))

    # Closed CCW profile in (r, z) from bottom center (0, 0) around exterior/rim to inner floor center (0, 3.0)
    if flange_mm > 0.0:
        r_flange = r_out + flange_mm                   # 50.0 mm (100.0 mm OD circular tape-down flange)
        flange_h = 3.0                                 # rigid 3.0 mm flat pad matching dish floor & rack flange
        flange_edge_h = 1.8                            # sturdy 1.8 mm vertical outer rim (9 layers @ 0.2 mm)
        fillet_w = min(1.5, flange_mm * 0.25)          # 1.5 mm x 45-deg reinforcing fillet into cylinder wall
        bevel_w = min(3.0, max(0.0, flange_mm - fillet_w) * 0.5)  # 3.0 mm smooth outer edge taper for tape
        base_rz = [
            (r_flange, 0.0),                           # outer bottom edge on build plate (z = 0)
            (r_flange, flange_edge_h),                 # sturdy outer rim (z = 1.8 mm)
            (r_flange - bevel_w, flange_h),            # smooth ~22-deg outer edge ramp to flat tape pad
            (r_out + fillet_w, flange_h),              # inner end of flat tape pad
            (r_out, flange_h + fillet_w),              # 45-deg reinforcing fillet into 70.0 mm OD main wall
        ]
    else:
        r_foot = r_out + 1.5                           # legacy 73.0 mm OD base trim collar
        base_rz = [
            (r_foot, 0.0),
            (r_foot, 4.0),
            (r_out, 5.5),
        ]

    ring_rz = [
        *base_rz,
        (r_out, total_h - 0.5), # top of outer cylindrical wall
        (r_out - 0.5, total_h), # outer 45-deg rim chamfer (z = 45.0 mm)
        (r_in + 0.5, total_h),  # inner rim lip (z = 45.0 mm)
        (r_in, total_h - 0.5),  # inner 45-deg rim chamfer to 66.0 mm ID
        (r_in, floor_z + 1.5),  # bottom of inner cylindrical wall
        (r_in - 1.5, floor_z),  # 45-deg leak-proof inner floor fillet (z = 3.0 mm)
    ]

    verts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]  # idx 0: bottom center
    ring_start: list[int] = []
    angles = [2.0 * math.pi * k / n_seg for k in range(n_seg)]

    for r, z in ring_rz:
        ring_start.append(len(verts))
        for a in angles:
            verts.append((r * math.cos(a), r * math.sin(a), z))

    idx_inner_center = len(verts)
    verts.append((0.0, 0.0, floor_z))

    faces: list[tuple[int, int, int]] = []

    # 1. Bottom flat disk (outward normal = -Z)
    s0 = ring_start[0]
    for k in range(n_seg):
        k1 = (k + 1) % n_seg
        faces.append((0, s0 + k1, s0 + k))

    # 2. Revolved quad strips along outer wall -> rim -> inner wall -> floor fillet
    for m in range(len(ring_rz) - 1):
        sa = ring_start[m]
        sb = ring_start[m + 1]
        for k in range(n_seg):
            k1 = (k + 1) % n_seg
            faces.append((sa + k, sa + k1, sb + k1))
            faces.append((sa + k, sb + k1, sb + k))

    # 3. Inner floor disk (outward normal = +Z)
    s_last = ring_start[-1]
    for k in range(n_seg):
        k1 = (k + 1) % n_seg
        faces.append((s_last + k, s_last + k1, idx_inner_center))

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def render_dish_preview(stl_path: Path, out_png: Path) -> None:
    """Load exported dish .STL into MuJoCo and render empty isometric, cross-angle, & 30 mL filled views."""
    # 30 mL (30,000 uL) fill height inside r = 33.0 mm dish: h = 30e-6 / (pi * 0.033^2) = 8.77 mm
    h_30ml = S.DISH.height_of_volume(S.DEFAULT_TUBE_VOLUME_UL)

    base_xml = f"""
    <mujoco model="stl_dish_preview">
      <visual>
        <headlight ambient="0.36 0.36 0.40" diffuse="0.48 0.48 0.48" specular="0.18 0.18 0.18"/>
        <global offwidth="1280" offheight="720"/>
      </visual>
      <asset>
        <mesh name="dish_stl" file="{stl_path.resolve()}" scale="0.001 0.001 0.001"/>
        <material name="pla_clear" rgba="0.988 0.604 0.196 1.0" specular="0.28" shininess="0.35"/>
        <material name="pla_trans" rgba="0.988 0.604 0.196 0.72" specular="0.32" shininess="0.45"/>
        <material name="bed_dark" rgba="0.16 0.18 0.22 1" specular="0.2" shininess="0.3"/>
      </asset>
      <worldbody>
        <light pos="0.18 -0.24 0.38" dir="-0.4 0.55 -0.72" diffuse="0.78 0.78 0.75" castshadow="true"/>
        <light pos="-0.22 0.20 0.32" dir="0.45 -0.45 -0.75" diffuse="0.42 0.44 0.48" castshadow="false"/>
        <geom type="box" size="0.085 0.085 0.002" pos="0 0 -0.002" material="bed_dark" contype="0" conaffinity="0"/>
        <geom name="dish_geom" type="mesh" mesh="dish_stl" material="pla_clear" contype="0" conaffinity="0"/>
        <camera name="iso" pos="0.135 -0.145 0.120" xyaxes="0.74 0.67 0 -0.37 0.41 0.83" fovy="42"/>
        <camera name="side" pos="0 -0.185 0.028" xyaxes="1 0 0 0 0.04 1" fovy="28"/>
      </worldbody>
    </mujoco>
    """
    m1 = mujoco.MjModel.from_xml_string(base_xml)
    d1 = mujoco.MjData(m1)
    mujoco.mj_forward(m1, d1)
    r1 = mujoco.Renderer(m1, 360, 480)
    r1.update_scene(d1, camera="iso")
    img_iso = r1.render().copy()
    r1.update_scene(d1, camera="side")
    img_side = r1.render().copy()
    r1.close()

    # Filled check with 30 mL blue poured liquid inside translucent dish
    liq_xml = (
        f'<geom type="cylinder" size="{S.DISH.radius - 0.0005} {h_30ml / 2.0}" '
        f'pos="0 0 {S.DISH_FLOOR_Z + h_30ml / 2.0}" rgba="0.12 0.34 0.88 0.88" contype="0" conaffinity="0"/>'
    )
    filled_xml = base_xml.replace('material="pla_clear" contype', 'material="pla_trans" contype').replace(
        "</worldbody>", liq_xml + "</worldbody>"
    )
    m2 = mujoco.MjModel.from_xml_string(filled_xml)
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    r2 = mujoco.Renderer(m2, 360, 480)
    r2.update_scene(d2, camera="iso")
    img_filled = r2.render().copy()
    r2.close()

    panel = np.concatenate((img_iso, img_side, img_filled), axis=1)
    im = Image.fromarray(panel)
    draw = ImageDraw.Draw(im)
    labels = [
        "1. Printable Dish STL Isometric (70 mm OD + 15 mm Flange)",
        "2. Side Profile (100 mm Tape Flange, 0° Overhang)",
        f"3. 30 mL Poured Fill Check (h = {h_30ml*1000:.1f} mm / 42 mm)",
    ]
    for idx, text in enumerate(labels):
        x0 = idx * 480
        draw.rectangle((x0, 0, x0 + 480, 28), fill=(20, 24, 30))
        draw.text((x0 + 12, 7), text, fill=(240, 245, 250))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "printable" / "pour_dish_70mm.stl")
    ap.add_argument("--flange-mm", type=float, default=15.0, help="Circular tape-down base flange width (mm)")
    args = ap.parse_args()

    verts, faces = build_dish_mesh_mm(n_seg=128, flange_mm=args.flange_mm)
    stats = audit_manifold_mesh(verts, faces)
    base_od = int(round(70.0 + 2.0 * args.flange_mm)) if args.flange_mm > 0.0 else 73
    write_binary_stl(args.out, verts, faces, f"Intro2Robo 70mm OD x 45mm pour dish ({base_od}mm base) - units: mm")
    preview_png = ROOT / "outputs" / "pour_dish_70mm_preview.png"
    render_dish_preview(args.out, preview_png)
    print(f"Exported {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")
    print(f"  Audit: {stats}")
    print(f"  Preview: {preview_png}")


if __name__ == "__main__":
    main()
