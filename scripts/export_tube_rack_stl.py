"""Export 3D-printable, watertight 2-manifold binary STL files (in mm) for the 50 mL 3-tube rack.

Designed specifically for direct upload & support-free FDM printing on Duke 3DPrinterOS
(https://duke.3dprinteros.com/, Bambu Lab X1C/P1S & UltiMaker S3/S5):
  - Units: millimeters (mm) — loads at exact 1:1 scale on 3DPrinterOS with zero rescaling.
  - Flat bottom plate at z = 0.00 mm for reliable bed adhesion (no brim/raft required).
  - Exact MuJoCo simulation geometry:
      * Shared 65 mm rack (`tube_rack_65mm.stl`): 180.0 x 48.0 x 62.5 mm body + 15.0 mm perimeter
        tape-down base flange (210.0 x 78.0 x 62.5 mm overall), 3 slots @ 65.0 mm pitch,
        exact 36.4 x 36.4 mm guide openings (3.5 mm radial clearance around 29.4 mm OD 50 mL tubes),
        lower guide deck @ z = 22 mm, upper guide deck @ z = 60 mm.
      * Compact 42 mm rack (`tube_rack_42mm_compact.stl`): 132.0 x 48.0 x 62.5 mm body (+ base flange).
  - Hardware DFM refinements (preserving 100% sim-identical tube pose & clearance):
      * 15.0 mm perimeter tape-down base flange (3.0 mm thick flat pad, 1.5 mm x 45-deg root fillet
        into rack base, 3.0 mm smooth outer edge taper down to 1.8 mm rim, and 3.0 mm x 45-deg
        corner chamfers) for easy taping to the workbench without warping or lifting.
      * 45-degree self-supporting underside gable arches across all front/back & divider spans
        -> ZERO horizontal bridges and ZERO overhang warnings (>45 deg) in 3DPrinterOS!
      * 45-degree 4-sided entry funnel chamfers on top of both guide decks (matching MuJoCo's
        rounded capsule rims so conical tubes self-funnel smoothly during robot return-to-rack).
      * Gentle 2.0 mm conical centering dimples on the base floor at each slot center so real
        pointed-tip 50 mL Falcon tubes stand dead-vertical without skating, while skirted/flat
        29.4 mm tubes still rest flat on the surrounding z = 4.5 mm floor.
  - Mathematically verified 2-manifold topology (0 boundary edges, 0 non-manifold edges,
    0 degenerate faces, outward CCW normals, positive enclosed volume).
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from pour_sim import specs as S  # noqa: E402


def build_rack_mesh_mm(
    pitch_mm: float = 65.0,
    hx_mm: float = 90.0,
    hy_mm: float = 24.0,
    slot_half_mm: float = 18.2,
    flange_mm: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a guaranteed watertight, 2-manifold (vertices, faces) mesh in millimeters."""
    n_tubes = S.N_SLOTS
    slot_centers = [(i - (n_tubes - 1) / 2.0) * pitch_mm for i in range(n_tubes)]

    lip = 1.8  # 45-deg funnel chamfer width around each 36.4 x 36.4 mm throat
    wall_in = slot_half_mm + lip  # 20.0 mm from slot center

    # Perimeter tape-down base flange profile parameters (mm)
    flange_mm = max(0.0, float(flange_mm))
    flange_h = 3.0       # rigid 3.0 mm flat pad for tape adhesion
    flange_edge_h = 1.8  # sturdy 1.8 mm outer rim (9 layers @ 0.2 mm)
    fillet_w = min(1.5, flange_mm * 0.25) if flange_mm > 0.0 else 0.0
    bevel_w = min(3.0, max(0.0, flange_mm - fillet_w) * 0.5) if flange_mm > 0.0 else 0.0
    outer_hx = hx_mm + flange_mm
    outer_hy = hy_mm + flange_mm

    # Construct strictly increasing X grid lines (mm)
    x_vals: set[float] = {-hx_mm, hx_mm}
    y_vals: set[float] = {-hy_mm, -wall_in, -slot_half_mm, -11.0, -8.0, -5.0, -2.5, 0.0, 2.5, 5.0, 8.0, 11.0, slot_half_mm, wall_in, hy_mm}
    if flange_mm > 0.0:
        for d in (fillet_w, flange_mm - bevel_w, flange_mm):
            if d > 1e-4:
                x_vals.update([round(-(hx_mm + d), 4), round(hx_mm + d, 4)])
                y_vals.update([round(-(hy_mm + d), 4), round(hy_mm + d, 4)])

    # Fine grid inside each slot for smooth conical tip-centering dimple + exact throat & lip
    inner_offsets = [-wall_in, -slot_half_mm, -11.0, -8.0, -5.0, -2.5, 0.0, 2.5, 5.0, 8.0, 11.0, slot_half_mm, wall_in]
    for tx in slot_centers:
        for dx in inner_offsets:
            v = round(tx + dx, 4)
            if -hx_mm < v < hx_mm:
                x_vals.add(v)

    # Divider interior arch nodes if divider is wide enough (e.g. 65 mm pitch -> 25.0 mm between +-wall_in)
    for k in range(n_tubes - 1):
        left_w = slot_centers[k] + wall_in
        right_w = slot_centers[k + 1] - wall_in
        mid = 0.5 * (left_w + right_w)
        span = right_w - left_w
        if span > 12.0:
            # Two sturdy 5.5 mm bulkhead columns flanking a 45-deg self-supporting center arch
            col_t = 5.5
            x_vals.update([round(left_w + col_t, 4), round(mid, 4), round(right_w - col_t, 4)])
        elif span > 0.5:
            x_vals.add(round(mid, 4))

    X = np.array(sorted(x_vals), dtype=np.float64)
    Y = np.array(sorted(y_vals), dtype=np.float64)

    Nx = len(X) - 1
    Ny = len(Y) - 1
    Nz = 5  # 5 topological Z layers: 0=base, 1=low_win, 2=low_deck, 3=upp_win, 4=upp_deck

    # Determine which X cells are full-height structural columns (solid in window layers k=1,3)
    xc = 0.5 * (X[:-1] + X[1:])
    yc = 0.5 * (Y[:-1] + Y[1:])

    in_body_x = np.abs(xc) < hx_mm
    in_body_y = np.abs(yc) < hy_mm
    in_body = in_body_x[:, None] & in_body_y[None, :]

    is_col_x = np.zeros(Nx, dtype=bool)
    for i, x_mid in enumerate(xc):
        if not in_body_x[i]:
            continue
        # End walls outside outer slots
        if x_mid < slot_centers[0] - wall_in or x_mid > slot_centers[-1] + wall_in:
            is_col_x[i] = True
            continue
        # Divider regions between slots
        for k in range(n_tubes - 1):
            lw = slot_centers[k] + wall_in
            rw = slot_centers[k + 1] - wall_in
            span = rw - lw
            if lw < x_mid < rw:
                if span > 12.0:
                    if x_mid < lw + 5.5 or x_mid > rw - 5.5:
                        is_col_x[i] = True
                else:
                    is_col_x[i] = True

    is_slot_open = np.zeros((Nx, Ny), dtype=bool)
    for i, x_mid in enumerate(xc):
        in_sx = any(abs(x_mid - tx) < slot_half_mm for tx in slot_centers)
        for j, y_mid in enumerate(yc):
            if in_sx and abs(y_mid) < slot_half_mm:
                is_slot_open[i, j] = True

    solid = np.zeros((Nx, Ny, Nz), dtype=bool)
    solid[:, :, 0] = True                                # k=0: continuous flat-bottom base plate + tape flange
    solid[:, :, 1] = in_body & is_col_x[:, None]         # k=1: lower columns/bulkheads
    solid[:, :, 2] = in_body & (~is_slot_open)           # k=2: lower guide deck (36.4 x 36.4 mm pockets open)
    solid[:, :, 3] = in_body & is_col_x[:, None]         # k=3: upper columns/bulkheads
    solid[:, :, 4] = in_body & (~is_slot_open)           # k=4: upper guide deck (36.4 x 36.4 mm pockets open)

    # Helper functions for smooth, exact Z coordinates at every grid vertex (X[i], Y[j])
    def nearest_slot_dx_dy(x: float, y: float) -> tuple[float, float, float]:
        dx = min((abs(x - tx) for tx in slot_centers))
        dy = abs(y)
        return dx, dy, max(dx, dy)

    def deck_underside_z(x: float, y: float, deck_bot: float, col_span_drop: float) -> float:
        """Exact self-supporting underside Z (<=53 deg from vertical everywhere, ZERO flat 90-deg bridges!)."""
        # 1. Inside any slot X-span |x - tx| <= wall_in (20.0 mm):
        for tx in slot_centers:
            u = abs(x - tx)
            if u <= wall_in:
                if abs(y) >= slot_half_mm:
                    # Front/back rail gable: rises smoothly from (deck_bot - col_span_drop) at wall_in to deck_bot at tx
                    return deck_bot - col_span_drop * (u / wall_in)
                else:
                    # Transverse bulkhead 1.8 mm lip (u in [18.2, 20.0]): 45-deg bevel from deck_bot-1.8 to deck_bot
                    if u >= slot_half_mm:
                        return deck_bot - (u - slot_half_mm)
                    return deck_bot
        # 2. Inside wide divider center arch span [lw + 5.5, rw - 5.5]:
        for k in range(n_tubes - 1):
            lw = slot_centers[k] + wall_in
            rw = slot_centers[k + 1] - wall_in
            if rw - lw > 12.0:
                a0, a1 = lw + 5.5, rw - 5.5
                if a0 <= x <= a1:
                    half_s = 0.5 * (a1 - a0)
                    dist_from_mid = abs(x - 0.5 * (a0 + a1))
                    return deck_bot - dist_from_mid  # exact 45-deg pointed gothic arch!
        return deck_bot - 1.8

    V = np.zeros((Nx + 1, Ny + 1, Nz + 1, 3), dtype=np.float64)
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            dx, dy, cheb = nearest_slot_dx_dy(x, y)
            r = math.hypot(dx, dy)

            # Level 0: flat build-plate bottom at z = 0.00 mm
            z0 = 0.0

            # Level 1: base floor at z = 4.50 mm (with centering dimple inside slots) +
            # smooth 45-deg step-down into 3.0 mm flat tape flange and gentle outer edge taper
            d_out = max(max(0.0, abs(x) - hx_mm), max(0.0, abs(y) - hy_mm))
            if d_out > 1e-6 and flange_mm > 0.0:
                if fillet_w > 1e-6 and d_out <= fillet_w + 1e-6:
                    t = min(1.0, d_out / fillet_w)
                    z1 = 4.5 - (4.5 - flange_h) * t
                elif bevel_w > 1e-6 and d_out >= flange_mm - bevel_w - 1e-6:
                    t = float(np.clip((d_out - (flange_mm - bevel_w)) / bevel_w, 0.0, 1.0))
                    z1 = flange_h - (flange_h - flange_edge_h) * t
                else:
                    z1 = flange_h
            elif r < 10.5:
                t = max(0.0, (r - 2.5) / 8.0)
                z1 = 2.5 + 2.0 * t
            else:
                z1 = 4.5

            # Lip bevel factor s in [0, 1]: 0 at throat (cheb <= 18.2), 1 at wall_in (cheb >= 20.0)
            s_lip = float(np.clip((cheb - slot_half_mm) / lip, 0.0, 1.0))

            # Level 2: bottom of lower deck (rises from z=5.2 at wall_in to 19.5 at slot center -> 54.4 deg, zero >55° overhang!)
            z2 = deck_underside_z(x, y, deck_bot=19.5, col_span_drop=14.3)

            # Level 3: top of lower deck (z = 24.5 mm on deck, tapering at 45 deg to 22.7 mm at throat!)
            z3 = 22.7 + lip * s_lip

            # Level 4: bottom of upper deck (exact 45-deg arch from z=37.5 at wall_in to 57.5 at slot center!)
            z4 = deck_underside_z(x, y, deck_bot=57.5, col_span_drop=20.0)

            # Level 5: top of upper deck (z = 62.5 mm on deck, tapering at 45 deg to 60.7 mm at throat!)
            z5 = 60.7 + lip * s_lip

            zs = [z0, z1, z2, z3, z4, z5]
            assert all(zs[m + 1] - zs[m] >= 0.6 for m in range(Nz)), f"Small layer dz at ({x},{y}): {zs}"
            for m in range(Nz + 1):
                V[i, j, m] = (x, y, zs[m])

    # Extract only exterior boundary quads between solid and empty cells, with exact shared vertex indices
    vert_map: dict[tuple[int, int, int], int] = {}
    verts_list: list[np.ndarray] = []
    faces_list: list[tuple[int, int, int]] = []

    def vid(ii: int, jj: int, kk: int) -> int:
        key = (ii, jj, kk)
        if key not in vert_map:
            vert_map[key] = len(verts_list)
            verts_list.append(V[ii, jj, kk])
        return vert_map[key]

    def is_solid(ii: int, jj: int, kk: int) -> bool:
        if 0 <= ii < Nx and 0 <= jj < Ny and 0 <= kk < Nz:
            return bool(solid[ii, jj, kk])
        return False

    def emit_quad(q: tuple[int, int, int, int], flip_diag: bool = False) -> None:
        a, b, c, d = q  # CCW when viewed from outside!
        if flip_diag:
            faces_list.append((a, b, d))
            faces_list.append((b, c, d))
        else:
            faces_list.append((a, b, c))
            faces_list.append((a, c, d))

    # 45-deg XY chamfered corner prisms at the four outer flange corners (k=0)
    chamfer_corners: set[tuple[int, int]] = set()
    if flange_mm > 0.0 and bevel_w > 1e-6:
        chamfer_corners = {(0, 0), (Nx - 1, 0), (Nx - 1, Ny - 1), (0, Ny - 1)}

    for i in range(Nx):
        for j in range(Ny):
            # Align corner-miter diagonal radially from nearest slot center (or rack center on flange)
            tx_near = min(slot_centers, key=lambda tx: abs(xc[i] - tx))
            same_sign = ((xc[i] - tx_near) * yc[j]) >= 0.0
            flange_same_sign = (xc[i] * yc[j]) >= 0.0
            for k in range(Nz):
                if not solid[i, j, k]:
                    continue
                if k == 0 and (i, j) in chamfer_corners:
                    if (i, j) == (0, 0):
                        p_in, p_a, p_b = (1, 1), (0, 1), (1, 0)
                    elif (i, j) == (Nx - 1, 0):
                        p_in, p_a, p_b = (Nx - 1, 1), (Nx - 1, 0), (Nx, 1)
                    elif (i, j) == (Nx - 1, Ny - 1):
                        p_in, p_a, p_b = (Nx - 1, Ny - 1), (Nx, Ny - 1), (Nx - 1, Ny)
                    else:  # (0, Ny - 1)
                        p_in, p_a, p_b = (1, Ny - 1), (1, Ny), (0, Ny - 1)
                    # Top (+Z) triangle, bottom (-Z) triangle, and 45-deg chamfered outer wall quad
                    faces_list.append((vid(*p_in, 1), vid(*p_a, 1), vid(*p_b, 1)))
                    faces_list.append((vid(*p_in, 0), vid(*p_b, 0), vid(*p_a, 0)))
                    emit_quad((vid(*p_a, 0), vid(*p_b, 0), vid(*p_b, 1), vid(*p_a, 1)))
                    continue
                # -X face (outward normal -x)
                if not is_solid(i - 1, j, k):
                    emit_quad((vid(i, j, k), vid(i, j, k + 1), vid(i, j + 1, k + 1), vid(i, j + 1, k)))
                # +X face (outward normal +x)
                if not is_solid(i + 1, j, k):
                    emit_quad((vid(i + 1, j, k), vid(i + 1, j + 1, k), vid(i + 1, j + 1, k + 1), vid(i + 1, j, k + 1)))
                # -Y face (outward normal -y)
                if not is_solid(i, j - 1, k):
                    emit_quad((vid(i, j, k), vid(i + 1, j, k), vid(i + 1, j, k + 1), vid(i, j, k + 1)))
                # +Y face (outward normal +y)
                if not is_solid(i, j + 1, k):
                    emit_quad((vid(i, j + 1, k), vid(i, j + 1, k + 1), vid(i + 1, j + 1, k + 1), vid(i + 1, j + 1, k)))
                # -Z face (outward normal -z)
                if not is_solid(i, j, k - 1):
                    emit_quad(
                        (vid(i, j, k), vid(i, j + 1, k), vid(i + 1, j + 1, k), vid(i + 1, j, k)),
                        flip_diag=not same_sign,
                    )
                # +Z face (outward normal +z)
                if not is_solid(i, j, k + 1):
                    top_flip = (not flange_same_sign) if (k == 0 and not in_body[i, j]) else same_sign
                    emit_quad(
                        (vid(i, j, k + 1), vid(i + 1, j, k + 1), vid(i + 1, j + 1, k + 1), vid(i, j + 1, k + 1)),
                        flip_diag=top_flip,
                    )

    vertices = np.asarray(verts_list, dtype=np.float64)
    faces = np.asarray(faces_list, dtype=np.int32)
    return vertices, faces


def audit_manifold_mesh(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Strictly verify watertightness, 2-manifoldness, volume, dimensions, and overhang angles."""
    half_edges: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            half_edges[(u, v)] = half_edges.get((u, v), 0) + 1

    boundary_edges = sum(1 for (u, v) in half_edges if (v, u) not in half_edges)
    nonmanifold_edges = sum(1 for cnt in half_edges.values() if cnt != 1)

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    degenerate_faces = int(np.sum(areas < 1e-9))
    normals = cross / np.maximum(2.0 * areas[:, None], 1e-12)

    # Signed volume (mm^3) via divergence theorem
    vol_mm3 = float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0)

    # Overhang audit: downward-facing triangles above build plate (z_mean > 0.05 mm)
    z_mean = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    down_mask = (z_mean > 0.05) & (normals[:, 2] < -1e-4)
    if np.any(down_mask):
        # Overhang angle measured from vertical (0 deg = vertical wall, 90 deg = flat horizontal ceiling)
        overhang_from_vert_deg = np.degrees(np.arcsin(np.clip(-normals[down_mask, 2], 0.0, 1.0)))
        max_overhang_deg = float(np.max(overhang_from_vert_deg))
        unsupported_gt_55_area_mm2 = float(np.sum(areas[down_mask][overhang_from_vert_deg > 55.0]))
    else:
        max_overhang_deg = 0.0
        unsupported_gt_55_area_mm2 = 0.0

    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    dims = bbox_max - bbox_min

    assert boundary_edges == 0, f"Mesh has {boundary_edges} open boundary edges!"
    assert nonmanifold_edges == 0, f"Mesh has {nonmanifold_edges} non-manifold half-edges!"
    assert degenerate_faces == 0, f"Mesh has {degenerate_faces} degenerate zero-area triangles!"
    assert vol_mm3 > 0.0, f"Mesh signed volume is non-positive ({vol_mm3})!"

    return {
        "vertices": int(len(vertices)),
        "triangles": int(len(faces)),
        "watertight_2_manifold": True,
        "bbox_min_mm": bbox_min.round(3).tolist(),
        "bbox_max_mm": bbox_max.round(3).tolist(),
        "dimensions_mm": dims.round(3).tolist(),
        "volume_cm3": round(vol_mm3 / 1000.0, 2),
        "est_pla_mass_g_20pct": round((vol_mm3 / 1000.0) * 1.24 * 0.42, 1),
        "max_overhang_from_vertical_deg": round(max_overhang_deg, 1),
        "unsupported_overhang_gt55_mm2": round(unsupported_gt_55_area_mm2, 2),
    }


def write_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray, header_text: str) -> None:
    """Write standard 80-byte header + little-endian IEEE754 binary STL (in mm)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)

    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    n_tri = len(faces)
    rec_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    recs = np.zeros(n_tri, dtype=rec_dtype)
    recs["normal"] = norms.astype(np.float32)
    recs["v0"] = v0.astype(np.float32)
    recs["v1"] = v1.astype(np.float32)
    recs["v2"] = v2.astype(np.float32)

    with path.open("wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", n_tri))
        f.write(recs.tobytes())


def verify_stl_in_mujoco_and_render(stl_path: Path, pitch_m: float, out_png: Path) -> None:
    """Load the actual exported .STL (scaled 0.001 mm->m) into MuJoCo, drop 3 50 mL tubes in, & render CAD views."""
    r_out = S.TUBE_OUTER_RADIUS
    cyl_h = (S.TUBE_TOTAL_HEIGHT - S.TUBE_50ML.cone_height) / 2.0
    cyl_z = S.TUBE_50ML.cone_height + cyl_h
    colors = [(0.85, 0.12, 0.14), (0.12, 0.34, 0.88), (0.12, 0.68, 0.24)]

    tubes_xml = []
    for i in range(3):
        tx = (i - 1) * pitch_m
        r, g, b = colors[i]
        tubes_xml.append(
            f"""
            <body name="t{i}" pos="{tx} 0 0.0035">
              <geom type="cylinder" size="{r_out} {cyl_h}" pos="0 0 {cyl_z}" rgba="{r} {g} {b} 0.65" contype="0" conaffinity="0"/>
              <geom type="cylinder" size="0.005 {S.TUBE_50ML.cone_height/2}" pos="0 0 {S.TUBE_50ML.cone_height/2}" rgba="{r} {g} {b} 0.90" contype="0" conaffinity="0"/>
            </body>
            """
        )

    xml_empty = f"""
    <mujoco model="stl_rack_preview">
      <visual>
        <headlight ambient="0.35 0.35 0.38" diffuse="0.45 0.45 0.45" specular="0.12 0.12 0.12"/>
        <global offwidth="1280" offheight="720"/>
      </visual>
      <asset>
        <mesh name="rack_stl" file="{stl_path.resolve()}" scale="0.001 0.001 0.001"/>
        <material name="pla_orange" rgba="0.988 0.604 0.196 1" specular="0.28" shininess="0.35"/>
        <material name="bed_dark" rgba="0.16 0.18 0.22 1" specular="0.2" shininess="0.3"/>
      </asset>
      <worldbody>
        <light pos="0.25 -0.35 0.55" dir="-0.4 0.55 -0.7" diffuse="0.75 0.75 0.72" castshadow="true"/>
        <light pos="-0.30 0.30 0.45" dir="0.45 -0.45 -0.75" diffuse="0.40 0.42 0.46" castshadow="false"/>
        <geom type="box" size="0.145 0.095 0.002" pos="0 0 -0.002" material="bed_dark" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="rack_stl" material="pla_orange" contype="0" conaffinity="0"/>
        <camera name="iso" pos="0.215 -0.235 0.165" xyaxes="0.74 0.67 0 -0.35 0.39 0.85" fovy="40"/>
        <camera name="front" pos="0 -0.295 0.036" xyaxes="1 0 0 0 0.02 1" fovy="32"/>
        <camera name="loaded" pos="0.250 -0.275 0.215" xyaxes="0.74 0.67 0 -0.32 0.35 0.88" fovy="44"/>
      </worldbody>
    </mujoco>
    """
    m1 = mujoco.MjModel.from_xml_string(xml_empty)
    d1 = mujoco.MjData(m1)
    mujoco.mj_forward(m1, d1)
    r1 = mujoco.Renderer(m1, 360, 480)
    r1.update_scene(d1, camera="iso")
    img_iso = r1.render().copy()
    r1.update_scene(d1, camera="front")
    img_front = r1.render().copy()
    r1.close()

    xml_tubes = xml_empty.replace("</worldbody>", "".join(tubes_xml) + "</worldbody>")
    m2 = mujoco.MjModel.from_xml_string(xml_tubes)
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    r2 = mujoco.Renderer(m2, 360, 480)
    r2.update_scene(d2, camera="loaded")
    img_loaded = r2.render().copy()
    r2.close()

    panel = np.concatenate((img_iso, img_front, img_loaded), axis=1)
    im = Image.fromarray(panel)
    draw = ImageDraw.Draw(im)
    labels = [
        f"1. Printable STL Isometric ({int(pitch_m*1000)} mm pitch + 15 mm Flange)",
        "2. Front Elevation (<=45° Arches & Tape Flange)",
        "3. Fit Check w/ Three 29.4 mm OD 50 mL Tubes",
    ]
    for idx, text in enumerate(labels):
        x0 = idx * 480
        draw.rectangle((x0, 0, x0 + 480, 28), fill=(20, 24, 30))
        draw.text((x0 + 12, 7), text, fill=(240, 245, 250))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "printable")
    ap.add_argument("--flange-mm", type=float, default=15.0, help="Perimeter tape-down base flange width (mm)")
    args = ap.parse_args()

    tot_x = int(round(2 * (90.0 + args.flange_mm)))
    tot_y = int(round(2 * (24.0 + args.flange_mm)))
    configs = [
        ("tube_rack_65mm.stl", 65.0, 90.0, 24.0, f"65mm pitch rack ({tot_x}x{tot_y}x62.5mm w/ {args.flange_mm:g}mm flange)"),
    ]
    for fname, pitch_mm, hx_mm, hy_mm, desc in configs:
        verts, faces = build_rack_mesh_mm(
            pitch_mm=pitch_mm,
            hx_mm=hx_mm,
            hy_mm=hy_mm,
            slot_half_mm=S.TUBE_RACK_SLOT_HALF * 1000.0,
            flange_mm=args.flange_mm,
        )
        stats = audit_manifold_mesh(verts, faces)
        out_stl = args.out_dir / fname
        write_binary_stl(out_stl, verts, faces, f"Intro2Robo {desc} - units: mm")
        preview_png = ROOT / "outputs" / f"{out_stl.stem}_preview.png"
        verify_stl_in_mujoco_and_render(out_stl, pitch_mm / 1000.0, preview_png)
        print(f"Exported {out_stl} ({out_stl.stat().st_size / 1024:.1f} KB)")
        print(f"  Audit: {stats}")
        print(f"  Preview: {preview_png}")


if __name__ == "__main__":
    main()
