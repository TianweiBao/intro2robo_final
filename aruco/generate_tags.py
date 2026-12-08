"""Generate exact DICT_4X4_50 PNGs and a dimensioned, vector PDF print sheet.

Run from the project root: python aruco/generate_tags.py
Requires OpenCV, Pillow, and reportlab. Existing files with the generated names
are replaced; all paths are relative to this script's directory.
"""
from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

DIRECTORY = Path(__file__).resolve().parent
TAG_IDS = tuple(range(10, 18))
ROLES = {17:'FRONT',11:'BACK',12:'LEFT',13:'RIGHT',14:'DISH',10:'RETIRED SPARE',15:'SPARE',16:'SPARE'}
MARKER_MM = 30.0
MARGIN_MM = 5.0
TILE_MM = MARKER_MM + 2 * MARGIN_MM
PIXELS_PER_MM = 20
MODULES = 6  # 4 data cells plus one black border cell on each side
DICTIONARY = "DICT_4X4_50"
PDF_NAME = "aruco_tags_10_to_17_print.pdf"
NAVY = colors.HexColor("#172B40")
TEAL = colors.HexColor("#087E8B")
GRAY = colors.HexColor("#526271")
LIGHT = colors.HexColor("#E4EAF0")


def text(pdf, x_mm, y_mm, value, size=10, color=NAVY, bold=False):
    pdf.setFillColor(color)
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    pdf.drawString(x_mm * mm, y_mm * mm, value)


def centered(pdf, x_mm, y_mm, value, size=10, color=NAVY, bold=False):
    pdf.setFillColor(color)
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    pdf.drawCentredString(x_mm * mm, y_mm * mm, value)


def draw_marker(pdf, bits, x_mm, y_mm, size_mm=MARKER_MM):
    """x/y is the lower-left of the outer BLACK square, not the white tile."""
    pdf.setFillColor(colors.white)
    pdf.rect(x_mm * mm, y_mm * mm, size_mm * mm, size_mm * mm, fill=1, stroke=0)
    cell = size_mm / MODULES
    pdf.setFillColor(colors.black)
    for row in range(MODULES):
        for column in range(MODULES):
            if bits[row, column] == 0:
                pdf.rect((x_mm + column * cell) * mm, (y_mm + (MODULES - 1 - row) * cell) * mm,
                         cell * mm, cell * mm, fill=1, stroke=0)


def dimension(pdf, x1, x2, y, label):
    pdf.setLineWidth(0.6)
    pdf.setStrokeColor(TEAL)
    pdf.line(x1 * mm, y * mm, x2 * mm, y * mm)
    for x in (x1, x2):
        pdf.line(x * mm, (y - 1.5) * mm, x * mm, (y + 1.5) * mm)
    centered(pdf, (x1 + x2) / 2, y + 2.2, label, 8.5, TEAL, True)


def cut_guides(pdf, x, y):
    """Ticks stay strictly outside the 40 mm tile and its white quiet zone."""
    pdf.setLineWidth(0.35)
    pdf.setStrokeColor(colors.HexColor("#A8B1BA"))
    for corner_x, dx in ((x, -1), (x + TILE_MM, 1)):
        for corner_y, dy in ((y, -1), (y + TILE_MM, 1)):
            pdf.line((corner_x + dx) * mm, corner_y * mm,
                     (corner_x + 2.5 * dx) * mm, corner_y * mm)
            pdf.line(corner_x * mm, (corner_y + dy) * mm,
                     corner_x * mm, (corner_y + 2.5 * dy) * mm)


def footer(pdf, page):
    pdf.setStrokeColor(LIGHT)
    pdf.setLineWidth(.5)
    pdf.line(14 * mm, 11 * mm, 201.9 * mm, 11 * mm)
    text(pdf, 14, 6.5, "DICT_4X4_50  |  IDs 10-17  |  print at 100% / Actual size", 7.5, GRAY)
    text(pdf, 184, 6.5, f"{page} / 2", 7.5, GRAY)


def guide_page(pdf, markers):
    text(pdf, 14, 263, "ARUCO / RACK TARGETS", 9, TEAL, True)
    text(pdf, 14, 250, "Eight tags. One physical standard.", 23, NAVY, True)
    text(pdf, 14, 240, "Print page 2 for mounting. Keep this page as the sizing reference.", 10, GRAY)

    pdf.setFillColor(colors.HexColor("#F1F5F8"))
    pdf.roundRect(14 * mm, 211 * mm, 187.9 * mm, 21 * mm, 2 * mm, fill=1, stroke=0)
    text(pdf, 19, 223, "DICTIONARY: DICT_4X4_50", 11, NAVY, True)
    text(pdf, 19, 215, "Rack: 17 front, 11 back, 12 left, 13 right | Dish: 14 | Spares: 10, 15, 16", 9, GRAY)

    text(pdf, 14, 200, "01  DIMENSIONS", 10, TEAL, True)
    # A real-scale example with dimensions placed outside the quiet zone.
    tile_x, tile_y = 20, 145
    pdf.setFillColor(colors.white)
    pdf.rect(tile_x * mm, tile_y * mm, TILE_MM * mm, TILE_MM * mm, fill=1, stroke=0)
    draw_marker(pdf, markers[17], tile_x + MARGIN_MM, tile_y + MARGIN_MM)
    cut_guides(pdf, tile_x, tile_y)
    dimension(pdf, tile_x, tile_x + TILE_MM, 140, "40 mm full tile")
    dimension(pdf, tile_x + MARGIN_MM, tile_x + MARGIN_MM + MARKER_MM, 191, "30 mm black square")
    text(pdf, 76, 183, "Black marker square", 11, NAVY, True)
    text(pdf, 76, 176, "30 x 30 mm (3.0 x 3.0 cm)", 10, GRAY)
    text(pdf, 76, 166, "White quiet zone", 11, NAVY, True)
    text(pdf, 76, 159, "5 mm on EACH side; keep it clean and visible.", 10, GRAY)
    text(pdf, 76, 149, "Complete cut-out", 11, NAVY, True)
    text(pdf, 76, 142, "40 x 40 mm (4.0 x 4.0 cm), including white.", 10, GRAY)

    text(pdf, 14, 124, "02  PRINT AND CHECK", 10, TEAL, True)
    instructions = [
        "Print page 2 on US Letter at 100% / Actual size. Disable Fit / Shrink to page.",
        "Measure the 50 mm check bar and a 30 mm black square before mounting.",
        "Cut at the outer corner guides. Preserve all 5 mm of white on all four sides.",
        "Use flat, opaque, matte white paper or labels; avoid glossy coverings and folds.",
    ]
    for i, line in enumerate(instructions):
        text(pdf, 14, 114 - i * 7, f"{i + 1}.  {line}", 9.3, GRAY)

    text(pdf, 14, 77, "03  DETECTION AND MOUNTING", 10, TEAL, True)
    notes = [
        "Nominal markerLength = 0.030 m; current 94% print batch = 0.0282 m black edge.",
        "The 4x4 code plus a one-cell black border gives 6x6 modules, each 5 mm wide.",
        "PNG files are 800x800 px at 508 DPI: 600 px marker + 100 px white per side.",
        "Front tag 17 replaces tag 10. Rack: 17/11/12/13; dish: 14. Keep spares unmounted.",
        "Keep tags clear of tube openings; check visibility on a side face or upper base plate.",
        "Record each mounted ID, orientation, and measured pose relative to the rack frame.",
        "This PDF is a print sheet, NOT a measured ArUco board layout or rack calibration.",
    ]
    for i, line in enumerate(notes):
        text(pdf, 14, 67 - i * 6.2, line, 8.9, GRAY)
    text(pdf, 14, 17, "Patterns generated with OpenCV generateImageMarker; size is a starting choice, not validated range.", 7.5, GRAY)
    footer(pdf, 1)
    pdf.showPage()


def print_page(pdf, markers):
    text(pdf, 14, 266, "ARUCO TAGS / PRINT SHEET", 17, NAVY, True)
    text(pdf, 14, 258, "DICT_4X4_50  |  30 mm black square  |  5 mm white on every side", 9.5, GRAY)
    column_centers = (60.975, 154.925)
    top_edges = (245, 190, 135, 80)
    for index, tag_id in enumerate(TAG_IDS):
        cx = column_centers[index % 2]
        x, y = cx - TILE_MM / 2, top_edges[index // 2] - TILE_MM
        pdf.setFillColor(colors.white)
        pdf.rect(x * mm, y * mm, TILE_MM * mm, TILE_MM * mm, fill=1, stroke=0)
        draw_marker(pdf, markers[tag_id], x + MARGIN_MM, y + MARGIN_MM)
        cut_guides(pdf, x, y)
        role = ROLES[tag_id]
        centered(pdf, cx, y - 5, f"ID {tag_id}  /  {role}  /  aruco_tag_{tag_id}.png", 9, NAVY, True)
        centered(pdf, cx, y - 9.2, "40 x 40 mm tile including the white buffer", 8, GRAY)
    text(pdf, 14, 23, "Print at 100% / Actual size. Check this bar measures exactly 50 mm.", 8.5, NAVY, True)
    pdf.setStrokeColor(colors.black)
    pdf.setLineWidth(.7)
    pdf.line(135 * mm, 17 * mm, 185 * mm, 17 * mm)
    for x in range(135, 186, 10):
        pdf.line(x * mm, 15.5 * mm, x * mm, 18.5 * mm)
    text(pdf, 14, 16, "Cut using corner ticks; keep the full white margins.", 8, GRAY)
    footer(pdf, 2)
    pdf.showPage()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf-only',action='store_true',help='update print sheet and manifest without rewriting individual PNGs')
    args = parser.parse_args()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    pixels = int(MARKER_MM * PIXELS_PER_MM)
    margin = int(MARGIN_MM * PIXELS_PER_MM)
    dpi = PIXELS_PER_MM * 25.4
    markers, records = {}, []
    for tag_id in TAG_IDS:
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, pixels, borderBits=1)
        tile = np.pad(marker, margin, constant_values=255)
        filename = f"aruco_tag_{tag_id}.png"
        if not args.pdf_only:
            Image.fromarray(tile).convert("1").save(DIRECTORY / filename, dpi=(dpi, dpi))
        # Validate the actual saved asset, rather than only the source bit array.
        saved = cv2.imread(str(DIRECTORY / filename), cv2.IMREAD_GRAYSCALE)
        _, ids, _ = detector.detectMarkers(saved)
        if ids is None or ids.ravel().tolist() != [tag_id]:
            raise RuntimeError(f"Saved PNG did not decode as ID {tag_id}")
        for turns in range(4):
            _, rotated_ids, _ = detector.detectMarkers(np.ascontiguousarray(np.rot90(saved, turns)))
            if rotated_ids is None or rotated_ids.ravel().tolist() != [tag_id]:
                raise RuntimeError(f"Rotated PNG did not decode as ID {tag_id}")
        markers[tag_id] = marker.reshape(MODULES, pixels // MODULES, MODULES, pixels // MODULES)[:, 0, :, 0]
        records.append(dict(id=tag_id, file=filename, role=ROLES[tag_id].lower().replace(' ','_'),
                            sha256=hashlib.sha256((DIRECTORY / filename).read_bytes()).hexdigest()))
    pdf = canvas.Canvas(str(DIRECTORY / PDF_NAME), pagesize=letter, pageCompression=1, invariant=1)
    pdf.setTitle("ArUco rack tags - DICT_4X4_50 IDs 10-17")
    pdf.setAuthor("Robotic pipetting project")
    pdf.setSubject("30 mm marker square, 5 mm quiet zone, 40 mm cut-out; print page 2 at 100 percent")
    guide_page(pdf, markers)
    print_page(pdf, markers)
    pdf.save()
    manifest = dict(schema_version=1, dictionary=DICTIONARY, ids=list(TAG_IDS),
                    marker_length_m=MARKER_MM / 1000, white_margin_each_side_m=MARGIN_MM / 1000,
                    tile_size_m=TILE_MM / 1000, border_bits=1, modules_per_side=MODULES,
                    module_size_m=MARKER_MM / MODULES / 1000, png_size_px=[800, 800],
                    png_marker_size_px=pixels, png_white_margin_px=margin, png_dpi=dpi,
                    pdf=PDF_NAME, print_page=2, paper="US Letter", tags=records,
                    mounting_status="assigned_ids_nominal_mounts_in_config/aruco_placements.json", opencv_version=cv2.__version__,
                    rack_ids=[17,11,12,13], dish_id=14, retired_rack_ids=[10], spare_ids=[10,15,16],
                    source="https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html")
    (DIRECTORY / "tag_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(TAG_IDS)} unique PNGs and {PDF_NAME} in {DIRECTORY}")
    print("Decoded every saved PNG at all four rotations. Print PDF page 2 at Actual size / 100%.")


if __name__ == "__main__":
    main()
