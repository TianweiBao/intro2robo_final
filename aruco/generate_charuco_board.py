"""Generate and decode-check physical ChArUco print assets; no calibration runs.

Run from the repository root: python aruco/generate_charuco_board.py
Uses the project's existing OpenCV, NumPy and Pillow dependencies. SVG is vector
and dimensioned in millimeters; browser print wrappers support Letter and A4.
Only the explicitly named calibration assets are replaced. Existing tags stay.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "calibration"
SQUARES = (5, 7)
SQUARE_M, MARKER_M = .030, .022
IDS = np.arange(18, 35, dtype=np.int32)
DICTIONARY = "DICT_4X4_50"
PPMM, QUIET_MM = 20, 10


def board_definition():
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    board = cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, MARKER_M, dictionary, IDS)
    board.setLegacyPattern(False)
    return dictionary, board


def pattern_rectangles(dictionary, board):
    """Exact black rectangles in mm, with OpenCV-generated marker bit patterns."""
    square, marker = SQUARE_M*1000, MARKER_M*1000
    rectangles = [(x*square, y*square, square, square)
                  for y in range(SQUARES[1]) for x in range(SQUARES[0]) if (x+y) % 2 == 0]
    for marker_id, corners in zip(board.getIds().ravel(), board.getObjPoints()):
        # Round only the source float32 object-point noise, to 1 micrometer.
        x, y = np.round(corners[0, :2].astype(float)*1000, 3)
        bits = cv2.aruco.generateImageMarker(dictionary, int(marker_id), 6, borderBits=1)
        cell = marker/6
        for row in range(6):
            for column in range(6):
                if bits[row, column] == 0:
                    rectangles.append((x+column*cell, y+row*cell, cell, cell))
    return rectangles


def print_sheet(rectangles, paper, width, height):
    x, y = (width-150)/2, (height-210)/2
    # Labels and scale bar stay outside the board's 10 mm white surround.
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" viewBox="0 0 {width} {height}">',
           '<title>Camera calibration - 5 by 7 ChArUco, 30 mm squares, 22 mm markers</title>',
           f'<rect width="{width}" height="{height}" fill="white"/>',
           f'<g font-family="Arial, sans-serif" text-anchor="middle" fill="#172b40"><text x="{width/2}" y="14" font-size="5">Camera calibration / ChArUco</text>',
           f'<text x="{width/2}" y="21" font-size="3.2">DICT_4X4_50 | IDs 18-34 | squares 30 mm | black markers 22 mm</text></g>',
           f'<g transform="translate({x:.9f},{y:.9f})" fill="black" shape-rendering="crispEdges">']
    svg += [f'<rect x="{rx:.9f}" y="{ry:.9f}" width="{rw:.9f}" height="{rh:.9f}"/>' for rx, ry, rw, rh in rectangles]
    svg += ['</g>', f'<g stroke="black" stroke-width="0.25"><path d="M {width/2-25} {height-15} h 50 M {width/2-25} {height-17} v 4 M {width/2+25} {height-17} v 4"/></g>',
            f'<g font-family="Arial, sans-serif" text-anchor="middle" fill="#172b40"><text x="{width/2}" y="{height-19}" font-size="3">50 mm scale check | patterned area 150 x 210 mm</text>',
            f'<text x="{width/2}" y="{height-5}" font-size="3">{paper} | Print at 100% / Actual size. No fit-to-page. Keep 10 mm white around pattern.</text></g></svg>']
    filename = f"charuco_{paper.lower().replace(' ', '_')}"
    path = OUT / f"{filename}.svg"
    path.write_text('\n'.join(svg)+'\n', encoding='utf-8')
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ChArUco calibration board - {paper}</title>
<style>@page {{size:{width}mm {height}mm; margin:0}}
body {{margin:0;background:#eee;font:16px Arial,sans-serif}} .help {{padding:16px;max-width:850px}}
img {{display:block;width:{width}mm;height:{height}mm;background:white}}
@media print {{body {{margin:0;background:white}} .help {{display:none}} img {{break-inside:avoid}}}}</style></head>
<body><div class="help"><h1>Print your ChArUco board</h1>
<p>Use {paper} paper, portrait, scale <b>100% / Actual size</b>, margins None, browser headers/footers Off.
Do not use Fit to page. Print this page or save it as PDF using the browser print menu.</p>
<p>Measure the 50 mm bar and 30 mm squares in both directions after printing. Mount flat on a rigid matte backing.
The 22 mm calibration markers differ from the project's 30 mm rack tags. Read README.txt before capturing images.</p>
<button onclick="window.print()">Print / Save as PDF</button> <a href="README.txt">Instructions</a></div>
<img src="{filename}.svg" alt="5 columns by 7 rows ChArUco board with 30 mm squares and 22 mm DICT_4X4_50 markers, IDs 18 through 34."></body></html>
'''
    (OUT / f"{filename}_print.html").write_text(html, encoding='utf-8')
    return path


def rasterize_svg_pattern(path):
    """Verify the SVG's actual written rectangle coordinates independently of PNG."""
    root = ET.parse(path).getroot()
    group = next(e for e in root if e.tag.endswith('g') and 'transform' in e.attrib)
    image = Image.new('L', (170*PPMM, 230*PPMM), 255)
    draw = ImageDraw.Draw(image)
    for rect in group:
        x, y, w, h = [float(rect.attrib[key]) for key in ('x', 'y', 'width', 'height')]
        box = [round((x+QUIET_MM)*PPMM), round((y+QUIET_MM)*PPMM),
               round((x+w+QUIET_MM)*PPMM)-1, round((y+h+QUIET_MM)*PPMM)-1]
        draw.rectangle(box, fill=0)
    return image


def verify_image(image, board, dictionary):
    detector = cv2.aruco.CharucoDetector(board)
    reports = []
    for turns in range(4):
        rotated = np.ascontiguousarray(np.rot90(image, turns))
        corners, corner_ids, _, marker_ids = detector.detectBoard(rotated)
        found = [] if marker_ids is None else sorted(marker_ids.ravel().tolist())
        chessboard_ids = [] if corner_ids is None else sorted(corner_ids.ravel().tolist())
        if found != IDS.tolist() or chessboard_ids != list(range(24)):
            raise RuntimeError(f"Board decode failed at rotation {turns*90}: IDs {found}, corners {chessboard_ids}")
        reports.append(dict(rotation_deg=turns*90, marker_ids=found, charuco_corners=len(corners)))
    return reports


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dictionary, board = board_definition()
    rectangles = pattern_rectangles(dictionary, board)
    patterns = [print_sheet(rectangles, 'US Letter', 215.9, 279.4),
                print_sheet(rectangles, 'A4', 210., 297.)]
    raw = board.generateImage((3000, 4200), marginSize=0, borderBits=1)
    bordered = cv2.copyMakeBorder(raw, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=255)
    image = Image.fromarray(bordered)
    image.save(OUT / 'charuco_board.png', dpi=(PPMM*25.4, PPMM*25.4))
    validation = dict(opencv_version=cv2.__version__,
                      png=verify_image(np.asarray(Image.open(OUT / 'charuco_board.png')), board, dictionary),
                      svg={p.name: verify_image(np.asarray(rasterize_svg_pattern(p)), board, dictionary) for p in patterns})
    # Small annotated preview for reviewing the page layout, not for printing.
    preview = Image.new('RGB', (850, 1100), 'white')
    draw = ImageDraw.Draw(preview)
    draw.text((425, 36), 'Camera calibration / ChArUco', anchor='mt', fill='#172b40', font=ImageFont.load_default(size=23))
    draw.text((425, 76), '5 x 7 | 30 mm squares | 22 mm markers | IDs 18-34', anchor='mt', fill='#172b40', font=ImageFont.load_default(size=15))
    # The raster comes from the actual written Letter SVG, not a separate design.
    pattern = rasterize_svg_pattern(patterns[0]).crop((200, 200, 3200, 4400)).resize((590, 827), Image.Resampling.NEAREST)
    preview.paste(pattern.convert('RGB'), (130, 137))
    draw.line((327, 1041, 523, 1041), fill='black', width=1)
    draw.text((425, 1008), '50 mm scale check | patterned area 150 x 210 mm', anchor='mt', fill='#172b40', font=ImageFont.load_default(size=13))
    draw.text((425, 1070), 'US Letter | Print SVG/HTML at 100% | 10 mm white surround', anchor='mt', fill='#172b40', font=ImageFont.load_default(size=13))
    preview.save(OUT / 'print_preview.png')
    manifest = dict(schema_version=1, purpose='physical_camera_intrinsics_calibration_board', units='meters',
        dictionary=DICTIONARY, squares_x=5, squares_y=7, square_length_m=SQUARE_M,
        marker_length_m=MARKER_M, marker_ids=IDS.tolist(), border_bits=1, legacy_pattern=False,
        pattern_size_m=[.150, .210], white_surround_min_m=.010, raster_pixels_per_mm=PPMM,
        opencv_version=cv2.__version__,
        board_axes='Origin at top-left patterned corner; +X right and +Y down on the print. All supplied board points have Z=0; use OpenCV point ordering.',
        chessboard_corners_m=board.getChessboardCorners().tolist(), marker_corners_m=[p.tolist() for p in board.getObjPoints()],
        physical_status='Unmeasured print: confirm square pitch in X/Y and board flatness before calibration; no camera is calibrated by this file.',
        references=['https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html',
                    'https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html'])
    manifest['sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*patterns, OUT / 'charuco_board.png']}
    (OUT / 'board_definition.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    (OUT / 'validation.json').write_text(json.dumps(validation, indent=2)+'\n', encoding='utf-8')
    print('Generated Letter/A4 vector sheets, print wrappers, PNG and board definition in aruco/calibration.')
    print('Verified PNG and both SVG patterns: all 17 markers and 24 ChArUco corners at four rotations.')


if __name__ == '__main__':
    main()
