"""Capture a labeled elevated board, then solve from independent measured anchors.

No robot connection, automatic physical measurements, or active calibration edits.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from pipette_sim.camera_calibration import board_from_definition, board_observation
from pipette_sim.elevated_board import backing_corner_anchors, measured_board_points, fit_and_score
from pipette_sim.physical_camera import validate_session_match, write_json
from pipette_sim.realsense_camera import open_calibration_camera
from pipette_sim.artifact_paths import repo_artifact_path

NEW_INTRINSICS = ROOT/'outputs/calibration_overhead-c920_20261209T005559638787Z/intrinsics_candidate.json'
GRID = ROOT/'config/plate_grid_points_1inch_candidate.json'
PLATE_CLICKS = ROOT/'outputs/overhead_grid_1inch_candidate_2026-12-08/plate_clicks_candidate.json'
REGISTRATION = ROOT/'outputs/overhead_new_intrinsics_saved_plate_review_01/registration_candidate.json'
CHECK_IDS = {0,3,20,23}


def read(path):
    return json.loads(repo_artifact_path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(repo_artifact_path(path).read_bytes()).hexdigest()


def new_destination(path, prefix):
    destination = (path or ROOT/'outputs'/(prefix+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))).resolve()
    if ROOT not in destination.parents or destination.exists():
        raise ValueError('Choose a NEW output directory inside this repository')
    return destination


def capture(args):
    destination = new_destination(args.output_dir,'elevated_board_')
    calibration = read(args.intrinsics)
    validate_session_match(calibration,calibration['device_profile'])
    if calibration['camera'] != 'overhead' or not calibration['review']['passes_pixel_review']:
        raise ValueError('Reviewed overhead intrinsics required')
    grid = read(args.grid_spec)
    board = board_from_definition(calibration['board_definition'])
    if len(board.getChessboardCorners()) != 24:
        raise ValueError('This labeled workflow expects the project 24-corner board')
    plan = dict(intrinsics=str(args.intrinsics.resolve()),grid_spec=str(args.grid_spec.resolve()),
                output=str(destination),anchor_ids=[0,23],heldout_corner_ids=sorted(CHECK_IDS),
                robot_motion_authorized=False)
    if args.plan:
        print(json.dumps(plan,indent=2))
        return
    camera = open_calibration_camera(args.source,calibration['device_profile'],backend=args.backend)
    window = 'ELEVATED BOARD | 0 green, 23 magenta | S save ALL 24 | Q cancel'
    try:
        frame,_ = camera.read()
        metadata = camera.metadata()
        validate_session_match(calibration,calibration['device_profile'],metadata)
        cv2.namedWindow(window,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window,1100,650)
        while True:
            observation = board_observation(frame,board)
            annotated = frame.copy()
            for identifier,point in zip(observation['charuco_ids'],observation['corners_px']):
                xy = tuple(np.round(point).astype(int))
                color = (0,255,0) if identifier==0 else (255,0,255) if identifier==23 else (255,160,0)
                cv2.circle(annotated,xy,7 if identifier in (0,23) else 3,color,2)
                cv2.putText(annotated,str(identifier),(xy[0]+6,xy[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
            cv2.putText(annotated,f'Corners {observation["corner_count"]}/24 | sharpness {observation["blur_score"]:.0f}',
                        (12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,220,255),2)
            cv2.putText(annotated,'LEVEL, rigid, stationary board. S saves; no robot motion.',
                        (12,50),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,255),1)
            cv2.imshow(window,annotated)
            key = cv2.waitKey(20)&255
            if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                return
            if key in (ord('s'),ord('S')):
                if observation['valid'] and observation['corner_count']==24:
                    frame,annotated = frame.copy(),annotated.copy()
                    metadata = camera.metadata()
                    validate_session_match(calibration,calibration['device_profile'],metadata)
                    break
                print('Not saved: require all 24 sharp corners visible; adjust board, not camera.')
            frame,_ = camera.read()
    finally:
        camera.close()
        cv2.destroyAllWindows()
    destination.mkdir(parents=True)
    for name,image in [('raw.png',frame),('labeled.png',annotated)]:
        if not cv2.imwrite(str(destination/name),image):
            raise ValueError('Failed to save board image')
    record = dict(scope='elevated_board_capture',**plan,image_sha256=digest(destination/'raw.png'),
                  intrinsics_sha256=digest(args.intrinsics),grid_sha256=digest(args.grid_spec),
                  observation=observation,camera_metadata=metadata)
    write_json(destination/'capture.json',record)
    template = dict(schema_version=1,capture=str(destination/'capture.json'),
                    reference_mode='backing_corner_and_edge',
                    face_up_and_level_checked=False,camera_plate_base_unchanged=False,
                    reference_uncertainty_mm=None,
                    instructions=['Do not fill any value from camera predictions.',
                                  'Measure each identified intersection using a plumb line or square.',
                                  'Plate +X: from row 1..9 toward holes 14/10.',
                                  'Plate +Y: along the numbered row from 9 toward 1.',
                                  'Offsets are signed millimeters from chosen hole center to vertical anchor projection.',
                                  'Height is intersection TOP above metal plate TOP, not tabletop.',
                                  'Board must stay fixed after capture; measure/check level at all four patterned corners.'],
                    backing_reference=dict(origin_plate_hole=None,corner_plumb_aligned=False,
                        edge_parallel_checked=False,edge_direction=None,board_interior_direction=None,
                        instructions=['Origin is the physical backing corner plumb above the chosen hole.',
                                      'Edge direction is toward_1 or toward_9.',
                                      'Board interior is toward_14_10 or away_from_14_10.',
                                      'For IDs 0 and 23 measure two perpendicular surface distances from that origin/reference edge.',
                                      'No nominal backing length is used; do not substitute a paper corner for the named backing corner.'],
                        intersections=[dict(corner_id=identifier,along_edge_mm=None,
                                            perpendicular_inward_mm=None,height_above_plate_mm=None)
                                       for identifier in (0,23)]))
    write_json(destination/'reference_measurements.json',template)
    print('Saved labeled board:',destination/'labeled.png')
    print('Measurement template:',destination/'reference_measurements.json')
    print('Do not move the board. Identify corners 0/23 in labeled.png and measure their physical references.')


def solve(args):
    reference = read(args.solve)
    if reference.get('schema_version')!=1 or reference.get('camera_plate_base_unchanged') is not True:
        raise ValueError('Confirm reference schema and unchanged camera/plate/base first')
    capture_path = repo_artifact_path(reference['capture'])
    record = read(capture_path)
    for path,key in [(capture_path.parent/'raw.png','image_sha256'),
                     (Path(record['intrinsics']),'intrinsics_sha256'),(Path(record['grid_spec']),'grid_sha256')]:
        if digest(path)!=record[key]:
            raise ValueError('Captured image, calibration or grid changed after capture')
    calibration = read(record['intrinsics'])
    validate_session_match(calibration,calibration['device_profile'],record['camera_metadata'])
    board = board_from_definition(calibration['board_definition'])
    grid = read(record['grid_spec'])
    mode = reference.get('reference_mode','internal_anchors')
    if mode not in ('internal_anchors','backing_corner_and_edge'):
        raise ValueError('Unknown physical reference mode')
    anchors = (backing_corner_anchors(reference['backing_reference'])
               if mode=='backing_corner_and_edge' else reference['anchors'])
    coordinates,measurement_review = measured_board_points(
        board.getChessboardCorners(),anchors,grid,
        reference.get('face_up_and_level_checked') is True,reference.get('reference_uncertainty_mm'))
    fixture = read(ROOT/'config/physical_plate_frame.json')
    base = np.asarray(fixture['base_mount']['T_base_from_plate']['matrix'],float)
    if not np.allclose(base[:3,2],[0,0,1]):
        raise ValueError('This horizontal-fixture workflow requires a level plate in base coordinates')
    old = read(args.registration)
    clicks = read(args.plate_clicks)
    if (old.get('camera')!='overhead' or not old.get('passed_plate_plane_review')
            or not np.isclose(clicks['grid_pitch_m'],grid['grid_pitch_m'],atol=1e-9,rtol=0)
            or not np.isclose(old.get('grid_pitch_m',float('nan')),grid['grid_pitch_m'],atol=1e-9,rtol=0)):
        raise ValueError('Require reviewed plate registration/clicks with matching measured grid')
    if digest(Path(clicks['image'])) != clicks['image_sha256']:
        raise ValueError('Plate image no longer matches the selected clicks')
    points = []
    for point in clicks['points']:
        # Rebuild metric XY from the selected measured grid, not legacy dimensions.
        spec = next(p for p in grid['points'] if p['label']==point['label'])
        xyz = base @ np.r_[np.asarray(spec['grid_steps_xy'])*grid['grid_pitch_m'],0,1]
        points.append(dict(label='plate_'+str(point['label']),group='plate',
                           split='fit' if point['label'] in old['fit_labels'] else 'check',
                           base_m=xyz[:3].tolist(),pixel_xy=point['pixel_xy']))
    observation = record['observation']
    detected = set(observation['charuco_ids'])
    if len(detected)!=24 or not CHECK_IDS.issubset(detected):
        raise ValueError('Capture must contain all 24 corners including excluded check IDs')
    for identifier,pixel in zip(observation['charuco_ids'],observation['corners_px']):
        xyz = base @ np.r_[coordinates[identifier],1]
        points.append(dict(label='board_'+str(identifier),group='elevated_board',
                           split='check' if identifier in CHECK_IDS else 'fit',base_m=xyz[:3].tolist(),pixel_xy=pixel))
    result = fit_and_score(points,calibration,old['T_base_from_overhead_camera'])
    result.update(capture=str(capture_path.resolve()),reference_measurements=str(args.solve.resolve()),
                  measurement_review=measurement_review,grid_pitch_m=grid['grid_pitch_m'],
                  grid_spec=record['grid_spec'],intrinsics=record['intrinsics'],
                  plate_clicks=str(args.plate_clicks.resolve()),plate_registration=str(args.registration.resolve()))
    destination = new_destination(args.output_dir,'elevated_board_fit_')
    destination.mkdir(parents=True)
    write_json(destination/'registration_candidate.json',result)
    for group in ('plate','elevated_board'):
        rows = [row for row in result['rows'] if row['group']==group and row['split']=='check']
        print(group,'excluded-check max:',f'{max(row["candidate_error_mm"] for row in rows):.3f} mm',
              '| previous pose:',f'{max(row["original_error_mm"] for row in rows):.3f} mm')
    print('Saved',destination,'; candidate only, fresh independent validation still required.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--capture',action='store_true')
    mode.add_argument('--solve',type=Path,metavar='REFERENCE_MEASUREMENTS_JSON')
    parser.add_argument('--intrinsics',type=Path,default=NEW_INTRINSICS)
    parser.add_argument('--grid-spec',type=Path,default=GRID)
    parser.add_argument('--registration',type=Path,default=REGISTRATION)
    parser.add_argument('--plate-clicks',type=Path,default=PLATE_CLICKS)
    parser.add_argument('--source',type=int,default=0)
    parser.add_argument('--backend',choices=['dshow','msmf','auto'],default='dshow')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--plan',action='store_true',help='no-hardware preview of capture configuration')
    args = parser.parse_args()
    if args.plan and args.solve:
        parser.error('--plan is available with --capture only')
    if args.capture:
        capture(args)
    else:
        solve(args)


if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError,TypeError,cv2.error) as exc:
        raise SystemExit(str(exc))
