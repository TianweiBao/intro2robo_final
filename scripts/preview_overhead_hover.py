"""Read-only selected-opening hover preview. Never connects to or commands robot.

The reported position is the TIP target, not a robot tool-origin command. A
current fixed-orientation tip/tool teach and route checks are separate steps.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from pipette_sim.physical_camera import validate_session_match,write_json
from pipette_sim.realsense_camera import open_calibration_camera
from pipette_sim.stationary_targeting import pixel_to_base_plane
from pipette_sim.artifact_paths import repo_artifact_path

INTRINSICS=ROOT/'outputs/overhead_c920_hover_trial_2026-12-08/intrinsics.json'
REGISTRATION=ROOT/'outputs/overhead_c920_hover_trial_2026-12-08/registration.json'


def hover_preview(pixel,calibration,registration,rim_height_mm,clearance_mm):
    if (not np.isfinite([rim_height_mm,clearance_mm]).all() or rim_height_mm<=0
            or not 20<=clearance_mm<=50):
        raise ValueError('Require a positive measured rim height and preview clearance of 20..50 mm')
    if (calibration.get('camera')!='overhead' or not calibration.get('review',{}).get('passes_pixel_review')
            or registration.get('camera')!='overhead'):
        raise ValueError('Require reviewed overhead intrinsics and matching camera registration')
    rim=pixel_to_base_plane(pixel,calibration,registration['T_base_from_overhead_camera'],rim_height_mm/1000)
    tip_hover=rim+np.array([0,0,clearance_mm/1000])
    return dict(scope='overhead_manual_selected_opening_hover_preview',selected_pixel_xy=list(pixel),
                rim_height_above_plate_mm=rim_height_mm,clearance_above_rim_mm=clearance_mm,
                estimated_rim_base_mm=(rim*1000).tolist(),estimated_tip_hover_base_mm=(tip_hover*1000).tolist(),
                robot_tool_origin_target=None,motion_command_sent=False,pipette_actuated=False,
                robot_motion_authorized=False,ready_for_execution=False,
                camera_registration_accepted=registration.get('accepted_for_hardware',False),
                measured_fixture_plane_mm=registration.get('measurement_review',{}).get('height_above_plate_mm'),
                prerequisites=['Current physical pipette mount and fixed tool orientation must be confirmed',
                               'Current tip-to-robot-tool relation must be taught or independently checked',
                               'Robot connection, current joints and complete local hover route must be reviewed'],
                limitation='Tip coordinates are estimates from an unaccepted registration, not executable tool coordinates; first trial is supervised hover only')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intrinsics',type=Path,default=INTRINSICS)
    parser.add_argument('--registration',type=Path,default=REGISTRATION)
    parser.add_argument('--source',type=int,default=0)
    parser.add_argument('--backend',choices=['dshow','msmf','auto'],default='dshow')
    parser.add_argument('--rim-height-mm',type=float,default=181.61)
    parser.add_argument('--clearance-mm',type=float,default=20)
    parser.add_argument('--image',type=Path,help='offline saved image of the unchanged physical scene')
    parser.add_argument('--pixel',type=float,nargs=2,help='offline test click, requires --image')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.pixel is not None and args.image is None:
        parser.error('--pixel requires --image')
    calibration=json.loads(args.intrinsics.read_text())
    registration=json.loads(args.registration.read_text())
    profile=calibration['device_profile']
    validate_session_match(calibration,profile)
    if repo_artifact_path(registration.get('intrinsics','')).resolve()!=args.intrinsics.resolve():
        raise ValueError('Registration must reference the selected intrinsic file')
    # Validate inputs without inventing an executable robot pose.
    hover_preview([profile['image_size_px'][0]/2,profile['image_size_px'][1]/2],calibration,
                  registration,args.rim_height_mm,args.clearance_mm)
    if args.plan:
        print(json.dumps(dict(intrinsics=str(args.intrinsics),registration=str(args.registration),
            rim_height_mm=args.rim_height_mm,clearance_mm=args.clearance_mm,
            kortex_available=importlib.util.find_spec('kortex_api') is not None,
            robot_connection_attempted=False,motion_command_sent=False,ready_for_execution=False),indent=2))
        return
    output=(args.output_dir or ROOT/'outputs'/('overhead_hover_preview_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))).resolve()
    if ROOT not in output.parents or output.exists():
        raise ValueError('Choose a new output directory inside this repository')
    if args.image:
        frame=cv2.imread(str(args.image))
        if frame is None or list(frame.shape[1::-1])!=profile['image_size_px']:
            raise ValueError('Saved image must match calibrated raw resolution')
        metadata=None
        captured_utc=None
    else:
        camera=open_calibration_camera(args.source,profile,backend=args.backend)
        window='OVERHEAD HOVER PREVIEW | S freeze | Q cancel | NO ROBOT MOTION'
        try:
            frame,_=camera.read()
            metadata=camera.metadata()
            validate_session_match(calibration,profile,metadata)
            cv2.namedWindow(window,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window,1100,650)
            while True:
                cv2.imshow(window,frame)
                key=cv2.waitKey(20)&255
                if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    return
                if key in (ord('s'),ord('S')):
                    frame=frame.copy()
                    captured_utc=datetime.now(timezone.utc).isoformat()
                    metadata=camera.metadata()
                    validate_session_match(calibration,profile,metadata)
                    break
                frame,_=camera.read()
        finally:
            camera.close()
            cv2.destroyAllWindows()
    selected=[list(args.pixel)] if args.pixel else []
    if not selected:
        window='Click CENTER OF TUBE OPENING | S save | U undo | Q cancel'
        cv2.namedWindow(window,cv2.WINDOW_NORMAL|cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window,1100,650)
        def callback(event,x,y,flags,param):
            if event==cv2.EVENT_LBUTTONDOWN:
                selected[:]=[[x,y]]
        cv2.setMouseCallback(window,callback)
        try:
            while True:
                annotated=frame.copy()
                if selected:
                    cv2.drawMarker(annotated,tuple(selected[0]),(0,0,255),cv2.MARKER_CROSS,25,2)
                cv2.imshow(window,annotated)
                key=cv2.waitKey(20)&255
                if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    return
                if key in (ord('u'),ord('U')):
                    selected.clear()
                if key in (ord('s'),ord('S')) and selected:
                    break
        finally:
            cv2.destroyAllWindows()
    x,y=selected[0]
    if not (0<=x<frame.shape[1] and 0<=y<frame.shape[0]):
        raise ValueError('Click outside image')
    report=hover_preview(selected[0],calibration,registration,args.rim_height_mm,args.clearance_mm)
    report.update(intrinsics=str(args.intrinsics.resolve()),intrinsics_sha256=hashlib.sha256(args.intrinsics.read_bytes()).hexdigest(),
                  registration=str(args.registration.resolve()),registration_sha256=hashlib.sha256(args.registration.read_bytes()).hexdigest(),
                  camera_metadata=metadata,source='saved_image' if args.image else 'live_camera',
                  captured_utc=captured_utc,created_utc=datetime.now(timezone.utc).isoformat(),
                  image_sha256=None)
    output.mkdir(parents=True)
    annotated=frame.copy()
    cv2.drawMarker(annotated,(round(x),round(y)),(0,0,255),cv2.MARKER_CROSS,25,2)
    for name,image in [('raw.png',frame),('selected_opening.png',annotated)]:
        if not cv2.imwrite(str(output/name),image):
            raise ValueError('Failed to save preview frame')
    report['image_sha256']=hashlib.sha256((output/'raw.png').read_bytes()).hexdigest()
    write_json(output/'preview.json',report)
    print('Estimated TIP hover Base XYZ (mm):',report['estimated_tip_hover_base_mm'])
    print('Saved',output/'preview.json')
    print('Preview only. No robot connection or motion; tool-origin target remains unset.')


if __name__=='__main__':
    try:
        main()
    except (ValueError,cv2.error) as exc:
        raise SystemExit(str(exc))
