"""Refresh active-model documentation renders; decode inspection tags from RGB.

Model poses select documentation viewpoints only, never perception/control inputs.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

import cv2
import mujoco
import numpy as np

from pipette_sim.scene_builder import look_at
from pipette_sim.sim import PipetteSim
from pipette_sim.physical_camera import write_json


def main():
    folder = ROOT/'aruco/placement_preview'
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    sim = PipetteSim()
    rows = []
    try:
        for name,body_name,offset,target,expected in (
            ('front_right','tube_rack',[.27,-.38,.25],[0,0,.098],{17,13}),
            ('back_left','tube_rack',[-.27,.38,.25],[0,0,.098],{11,12}),
            ('dish','dish',[0,-.012,.22],[0,0,.005],{14})):
            body = sim.data.body(body_name)
            rotation = body.xmat.reshape(3,3)
            position = body.xpos+rotation @ offset
            destination = body.xpos+rotation @ target
            axes = np.fromstring(look_at(position,destination),sep=' ')
            camera = sim.model.camera('overview').id
            sim.model.cam_pos[camera] = position
            camera_rotation = np.column_stack((axes[:3],axes[3:],np.cross(axes[:3],axes[3:])))
            mujoco.mju_mat2Quat(sim.model.cam_quat[camera],camera_rotation.ravel())
            sim.model.cam_fovy[camera] = 42 if body_name=='dish' else 30
            mujoco.mj_forward(sim.model,sim.data)
            rgb = sim.render('overview',1000,1000)
            _,ids,_ = detector.detectMarkers(rgb)
            found = set() if ids is None else set(ids.ravel().tolist())
            if not expected <= found:
                raise ValueError(f'{name}: expected {expected}, decoded {found}')
            if not cv2.imwrite(str(folder/f'applied_{name}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
                raise ValueError('Could not save documentation render')
            rows.append(dict(image=f'applied_{name}.png',detected_ids=sorted(found)))
        sim.reset()
        for camera in ('side','top','wrist'):
            rgb = sim.render(camera,1280,720)
            cv2.imwrite(str(folder/f'applied_scene_{camera}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        with mujoco.Renderer(sim.model,640,960) as renderer:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = sim.data.body('tube_rack').xpos+[0,0,.11]
            camera.distance,camera.azimuth,camera.elevation = .40,125,-25
            renderer.update_scene(sim.data,camera=camera)
            cv2.imwrite(str(ROOT/'docs/media/tube_model.png'),cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR))
        write_json(folder/'applied_validation.json',dict(scope='active_model_documentation_RGB_detection',
            active_rack_ids=[17,11,12,13],dish_id=14,front_replaces=10,views=rows))
    finally:
        sim.close()
    print('Refreshed documentation images; inspection RGB decoded all configured faces.')


if __name__ == '__main__':
    main()
