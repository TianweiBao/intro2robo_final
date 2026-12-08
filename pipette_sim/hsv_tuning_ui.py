"""Offline development-image HSV controls; held-out images never enter the UI."""
from __future__ import annotations

import cv2
import numpy as np

from .basin_vision import COLOR_ORDER, DRAW_BGR
from .hsv_calibration import apply_sliders, slider_values
from .vision_config import vision_config_from_dict
from .vision_dataset import dataset_path

SLIDERS = ('H start', 'H end', 'S min', 'S max', 'V min', 'V max')


def preview_panels(image, config):
    masks = config.masks(image)
    observations = config.observe(image, 'development_preview')
    panels = [image.copy()]
    cv2.putText(panels[0], 'RAW development image', (8,24), cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
    for color in COLOR_ORDER:
        panel = cv2.cvtColor(masks[color].astype(np.uint8)*255,cv2.COLOR_GRAY2BGR)
        for obs in observations:
            if obs.color == color:
                x,y,w,h = obs.bbox_px
                cv2.rectangle(panel,(x,y),(x+w,y+h),DRAW_BGR[color],2)
        cv2.putText(panel,color+' mask + accepted region boxes',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,DRAW_BGR[color],2)
        panels.append(panel)
    scale = min(640/image.shape[1],360/image.shape[0])
    size = (max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale)))
    panels = [cv2.resize(panel,size,interpolation=cv2.INTER_NEAREST) for panel in panels]
    return np.vstack((np.hstack(panels[:2]),np.hstack(panels[2:])))


def interactive_adjust(data, root, items):
    controls, view = 'HSV controls', 'Development: raw and RGB masks'
    color, index, last_path, image = 'red', 0, None, None
    cv2.namedWindow(controls,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(controls,600,400)
    cv2.namedWindow(view,cv2.WINDOW_NORMAL)
    try:
        values = slider_values(data['hsv_ranges'][color])
        for name,value,maximum in zip(SLIDERS,values,(179,179,255,255,255,255)):
            cv2.createTrackbar(name,controls,value,maximum,lambda _:None)
        cv2.createTrackbar('Cleanup radius',controls,(data['kernel_size']-1)//2,10,lambda _:None)
        cv2.createTrackbar('Min area',controls,int(data['min_area_px']),100000,lambda _:None)
        print('1 RED / 2 GREEN / 3 BLUE | N/P next/previous DEVELOPMENT image | S save new config | Q/Esc cancel')
        print('H start > H end wraps through 179/0. S/V minimum must not exceed maximum.')
        while True:
            item = items[index]
            path = dataset_path(root,item['image'])
            if path != last_path:
                image,last_path = cv2.imread(str(path)),path
            try:
                data = apply_sliders(data,color,[cv2.getTrackbarPos(name,controls) for name in SLIDERS],
                    cv2.getTrackbarPos('Cleanup radius',controls),max(1,cv2.getTrackbarPos('Min area',controls)))
                config = vision_config_from_dict(data)
                error = None
            except ValueError as exc:
                error = str(exc)
                config = vision_config_from_dict(data)
            panels = preview_panels(image,config)
            label = error or f'{index+1}/{len(items)} {color.upper()} | {item["id"]} | S save, Q cancel'
            cv2.putText(panels,label,(8,panels.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,255),1)
            cv2.imshow(view,panels)
            key = cv2.waitKey(30) & 0xff
            if key in (ord('q'),27) or any(cv2.getWindowProperty(w,cv2.WND_PROP_VISIBLE)<1 for w in (controls,view)):
                return None
            if key == ord('s') and error is None:
                data['manual_adjustment'] = dict(source_split='development',image_ids=[i['id'] for i in items],
                    note='User-adjusted HSV/morphology/region-area controls; held-out evaluation still required')
                return data
            if key in (ord('1'),ord('2'),ord('3')):
                color = COLOR_ORDER[key-ord('1')]
                for name,value in zip(SLIDERS,slider_values(data['hsv_ranges'][color])):
                    cv2.setTrackbarPos(name,controls,value)
            if key in (ord('n'),ord('p')):
                index = (index+(1 if key==ord('n') else -1)) % len(items)
    finally:
        cv2.destroyAllWindows()
