"""Display-only calibration instructions; raw images never pass through saves."""
import cv2
import numpy as np


def instruction_view(frame, title, lines, status='', color=(0, 220, 255), width=1100, max_image_height=580):
    height, image_width = frame.shape[:2]
    scale = min(width/image_width, max_image_height/height)
    shown_width, shown_height = max(1, round(image_width*scale)), max(1, round(height*scale))
    image = cv2.resize(frame, (shown_width, shown_height), interpolation=cv2.INTER_AREA)
    panel_height = 56+28*len(lines)+(34 if status else 0)
    view = np.full((shown_height+panel_height, width, 3), 24, np.uint8)
    left = (width-shown_width)//2
    view[:shown_height, left:left+shown_width] = image
    cv2.putText(view, title, (14, shown_height+31), cv2.FONT_HERSHEY_SIMPLEX, .78, color, 2)
    for index, line in enumerate(lines):
        cv2.putText(view, line, (14, shown_height+62+28*index), cv2.FONT_HERSHEY_SIMPLEX, .59, (245,245,245), 1, cv2.LINE_AA)
    if status:
        cv2.putText(view, status, (14, view.shape[0]-14), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
    return view
