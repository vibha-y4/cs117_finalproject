import numpy as np
import cv2
import pickle
import matplotlib.pyplot as plt
from scanner.calibration import load_calibration, Camera, makerotation, calibrate_pose
from config import CALIB_DIR, SCANS

# load intrinsics
calib = load_calibration(CALIB_DIR)

# try to find checkerboard in the color images of grab_0
# the color_C0_00 image has the gnome in front of the scanner
# we need the checkerboard — check if it's visible in any grab
BOARD = (8, 6)

for grab in SCANS:
    for cam_id in ['C0', 'C1']:
        img_path = grab / f"color_{cam_id}_00_u.png"
        img = cv2.imread(str(img_path))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, BOARD, None)
        print(f"{grab.name} {cam_id}: checkerboard found = {ret}")