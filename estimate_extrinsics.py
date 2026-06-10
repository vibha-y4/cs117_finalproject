import numpy as np
import cv2
import pickle
from pathlib import Path
from scanner.calibration import load_calibration, Camera, makerotation
from config import CALIB_DIR

calib = load_calibration(CALIB_DIR)

BOARD = (8, 6)
objp = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
objp[:, :2] = 2.8 * np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2)

# collect matching checkerboard detections from BOTH cameras simultaneously
# both cameras must see the board in the same image index
files_C0 = sorted(CALIB_DIR.glob("frame_C0_*_u.png"))
files_C1 = sorted(CALIB_DIR.glob("frame_C1_*_u.png"))

obj_points = []
img_points_L = []
img_points_R = []
img_size = None

for f0, f1 in zip(files_C0, files_C1):
    imgL = cv2.imread(str(f0))
    imgR = cv2.imread(str(f1))
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    if img_size is None:
        img_size = (grayL.shape[1], grayL.shape[0])

    retL, cornersL = cv2.findChessboardCorners(grayL, BOARD, None)
    retR, cornersR = cv2.findChessboardCorners(grayR, BOARD, None)

    if retL and retR:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        cornersL = cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), criteria)
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), criteria)
        obj_points.append(objp)
        img_points_L.append(cornersL)
        img_points_R.append(cornersR)
        print(f"Paired: {f0.name} + {f1.name}")

print(f"\n{len(obj_points)} paired images for stereo calibration")

KL = calib['C0']['camera_matrix']
KR = calib['C1']['camera_matrix']
distL = calib['C0']['dist']
distR = calib['C1']['dist']

# stereo calibrate — fixes intrinsics, solves for R and t between cameras
flags = cv2.CALIB_FIX_INTRINSIC
ret, KL, distL, KR, distR, R, t, E, F = cv2.stereoCalibrate(
    obj_points, img_points_L, img_points_R,
    KL, distL, KR, distR,
    img_size, flags=flags
)

print(f"\nStereo calibration RMS error: {ret:.4f} px")
print(f"Rotation R:\n{R}")
print(f"Translation t: {t.T}")
print(f"Baseline: {np.linalg.norm(t):.2f} mm")

# set camL at origin, camR relative to camL
camL = Camera(
    f=calib['C0']['f'],
    c=calib['C0']['c'],
    R=np.eye(3),
    t=np.zeros((3,1))
)
camR = Camera(
    f=calib['C1']['f'],
    c=calib['C1']['c'],
    R=R,
    t=t
)

out_path = CALIB_DIR / "extrinsics.pkl"
with open(out_path, 'wb') as f:
    pickle.dump({'C0': camL, 'C1': camR}, f)
print(f"\nSaved stereo extrinsics to {out_path}")