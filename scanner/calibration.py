import numpy as np
import cv2
import pickle
import scipy.optimize
from pathlib import Path


def makerotation(rx, ry, rz):
    """
    Build a rotation matrix from Tait-Bryan angles (degrees).
    Applies Rx, then Ry, then Rz.
    """
    rx, ry, rz = np.radians(rx), np.radians(ry), np.radians(rz)
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    return Rz @ Ry @ Rx


class Camera:
    """
    Encapsulates intrinsic and extrinsic camera parameters.

    Attributes
    ----------
    f : float       - focal length in pixels
    c : (2,1) array - principal point [cx, cy]
    R : (3,3) array - rotation matrix
    t : (3,1) array - camera center in world coordinates
    """
    def __init__(self, f, c, R, t):
        self.f = f
        self.c = c
        self.R = R
        self.t = t

    def __str__(self):
        return f'Camera:\n f={self.f}\n c={self.c.T}\n R={self.R}\n t={self.t.T}'

    def project(self, pts3):
        """
        Project 3D world points into 2D image coordinates.

        Parameters
        ----------
        pts3 : (3, N) array of 3D world points

        Returns
        -------
        pts2 : (2, N) array of image coordinates
        """
        assert pts3.shape[0] == 3
        # transform to camera coordinate system and perspective divide
        pts3_cam = self.R @ (pts3 - self.t)
        z = pts3_cam[2, :]
        x = pts3_cam[0, :] / z
        y = pts3_cam[1, :] / z
        pts2 = self.f * np.vstack([x, y]) + self.c
        return pts2

    def update_extrinsics(self, params):
        """Update R and t from a 6-vector [rx, ry, rz, tx, ty, tz]."""
        self.R = makerotation(params[0], params[1], params[2])
        self.t = np.array([[params[3], params[4], params[5]]]).T


def residuals(pts3, pts2, cam, params):
    """
    Compute reprojection residuals for use with scipy.optimize.leastsq.

    Parameters
    ----------
    pts3   : (3, N) - 3D world points
    pts2   : (2, N) - observed 2D image points
    cam    : Camera - camera with intrinsics set
    params : (6,)   - extrinsic parameter vector [rx,ry,rz,tx,ty,tz]

    Returns
    -------
    residuals : (2N,) flattened difference between observed and projected points
    """
    cam.update_extrinsics(params)
    return (pts2 - cam.project(pts3)).flatten()


def calibrate_pose(pts3, pts2, cam, params_init):
    """
    Estimate camera extrinsics (R, t) by minimizing reprojection error.

    Parameters
    ----------
    pts3        : (3, N) - 3D calibration object points
    pts2        : (2, N) - corresponding 2D image points
    cam         : Camera - camera with intrinsics already set
    params_init : (6,)   - initial guess [rx, ry, rz, tx, ty, tz]

    Returns
    -------
    cam : Camera with updated R, t
    """
    result = scipy.optimize.leastsq(
        lambda params: residuals(pts3, pts2, cam, params),
        params_init
    )
    cam.update_extrinsics(result[0])
    return cam


def load_calibration(calib_dir, cache_path=None):
    """
    Calibrate both cameras (C0=left, C1=right) from checkerboard images.
    Uses 6x8 inner corners with 2.8mm square spacing (from professor's calibrate.py).
    Results are cached to a pickle file to avoid rerunning.

    Parameters
    ----------
    calib_dir  : Path - directory containing frame_C0_##_u.png and frame_C1_##_u.png
    cache_path : Path - where to cache result (default: calib_dir/calibration.pkl)

    Returns
    -------
    calib : dict with keys 'C0' and 'C1', each a dict containing:
        'f'               : float   - focal length in pixels (average of fx, fy)
        'c'               : (2,1)   - principal point
        'dist'            : (1,5)   - distortion coefficients
        'camera_matrix'   : (3,3)   - full intrinsic matrix K
        'reprojection_error' : float
    """
    calib_dir = Path(calib_dir)
    if cache_path is None:
        cache_path = calib_dir / "calibration.pkl"

    # return cached result if available
    if cache_path.exists():
        print(f"Loading cached calibration from {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    print("Running calibration from checkerboard images...")

    # 6x8 inner corners, 2.8mm squares — matches professor's calibrate.py exactly
    BOARD = (8, 6)
    objp = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    objp[:, :2] = 2.8 * np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2)

    calib = {}

    for cam_id in ['C0', 'C1']:
        print(f"\nCalibrating camera {cam_id}...")
        img_files = sorted(calib_dir.glob(f"frame_{cam_id}_*_u.png"))
        print(f"  Found {len(img_files)} images")

        obj_points = []
        img_points = []
        img_size = None

        for img_path in img_files:
            img = cv2.imread(str(img_path))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if img_size is None:
                img_size = (gray.shape[1], gray.shape[0])

            ret, corners = cv2.findChessboardCorners(gray, BOARD, None)
            if ret:
                # refine corner locations to subpixel accuracy
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                obj_points.append(objp)
                img_points.append(corners)

        print(f"  {len(obj_points)}/{len(img_files)} images had valid corners")
        assert len(obj_points) >= 4, f"Need at least 4 valid images for {cam_id}"

        ret, K, dist, _, _ = cv2.calibrateCamera(
            obj_points, img_points, img_size, None, None
        )

        # average fx and fy into a single focal length as in assignment 3
        f = (K[0, 0] + K[1, 1]) / 2.0
        c = np.array([[K[0, 2]], [K[1, 2]]])

        calib[cam_id] = {
            'f': f,
            'c': c,
            'dist': dist,
            'camera_matrix': K,
            'reprojection_error': ret,
        }
        print(f"  Reprojection error: {ret:.4f} px  |  f={f:.1f}  |  c=({c[0,0]:.1f}, {c[1,0]:.1f})")

    with open(cache_path, 'wb') as f:
        pickle.dump(calib, f)
    print(f"\nCalibration saved to {cache_path}")
    return calib