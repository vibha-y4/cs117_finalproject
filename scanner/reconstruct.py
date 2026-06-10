import numpy as np
from dataclasses import dataclass
from pathlib import Path
import cv2
import pickle

from scanner.calibration import Camera
from scanner.decode import decode


@dataclass
class ScanData:
    """
    Container keeping pts3, pts2L, pts2R, and colors synchronized.
    All arrays are (3,N) or (2,N) with the same N.
    """
    pts3:   np.ndarray   # (3, N) - 3D world coordinates in mm
    pts2L:  np.ndarray   # (2, N) - left image pixel coordinates
    pts2R:  np.ndarray   # (2, N) - right image pixel coordinates
    colors: np.ndarray   # (3, N) - RGB values in [0, 255]

    def filter(self, mask):
        """Return a new ScanData keeping only the columns where mask is True."""
        return ScanData(
            pts3=self.pts3[:, mask],
            pts2L=self.pts2L[:, mask],
            pts2R=self.pts2R[:, mask],
            colors=self.colors[:, mask],
        )

    @property
    def N(self):
        return self.pts3.shape[1]


def triangulate(pts2L, camL, pts2R, camR):
    """
    Triangulate N corresponding point pairs from two calibrated cameras
    using least-squares ray intersection (from assignment 2/3).

    Parameters
    ----------
    pts2L : (2, N) - left image coordinates
    camL  : Camera - left camera
    pts2R : (2, N) - right image coordinates
    camR  : Camera - right camera

    Returns
    -------
    pts3 : (3, N) - 3D world coordinates
    """
    assert pts2L.shape[0] == 2
    assert pts2R.shape[0] == 2
    assert pts2L.shape[1] == pts2R.shape[1]

    N = pts2L.shape[1]
    pts3 = np.zeros((3, N))

    for i in range(N):
        # normalize by focal length and principal point
        xL = (pts2L[0, i] - float(camL.c[0])) / camL.f
        yL = (pts2L[1, i] - float(camL.c[1])) / camL.f
        xR = (pts2R[0, i] - float(camR.c[0])) / camR.f
        yR = (pts2R[1, i] - float(camR.c[1])) / camR.f

        # rotate ray directions into world space
        dL = camL.R.T @ np.array([xL, yL, 1.0])
        dR = camR.R.T @ np.array([xR, yR, 1.0])

        # least-squares ray intersection: sL*dL - sR*dR = camR.t - camL.t
        A = np.column_stack((dL, -dR))
        b = (camR.t - camL.t).flatten()
        result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        sL, sR = result

        # average the two ray endpoints
        p3L = camL.t.flatten() + sL * dL
        p3R = camR.t.flatten() + sR * dR
        pts3[:, i] = 0.5 * (p3L + p3R)

    return pts3


def reconstruct(scan_dir, camL, camR, params, bg_dir=None, cache_path=None):
    """
    Run full decode + triangulate pipeline on one scan directory.
    Results cached to pickle to avoid rerunning.

    Parameters
    ----------
    scan_dir   : Path - directory containing frame_C0/C1_##_u.png and color_C0/C1_##_u.png
    camL       : Camera - calibrated left camera
    camR       : Camera - calibrated right camera
    params     : dict   - pipeline parameters (see config.py DEFAULT_PARAMS)
    bg_dir     : Path   - directory containing background color images (color_C0/C1_00_u.png).
                          If None, falls back to scan_dir. Pass SCANS[0] for grabs 1-4 so all
                          scans share the same static background reference from grab_0.
    cache_path : Path   - where to cache ScanData (default: scan_dir/scandata.pkl)

    Returns
    -------
    data : ScanData with pts3, pts2L, pts2R, colors
    """
    scan_dir = Path(scan_dir)
    bg_dir   = Path(bg_dir) if bg_dir is not None else scan_dir
    
    if cache_path is None:
        cache_path = scan_dir / "scandata.pkl"

    if cache_path.exists():
        print(f"Loading cached scan data from {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    print(f"Processing scan: {scan_dir.name}")
    print(f"  Using background from: {bg_dir.name}")
    threshold = params.get('decode_threshold', 0.02)

    prefixL = str(scan_dir / "frame_C0_")
    prefixR = str(scan_dir / "frame_C1_")

    # decode horizontal and vertical gray codes for both cameras
    HL, HmaskL = decode(prefixL, 0,  threshold)
    VL, VmaskL = decode(prefixL, 20, threshold)
    HR, HmaskR = decode(prefixR, 0,  threshold)
    VR, VmaskR = decode(prefixR, 20, threshold)

    h, w = HL.shape

    # combine H and V into single 20-bit code per pixel
    CL = (1024.0 * HL + VL).astype(np.int32)
    CR = (1024.0 * HR + VR).astype(np.int32)
    maskL = HmaskL & VmaskL
    maskR = HmaskR & VmaskR

    # background subtraction — compare current scan's object image against the
    # reference background from bg_dir (grab_0 for all scans, since the turntable
    # background is static across all grabs)
    bg_thresh = params.get('bg_threshold', 10)
    for cam_id in ['C0', 'C1']:
        obj_path = scan_dir / f"color_{cam_id}_01_u.png"   # lit object, always from current scan
        bg_path  = bg_dir   / f"color_{cam_id}_00_u.png"   # empty background, from bg_dir
        if obj_path.exists() and bg_path.exists():
            obj_img = cv2.imread(str(obj_path)).astype(float)
            bg_img  = cv2.imread(str(bg_path)).astype(float)
            diff = np.max(np.abs(obj_img - bg_img), axis=2)
            fg_mask = diff > bg_thresh
            if cam_id == 'C0':
                maskL &= fg_mask
            else:
                maskR &= fg_mask
        else:
            print(f"  WARNING: missing color images for {cam_id} "
                  f"(obj={obj_path.exists()}, bg={bg_path.exists()})")

    print(f"  After bg subtraction: maskL={maskL.sum():,}, maskR={maskR.sum():,}")

    # find pixels with matching codes in both cameras
    CL_flat = CL.flatten()
    CR_flat = CR.flatten()
    valid_L = np.where(maskL.flatten())[0]
    valid_R = np.where(maskR.flatten())[0]

    codesL = CL_flat[valid_L]
    codesR = CR_flat[valid_R]

    # deduplicate codes (keep first occurrence of each code per camera)
    uL, firstL = np.unique(codesL, return_index=True)
    uR, firstR = np.unique(codesR, return_index=True)
    validL_unique = valid_L[firstL]
    validR_unique = valid_R[firstR]

    # find codes present in both cameras
    common, idxL, idxR = np.intersect1d(uL, uR, return_indices=True)
    matchL = validL_unique[idxL]
    matchR = validR_unique[idxR]

    # convert flat indices back to 2D pixel coordinates
    xx, yy = np.meshgrid(range(w), range(h))
    xx = xx.reshape(-1, 1)
    yy = yy.reshape(-1, 1)
    pts2L = np.concatenate((xx[matchL], yy[matchL]), axis=1).T  # (2, N)
    pts2R = np.concatenate((xx[matchR], yy[matchR]), axis=1).T  # (2, N)

    print(f"  Triangulating {pts2L.shape[1]:,} correspondences...")
    pts3 = triangulate(pts2L, camL, pts2R, camR)

    # extract RGB colors for each point from the current scan's left color image
    # use the object image (_01) so colors reflect the gnome under normal lighting
    color_path = scan_dir / "color_C0_01_u.png"
    if not color_path.exists():
        color_path = scan_dir / "color_C0_00_u.png"  # fallback if _01 missing
    color_img = cv2.imread(str(color_path))
    color_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
    px = np.clip(pts2L[0].astype(int), 0, w-1)
    py = np.clip(pts2L[1].astype(int), 0, h-1)
    colors = color_img[py, px].T.astype(float)  # (3, N) RGB

    data = ScanData(pts3=pts3, pts2L=pts2L, pts2R=pts2R, colors=colors)

    with open(cache_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"  Saved to {cache_path}  ({data.N:,} points)")

    return data