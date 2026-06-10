"""
align.py — tools for aligning multiple scans into a common coordinate system.

Two public functions:
    pick_correspondences(scan_a, scan_b)  — interactive point picker
    rigid_align(pts_src, pts_dst)         — SVD-based rotation + translation
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # change to 'Qt5Agg' if TkAgg is unavailable on your machine


# ── SVD rigid alignment ───────────────────────────────────────────────────────

def rigid_align(pts_src, pts_dst):
    """
    Find the rotation R and translation t that best aligns pts_src to pts_dst
    using the SVD method from lecture (Umeyama / Procrustes).

    Given N corresponding 3D point pairs, solves:
        pts_dst ≈ R @ pts_src + t

    Parameters
    ----------
    pts_src : (3, N) - points from the scan being aligned (source)
    pts_dst : (3, N) - corresponding points in the reference scan (destination)

    Returns
    -------
    R : (3, 3) - rotation matrix
    t : (3, 1) - translation vector
    """
    assert pts_src.shape == pts_dst.shape
    assert pts_src.shape[0] == 3

    # 1. compute centroids
    c_src = pts_src.mean(axis=1, keepdims=True)
    c_dst = pts_dst.mean(axis=1, keepdims=True)

    # 2. center both point sets
    A = pts_src - c_src
    B = pts_dst - c_dst

    # 3. compute cross-covariance matrix and SVD
    H = A @ B.T
    U, S, Vt = np.linalg.svd(H)

    # 4. recover rotation (handle reflection edge case)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T

    # 5. recover translation
    t = c_dst - R @ c_src

    residuals = np.linalg.norm((R @ pts_src + t) - pts_dst, axis=0)
    print(f"  Alignment residuals — mean: {residuals.mean():.2f} mm, "
          f"max: {residuals.max():.2f} mm")

    return R, t


def apply_alignment(pts3, R, t):
    """
    Apply a rigid transform (R, t) to a set of 3D points.

    Parameters
    ----------
    pts3 : (3, N)
    R    : (3, 3)
    t    : (3, 1)

    Returns
    -------
    pts3_aligned : (3, N)
    """
    return R @ pts3 + t


# ── interactive point picker ──────────────────────────────────────────────────

def pick_correspondences(scan_a_dir, scan_b_dir, n_points=4, cam_id='C0'):
    """
    Display the color images from two scan directories side by side and let
    the user click N corresponding points in each image.  For each clicked
    2D point the nearest reconstructed point in pts2L is found and the
    matching 3D coordinate is returned.

    Parameters
    ----------
    scan_a_dir : Path  - reference scan directory (e.g. grab_0)
    scan_b_dir : Path  - scan to align (e.g. grab_1)
    n_points   : int   - number of corresponding points to click (>=3, more is better)
    cam_id     : str   - which camera's color image to display ('C0' or 'C1')

    Returns
    -------
    pts3_a : (3, N) - 3D points in scan_a's coordinate system
    pts3_b : (3, N) - corresponding 3D points in scan_b's coordinate system

    Instructions
    ------------
    Click the SAME feature (e.g. tip of hat, eye, belt buckle) in the LEFT image
    first, then the RIGHT image.  Repeat for all N points.  The figure title
    will guide you.  Close the window when done.
    """
    import pickle
    import cv2

    def load_scan(scan_dir):
        """Load color image and scandata from a scan directory."""
        pkl_path = scan_dir / "scandata.pkl"
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        img_path = scan_dir / f"color_{cam_id}_01_u.png"
        if not img_path.exists():
            img_path = scan_dir / f"color_{cam_id}_00_u.png"
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img, data

    img_a, data_a = load_scan(scan_a_dir)
    img_b, data_b = load_scan(scan_b_dir)

    clicks_a = []  # (col, row) pixel clicks in image A
    clicks_b = []  # (col, row) pixel clicks in image B
    state = {'phase': 'a', 'count': 0}  # tracks which image we're collecting

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16, 7))
    ax_a.imshow(img_a)
    ax_b.imshow(img_b)
    ax_a.set_title(f'{scan_a_dir.name}  (reference)')
    ax_b.set_title(f'{scan_b_dir.name}  (to align)')
    fig.suptitle(f'Click point 1 of {n_points} in LEFT image ({scan_a_dir.name})',
                 fontsize=13)

    def on_click(event):
        if event.inaxes is None or event.button != 1:
            return
        x, y = event.xdata, event.ydata
        phase = state['phase']
        count = state['count']

        if phase == 'a' and event.inaxes == ax_a:
            clicks_a.append((x, y))
            ax_a.plot(x, y, 'r+', markersize=14, markeredgewidth=2)
            ax_a.text(x + 5, y - 5, str(count + 1), color='red', fontsize=11)
            state['phase'] = 'b'
            fig.suptitle(f'Now click point {count + 1} of {n_points} '
                         f'in RIGHT image ({scan_b_dir.name})', fontsize=13)

        elif phase == 'b' and event.inaxes == ax_b:
            clicks_b.append((x, y))
            ax_b.plot(x, y, 'r+', markersize=14, markeredgewidth=2)
            ax_b.text(x + 5, y - 5, str(count + 1), color='red', fontsize=11)
            state['count'] += 1
            state['phase'] = 'a'
            if state['count'] < n_points:
                fig.suptitle(f'Click point {state["count"] + 1} of {n_points} '
                             f'in LEFT image ({scan_a_dir.name})', fontsize=13)
            else:
                fig.suptitle('Done! Close this window to continue.', fontsize=13)

        fig.canvas.draw()

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.tight_layout()
    plt.show()

    assert len(clicks_a) == n_points and len(clicks_b) == n_points, \
        f"Expected {n_points} clicks per image, got {len(clicks_a)} and {len(clicks_b)}"

    def clicks_to_3d(clicks, data):
        """For each clicked pixel, find nearest point in pts2L and return its pts3."""
        pts2 = data.pts2L.T  # (N, 2)
        pts3_out = []
        for (cx, cy) in clicks:
            click = np.array([cx, cy])
            dists = np.linalg.norm(pts2 - click, axis=1)
            nearest = np.argmin(dists)
            pts3_out.append(data.pts3[:, nearest])
            print(f"  Clicked ({cx:.0f}, {cy:.0f}) → nearest pts2L "
                  f"({pts2[nearest,0]:.0f}, {pts2[nearest,1]:.0f}) → "
                  f"3D {data.pts3[:, nearest]}")
        return np.array(pts3_out).T  # (3, N)

    print(f"\nResolving clicks to 3D for {scan_a_dir.name}:")
    pts3_a = clicks_to_3d(clicks_a, data_a)
    print(f"Resolving clicks to 3D for {scan_b_dir.name}:")
    pts3_b = clicks_to_3d(clicks_b, data_b)

    return pts3_a, pts3_b