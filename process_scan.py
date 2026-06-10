import sys
import numpy as np
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from scanner.calibration import load_calibration, Camera
from scanner.reconstruct import reconstruct
from scanner.mesh import prune_bounding_box, prune_outliers_knn, build_mesh, smooth_mesh
from config import CALIB_DIR, SCANS, DEFAULT_PARAMS, OUT_DIR

calib = load_calibration(CALIB_DIR)
with open(CALIB_DIR / "extrinsics.pkl", 'rb') as f:
    extrinsics = pickle.load(f)

camL = Camera(f=calib['C0']['f'], c=calib['C0']['c'],
              R=extrinsics['C0'].R, t=extrinsics['C0'].t)
camR = Camera(f=calib['C1']['f'], c=calib['C1']['c'],
              R=extrinsics['C1'].R, t=extrinsics['C1'].t)

BG_DIR = SCANS[0]

BOX = {
    'x': (-12, 4),
    'y': (-9, 14),
    'z': (-68, -48),
}

TRITHRESH = 5.0
SMOOTH_ITER = 3 
KNN_DIST = 4.0    

if len(sys.argv) < 2 or sys.argv[1] == 'all':
    indices = list(range(len(SCANS)))
else:
    indices = [int(a) for a in sys.argv[1:]]

for idx in indices:
    scan_dir = SCANS[idx]
    print(f"\n{'='*50}")
    print(f"Processing {scan_dir.name}")
    print('='*50)

    if idx != 0:
        stale = scan_dir / "scandata.pkl"
        if stale.exists():
            stale.unlink()
            print(f"  Deleted stale cache for {scan_dir.name}")

    data = reconstruct(scan_dir, camL, camR, DEFAULT_PARAMS, bg_dir=BG_DIR)
    print(f"Raw points: {data.N:,}")

    data = prune_bounding_box(data, BOX)

    data = prune_outliers_knn(data, k=6, max_dist=KNN_DIST)

    pts3, colors, tri = build_mesh(data, trithresh=TRITHRESH)

    pts3 = smooth_mesh(pts3, tri, iterations=SMOOTH_ITER)

    out_pkl = OUT_DIR / "scans" / f"{scan_dir.name}_mesh.pkl"
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, 'wb') as f:
        pickle.dump({'pts3': pts3, 'colors': colors, 'tri': tri}, f)
    print(f"  Saved mesh to {out_pkl}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                              subplot_kw={'projection': '3d'})
    for ax, (elev, azim, title) in zip(axes, [(-60, -90, 'Front'), (-20, 180, 'Side')]):
        ax.plot_trisurf(pts3[0], pts3[1], pts3[2],
                        triangles=tri, color='steelblue',
                        antialiased=False, alpha=0.9)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f'{scan_dir.name} — {title}')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')

    plt.suptitle(f'{scan_dir.name}: {pts3.shape[1]:,} vertices, {tri.shape[0]:,} triangles')
    plt.tight_layout()
    out_img = OUT_DIR / "scans" / f"{scan_dir.name}_mesh.png"
    plt.savefig(out_img, dpi=150)
    plt.show()
    print(f"  Saved preview to {out_img}")