import numpy as np
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scanner.calibration import load_calibration, Camera
from scanner.reconstruct import reconstruct
from config import CALIB_DIR, SCANS, DEFAULT_PARAMS

# load intrinsics
calib = load_calibration(CALIB_DIR)

# load extrinsics
with open(CALIB_DIR / "extrinsics.pkl", 'rb') as f:
    extrinsics = pickle.load(f)

# build Camera objects with both intrinsics and extrinsics
camL = Camera(
    f=calib['C0']['f'],
    c=calib['C0']['c'],
    R=extrinsics['C0'].R,
    t=extrinsics['C0'].t
)
camR = Camera(
    f=calib['C1']['f'],
    c=calib['C1']['c'],
    R=extrinsics['C1'].R,
    t=extrinsics['C1'].t
)

print(f"camL: f={camL.f:.1f}, t={camL.t.T}")
print(f"camR: f={camR.f:.1f}, t={camR.t.T}")
print(f"Baseline: {np.linalg.norm(camL.t - camR.t):.1f} mm")

# run reconstruction on grab_0
data = reconstruct(SCANS[0], camL, camR, DEFAULT_PARAMS)

print(f"\nReconstructed {data.N:,} points")
print(f"X: {data.pts3[0].min():.1f} to {data.pts3[0].max():.1f}")
print(f"Y: {data.pts3[1].min():.1f} to {data.pts3[1].max():.1f}")
print(f"Z: {data.pts3[2].min():.1f} to {data.pts3[2].max():.1f}")

# quick 3D scatter plot to see if points look reasonable
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
step = max(1, data.N // 20000)  # subsample for speed
ax.scatter(data.pts3[0, ::step], data.pts3[1, ::step], data.pts3[2, ::step],
           s=0.3, c='steelblue', depthshade=True)
ax.set_title(f'grab_0 reconstruction ({data.N:,} points)')
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
plt.tight_layout()
plt.savefig('outputs/grab_0_preview.png', dpi=150)
print("Saved preview to outputs/grab_0_preview.png")
plt.show()