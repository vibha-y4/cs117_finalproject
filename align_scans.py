"""
align_scans.py — align all scans into grab_0's coordinate system,
                 merge into a single point cloud, and save as a PLY file.

Usage:
    python align_scans.py              # align all grabs (skips already-saved transforms)
    python align_scans.py redo 2 3     # force redo alignment for grab_2 and grab_3 only
    python align_scans.py merge        # skip picking, just re-merge using saved transforms

Transforms are cached to outputs/transforms.pkl so you can redo individual
grabs without re-clicking all of them.
"""

import sys
import pickle
import numpy as np
from pathlib import Path

from align import pick_correspondences, rigid_align, apply_alignment
from meshutils import writeply
from config import SCANS, OUT_DIR

OUT_DIR.mkdir(parents=True, exist_ok=True)
TRANSFORMS_PKL = OUT_DIR / "transforms.pkl"

# ── parse arguments ───────────────────────────────────────────────────────────
merge_only = 'merge' in sys.argv
redo_indices = set()
if 'redo' in sys.argv:
    redo_pos = sys.argv.index('redo')
    redo_indices = set(int(x) for x in sys.argv[redo_pos + 1:])
    print(f"Will redo alignment for grabs: {sorted(redo_indices)}")

# ── load cached transforms if they exist ─────────────────────────────────────
if TRANSFORMS_PKL.exists():
    with open(TRANSFORMS_PKL, 'rb') as f:
        transforms = pickle.load(f)
    print(f"Loaded existing transforms from {TRANSFORMS_PKL}")
    for i, (R, t) in transforms.items():
        resid_note = ""
        print(f"  grab_{i}: transform loaded")
else:
    transforms = {}  # dict: grab index -> (R, t)

# ── load all meshes ───────────────────────────────────────────────────────────
print("\nLoading meshes...")
meshes = []
for scan_dir in SCANS:
    pkl_path = OUT_DIR / "scans" / f"{scan_dir.name}_mesh.pkl"
    with open(pkl_path, 'rb') as f:
        d = pickle.load(f)
    meshes.append({'pts3': d['pts3'], 'colors': d['colors'], 'tri': d['tri']})
    print(f"  {scan_dir.name}: {d['pts3'].shape[1]:,} vertices")

# ── align grabs 1-4 to grab_0 ────────────────────────────────────────────────
N_POINTS = 5

if not merge_only:
    for i in range(1, len(SCANS)):
        # skip if we already have a good transform and aren't forcing a redo
        if i in transforms and i not in redo_indices:
            print(f"\n  grab_{i}: using cached transform (run with 'redo {i}' to redo)")
            continue

        print(f"\n{'='*50}")
        print(f"Aligning {SCANS[i].name} → {SCANS[0].name}")
        print(f"  Click {N_POINTS} corresponding points.")
        print(f"  Tips: spread points around the object (top/middle/bottom/sides).")
        print(f"  Avoid clicking near the base/turntable — those points are noisy.")
        print('='*50)

        while True:
            pts3_ref, pts3_src = pick_correspondences(
                scan_a_dir=SCANS[0],
                scan_b_dir=SCANS[i],
                n_points=N_POINTS,
            )
            R, t = rigid_align(pts_src=pts3_src, pts_dst=pts3_ref)

            # warn if residuals are too high and offer a retry
            from align import rigid_align as _ra
            residuals = np.linalg.norm((R @ pts3_src + t) - pts3_ref, axis=0)
            mean_resid = residuals.mean()

            if mean_resid > 3.0:
                print(f"\n  WARNING: mean residual {mean_resid:.2f} mm is high (should be <3mm).")
                print(f"  This usually means one or more clicked points were mismatched.")
                ans = input("  Retry? (y/n): ").strip().lower()
                if ans == 'y':
                    continue
            break

        transforms[i] = (R, t)

        # save after every grab so progress isn't lost
        with open(TRANSFORMS_PKL, 'wb') as f:
            pickle.dump(transforms, f)
        print(f"  Saved transforms to {TRANSFORMS_PKL}")

# ── merge all scans ───────────────────────────────────────────────────────────
print(f"\n{'='*50}")
print("Merging all scans...")

all_pts3   = []
all_colors = []

for i, (scan_dir, mesh) in enumerate(zip(SCANS, meshes)):
    pts3   = mesh['pts3']
    colors = mesh['colors']

    if i == 0:
        R, t = np.eye(3), np.zeros((3, 1))  # grab_0 is the reference, no transform
    else:
        if i not in transforms:
            print(f"  WARNING: no transform for {scan_dir.name}, skipping")
            continue
        R, t = transforms[i]

    pts3_aligned = apply_alignment(pts3, R, t)
    all_pts3.append(pts3_aligned)
    all_colors.append(colors)
    print(f"  {scan_dir.name}: {pts3.shape[1]:,} points added")

merged_pts3   = np.hstack(all_pts3)
merged_colors = np.hstack(all_colors)
print(f"\nTotal merged points: {merged_pts3.shape[1]:,}")

# ── save PLY ──────────────────────────────────────────────────────────────────
colors_normalized = merged_colors / 255.0
out_ply = OUT_DIR / "merged.ply"
writeply(merged_pts3, colors_normalized, np.zeros((0, 3), dtype=int), str(out_ply))
print(f"\nSaved merged point cloud to {out_ply}")
print("Load this into Meshlab and run Poisson surface reconstruction.")