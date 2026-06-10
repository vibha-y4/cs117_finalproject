import numpy as np
import cv2
import trimesh
import open3d
from config import CALIB_DIR, SCAN_DIR, SCANS

print("✓ All imports working")
print(f"✓ Calib dir exists: {CALIB_DIR.exists()}")
print(f"✓ Scan dir exists: {SCAN_DIR.exists()}")
for s in SCANS:
    print(f"  {'✓' if s.exists() else '✗'} {s.name}: {s.exists()}")