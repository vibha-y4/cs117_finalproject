import numpy as np
import cv2
from scanner.decode import decode
from config import SCANS

scan_dir = SCANS[0]
prefixL = str(scan_dir / "frame_C0_")
prefixR = str(scan_dir / "frame_C1_")

print("=== Decoding left camera ===")
HL, HmaskL = decode(prefixL, 0, threshold=0.02)
VL, VmaskL = decode(prefixL, 20, threshold=0.02)
maskL = HmaskL & VmaskL
CL = (1024.0 * HL + VL).astype(np.int32)
print(f"Valid pixels in L: {maskL.sum():,}")
print(f"Unique codes in L: {np.unique(CL[maskL]).size:,}")

print("\n=== Decoding right camera ===")
HR, HmaskR = decode(prefixR, 0, threshold=0.02)
VR, VmaskR = decode(prefixR, 20, threshold=0.02)
maskR = HmaskR & VmaskR
CR = (1024.0 * HR + VR).astype(np.int32)
print(f"Valid pixels in R: {maskR.sum():,}")
print(f"Unique codes in R: {np.unique(CR[maskR]).size:,}")

print("\n=== Background subtraction ===")
obj = cv2.imread(str(scan_dir / "color_C0_00_u.png")).astype(float)
bg  = cv2.imread(str(scan_dir / "color_C0_01_u.png")).astype(float)
diff = np.max(np.abs(obj - bg), axis=2)
print(f"Diff min={diff.min():.1f} max={diff.max():.1f} mean={diff.mean():.1f}")
for thresh in [5, 10, 20, 30, 50]:
    fg = diff > thresh
    combined = maskL & fg
    print(f"  bg_threshold={thresh}: fg={fg.sum():,}  combined with maskL={combined.sum():,}")

print("\n=== Code overlap without bg mask ===")
codesL = CL[maskL]
codesR = CR[maskR]
common = np.intersect1d(codesL, codesR)
print(f"Common codes (no bg mask): {common.size:,}")