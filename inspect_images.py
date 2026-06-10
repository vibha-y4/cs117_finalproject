import cv2
import numpy as np
import matplotlib.pyplot as plt
from config import SCANS

scan_dir = SCANS[0]

obj = cv2.imread(str(scan_dir / "color_C0_00_u.png"))
bg  = cv2.imread(str(scan_dir / "color_C0_01_u.png"))

obj_rgb = cv2.cvtColor(obj, cv2.COLOR_BGR2RGB)
bg_rgb  = cv2.cvtColor(bg,  cv2.COLOR_BGR2RGB)

diff = np.max(np.abs(obj.astype(float) - bg.astype(float)), axis=2)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes[0].imshow(obj_rgb)
axes[0].set_title('color_C0_00 (object)')
axes[1].imshow(bg_rgb)
axes[1].set_title('color_C0_01 (background)')
axes[2].imshow(diff, cmap='hot', vmax=50)
axes[2].set_title('difference (max across channels)')
plt.tight_layout()
plt.savefig('outputs/inspect_bg.png', dpi=100)
plt.show()
print("Saved to outputs/inspect_bg.png")