from scanner.calibration import load_calibration
from config import CALIB_DIR

calib = load_calibration(CALIB_DIR)
for cam in ['C0', 'C1']:
    print(f"{cam}: f={calib[cam]['f']:.1f}  error={calib[cam]['reprojection_error']:.3f}px")