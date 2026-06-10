from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CALIB_DIR = DATA_DIR / "calib"
SCAN_DIR = DATA_DIR / "david"
OUT_DIR = ROOT / "outputs"

SCANS = [SCAN_DIR / f"grab_{i}" for i in range(5)]

DEFAULT_PARAMS = {
    "bg_threshold": 10,
    "decode_threshold": 0.02,
    "smooth_iters": 3,
    "max_edge_len": 0.05,
}