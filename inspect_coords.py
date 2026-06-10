import pickle
from config import SCANS, OUT_DIR

for i in [0, 1]:
    with open(OUT_DIR / "scans" / f"grab_{i}_mesh.pkl", 'rb') as f:
        d = pickle.load(f)
    pts3 = d['pts3']
    print(f"grab_{i}:")
    print(f"  z range: {pts3[2].min():.1f} to {pts3[2].max():.1f}")
    print(f"  y range: {pts3[1].min():.1f} to {pts3[1].max():.1f}")
    print(f"  x range: {pts3[0].min():.1f} to {pts3[0].max():.1f}")