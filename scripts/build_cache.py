"""Decode every photo once (deterministic preprocessing + resize) and compute the colour biomarkers.

    python scripts/build_cache.py                    # 512 px (proposed model)
    python scripts/build_cache.py --sizes 512 384 224   # also the resolution ablations
"""
import argparse

import _common  # noqa: F401
from hbfusion.data import load_data
from hbfusion.preprocessing import build_cache

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[512])
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    df = load_data()
    print(f"{len(df)} sessions, {df.person_id.nunique()} persons")
    build_cache(df, img_sizes=tuple(args.sizes), workers=args.workers)
