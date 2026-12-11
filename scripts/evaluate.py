"""Pooled out-of-fold metrics, per-fold metrics and error by Hb range for a finished cross-validation run.

    python scripts/evaluate.py --oof outputs/cv/proposed/oof_predictions.csv
"""
import argparse
from pathlib import Path

import pandas as pd

import _common  # noqa: F401
from hbfusion.data import load_data
from hbfusion.metrics import error_by_range, hb_metrics, load_oof

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--column", default="y_pred", help="prediction column (y_pred = model output)")
    args = ap.parse_args()

    df = load_data()
    o = load_oof(args.oof, args.column)
    sex = df.set_index("record_id").sex
    out = Path(args.oof).parent

    pooled = pd.DataFrame([hb_metrics(o.y_true, o.y_pred, sex.loc[o.record_id].values)])
    per_fold = pd.DataFrame([dict(fold=k, **hb_metrics(g.y_true, g.y_pred, sex.loc[g.record_id].values))
                             for k, g in o.groupby("fold")])
    by_range = error_by_range({"model": o})

    pooled.to_csv(out / "pooled_metrics.csv", index=False)
    per_fold.to_csv(out / "per_fold_metrics.csv", index=False)
    by_range.to_csv(out / "error_by_hb_range.csv")
    pd.set_option("display.width", 200)
    print("pooled:\n", pooled.round(4).to_string(index=False))
    print("\nper fold:\n", per_fold[["fold", "n", "mae", "rmse", "r2"]].round(4).to_string(index=False))
    print(f"fold MAE mean {per_fold.mae.mean():.4f} +/- {per_fold.mae.std():.4f}")
    print("\nMAE by Hb range:\n", by_range.round(3).to_string())
    print(f"\nwritten to {out}")
