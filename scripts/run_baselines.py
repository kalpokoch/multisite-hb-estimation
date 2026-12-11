"""Baseline models (Ridge + 9 deep architectures, each with its own standard recipe) under the same
cross-validation protocol, and their comparison with the proposed model.

    python scripts/run_baselines.py
    python scripts/run_baselines.py --models ridge resnet50 swin_t
    python scripts/run_baselines.py --summary-only --reference outputs/cv/proposed/oof_predictions.csv
"""
import argparse
import dataclasses

import _common  # noqa: F401
from hbfusion import baselines as B
from hbfusion.config import N_FOLDS, OUTPUT_ROOT
from hbfusion.data import load_data
from hbfusion.metrics import collect_oofs, compare, error_by_range, load_oof

PROPOSED = "Swin-T sensor fusion (proposed)"

if __name__ == "__main__":
    names_all = list(B.CLASSICAL) + [r.name for r in B.RECIPES]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=names_all, choices=names_all)
    ap.add_argument("--reference", default=str(OUTPUT_ROOT / "cv" / "proposed" / "oof_predictions.csv"))
    ap.add_argument("--out", default=str(OUTPUT_ROOT / "baselines"))
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--epochs", type=int, default=None, help="override (quick tests only)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    df = load_data()
    if not args.summary_only:
        B.build_cache(df)
        cache = B.open_cache()
        for name in args.models:
            if name in B.CLASSICAL:
                B.run_classical(name, df, args.out, folds=args.folds)
            else:
                rc = dataclasses.replace(B.RECIPE_BY_NAME[name], folds=tuple(args.folds))
                if args.epochs:
                    rc = dataclasses.replace(rc, max_epochs=args.epochs)
                print(f"\n=== {rc.label}: {rc.source}")
                B.run_deep(rc, df, args.out, cache, workers=args.workers)

    labels = {**{k: v["label"] for k, v in B.CLASSICAL.items()}, **{r.name: r.label for r in B.RECIPES}}
    oofs = {PROPOSED: load_oof(args.reference)}
    oofs.update({labels[k]: o for k, o in collect_oofs(args.out, args.models).items()})
    if len(oofs) > 1:
        if set(args.folds) != set(range(N_FOLDS)):
            oofs = {n: o[o.fold.isin(args.folds)] for n, o in oofs.items()}
        summary = compare(df, oofs, PROPOSED).sort_values("mae").reset_index(drop=True)
        summary.to_csv(f"{args.out}/baseline_summary.csv", index=False)
        error_by_range(oofs).to_csv(f"{args.out}/baseline_error_by_hb_range.csv")
        cols = ["model", "mae", "rmse", "r2", "severe_auc", "anemia_auc", "dMAE", "dMAE_lo", "dMAE_hi", "p_holm_MAE"]
        print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))
