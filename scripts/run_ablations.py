"""Architecture and hyperparameter ablations (fixed 40 epochs per fold; see hbfusion/variants.py).

    python scripts/run_ablations.py --suite architecture
    python scripts/run_ablations.py --suite hyperparameters --variants img_384 lr_bb_x3
    python scripts/run_ablations.py --suite architecture --summary-only \
        --reference outputs/cv/proposed/oof_predictions.csv

The summary compares every finished variant with the reference OOF predictions (the proposed model) using a
person-level paired bootstrap (2,000 resamples).
"""
import argparse
import dataclasses

import _common  # noqa: F401
from hbfusion.config import OUTPUT_ROOT
from hbfusion.data import load_data
from hbfusion.engine import run_cv
from hbfusion.metrics import collect_oofs, compare, load_oof
from hbfusion.preprocessing import attach_biomarkers, build_cache
from hbfusion.variants import HYPERPARAMETERS_TIER1, REFERENCE_40EP, SUITES

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=list(SUITES), required=True)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="default: all architecture variants, or hyperparameter tier 1")
    ap.add_argument("--with-reference", action="store_true", help="also train the proposed model with 40 epochs")
    ap.add_argument("--reference", default=str(OUTPUT_ROOT / "cv" / "proposed" / "oof_predictions.csv"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=None, help="override (quick tests only)")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    out = args.out or str(OUTPUT_ROOT / "ablations" / args.suite)
    pool = {v.name: v for v in SUITES[args.suite]}
    names = args.variants or (list(pool) if args.suite == "architecture" else HYPERPARAMETERS_TIER1)
    todo = [pool[n] for n in names]
    if args.with_reference:
        todo.insert(0, REFERENCE_40EP)
    todo = [dataclasses.replace(v, folds=tuple(args.folds)) for v in todo]
    if args.epochs:
        todo = [dataclasses.replace(v, epochs=args.epochs, warmup_epochs=min(v.warmup_epochs, args.epochs - 1))
                for v in todo]

    df = load_data()
    build_cache(df, img_sizes=tuple(sorted({v.img_size for v in todo})))
    df = attach_biomarkers(df)
    if not args.summary_only:
        for v in todo:
            print(f"\n=== {v.name}: {v.description}")
            run_cv(v, df, out)

    oofs = {"reference": load_oof(args.reference)}
    oofs.update(collect_oofs(out, [v.name for v in todo]))
    if len(oofs) > 1:
        summary = compare(df, oofs, "reference")
        summary.to_csv(f"{out}/ablation_summary.csv", index=False)
        cols = ["model", "mae", "rmse", "r2", "dMAE", "dMAE_lo", "dMAE_hi", "dR2", "dR2_lo", "dR2_hi"]
        print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))
