"""Train and evaluate the proposed model with person-grouped 5-fold cross-validation.

Per fold: up to 100 epochs (5 warm-up epochs with the backbone frozen), cosine annealing (T_max = 100), early
stopping on the inner validation split (patience 15, minimum improvement 0.005 g/dL MAE); the held-out fold is
predicted once with test-time augmentation. Writes <out>/<name>/fold_k/ (checkpoint, log, predictions) and
<out>/<name>/oof_predictions.csv. Finished folds are skipped when re-run.

    python scripts/train_cv.py
    python scripts/train_cv.py --folds 0 --epochs 2 --name smoke     # quick test
"""
import argparse
import dataclasses

import _common  # noqa: F401
from hbfusion.config import OUTPUT_ROOT, Cfg
from hbfusion.data import load_data
from hbfusion.engine import run_cv
from hbfusion.preprocessing import attach_biomarkers, build_cache

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUTPUT_ROOT / "cv"))
    ap.add_argument("--name", default="proposed")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=None, help="override the maximum number of epochs")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    cfg = Cfg(name=args.name, folds=tuple(args.folds), num_workers=args.workers)
    if args.epochs:
        cfg = dataclasses.replace(cfg, epochs=args.epochs, warmup_epochs=min(cfg.warmup_epochs, args.epochs - 1))
    df = load_data()
    build_cache(df, img_sizes=(cfg.img_size,))
    df = attach_biomarkers(df)
    run_cv(cfg.resolved(), df, args.out)
