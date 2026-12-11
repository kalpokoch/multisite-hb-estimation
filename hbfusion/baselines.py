"""Baseline models for comparison with the proposed model.

Shared with the proposed model (evaluation protocol): the same sessions, the same 5 person-grouped outer folds,
the same inner validation split for checkpoint selection, the same inputs (four photo sites + demographics),
the same metrics and statistics, one seed (42).

Not shared (each baseline uses its own standard recipe):
* deep baselines: ImageNet input (resize 256, centre crop 224), the optimiser / learning rate / schedule / weight
  decay of the original paper or the torchvision reference recipe (RECIPES), plain MSE loss, a feature-concatenation
  fusion head (a missing photo gives zero features, plus four presence flags), a fixed 40-epoch schedule
  (the epoch with the best inner-validation MAE is kept), no test-time augmentation;
* Ridge: per-site colour features + demographics + presence flags, median imputation of missing colour features
  (training fold), alpha chosen by person-grouped 5-fold grid search inside each outer training fold.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.transforms import functional as TF

from .config import (AGE_COL, ALL_SITES, CACHE_ROOT as _CACHE, COLOR_BIOMARKER_FEATURE_NAMES, GROUP_COL,
                     HEIGHT_COL, IMAGENET_MEAN, IMAGENET_STD, N_FOLDS, TARGET_COL, WEIGHT_COL)
from .data import fold_indices, seed_everything
from .dataset import _worker_init_fn
from .engine import DEVICE
from .preprocessing import compute_color_biomarkers

CACHE_ROOT = Path(os.environ.get("HB_BENCH_CACHE", _CACHE / "benchmarks"))
SITES = ALL_SITES
GROUP = GROUP_COL
TARGET = TARGET_COL
SEED = 42
STORE_RES, CROP = 256, 224           # canonical ImageNet eval: resize 256 -> centre crop 224
EPOCHS = 40                          # fixed schedule for every deep baseline (no early stopping)
COLOR_FEATS = COLOR_BIOMARKER_FEATURE_NAMES


# ============================================================
# DECODE CACHE: each JPEG decoded once -> 256x256 uint8 + standard colour features
# ============================================================
def _cache_files():
    return {k: CACHE_ROOT / f"{k}_{STORE_RES}.npy" for k in SITES}, CACHE_ROOT / "color_features.csv"


def _decode(path):
    img = Image.open(path)
    img.draft("RGB", (STORE_RES * 2, STORE_RES * 2))     # fast JPEG DCT downscale, still >= 2x target
    img = img.convert("RGB")
    img = transforms.Resize(STORE_RES)(img)              # shorter side -> 256 (antialiased)
    feats = compute_color_biomarkers(img)              # whole field of view, no site-specific crop
    img = transforms.CenterCrop(STORE_RES)(img)
    return path, np.asarray(img, dtype=np.uint8), feats


def build_cache(df, workers=None):
    img_files, feat_file = _cache_files()
    if all(p.exists() for p in img_files.values()) and feat_file.exists():
        print(f"benchmark cache ready: {CACHE_ROOT}")
        return
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    n = len(df)
    feats = pd.DataFrame({"record_id": df.record_id.values})
    t0 = time.time()
    for k in SITES:
        arr = np.lib.format.open_memmap(str(img_files[k]) + ".tmp.npy", mode="w+", dtype=np.uint8,
                                        shape=(n, STORE_RES, STORE_RES, 3))
        rows_by_path = {}
        for i, p in enumerate(df[f"full_path_{k}"]):
            if p:
                rows_by_path.setdefault(p, []).append(i)
        fk = {c: np.full(n, np.nan) for c in COLOR_FEATS}
        with cf.ProcessPoolExecutor(workers or min(64, os.cpu_count())) as ex:
            for p, a, f in ex.map(_decode, list(rows_by_path), chunksize=8):
                for i in rows_by_path[p]:
                    arr[i] = a
                    for c in COLOR_FEATS:
                        fk[c][i] = f[c]
        arr.flush(); del arr
        os.replace(str(img_files[k]) + ".tmp.npy", img_files[k])
        for c in COLOR_FEATS:
            feats[f"{k}__{c}"] = fk[c]
        print(f"  {k}: {len(rows_by_path)} images  {time.time() - t0:.0f}s", flush=True)
    feats.to_csv(feat_file, index=False)
    print(f"benchmark cache built in {time.time() - t0:.0f}s -> {CACHE_ROOT}")


def open_cache():
    img_files, feat_file = _cache_files()
    return {k: np.load(img_files[k], mmap_mode="r") for k in SITES}


def load_color_features(df):
    f = pd.read_csv(_cache_files()[1], dtype={"record_id": str})
    assert (f.record_id.values == df.record_id.values).all()
    return f.drop(columns="record_id")


# ============================================================
# DEMOGRAPHICS
# ============================================================
def demographics(df):
    """Raw demographic block: age, weight, height, BMI + one-hot sex / ethnicity / complexion."""
    d = pd.DataFrame({"age": df[AGE_COL].values, "weight": df[WEIGHT_COL].values,
                      "height": df[HEIGHT_COL].values})
    d["bmi"] = d.weight / (d.height / 100.0) ** 2
    for c in ("gender_idx", "race_idx", "complexion_idx"):
        d = d.join(pd.get_dummies(df[c].astype(int), prefix=c.replace("_idx", "")).astype(float).set_index(d.index))
    return d


CONT_COLS = ["age", "weight", "height", "bmi"]


# ============================================================
# CLASSICAL BASELINES (colour features + demographics, own grid search)
# ============================================================
def classical_matrix(df):
    X = load_color_features(df)
    for k in SITES:
        X[f"has_{k}"] = df[f"has_{k}"].astype(float).values
    return pd.concat([X, demographics(df)], axis=1)


def _imp_scale(m):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", m)])


CLASSICAL = {
    "ridge": dict(label="Ridge regression (colour + demographics)",
                  make=lambda: _imp_scale(Ridge()),
                  grid={"m__alpha": list(np.logspace(-3, 3, 13))}),
}


def run_classical(name, df, out_root, folds=range(N_FOLDS)):
    spec = CLASSICAL[name]
    out_dir = Path(out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, g = classical_matrix(df), df[TARGET].to_numpy(float), df[GROUP].to_numpy()
    n_combos = int(np.prod([len(v) for v in spec["grid"].values()]))
    preds = []
    for k in folds:
        f_csv = out_dir / f"fold_{k}" / "val_predictions.csv"
        if f_csv.exists():
            preds.append(pd.read_csv(f_csv, dtype={"record_id": str}).assign(fold=k)); continue
        t0 = time.time()
        tr, va = np.where(df.fold.values != k)[0], np.where(df.fold.values == k)[0]
        gs = GridSearchCV(spec["make"](), spec["grid"], cv=GroupKFold(5), scoring="neg_mean_absolute_error",
                          n_jobs=min(n_combos * 5, 48), refit=True)
        gs.fit(X.iloc[tr], y[tr], groups=g[tr])     # tuning uses outer-training people only
        p = gs.predict(X.iloc[va])
        f_csv.parent.mkdir(parents=True, exist_ok=True)
        fr = pd.DataFrame({"record_id": df.record_id.values[va], "y_true": y[va], "y_pred": p})
        fr.to_csv(f_csv, index=False)
        json.dump({kk: (vv if isinstance(vv, (str, int)) else float(vv)) for kk, vv in gs.best_params_.items()},
                  open(f_csv.parent / "best_params.json", "w"))
        preds.append(fr.assign(fold=k))
        print(f"[{name}] fold {k}: MAE {np.abs(p - y[va]).mean():.4f}  best {gs.best_params_}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    if len(preds) == len(list(folds)):          # all requested folds (smoke: fold 0 only)
        pd.concat(preds).to_csv(out_dir / "oof_predictions.csv", index=False)


# ============================================================
# DEEP BASELINES -- each with its own published / reference fine-tuning recipe
# ============================================================
@dataclass
class Recipe:
    name: str
    label: str
    arch: str
    optimizer: str                 # sgd | adam | adamw | rmsprop
    lr: float
    weight_decay: float
    schedule: str                  # cosine | plateau | exp
    source: str = ""
    momentum: float = 0.9
    nesterov: bool = False
    rms_alpha: float = 0.9
    eps: float = 1e-8
    warmup_epochs: int = 0
    exp_gamma: float = 0.97
    plateau_factor: float = 0.1
    plateau_patience: int = 1
    batch_size: int = 32
    accum: int = 1
    grad_clip: float | None = None
    head_dropout: float = 0.2
    drop_path: float = 0.0
    max_epochs: int = EPOCHS               # every epoch is run; LR schedules span all 40
    folds: tuple = (0, 1, 2, 3, 4)


RECIPES = [
    Recipe("resnet50", "ResNet-50", "resnet50", "sgd", lr=0.0125, weight_decay=1e-4, schedule="cosine",
           nesterov=False,
           source="He et al. 2016 / torchvision reference: SGD m=0.9, lr 0.1 @ bs 256 -> 0.0125 @ bs 32 "
                  "(linear scaling), wd 1e-4, cosine"),
    Recipe("densenet121", "DenseNet-121", "densenet121", "adam", lr=1e-3, weight_decay=0.0, schedule="plateau",
           batch_size=16, accum=1,
           source="CheXNet (Rajpurkar et al. 2017): Adam(0.9, 0.999), lr 1e-3, bs 16, LR x0.1 when the "
                  "validation loss plateaus"),
    Recipe("efficientnet_b0", "EfficientNet-B0", "efficientnet_b0", "rmsprop", lr=0.016 * 32 / 256,
           weight_decay=1e-5, schedule="exp", rms_alpha=0.9, eps=1e-3, exp_gamma=0.97 ** (1 / 2.4),
           warmup_epochs=0,
           source="Tan & Le 2019: RMSProp(decay 0.9, m 0.9, eps 1e-3), lr 0.016 @ bs 256 -> 0.002 @ bs 32, "
                  "wd 1e-5, LR x0.97 every 2.4 epochs"),
    Recipe("mobilenet_v3_large", "MobileNetV3-Large", "mobilenet_v3_large", "rmsprop", lr=0.064 * 32 / 1024,
           weight_decay=1e-5, schedule="exp", rms_alpha=0.9, eps=0.0316, exp_gamma=0.973,
           source="Howard et al. 2019 / torchvision reference: RMSProp(m 0.9, eps 0.0316), lr 0.064 @ bs 1024 "
                  "-> 0.002 @ bs 32, wd 1e-5, LR x0.973 per epoch"),
    Recipe("convnext_tiny", "ConvNeXt-T", "convnext_tiny", "adamw", lr=5e-5, weight_decay=0.05, schedule="cosine",
           warmup_epochs=5, drop_path=0.1,
           source="Liu et al. 2022 fine-tuning: AdamW, lr 5e-5, wd 0.05, 5-epoch linear warm-up + cosine, "
                  "stochastic depth 0.1"),
    Recipe("vit_b_16", "ViT-B/16", "vit_b_16", "sgd", lr=0.001, weight_decay=0.0, schedule="cosine",
           warmup_epochs=2, grad_clip=1.0, batch_size=16, accum=2,
           source="Dosovitskiy et al. 2021 fine-tuning: SGD m=0.9, no wd, lr from {0.001..0.03} (lowest, "
                  "small batch), global-norm clip 1, warm-up + cosine; bs 32 as 16x2 accumulation"),
    Recipe("swin_t", "Swin-T (standard recipe)", "swin_t", "adamw", lr=1e-3 * 32 / 1024, weight_decay=0.05,
           schedule="cosine", warmup_epochs=5, drop_path=0.2, grad_clip=5.0,
           source="Liu et al. 2021: AdamW, lr 1e-3 @ bs 1024 -> 3.1e-5 @ bs 32 (linear scaling), wd 0.05, "
                  "5-epoch warm-up + cosine, stochastic depth 0.2, clip 5"),
    Recipe("swin_v2_t", "Swin-V2-T", "swin_v2_t", "adamw", lr=1e-3 * 32 / 1024, weight_decay=0.05,
           schedule="cosine", warmup_epochs=5, drop_path=0.2, grad_clip=5.0,
           source="Liu et al. 2022 (Swin V2): AdamW, lr 1e-3 @ bs 1024 -> 3.1e-5 @ bs 32, wd 0.05, "
                  "5-epoch warm-up + cosine, stochastic depth 0.2, clip 5"),
    Recipe("maxvit_t", "MaxViT-T", "maxvit_t", "adamw", lr=3e-3 * 32 / 4096, weight_decay=0.05,
           schedule="cosine", warmup_epochs=5, drop_path=0.2, grad_clip=1.0, batch_size=16, accum=2,
           source="Tu et al. 2022: AdamW, lr 3e-3 @ bs 4096 -> 2.3e-5 @ bs 32, wd 0.05, warm-up + cosine, "
                  "stochastic depth 0.2, clip 1; bs 32 as 16x2 accumulation"),
]
RECIPE_BY_NAME = {r.name: r for r in RECIPES}


def make_backbone(arch, drop_path=0.0):
    if arch == "resnet50":
        m = models.resnet50(weights="DEFAULT"); d = m.fc.in_features; m.fc = nn.Identity()
    elif arch == "densenet121":
        m = models.densenet121(weights="DEFAULT"); d = m.classifier.in_features; m.classifier = nn.Identity()
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights="DEFAULT"); d = m.classifier[1].in_features; m.classifier = nn.Identity()
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights="DEFAULT"); d = m.classifier[0].in_features; m.classifier = nn.Identity()
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights="DEFAULT", stochastic_depth_prob=drop_path)
        d = m.classifier[2].in_features; m.classifier[2] = nn.Identity()
    elif arch == "vit_b_16":
        m = models.vit_b_16(weights="DEFAULT"); d = m.heads.head.in_features; m.heads = nn.Identity()
    elif arch in ("swin_t", "swin_v2_t"):
        m = getattr(models, arch)(weights="DEFAULT")     # torchvision builds these with stochastic depth 0.2
        d = m.head.in_features; m.head = nn.Identity()
    elif arch == "maxvit_t":
        m = models.maxvit_t(weights="DEFAULT")          # stochastic depth 0.2 built in
        d = m.classifier[5].in_features; m.classifier[5] = nn.Identity()
    else:
        raise ValueError(arch)
    return m, d


class MultiSiteRegressor(nn.Module):
    """Standard multi-view baseline: one shared ImageNet backbone per photo, feature concatenation
    [site features (zero if absent) | presence flags | demographics MLP] -> MLP -> Hb."""

    def __init__(self, arch, n_tab, drop_path=0.0, dropout=0.2):
        super().__init__()
        self.backbone, self.D = make_backbone(arch, drop_path)
        self.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.ReLU(True))
        in_dim = len(SITES) * self.D + len(SITES) + 64
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, 256), nn.ReLU(True),
                                  nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, imgs, has, tab):
        B, S = has.shape
        flat, m = imgs.flatten(0, 1), has.flatten() > 0
        f = torch.zeros(B * S, self.D, device=imgs.device, dtype=torch.float32)
        if m.any():
            f[m] = self.backbone(flat[m]).float()
        x = torch.cat([f.view(B, S * self.D), has.float(), self.tab(tab)], 1)
        return self.head(x).squeeze(1)


_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)


class BenchDataset(Dataset):
    def __init__(self, df, rows, cache, tab, hb_n, train):
        self.rows, self.cache, self.tab, self.hb_n, self.train = np.asarray(rows), cache, tab, hb_n, train
        self.has = np.stack([df[f"has_{k}"].to_numpy(bool) for k in SITES], 1)
        # standard ImageNet-style fine-tuning augmentation (no colour jitter: colour is the signal)
        self.aug = transforms.Compose([transforms.RandomResizedCrop(CROP, scale=(0.5, 1.0), antialias=True),
                                       transforms.RandomHorizontalFlip()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        i = int(self.rows[j])
        imgs = torch.zeros(len(SITES), 3, CROP, CROP, dtype=torch.uint8)
        for s, k in enumerate(SITES):
            if self.has[i, s]:
                x = torch.from_numpy(np.array(self.cache[k][i])).permute(2, 0, 1)
                imgs[s] = self.aug(x) if self.train else TF.center_crop(x, [CROP, CROP])
        return imgs, torch.from_numpy(self.has[i].astype(np.float32)), torch.from_numpy(self.tab[i]), \
            torch.tensor(self.hb_n[i], dtype=torch.float32), torch.tensor(i)


def _make_optimizer(rc, params):
    if rc.optimizer == "sgd":
        return torch.optim.SGD(params, lr=rc.lr, momentum=rc.momentum, nesterov=rc.nesterov, weight_decay=rc.weight_decay)
    if rc.optimizer == "adam":
        return torch.optim.Adam(params, lr=rc.lr, weight_decay=rc.weight_decay)
    if rc.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=rc.lr, weight_decay=rc.weight_decay)
    if rc.optimizer == "rmsprop":
        return torch.optim.RMSprop(params, lr=rc.lr, alpha=rc.rms_alpha, eps=rc.eps, momentum=rc.momentum,
                                   weight_decay=rc.weight_decay)
    raise ValueError(rc.optimizer)


def _make_scheduler(rc, opt):
    if rc.schedule == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=rc.plateau_factor, patience=rc.plateau_patience)
    w, T = rc.warmup_epochs, rc.max_epochs
    if rc.schedule == "cosine":
        f = lambda e: (e + 1) / w if e < w else 0.5 * (1 + math.cos(math.pi * (e - w) / max(1, T - w)))
    elif rc.schedule == "exp":
        f = lambda e: (e + 1) / w if e < w else rc.exp_gamma ** (e - w)
    else:
        raise ValueError(rc.schedule)
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _tab_block(df, tr_idx):
    d = demographics(df)
    mu, sd = d.iloc[tr_idx][CONT_COLS].mean(), d.iloc[tr_idx][CONT_COLS].std() + 1e-6
    d[CONT_COLS] = (d[CONT_COLS] - mu) / sd
    return d.to_numpy(np.float32)


def _loader(ds, bs, train, workers):
    return DataLoader(ds, batch_size=bs, shuffle=train, drop_last=train, num_workers=workers, pin_memory=True,
                      worker_init_fn=_worker_init_fn, persistent_workers=workers > 0)


def _epoch(rc, model, dl, opt, train):
    model.train(train)
    mean, std = _MEAN.to(DEVICE), _STD.to(DEVICE)
    preds, tgts, rows, tot = [], [], [], 0.0
    if train:
        opt.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(train):
        for bi, (imgs, has, tab, y, i) in enumerate(dl):
            imgs = (imgs.to(DEVICE, non_blocking=True).float().div_(255) - mean) / std
            has, tab, y = has.to(DEVICE), tab.to(DEVICE), y.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                p = model(imgs, has, tab)
            loss = nn.functional.mse_loss(p.float(), y)
            if train:
                (loss / rc.accum).backward()
                if (bi + 1) % rc.accum == 0 or bi + 1 == len(dl):
                    if rc.grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), rc.grad_clip)
                    opt.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss.detach()) * len(y)
            preds.append(p.detach().float().cpu()); tgts.append(y.cpu()); rows.append(i)
    return tot / len(dl.dataset), torch.cat(preds).numpy(), torch.cat(tgts).numpy(), torch.cat(rows).numpy()


def run_deep_fold(rc, df, fold, out_dir, cache, workers=16, verbose=True):
    fold_dir = Path(out_dir) / f"fold_{fold}"
    done = fold_dir / "fold_row.json"
    if done.exists():
        if verbose:
            print(f"[{rc.name}] fold {fold}: already done, skipping")
        return json.load(open(done))
    fold_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    tr_idx, es_idx, val_idx = fold_indices(df, fold)               # same inner split as the proposed model
    hb = df[TARGET].to_numpy(np.float32)
    mu, sd = float(hb[tr_idx].mean()), float(hb[tr_idx].std())
    hb_n = (hb - mu) / sd
    tab = _tab_block(df, tr_idx)
    mk = lambda rows, train, bs: _loader(BenchDataset(df, rows, cache, tab, hb_n, train), bs, train,
                                         workers if train else max(2, workers // 2))
    tr_dl, es_dl, va_dl = mk(tr_idx, True, rc.batch_size), mk(es_idx, False, 32), mk(val_idx, False, 32)

    model = MultiSiteRegressor(rc.arch, tab.shape[1], rc.drop_path, rc.head_dropout).to(DEVICE)
    opt = _make_optimizer(rc, model.parameters())
    sched = _make_scheduler(rc, opt)
    best, best_state, best_ep, hist = 1e9, None, 0, []
    t_fold = time.time()
    for ep in range(1, rc.max_epochs + 1):
        t0 = time.time()
        tr_loss, p, t, _ = _epoch(rc, model, tr_dl, opt, True)
        tr_mae = float(np.abs(p - t).mean() * sd)
        es_loss, p, t, _ = _epoch(rc, model, es_dl, None, False)
        es_mae = float(np.abs(p - t).mean() * sd)
        sched.step(es_loss) if rc.schedule == "plateau" else sched.step()
        improved = es_mae < best
        if improved:
            best, best_ep = es_mae, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hist.append(dict(epoch=ep, train_mse=tr_loss, train_mae=tr_mae, es_mse=es_loss, es_mae=es_mae,
                         lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        line = (f"[{time.strftime('%H:%M:%S')}] {rc.name} fold {fold} ep {ep:>2} tr_mae {tr_mae:.3f} "
                f"es_mae {es_mae:.3f} lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s"
                f"{'  *best*' if improved else ''}")
        with open(fold_dir / "log.txt", "a") as f:
            f.write(line + "\n")
        if verbose:
            print(line, flush=True)
    model.load_state_dict(best_state)
    _, p, t, rows = _epoch(rc, model, va_dl, None, False)
    pred = pd.DataFrame({"record_id": df.record_id.values[rows], "y_true": hb[rows], "y_pred": p * sd + mu})
    pred.to_csv(fold_dir / "val_predictions.csv", index=False)
    pd.DataFrame(hist).to_csv(fold_dir / "training_history.csv", index=False)
    e = pred.y_pred - pred.y_true
    row = dict(model=rc.name, fold=fold, best_epoch=best_ep, epochs_run=len(hist), es_mae_best=best,
               val_mae=float(e.abs().mean()), val_rmse=float(np.sqrt((e ** 2).mean())),
               val_r2=float(1 - (e ** 2).sum() / ((pred.y_true - pred.y_true.mean()) ** 2).sum()),
               minutes=(time.time() - t_fold) / 60)
    json.dump(row, open(done, "w"))
    print(f"[{rc.name}] fold {fold} done: val MAE {row['val_mae']:.4f} R2 {row['val_r2']:.4f} "
          f"(best epoch {best_ep}/{len(hist)}, {row['minutes']:.1f} min)", flush=True)
    del model, opt, best_state, tr_dl, es_dl, va_dl
    torch.cuda.empty_cache()
    return row


def run_deep(rc, df, out_root, cache, workers=16):
    out_dir = Path(out_root) / rc.name
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(asdict(rc), open(out_dir / "recipe.json", "w"), indent=1, default=list)
    rows = [run_deep_fold(rc, df, f, out_dir, cache, workers) for f in rc.folds]
    pd.DataFrame(rows).to_csv(out_dir / "fold_summary.csv", index=False)
    pd.concat([pd.read_csv(out_dir / f"fold_{f}" / "val_predictions.csv", dtype={"record_id": str}).assign(fold=f)
               for f in rc.folds]).to_csv(out_dir / "oof_predictions.csv", index=False)
    return rows


@torch.no_grad()
def complexity(arch, res, n_images=4, n_views=1):
    """Parameters (M) and forward GFLOPs per session (= n_images photos x n_views TTA views)."""
    from torch.utils.flop_counter import FlopCounterMode
    m, _ = make_backbone(arch)
    m.eval()
    x = torch.randn(1, 3, res, res)
    with FlopCounterMode(display=False) as fc:
        m(x)
    return dict(params_M=sum(p.numel() for p in m.parameters()) / 1e6,
                gflops_per_image=fc.get_total_flops() / 2e9,      # multiply-accumulate convention
                gflops_per_session=fc.get_total_flops() / 2e9 * n_images * n_views, input_px=res)
