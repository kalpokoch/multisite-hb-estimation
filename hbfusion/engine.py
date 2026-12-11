"""Training loop, test-time-augmented prediction and the 5-fold cross-validation driver."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import functional as TF

from .config import IMAGENET_MEAN, IMAGENET_STD, N_FOLDS, TAB, TARGET_COL
from .data import fold_indices, seed_everything
from .dataset import HbDataset, fold_statistics, make_loader, make_weighter
from .losses import compute_loss
from .model import HbSensorFusionNet, fuse_predictions
from .preprocessing import open_cache

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
MODEL_TYPE = "HbSensorFusionNet_v1_512"


def to_device(cfg, batch):
    b = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
    presence = {k: b[f"has_{k}"] for k in cfg.sites}
    if cfg.use_tabular:
        presence[TAB] = torch.ones_like(b["hb"])
    mean, std = _MEAN.to(DEVICE), _STD.to(DEVICE)
    imgs = {k: (b[f"img_{k}"].float().div_(255.0) - mean) / std for k in cfg.sites}
    return b, imgs, presence


def run_epoch(cfg, model, loader, optimizer, norm, train):
    """One pass; returns (loss, MAE, R2) of the model output in g/dL."""
    model.train(train)
    hb_mean, hb_std = norm
    tot = torch.zeros((), device=DEVICE)
    preds, tgts = [], []
    if train:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(train):
        for bi, batch in enumerate(loader):
            b, imgs, presence = to_device(cfg, batch)
            hb = b["hb"]; hb_n = (hb - hb_mean) / hb_std
            w = b["w"] if train else torch.ones_like(hb)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                mus, lvs, feats = model(b, imgs, presence)
                loss, mu_late, _, mu_attn, _ = compute_loss(cfg, model, mus, lvs, feats, presence, hb_n, w)
            if train:
                (loss / cfg.grad_accum).backward()
                if (bi + 1) % cfg.grad_accum == 0 or (bi + 1) == len(loader):
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
            tot += loss.detach().float() * hb.size(0)
            out = mu_attn if cfg.use_attn_fusion else mu_late
            preds.append(out.detach().float() * hb_std + hb_mean); tgts.append(hb.float())
    p, t = torch.cat(preds).cpu().numpy(), torch.cat(tgts).cpu().numpy()
    return float(tot) / len(loader.dataset), float(np.abs(p - t).mean()), \
        1 - float(((p - t) ** 2).sum()) / float(((t - t.mean()) ** 2).sum())


@torch.no_grad()
def predict(cfg, model, loader, norm):
    """Held-out prediction with test-time augmentation (identity, horizontal flip, +/- tta_rot degrees):
    per-modality outputs and features are averaged over the views, then fused once. Runs in fp32."""
    model.eval()
    hb_mean, hb_std = norm
    rows = []
    for batch in loader:
        b, imgs, presence = to_device(cfg, batch)
        views = [lambda x: x]
        if cfg.tta:
            views += [lambda x: torch.flip(x, [3]), lambda x: TF.rotate(x, cfg.tta_rot), lambda x: TF.rotate(x, -cfg.tta_rot)]
        acc = None
        for v in views:
            cur = model.heads_from_features(model.image_features({k: v(x) for k, x in imgs.items()}, presence), b)
            acc = cur if acc is None else tuple({k: a[k] + c[k] for k in a} for a, c in zip(acc, cur))
        mus, lvs, feats = ({k: x / len(views) for k, x in d.items()} for d in acc)
        if cfg.use_tabular:
            mus[TAB], lvs[TAB], feats[TAB] = model.forward_tabular(b)
        mu_late, var_late = fuse_predictions(mus, lvs, presence)
        r = {"row": b["row"].cpu().numpy(), "y_true": b["hb"].float().cpu().numpy()}
        if cfg.use_attn_fusion:
            a_mu, a_lv = model.attn_fusion(feats, presence)
            r["mu_fused"] = (a_mu.float() * hb_std + hb_mean).cpu().numpy()
            r["var_fused"] = ((F.softplus(a_lv.float()) + 1e-6) * hb_std ** 2).cpu().numpy()
        r["mu_latefusion"] = (mu_late.float() * hb_std + hb_mean).cpu().numpy()
        r["var_latefusion"] = (var_late.float() * hb_std ** 2).cpu().numpy()
        for k in mus:
            r[f"mu_{k}"] = (mus[k].float() * hb_std + hb_mean).cpu().numpy()
            r[f"var_{k}"] = ((F.softplus(lvs[k].float()) + 1e-6) * hb_std ** 2).cpu().numpy()
            r[f"has_{k}"] = presence[k].cpu().numpy().astype(bool)
        rows.append(pd.DataFrame(r))
    out = pd.concat(rows, ignore_index=True)
    out["y_pred"] = out["mu_fused"] if cfg.use_attn_fusion else out["mu_latefusion"]
    return out


def save_checkpoint(path, state, stats_, fold, cfg):
    torch.save({"state_dict": state,
                "hb_mean": stats_["hb"][0], "hb_std": stats_["hb"][1],
                "age_mean": stats_["age"][0], "age_std": stats_["age"][1],
                "weight_mean": stats_["weight"][0], "weight_std": stats_["weight"][1],
                "height_mean": stats_["height"][0], "height_std": stats_["height"][1],
                "extra_feat_stats": stats_["extra"], "model_type": MODEL_TYPE, "fold": fold,
                "cfg": asdict(cfg)}, path)


def train_fold(cfg, df, fold, out_dir, verbose=True):
    """Train on the fold's inner-training split, select the epoch on the inner validation split, then
    predict the outer held-out fold once. Resumable: a finished fold (fold_row.json) is skipped."""
    fold_dir = Path(out_dir) / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    done = fold_dir / "fold_row.json"
    if done.exists():
        if verbose:
            print(f"[{cfg.name}] fold {fold}: already done, skipping")
        return json.load(open(done))

    seed_everything(cfg.seed)
    tr_idx, es_idx, val_idx = fold_indices(df, fold)
    stats_ = fold_statistics(cfg, df.iloc[tr_idx])
    norm = stats_["hb"]
    weighter = make_weighter(cfg, df.iloc[tr_idx][TARGET_COL].values)
    train_cache, eval_cache = open_cache(cfg.img_size)
    train_dl = make_loader(HbDataset(cfg, df, tr_idx, "train", train_cache, stats_, weighter), cfg, True)
    es_dl = make_loader(HbDataset(cfg, df, es_idx, "eval", eval_cache, stats_, weighter), cfg, False)
    val_dl = make_loader(HbDataset(cfg, df, val_idx, "eval", eval_cache, stats_, weighter), cfg, False)

    model = HbSensorFusionNet(cfg, df.attrs["n_classes"]).to(DEVICE)
    bb = list(model.image_backbone.parameters())
    head = [p for n, p in model.named_parameters() if not n.startswith("image_backbone.")]
    opt = AdamW([{"params": bb, "lr": cfg.lr_backbone}, {"params": head, "lr": cfg.lr_head_warmup}],
                weight_decay=cfg.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.eta_min)
    for p in bb:
        p.requires_grad = cfg.warmup_epochs == 0           # backbone frozen during warm-up
    if cfg.warmup_epochs == 0:
        opt.param_groups[1]["lr"] = cfg.lr_head

    best_mae, best_state, best_epoch, patience_ctr, hist = 1e9, None, 0, 0, []
    t_fold = time.time()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        if cfg.warmup_epochs > 0 and epoch == cfg.warmup_epochs + 1:
            for p in bb:
                p.requires_grad = True
            opt.param_groups[1]["lr"] = cfg.lr_head
        tr_loss, tr_mae, tr_r2 = run_epoch(cfg, model, train_dl, opt, norm, True)
        es_loss, es_mae, es_r2 = run_epoch(cfg, model, es_dl, None, norm, False)
        sched.step()
        improved = es_mae < best_mae - (cfg.min_delta if cfg.early_stopping else 0.0)
        if improved:
            best_mae, best_epoch, patience_ctr = es_mae, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
        dt = time.time() - t0
        hist.append(dict(epoch=epoch, train_loss=tr_loss, train_mae=tr_mae, train_r2=tr_r2,
                         val_inner_mae=es_mae, val_inner_r2=es_r2, sec=dt))
        line = (f"[{time.strftime('%H:%M:%S')}] {cfg.name} fold {fold} ep {epoch:>3}/{cfg.epochs} tr_mae {tr_mae:.4f} "
                f"inner_mae {es_mae:.4f} inner_r2 {es_r2:.4f} {dt:.0f}s{'  *best*' if improved else ''}")
        with open(fold_dir / "log.txt", "a") as f:
            f.write(line + "\n")
        if verbose:
            print(line, flush=True)
        if cfg.early_stopping and epoch > cfg.warmup_epochs and patience_ctr >= cfg.patience:
            if verbose:
                print(f"early stop at epoch {epoch}", flush=True)
            break
    epochs_run = epoch

    model.load_state_dict(best_state)
    if cfg.save_checkpoint:
        save_checkpoint(fold_dir / "hb_model_sensorfusion_v1_512_best.pth", best_state, stats_, fold, cfg)
    pred = predict(cfg, model, val_dl, norm)
    pred.insert(0, "record_id", df.record_id.values[pred.row.values])
    pred = pred.drop(columns="row")
    pred.to_csv(fold_dir / "val_predictions.csv", index=False)
    pd.DataFrame(hist).to_csv(fold_dir / "training_history.csv", index=False)
    y, p = pred.y_true.values, pred.y_pred.values
    row = dict(variant=cfg.name, fold=fold, best_epoch=best_epoch, epochs_run=epochs_run, inner_mae_best=best_mae,
               val_mae=float(np.abs(p - y).mean()), val_rmse=float(np.sqrt(((p - y) ** 2).mean())),
               val_r2=float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
               val_mae_latefusion=float(np.abs(pred.mu_latefusion.values - y).mean()),
               minutes=(time.time() - t_fold) / 60)
    json.dump(row, open(done, "w"))
    print(f"[{cfg.name}] fold {fold}: held-out MAE {row['val_mae']:.4f} R2 {row['val_r2']:.4f} "
          f"(best epoch {best_epoch}/{epochs_run}, {row['minutes']:.1f} min)", flush=True)
    del model, opt, best_state, train_dl, es_dl, val_dl
    torch.cuda.empty_cache()
    return row


def run_cv(cfg, df, out_root):
    """All folds of one configuration; writes config.json, fold_summary.csv and oof_predictions.csv."""
    out_dir = Path(out_root) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(asdict(cfg), open(out_dir / "config.json", "w"), indent=1, default=list)
    rows = [train_fold(cfg, df, f, out_dir) for f in cfg.folds]
    pd.DataFrame(rows).to_csv(out_dir / "fold_summary.csv", index=False)
    if set(cfg.folds) == set(range(N_FOLDS)):
        oof = pd.concat([pd.read_csv(out_dir / f"fold_{f}" / "val_predictions.csv").assign(fold=f) for f in range(N_FOLDS)])
        oof.to_csv(out_dir / "oof_predictions.csv", index=False)
    return rows
