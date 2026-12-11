"""Training/evaluation dataset, random augmentation, sample weighting and data loaders."""
from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image
from scipy import stats
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import AGE_COL, COLOR_BIOMARKER_SUBSETS, GLARE_SITES, HEIGHT_COL, TARGET_COL, WEIGHT_COL


def build_train_aug(cfg, key):
    """Random augmentation applied to the cached 544 px image."""
    steps = [transforms.RandomCrop(cfg.img_size), transforms.RandomHorizontalFlip(0.5)]
    if key in GLARE_SITES:                     # tongue: no vertical flip, no colour jitter
        steps += [transforms.RandomRotation(20)]
    else:
        steps += [transforms.RandomVerticalFlip(0.5), transforms.RandomRotation(20),
                  transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05)]
    return transforms.Compose(steps)


def fold_statistics(cfg, tr_df):
    """Normalisation statistics computed on the inner-training split only."""
    s = {"age": (tr_df[AGE_COL].mean(), tr_df[AGE_COL].std()),
         "weight": (tr_df[WEIGHT_COL].mean(), tr_df[WEIGHT_COL].std()),
         "height": (tr_df[HEIGHT_COL].mean(), tr_df[HEIGHT_COL].std()), "extra": {}}
    if cfg.color_biomarkers:
        for k in cfg.sites:
            v = tr_df[tr_df[f"has_{k}"]]
            for c in COLOR_BIOMARKER_SUBSETS[k]:
                s["extra"][f"{k}_{c}"] = (float(v[f"{k}_{c}"].mean()), float(v[f"{k}_{c}"].std()) + 1e-6)
    s["hb"] = (float(tr_df[TARGET_COL].mean()), float(tr_df[TARGET_COL].std()))
    return s


class HbDataset(Dataset):
    """One item = one session: up to four uint8 images, presence flags, colour biomarkers, demographics."""

    def __init__(self, cfg, df, rows, split, cache, stats_, weighter=None):
        self.cfg, self.rows, self.split, self.cache = cfg, np.asarray(rows), split, cache
        self.aug = {k: build_train_aug(cfg, k) for k in cfg.sites}
        n = len(df)
        self.hb = df[TARGET_COL].to_numpy(np.float32)
        self.has = {k: df[f"has_{k}"].to_numpy(bool) for k in cfg.sites}
        self.cont = np.stack([(df[AGE_COL].to_numpy(float) - stats_["age"][0]) / stats_["age"][1],
                              (df[WEIGHT_COL].to_numpy(float) - stats_["weight"][0]) / stats_["weight"][1],
                              (df[HEIGHT_COL].to_numpy(float) - stats_["height"][0]) / stats_["height"][1]], 1).astype(np.float32)
        self.cat = df[["race_idx", "complexion_idx", "gender_idx"]].to_numpy(np.int64)
        self.extra = {}
        if cfg.color_biomarkers:
            for k in cfg.sites:
                cols = [f"{k}_{c}" for c in COLOR_BIOMARKER_SUBSETS[k]]
                mu = np.array([stats_["extra"][c][0] for c in cols]); sd = np.array([stats_["extra"][c][1] for c in cols])
                self.extra[k] = ((df[cols].to_numpy(float) - mu) / sd).astype(np.float32)
        self.w = (weighter.weight_np(self.hb) if weighter is not None else np.ones(n)).astype(np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        i = int(self.rows[j])
        keep = {}
        for k in self.cfg.sites:
            has = bool(self.has[k][i])
            if self.split == "train" and has and self.cfg.modality_dropout > 0 and random.random() < self.cfg.modality_dropout:
                has = False                                          # modality dropout (training only)
            keep[k] = has
        if not self.cfg.use_tabular and not any(keep.values()):
            keep["eyelid"] = True                                    # at least one token without the tabular branch
        s = {}
        for k in self.cfg.sites:
            if keep[k]:
                if self.split == "train":
                    arr = np.array(self.aug[k](Image.fromarray(np.asarray(self.cache[k][i]))))
                else:
                    arr = np.array(self.cache[k][i])
                s[f"img_{k}"] = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
            else:
                s[f"img_{k}"] = torch.zeros(3, self.cfg.img_size, self.cfg.img_size, dtype=torch.uint8)
            s[f"has_{k}"] = torch.tensor(float(keep[k]))
            if k in self.extra:
                s[f"extra_feats_{k}"] = torch.from_numpy(self.extra[k][i])
        s["cont_feats"] = torch.from_numpy(self.cont[i])
        s["race_idx"], s["complexion_idx"], s["gender_idx"] = (torch.tensor(int(v)) for v in self.cat[i])
        s["hb"] = torch.tensor(self.hb[i])
        s["w"] = torch.tensor(self.w[i])
        s["row"] = torch.tensor(i)
        return s


class ContinuousHbWeighter:
    """Inverse-density ("rarity") weights from a KDE of the training Hb values."""

    def __init__(self, train_hb, alpha, w_max):
        self.kde = stats.gaussian_kde(train_hb); self.alpha, self.w_max = alpha, w_max
        self.norm_const = float(self._raw(train_hb).mean())

    def _raw(self, hb):
        return np.clip((1.0 / self.kde(hb)) ** self.alpha, 1.0, self.w_max)

    def weight_np(self, hb):
        return self._raw(hb) / self.norm_const


class BandFocusedHbWeighter:
    """Peak weight inside the Hb band [low, high], decaying exponentially outside it (used by the proposed model)."""

    def __init__(self, train_hb, low, high, peak, floor, decay):
        self.low, self.high, self.peak, self.floor, self.decay = low, high, peak, floor, decay
        self.norm_const = float(self._raw(np.asarray(train_hb)).mean())

    def _raw(self, hb):
        hb = np.asarray(hb, dtype=np.float64); w = np.full_like(hb, self.peak)
        lo, hi = hb < self.low, hb > self.high
        w[lo] = self.floor + (self.peak - self.floor) * np.exp(-(self.low - hb[lo]) / self.decay)
        w[hi] = self.floor + (self.peak - self.floor) * np.exp(-(hb[hi] - self.high) / self.decay)
        return w

    def weight_np(self, hb):
        return self._raw(hb) / self.norm_const


def make_weighter(cfg, train_hb):
    if cfg.weighting == "band":
        return BandFocusedHbWeighter(train_hb, cfg.band_low, cfg.band_high, cfg.band_peak, cfg.band_floor, cfg.band_decay)
    if cfg.weighting == "rarity":
        return ContinuousHbWeighter(train_hb, cfg.rarity_alpha, cfg.rarity_wmax)
    return None


def _worker_init_fn(worker_id):
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(seed); random.seed(seed)


def make_loader(ds, cfg, train):
    nw = cfg.num_workers if train else max(2, cfg.num_workers // 4)
    return DataLoader(ds, batch_size=cfg.batch_size if train else cfg.eval_batch_size, shuffle=train,
                      drop_last=train, num_workers=nw, pin_memory=True, worker_init_fn=_worker_init_fn,
                      persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)
