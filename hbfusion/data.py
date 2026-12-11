"""Session table, person-grouped cross-validation folds and the inner validation split."""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .config import (AGE_COL, CSV_PATH, CV_SEED, GROUP_COL, HB_BINS, HB_MAX, HB_MIN, HEIGHT_COL, IMAGE_ROOT,
                     INNER_DEN, N_FOLDS, SITE_SRC, TARGET_COL, WEIGHT_COL)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def category_encodings(raw):
    """Integer codes for the categorical inputs: sorted observed values, then "unknown"."""
    def _enc(col):
        vals = sorted(raw[col].dropna().astype(str).unique().tolist()) + ["unknown"]
        return {v: i for i, v in enumerate(vals)}
    return {"race": _enc("ethnicity"), "complexion": _enc("complexion"), "gender": _enc("sex")}


def load_raw(csv_path=CSV_PATH):
    raw = pd.read_csv(csv_path)
    assert not raw.suspected_error_flag.astype(bool).any()
    return raw[raw.in_main_set].reset_index(drop=True)


def load_data(csv_path=CSV_PATH, image_root=IMAGE_ROOT):
    """The analysed sessions (in_main_set), image paths, presence flags and the 5 outer folds.

    Folds: StratifiedGroupKFold over persons (group_id), stratified by Hb bin, seed 2026, so that all
    sessions of a person fall in the same fold."""
    raw = load_raw(csv_path)
    enc = category_encodings(raw)
    df = pd.DataFrame({
        "record_id": raw.record_id.astype(int).astype(str),
        TARGET_COL: raw.hb.astype(float),
        AGE_COL: raw.age.astype(float),
        WEIGHT_COL: raw.weight.astype(float).fillna(raw.weight.median()),
        HEIGHT_COL: raw.height.astype(float).fillna(raw.height.median()),
        "race_idx": raw.ethnicity.astype(str).where(raw.ethnicity.notna(), "unknown").map(enc["race"]).astype(int),
        "complexion_idx": raw.complexion.astype(str).where(raw.complexion.notna(), "unknown").map(enc["complexion"]).astype(int),
        "gender_idx": raw.sex.astype(str).where(raw.sex.notna(), "unknown").map(enc["gender"]).astype(int),
        GROUP_COL: raw.group_id.astype(int),
        "sex": raw.sex,
    })
    for key, (col, folder) in SITE_SRC.items():
        paths = [str(image_root / folder / os.path.basename(p)) if isinstance(p, str) else "" for p in raw[col]]
        has = [bool(p) and os.path.isfile(p) for p in paths]
        df[f"full_path_{key}"] = [p if h else "" for p, h in zip(paths, has)]
        df[f"has_{key}"] = has
    assert df.has_eyelid.all(), f"eyelid photos missing: check HB_IMAGE_ROOT ({image_root})"
    assert df[TARGET_COL].between(HB_MIN, HB_MAX).all()
    df["hb_bin_int"] = pd.cut(df[TARGET_COL], bins=HB_BINS, labels=False).astype(int)

    fold = np.full(len(df), -1)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    for k, (_, va) in enumerate(sgkf.split(df, df.hb_bin_int, df[GROUP_COL])):
        fold[va] = k
    df["fold"] = fold
    assert df.groupby(GROUP_COL).fold.nunique().max() == 1
    df.attrs["n_classes"] = {k: len(v) for k, v in enc.items()}
    return df


def make_inner_split(df, train_idx, fold):
    """Inner person-grouped validation split (1/9 of the fold's training persons) for early stopping
    and checkpoint selection. The outer held-out fold is never used for either."""
    sg = StratifiedGroupKFold(n_splits=INNER_DEN, shuffle=True, random_state=CV_SEED + 100 + fold)
    a, b = next(sg.split(train_idx, df.hb_bin_int.to_numpy()[train_idx], df[GROUP_COL].to_numpy()[train_idx]))
    return train_idx[a], train_idx[b]


def fold_indices(df, fold):
    """(inner-train, inner-validation, outer held-out) row indices for one fold."""
    train_idx, val_idx = np.where(df.fold.values != fold)[0], np.where(df.fold.values == fold)[0]
    tr_idx, es_idx = make_inner_split(df, train_idx, fold)
    return tr_idx, es_idx, val_idx
