"""Deterministic image preprocessing, colour biomarkers and the decoded-image cache.

Per site (applied before any random augmentation):
  palm, fingertips : 85% centre crop
  tongue           : glare suppression (HSV threshold + Telea inpainting) and shades-of-gray colour constancy
  all              : resize to 544 px (training, then random 512 crop) and 512 px (evaluation)
Colour biomarkers are computed on the raw image (after the centre crop, without glare correction).

The cache stores every image once as uint8 at both resolutions, so training does not re-decode JPEGs.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import time
from collections import OrderedDict

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

from .config import ALL_SITES, CACHE_ROOT, CENTER_CROP, COLOR_BIOMARKER_FEATURE_NAMES, GLARE_SITES


class CenterCropFraction:
    def __init__(self, fraction):
        self.fraction = fraction

    def __call__(self, img):
        w, h = img.size
        return TF.center_crop(img, [int(round(h * self.fraction)), int(round(w * self.fraction))])


def suppress_glare(pil_img, v_thresh=220, s_thresh=60, inpaint_radius=5):
    arr = np.asarray(pil_img.convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    glare_mask = ((hsv[..., 2] >= v_thresh) & (hsv[..., 1] <= s_thresh)).astype(np.uint8) * 255
    if not glare_mask.any():
        return pil_img
    bgr = cv2.inpaint(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), glare_mask, inpaint_radius, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def shades_of_gray(pil_img, power=6):
    arr = np.asarray(pil_img).astype(np.float32)
    rgb_avg = np.power(np.mean(np.power(arr, power), axis=(0, 1)), 1.0 / power)
    scale = np.mean(rgb_avg) / (rgb_avg + 1e-6)
    return Image.fromarray(np.clip(arr * scale[None, None, :], 0, 255).astype(np.uint8))


def compute_color_biomarkers(pil_img):
    rgb = np.asarray(pil_img.convert("RGB")).astype(np.float64)
    hsv = np.asarray(pil_img.convert("HSV")).astype(np.float64)
    lab = np.asarray(pil_img.convert("LAB")).astype(np.int16)
    a_ch = np.where(lab[..., 1] > 127, lab[..., 1] - 256, lab[..., 1]).astype(np.float64)
    b_ch = np.where(lab[..., 2] > 127, lab[..., 2] - 256, lab[..., 2]).astype(np.float64)
    f = OrderedDict()
    f["rgb_r_mean"], f["rgb_r_std"] = float(rgb[..., 0].mean()), float(rgb[..., 0].std())
    f["rgb_g_mean"], f["rgb_g_std"] = float(rgb[..., 1].mean()), float(rgb[..., 1].std())
    f["rgb_b_mean"], f["rgb_b_std"] = float(rgb[..., 2].mean()), float(rgb[..., 2].std())
    f["hsv_h_mean"], f["hsv_s_mean"], f["hsv_v_mean"] = (float(hsv[..., i].mean()) for i in range(3))
    f["lab_l_mean"], f["lab_a_mean"], f["lab_b_mean"] = float(lab[..., 0].mean()), float(a_ch.mean()), float(b_ch.mean())
    f["redness_index"] = f["lab_a_mean"]
    f["red_yellow_ratio"] = f["rgb_r_mean"] / (f["rgb_g_mean"] + f["rgb_b_mean"] + 1e-6)
    return f


def resolution_pair(img_size):
    """(training resize, evaluation size): 544/512 for 512 px."""
    return int(round(img_size * 544 / 512)), img_size


def preprocess_image(key, path, img_size=512):
    """Single image, evaluation path: returns (uint8 HxWx3 model input, colour biomarkers)."""
    tr, ev = resolution_pair(img_size)
    raw = Image.open(path).convert("RGB")
    crop = CenterCropFraction(CENTER_CROP[key]) if CENTER_CROP[key] else None
    base = crop(raw) if crop else raw
    bio = compute_color_biomarkers(base)
    if key in GLARE_SITES:
        base = transforms.Resize((tr, tr))(shades_of_gray(suppress_glare(raw)))
    return np.asarray(transforms.Resize((ev, ev))(base)), bio


def _cache_paths(train_res, eval_res, root=CACHE_ROOT):
    return {"train": {k: root / f"{k}_{train_res}.npy" for k in ALL_SITES},
            "eval": {k: root / f"{k}_{eval_res}_eval.npy" for k in ALL_SITES},
            "bio": root / "color_biomarkers.csv"}


def _process_one(args):
    key, path, res_pairs, want_bio = args
    raw = Image.open(path).convert("RGB")
    crop = CenterCropFraction(CENTER_CROP[key]) if CENTER_CROP[key] else None
    bio = compute_color_biomarkers(crop(raw) if crop else raw) if want_bio else None
    out = {}
    if key in GLARE_SITES:
        corrected = shades_of_gray(suppress_glare(raw))
        for tr, ev in res_pairs:
            g = transforms.Resize((tr, tr))(corrected)
            out[(tr, ev)] = (np.asarray(g), np.asarray(transforms.Resize((ev, ev))(g)))
    else:
        base = crop(raw) if crop else raw
        for tr, ev in res_pairs:
            out[(tr, ev)] = (np.asarray(transforms.Resize((tr, tr))(base)),
                             np.asarray(transforms.Resize((ev, ev))(base)))
    return key, path, out, bio


def build_cache(df, img_sizes=(512,), workers=None):
    """Decode every image once for each requested resolution. Arrays are indexed by df row; absent rows stay zero."""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    pairs = [resolution_pair(s) for s in img_sizes]
    bio_path = _cache_paths(*pairs[0])["bio"]
    need_bio = not bio_path.exists()
    missing = [p for p in pairs if not all(_cache_paths(*p)["train"][k].exists() and _cache_paths(*p)["eval"][k].exists()
                                           for k in ALL_SITES)]
    if not missing and not need_bio:
        print(f"cache ready: {CACHE_ROOT} (sizes {list(img_sizes)})")
        return
    print(f"building cache for {missing or 'biomarkers only'} -> {CACHE_ROOT}")
    n, arrays = len(df), {}
    for tr, ev in missing:
        for k in ALL_SITES:
            p = _cache_paths(tr, ev)
            arrays[(tr, ev, k, "train")] = np.lib.format.open_memmap(str(p["train"][k]) + ".tmp.npy", mode="w+",
                                                                     dtype=np.uint8, shape=(n, tr, tr, 3))
            arrays[(tr, ev, k, "eval")] = np.lib.format.open_memmap(str(p["eval"][k]) + ".tmp.npy", mode="w+",
                                                                    dtype=np.uint8, shape=(n, ev, ev, 3))
    rows_by_path = {}
    for k in ALL_SITES:
        for i, p in enumerate(df[f"full_path_{k}"]):
            if p:
                rows_by_path.setdefault((k, p), []).append(i)
    jobs = [(k, p, missing, need_bio) for (k, p) in rows_by_path]
    bio_rows, t0 = {}, time.time()
    with cf.ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        for j, (k, p, out, bio) in enumerate(ex.map(_process_one, jobs, chunksize=4)):
            for (tr, ev), (a_tr, a_ev) in out.items():
                for i in rows_by_path[(k, p)]:
                    arrays[(tr, ev, k, "train")][i] = a_tr
                    arrays[(tr, ev, k, "eval")][i] = a_ev
            if bio is not None:
                bio_rows[(k, p)] = bio
            if (j + 1) % 1000 == 0:
                print(f"  {j + 1}/{len(jobs)} images  {time.time() - t0:.0f}s", flush=True)
    for arr in arrays.values():
        arr.flush()
    arrays.clear()
    for tr, ev in missing:
        for k in ALL_SITES:
            for split in ("train", "eval"):
                final = _cache_paths(tr, ev)[split][k]
                os.replace(str(final) + ".tmp.npy", final)
    if need_bio:
        rec = []
        for i in range(n):
            row = {}
            for k in ALL_SITES:
                b = bio_rows.get((k, df[f"full_path_{k}"].iat[i]), {})
                for fn in COLOR_BIOMARKER_FEATURE_NAMES:
                    row[f"{k}_{fn}"] = b.get(fn, 0.0)
            rec.append(row)
        pd.DataFrame(rec).assign(record_id=df.record_id.values).to_csv(bio_path, index=False)
    print(f"cache built in {time.time() - t0:.0f}s")


def attach_biomarkers(df):
    bio = pd.read_csv(CACHE_ROOT / "color_biomarkers.csv", dtype={"record_id": str})
    assert (bio.record_id.values == df.record_id.values).all(), "cache does not match the session table; rebuild it"
    for c in bio.columns:
        if c != "record_id":
            df[c] = bio[c].values
    return df


def open_cache(img_size):
    tr, ev = resolution_pair(img_size)
    p = _cache_paths(tr, ev)
    return ({k: np.load(p["train"][k], mmap_mode="r") for k in ALL_SITES},
            {k: np.load(p["eval"][k], mmap_mode="r") for k in ALL_SITES})
