"""Checks that (1) the decoded-image cache equals the preprocessing applied to the raw photos, and (2) the
batched backbone forward (all present images of all sites in one call) equals a per-site forward.

    python scripts/verify_pipeline.py
"""
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import _common  # noqa: F401
from hbfusion.config import ALL_SITES, CENTER_CROP, GLARE_SITES, Cfg
from hbfusion.data import load_data
from hbfusion.engine import DEVICE
from hbfusion.model import HbSensorFusionNet
from hbfusion.preprocessing import CenterCropFraction, open_cache, shades_of_gray, suppress_glare

if __name__ == "__main__":
    df = load_data()
    tr_cache, ev_cache = open_cache(512)
    rs = np.random.default_rng(0)
    R544, R512 = transforms.Resize((544, 544)), transforms.Resize((512, 512))
    for k in ALL_SITES:
        for i in rs.choice(np.where(df[f"has_{k}"])[0], 3, replace=False):
            img = Image.open(df[f"full_path_{k}"].iat[i]).convert("RGB")
            if k in GLARE_SITES:
                g = R544(shades_of_gray(suppress_glare(img)))
                ref_tr, ref_ev = np.asarray(g), np.asarray(R512(g))
            else:
                if CENTER_CROP[k]:
                    img = CenterCropFraction(CENTER_CROP[k])(img)
                ref_tr, ref_ev = np.asarray(R544(img)), np.asarray(R512(img))
            assert np.array_equal(ref_tr, tr_cache[k][i]) and np.array_equal(ref_ev, ev_cache[k][i]), (k, i)
    print("cache == preprocessing of the raw photos: OK")

    cfg = Cfg()
    model = HbSensorFusionNet(cfg, df.attrs["n_classes"]).to(DEVICE).eval()
    B = 6
    imgs = {k: torch.randn(B, 3, 224, 224, device=DEVICE) for k in cfg.sites}
    pres = {k: torch.tensor([1., 1., 0., 1., 0., 1.], device=DEVICE) for k in cfg.sites}
    with torch.no_grad():
        f = model.image_features(imgs, pres)
        for k in cfg.sites:
            ref = model.image_backbone(imgs[k]); m = pres[k] > 0
            assert (f[k][m] - ref[m]).abs().max() < 1e-3 * ref.abs().max(), k
            assert (f[k][~m] == 0).all()
    print("batched backbone forward == per-site forward: OK")
