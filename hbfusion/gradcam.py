"""Grad-CAM for the fused (cross-attention) Hb prediction.

Target: the fused output in normalised Hb units (CAM_SIGN=+1 highlights regions that raise the prediction).
Layer: output of the last Swin-T stage (16x16 tokens at 512 px). The four sites share one backbone, so one
backward pass of the fused output gives a map per site; while a site is explained, the other sites' features are
held fixed. With TTA, a map is computed in each of the 4 views, warped back to the original frame and averaged.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .config import ALL_SITES, COLOR_BIOMARKER_SUBSETS, IMAGENET_MEAN, IMAGENET_STD, TAB, Cfg
from .engine import DEVICE, MODEL_TYPE
from .model import HbSensorFusionNet
from .preprocessing import preprocess_image

SITE_IDX = {k: i for i, k in enumerate(ALL_SITES)}
LAYER_IDX = {"stage3": 5, "stage4": 7}


def load_checkpoint_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("model_type", MODEL_TYPE) == MODEL_TYPE, ck.get("model_type")
    sd = ck["state_dict"]
    n_classes = {"race": sd["race_emb.weight"].shape[0], "complexion": sd["complexion_emb.weight"].shape[0],
                 "gender": sd["gender_emb.weight"].shape[0]}
    model = HbSensorFusionNet(Cfg(pretrained=False, grad_checkpointing=False), n_classes)
    model.load_state_dict(sd, strict=True)
    model = model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


def build_inputs(row, ck, encodings, img_size=512):
    """Model inputs for one session (row: image paths, presence flags and demographics)."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1); std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    s = {"img": {}, "disp": {}, "extra": {}, "has": {}}
    for k in ALL_SITES:
        has = bool(row[f"has_{k}"])
        if has:
            disp, bio = preprocess_image(k, row[f"path_{k}"], img_size)
            t = (torch.from_numpy(disp.copy()).permute(2, 0, 1).float() / 255.0 - mean) / std
        else:
            disp, bio, t = None, {}, torch.zeros(3, img_size, img_size)
        st = ck["extra_feat_stats"]
        ex = [(bio.get(c, 0.0) - st[f"{k}_{c}"][0]) / st[f"{k}_{c}"][1] for c in COLOR_BIOMARKER_SUBSETS[k]]
        s["img"][k] = t[None].to(DEVICE); s["disp"][k] = disp
        s["extra"][k] = torch.tensor([ex], dtype=torch.float32, device=DEVICE)
        s["has"][k] = torch.tensor([float(has)], device=DEVICE)
    code = lambda v, enc: enc[str(v)] if isinstance(v, str) or not pd.isna(v) else enc["unknown"]
    s["tab"] = {"cont_feats": torch.tensor([[(row.age - ck["age_mean"]) / ck["age_std"],
                                             (row.weight - ck["weight_mean"]) / ck["weight_std"],
                                             (row.height - ck["height_mean"]) / ck["height_std"]]],
                                           dtype=torch.float32, device=DEVICE),
                "race_idx": torch.tensor([code(row.ethnicity, encodings["race"])], device=DEVICE),
                "complexion_idx": torch.tensor([code(row.complexion, encodings["complexion"])], device=DEVICE),
                "gender_idx": torch.tensor([code(row.sex, encodings["gender"])], device=DEVICE)}
    return s


class GradCAM:
    def __init__(self, model, ck, use_tta=True, layer="stage4", sign=+1, tta_rot=8.0):
        self.model, self.ck, self.sign = model, ck, sign
        self.layer = LAYER_IDX[layer]
        views = [("identity", 0.0), ("hflip", 0.0), ("rot", tta_rot), ("rot", -tta_rot)]
        self.views = views if use_tta else views[:1]

    @staticmethod
    def apply_view(x, v):
        if v[0] == "hflip":
            return torch.flip(x, [3])
        return TF.rotate(x, v[1]) if v[0] == "rot" else x

    @staticmethod
    def invert_view(m, v):
        if v[0] == "hflip":
            return torch.flip(m, [3])
        return TF.rotate(m, -v[1], interpolation=InterpolationMode.BILINEAR) if v[0] == "rot" else m

    def _backbone(self, x, keep_act):
        bb, act = self.model.image_backbone, None
        for i, m in enumerate(bb.features):
            x = m(x)
            if keep_act and i == self.layer:
                act = x                                         # (B, H, W, C), channels-last
        return bb.flatten(bb.avgpool(bb.permute(bb.norm(x)))), act

    def site_feat(self, s, key, x, keep_act=False):
        f, act = self._backbone(x, keep_act)
        f = f + self.model.modality_embed.weight[SITE_IDX[key]]
        return torch.cat([f, s["extra"][key].expand(x.size(0), -1)], 1), act

    def fused(self, s, feats):
        _, _, feats[TAB] = self.model.forward_tabular(s["tab"])
        presence = dict(s["has"]); presence[TAB] = torch.ones(1, device=DEVICE)
        mu, _ = self.model.attn_fusion(feats, presence)
        return mu, mu * self.ck["hb_std"] + self.ck["hb_mean"]

    @torch.no_grad()
    def predict(self, s, imgs=None):
        """TTA-averaged fused prediction (g/dL); imgs overrides the inputs (occlusion tests)."""
        imgs = imgs or s["img"]
        feats = {k: torch.stack([self.site_feat(s, k, self.apply_view(imgs[k], v))[0] for v in self.views]).mean(0)
                 for k in ALL_SITES}
        return feats, float(self.fused(s, dict(feats))[1])

    def __call__(self, s):
        """Per-site maps (HxW, original frame; None for absent sites) and the fused prediction."""
        feats0, pred = self.predict(s)
        H = s["img"]["eyelid"].shape[-1]
        cams = {}
        for k in ALL_SITES:
            if not s["has"][k].item():
                cams[k] = None
                continue
            x = s["img"][k].clone().requires_grad_(True)
            fv, acts = [], []
            for v in self.views:
                f, a = self.site_feat(s, k, self.apply_view(x, v), keep_act=True)
                fv.append(f); acts.append(a)
            feats = {j: (torch.stack(fv).mean(0) if j == k else feats0[j]) for j in ALL_SITES}
            mu, _ = self.fused(s, feats)
            grads = torch.autograd.grad(self.sign * mu.sum(), acts)
            acc = torch.zeros(1, 1, H, H, device=DEVICE)
            for v, a, g in zip(self.views, acts, grads):
                w = g.mean(dim=(1, 2), keepdim=True)                                  # GAP of the gradients
                cam = F.relu((a * w).sum(-1, keepdim=True)).permute(0, 3, 1, 2)
                cam = F.interpolate(cam, size=(H, H), mode="bilinear", align_corners=False)
                acc += self.invert_view(cam, v)
            cams[k] = (acc / len(self.views))[0, 0].detach().cpu().numpy()
        return cams, pred


def occlude(s, key, cam, frac, top):
    """Zero (= ImageNet mean colour) the top or bottom `frac` of a site's Grad-CAM pixels."""
    flat = cam.ravel(); n = int(round(frac * flat.size)); order = np.argsort(flat)
    mask = np.zeros(flat.size, bool); mask[order[-n:] if top else order[:n]] = True
    m = torch.from_numpy(mask.reshape(cam.shape)).to(DEVICE)
    imgs = dict(s["img"]); imgs[key] = s["img"][key].masked_fill(m[None, None], 0.0)
    return imgs


def randomised(model, seed=0):
    """Model-parameter randomisation test (Adebayo et al., 2018): re-initialise the last Swin stage and all heads."""
    m = copy.deepcopy(model)
    torch.manual_seed(seed)
    for mod in [m.image_backbone.features[7], m.image_backbone.norm, m.attn_fusion, m.image_heads, m.modality_embed]:
        for sub in mod.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()
    return m.eval()
