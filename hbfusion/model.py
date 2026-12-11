"""HbSensorFusionNet: shared Swin-T backbone over the photo sites, per-site Gaussian heads, a tabular
branch, inverse-variance late fusion, and a masked cross-attention fusion head (the model output).

Checkpoints written by engine.train_fold load with strict=True."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torchvision import models

from .config import (ALL_SITES, COLOR_BIOMARKER_SUBSETS, COMPLEXION_EMBED_DIM, GENDER_EMBED_DIM, RACE_EMBED_DIM,
                     TAB)


class SharedImageBackbone(nn.Module):
    """Swin-T (ImageNet-1k weights) shared by all photo sites; outputs the pooled 768-d feature."""

    def __init__(self, cfg):
        super().__init__()
        base = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if cfg.pretrained else None)
        self.features, self.norm, self.permute = base.features, base.norm, base.permute
        self.avgpool, self.flatten = base.avgpool, base.flatten
        self.out_features = base.head.in_features
        self.ckpt = cfg.grad_checkpointing
        if self.ckpt is None:
            self.ckpt = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 40e9

    def forward(self, x):
        if self.ckpt and self.training and torch.is_grad_enabled():
            for stage in self.features:              # recompute activations per stage in the backward pass
                x = torch.utils.checkpoint.checkpoint(stage, x, use_reentrant=False)
        else:
            x = self.features(x)
        return self.flatten(self.avgpool(self.permute(self.norm(x))))


class ModalityHead(nn.Module):
    """Per-modality Gaussian head: feature -> (mu, log_var) in normalised Hb units."""

    def __init__(self, in_dim, hidden_dim, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(True), nn.Dropout(p))
        self.out = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        o = self.out(self.net(x))
        return o[:, 0], o[:, 1]


class CrossAttnFusionHead(nn.Module):
    """Masked attention fusion over modality tokens (eyelid, tongue, palm, fingertips, demographics).

    Each modality's feature is projected to attn_dim and given a learned modality embedding. A Transformer
    encoder runs over the tokens with a key-padding mask, so absent modalities take no part in attention;
    the output is a masked mean over present tokens, mapped to (mu, log_var)."""

    def __init__(self, feat_dims, attn_dim, n_heads, n_layers, ff_dim):
        super().__init__()
        self.keys = list(feat_dims)
        self.proj = nn.ModuleDict({k: nn.Linear(d, attn_dim) for k, d in feat_dims.items()})
        self.type_embed = nn.Embedding(len(self.keys), attn_dim)
        layer = nn.TransformerEncoderLayer(d_model=attn_dim, nhead=n_heads, dim_feedforward=ff_dim,
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(attn_dim, 2)

    def forward(self, feats, presence):
        tokens = [self.proj[k](feats[k]) + self.type_embed.weight[i] for i, k in enumerate(self.keys)]
        pad = torch.stack([presence[k] < 0.5 for k in self.keys], 1)          # True = absent
        h = self.encoder(torch.stack(tokens, 1), src_key_padding_mask=pad)
        pres = torch.stack([presence[k] for k in self.keys], 1).to(h.dtype)
        pooled = (h * pres.unsqueeze(-1)).sum(1) / pres.sum(1, keepdim=True).clamp(min=1.0)
        o = self.out(pooled)
        return o[:, 0], o[:, 1]


class HbSensorFusionNet(nn.Module):
    def __init__(self, cfg, n_classes):
        super().__init__()
        self.cfg = cfg
        self.sites = list(cfg.sites)
        self.site_idx = {k: ALL_SITES.index(k) for k in self.sites}
        self.image_backbone = SharedImageBackbone(cfg)
        D = self.image_backbone.out_features
        self.modality_embed = nn.Embedding(len(ALL_SITES), D)
        extra = {k: len(COLOR_BIOMARKER_SUBSETS[k]) if cfg.color_biomarkers else 0 for k in self.sites}
        self.image_heads = nn.ModuleDict({k: ModalityHead(D + extra[k], cfg.head_hidden_dim, cfg.head_dropout)
                                          for k in self.sites})
        feat_dims = {k: D + extra[k] for k in self.sites}
        if cfg.use_tabular:
            self.cont_norm = nn.BatchNorm1d(3)
            self.race_emb = nn.Embedding(n_classes["race"], RACE_EMBED_DIM)
            self.complexion_emb = nn.Embedding(n_classes["complexion"], COMPLEXION_EMBED_DIM)
            self.gender_emb = nn.Embedding(n_classes["gender"], GENDER_EMBED_DIM)
            tab_in = 3 + RACE_EMBED_DIM + COMPLEXION_EMBED_DIM + GENDER_EMBED_DIM
            self.tabular_feat_extractor = nn.Sequential(nn.Linear(tab_in, cfg.head_hidden_dim), nn.ReLU(True))
            self.tabular_head = ModalityHead(cfg.head_hidden_dim, cfg.head_hidden_dim, cfg.head_dropout)
            feat_dims[TAB] = cfg.head_hidden_dim
        if cfg.use_attn_fusion:
            self.attn_fusion = CrossAttnFusionHead(feat_dims, cfg.attn_dim, cfg.attn_heads, cfg.attn_layers,
                                                   cfg.attn_ff_dim)

    def image_features(self, imgs, presence):
        """One backbone call over the present images of all sites; absent rows get a zero feature
        (masked everywhere downstream)."""
        B = next(iter(imgs.values())).size(0)
        D = self.image_backbone.out_features
        idx = {k: presence[k].nonzero(as_tuple=True)[0] for k in self.sites}
        stacked = torch.cat([imgs[k][idx[k]] for k in self.sites], 0)
        f = self.image_backbone(stacked) if stacked.size(0) > 0 else None
        out, start = {}, 0
        for k in self.sites:
            n = idx[k].numel()
            full = torch.zeros(B, D, device=stacked.device, dtype=f.dtype if f is not None else torch.float32)
            if n:
                full = full.index_copy(0, idx[k], f[start:start + n])
            start += n
            out[k] = full
        return out

    def heads_from_features(self, raw_feats, batch):
        mus, lvs, feats = {}, {}, {}
        for k in self.sites:
            feat = raw_feats[k] + self.modality_embed.weight[self.site_idx[k]]
            if self.cfg.color_biomarkers:
                feat = torch.cat([feat, batch[f"extra_feats_{k}"].to(feat.dtype)], 1)
            mus[k], lvs[k] = self.image_heads[k](feat)
            feats[k] = feat
        return mus, lvs, feats

    def forward_tabular(self, batch):
        x = torch.cat([self.cont_norm(batch["cont_feats"]), self.race_emb(batch["race_idx"]),
                       self.complexion_emb(batch["complexion_idx"]), self.gender_emb(batch["gender_idx"])], 1)
        feat = self.tabular_feat_extractor(x)
        mu, lv = self.tabular_head(feat)
        return mu, lv, feat

    def forward(self, batch, imgs, presence):
        mus, lvs, feats = self.heads_from_features(self.image_features(imgs, presence), batch)
        if self.cfg.use_tabular:
            mus[TAB], lvs[TAB], feats[TAB] = self.forward_tabular(batch)
        return mus, lvs, feats


def fuse_predictions(mus, log_vars, presence, eps=1e-6):
    """Inverse-variance late fusion of the per-modality Gaussians over present modalities."""
    num, den = 0.0, 0.0
    for k in mus:
        w = presence[k] / (F.softplus(log_vars[k]) + eps)
        num, den = num + w * mus[k], den + w
    return num / den, 1.0 / den
