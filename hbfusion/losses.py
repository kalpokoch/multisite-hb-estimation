"""Training loss: per-modality Gaussian NLL + variance calibration + late-fusion NLL + attention-fusion NLL,
each weighted per sample (Hb band weighting) and masked by modality presence."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import fuse_predictions

gnll = nn.GaussianNLLLoss(reduction="none", full=True, eps=1e-6)


def compute_loss(cfg, model, mus, log_vars, feats, presence, hb_n, w):
    total = 0.0
    if cfg.per_modality_loss_w > 0 or cfg.calibration_loss:
        per_mod, calib = 0.0, 0.0
        for k in mus:
            var = F.softplus(log_vars[k]) + 1e-6
            denom = presence[k].sum().clamp(min=1.0)
            per_mod = per_mod + (gnll(mus[k], hb_n, var) * w * presence[k]).sum() / denom
            if cfg.calibration_loss:
                # pushes each modality's log-variance towards its own log squared error (mu detached)
                err = (mus[k].detach() - hb_n).pow(2)
                calib = calib + ((torch.log(var) - torch.log(err + 1e-6)).pow(2) * w * presence[k]).sum() / denom
        total = total + cfg.per_modality_loss_w * per_mod
        if cfg.calibration_loss:
            total = total + cfg.calibration_loss_w * calib
    mu_late, var_late = fuse_predictions(mus, log_vars, presence)
    if cfg.fused_loss_w > 0:
        total = total + cfg.fused_loss_w * (gnll(mu_late, hb_n, var_late) * w).mean()
    mu_attn = var_attn = None
    if cfg.use_attn_fusion:
        a_mu, a_lv = model.attn_fusion(feats, presence)
        var_attn = F.softplus(a_lv) + 1e-6
        total = total + cfg.attn_loss_w * (gnll(a_mu, hb_n, var_attn) * w).mean()
        mu_attn = a_mu
    return total, mu_late, var_late, mu_attn, var_attn
