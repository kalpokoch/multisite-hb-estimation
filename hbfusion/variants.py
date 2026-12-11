"""Ablation variants. Each changes only the listed fields of the proposed configuration and is trained with a
fixed 40-epoch schedule (cosine T_max = 40, no early stopping; the epoch with the best inner-validation MAE is kept)."""
from __future__ import annotations

from .config import Cfg

ABLATION_SCHEDULE = dict(epochs=40, early_stopping=False, save_checkpoint=False)


def variant(name, description, **overrides):
    return Cfg(name=name, description=description, **{**ABLATION_SCHEDULE, **overrides}).resolved()


_base = Cfg()

ARCHITECTURE = [
    variant("no_attn_fusion", "A1: no cross-attention fusion; output = inverse-variance late fusion",
            use_attn_fusion=False),
    variant("attn_only_no_aux", "A2: attention head only; no per-site NLL, late-fusion or calibration losses",
            per_modality_loss_w=0.0, fused_loss_w=0.0, calibration_loss=False),
    variant("no_color_biomarkers", "A3: no hand-crafted colour biomarkers in the site tokens",
            color_biomarkers=False),
    variant("eyelid_only", "A4: eyelid photo + demographics only", sites=("eyelid",)),
    variant("no_tabular", "A5: photos only, no demographic branch", use_tabular=False),
]

HYPERPARAMETERS = [
    variant("img_384", "H1: resolution 384 px", img_size=384, train_resize=408),
    variant("img_224", "H2: resolution 224 px", img_size=224, train_resize=238),
    variant("lr_bb_x0.3", "H3: backbone LR x0.3", lr_backbone=_base.lr_backbone * 0.3),
    variant("lr_bb_x3", "H4: backbone LR x3", lr_backbone=_base.lr_backbone * 3),
    variant("lr_head_x0.3", "H5: head LR x0.3", lr_head=_base.lr_head * 0.3, lr_head_warmup=_base.lr_head_warmup * 0.3),
    variant("lr_head_x3", "H6: head LR x3", lr_head=_base.lr_head * 3, lr_head_warmup=_base.lr_head_warmup * 3),
    variant("moddrop_0", "H7: modality dropout 0", modality_dropout=0.0),
    variant("moddrop_0.3", "H8: modality dropout 0.30", modality_dropout=0.30),
    variant("weight_none", "H9: uniform sample weights", weighting="none"),
    variant("weight_rarity", "H10: inverse-density (KDE) sample weights", weighting="rarity"),
    variant("calib_0", "H11: variance-calibration loss off", calibration_loss=False),
    variant("calib_0.5", "H12: variance-calibration weight 0.5", calibration_loss_w=0.5),
    variant("attn_layers_1", "H13: 1 fusion-transformer layer", attn_layers=1),
    variant("attn_layers_4", "H14: 4 fusion-transformer layers", attn_layers=4),
    variant("wd_1e-4", "H15: weight decay 1e-4", weight_decay=1e-4),
    variant("wd_1e-2", "H16: weight decay 1e-2", weight_decay=1e-2),
]
HYPERPARAMETERS_TIER1 = ["img_384", "img_224", "lr_bb_x0.3", "lr_bb_x3", "moddrop_0", "moddrop_0.3", "weight_none", "calib_0"]

SUITES = {"architecture": ARCHITECTURE, "hyperparameters": HYPERPARAMETERS}
REFERENCE_40EP = variant("proposed_40ep", "proposed configuration, 40-epoch schedule (like-for-like reference)")
