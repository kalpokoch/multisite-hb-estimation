"""Paths, fixed constants and the model/training configuration.

Paths are read from environment variables so the code runs on any machine:
  HB_CSV          clean session table (anemia_hb_master_clean.csv)
  HB_IMAGE_ROOT   folder holding the four photo folders (see SITE_SRC)
  HB_CACHE_ROOT   decoded-image cache (created by scripts/build_cache.py)
  HB_OUTPUT_ROOT  where runs write their outputs
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CSV_PATH = Path(os.environ.get("HB_CSV", REPO / "data" / "anemia_hb_master_clean.csv"))
IMAGE_ROOT = Path(os.environ.get("HB_IMAGE_ROOT", REPO / "data" / "images"))
CACHE_ROOT = Path(os.environ.get("HB_CACHE_ROOT", REPO / "cache"))
OUTPUT_ROOT = Path(os.environ.get("HB_OUTPUT_ROOT", REPO / "outputs"))

# ---------------- data / protocol ----------------
TARGET_COL, AGE_COL, WEIGHT_COL, HEIGHT_COL, GROUP_COL = "hb%", "Age", "weight", "height", "person_id"
HB_MIN, HB_MAX = 3.0, 20.0
HB_BINS = [0, 7, 8, 9, 10, 11, 12, 13, 14, 16, 100]      # stratification bins for the folds
N_FOLDS, CV_SEED, INNER_DEN = 5, 2026, 9                  # 5 outer folds; inner split = 1/9 of training persons

# site -> (path column in the CSV, image folder under HB_IMAGE_ROOT)
SITE_SRC = {"eyelid": ("path_eyelid", "Pic_1_(lower_eye_lid)"), "tongue": ("path_tongue", "Tongue_back"),
            "palm": ("path_palm", "Palm"), "fingertips": ("path_hand", "Pic_4_Fingertips")}
ALL_SITES = list(SITE_SRC)
TAB = "tabular"
CENTER_CROP = {"eyelid": None, "tongue": None, "palm": 0.85, "fingertips": 0.85}
GLARE_SITES = {"tongue"}                                  # glare suppression + shades-of-gray colour constancy

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RACE_EMBED_DIM, COMPLEXION_EMBED_DIM, GENDER_EMBED_DIM = 8, 4, 2

COLOR_BIOMARKER_FEATURE_NAMES = [
    "rgb_r_mean", "rgb_r_std", "rgb_g_mean", "rgb_g_std", "rgb_b_mean", "rgb_b_std",
    "hsv_h_mean", "hsv_s_mean", "hsv_v_mean", "lab_l_mean", "lab_a_mean", "lab_b_mean",
    "redness_index", "red_yellow_ratio",
]
COLOR_BIOMARKER_SUBSETS = {
    "eyelid":     ["redness_index", "lab_a_mean", "red_yellow_ratio", "hsv_s_mean"],
    "tongue":     ["lab_l_mean", "lab_a_mean", "lab_b_mean", "redness_index", "hsv_s_mean"],
    "palm":       ["redness_index", "red_yellow_ratio", "rgb_r_mean", "rgb_g_mean", "rgb_b_mean"],
    "fingertips": ["redness_index", "red_yellow_ratio", "rgb_r_mean", "rgb_g_mean", "rgb_b_mean"],
}


@dataclass
class Cfg:
    """Defaults reproduce the proposed model. Ablations override individual fields (see variants.py)."""
    name: str = "proposed"
    description: str = "Swin-T sensor fusion, 512 px, masked cross-attention fusion"
    # --- schedule ---
    epochs: int = 100                     # maximum epochs; cosine annealing uses T_max = epochs
    warmup_epochs: int = 5                # backbone frozen, head LR = lr_head_warmup
    early_stopping: bool = True           # on the inner validation split
    patience: int = 15
    min_delta: float = 0.005              # g/dL improvement in MAE
    folds: tuple = (0, 1, 2, 3, 4)
    seed: int = 42
    # --- inputs ---
    sites: tuple = ("eyelid", "tongue", "palm", "fingertips")
    use_tabular: bool = True
    color_biomarkers: bool = True
    img_size: int = 512
    train_resize: int = 544
    # --- architecture ---
    pretrained: bool = True
    use_attn_fusion: bool = True          # False: output = inverse-variance late fusion
    attn_dim: int = 256
    attn_heads: int = 4
    attn_layers: int = 2
    attn_ff_dim: int = 512
    head_hidden_dim: int = 64
    head_dropout: float = 0.3
    # --- losses ---
    per_modality_loss_w: float = 1.0
    fused_loss_w: float = 1.0
    attn_loss_w: float = 1.0
    calibration_loss: bool = True
    calibration_loss_w: float = 0.1
    weighting: str = "band"               # "band" | "rarity" | "none"
    band_low: float = 8.0
    band_high: float = 12.0
    band_peak: float = 2.0
    band_floor: float = 0.3
    band_decay: float = 4.0
    rarity_alpha: float = 0.3
    rarity_wmax: float = 8.0
    # --- regularisation / test-time augmentation ---
    modality_dropout: float = 0.15
    tta: bool = True
    tta_rot: float = 8.0
    # --- optimisation (effective batch 128 = 16 x 8 accumulation) ---
    batch_size: int = 16
    eff_batch_size: int = 128
    eval_batch_size: int = 32
    lr_backbone: float = 2e-5
    lr_head: float = 2e-4
    lr_head_warmup: float = 2e-3
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    eta_min: float = 1e-6
    # --- runtime (do not change results) ---
    grad_checkpointing: bool | None = None   # None: enabled automatically on GPUs with < 40 GB
    num_workers: int = 16
    save_checkpoint: bool = True

    def resolved(self):
        assert set(self.sites) <= set(ALL_SITES) and "eyelid" in self.sites
        assert self.weighting in ("band", "rarity", "none")
        assert self.eff_batch_size % self.batch_size == 0
        return self

    @property
    def grad_accum(self):
        return self.eff_batch_size // self.batch_size
