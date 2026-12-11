"""Evaluation metrics and statistical comparison of out-of-fold (OOF) predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .config import GROUP_COL


def hb_metrics(y, p, sex=None):
    """MAE, RMSE, R2, Pearson r, calibration slope; severe anaemia (Hb < 8) MAE and AUC; anaemia AUC with the
    WHO sex-specific thresholds (women < 12, men < 13 g/dL; score = threshold - predicted Hb; one pooled ROC;
    sessions without recorded sex are excluded)."""
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y
    out = dict(n=len(y), mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean()),
               r2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
               pearson_r=np.corrcoef(y, p)[0, 1], slope=np.polyfit(y, p, 1)[0], pred_sd=p.std())
    sev = y < 8
    out["severe_n"] = int(sev.sum())
    out["severe_mae"] = np.abs(e[sev]).mean() if sev.any() else np.nan
    out["severe_auc"] = roc_auc_score(sev, -p) if 0 < sev.sum() < len(y) else np.nan
    if sex is not None:
        sx = np.asarray(sex, object); ok = pd.notna(sx)
        cut = np.where(sx == "F", 12.0, 13.0); an = (y < cut) & ok
        out["anemia_auc"] = roc_auc_score(an[ok], (cut - p)[ok]) if 0 < an[ok].sum() < ok.sum() else np.nan
    return out


def load_oof(path, column="y_pred"):
    """OOF frame (record_id, y_true, y_pred, fold) from an oof_predictions.csv."""
    o = pd.read_csv(path, dtype={"record_id": str})
    if column not in o and column == "y_pred" and "mu_fused" in o:
        column = "mu_fused"                                # model output column of the proposed model
    return pd.DataFrame({"record_id": o.record_id, "y_true": o.y_true, "y_pred": o[column], "fold": o.fold})


def paired_bootstrap(df, a, b, n_boot=2000, seed=0):
    """Person-level paired bootstrap of (a - b): dMAE and dR2 with 95% CI and two-sided bootstrap p-values,
    plus a Wilcoxon signed-rank test on per-person MAE. Positive dMAE = a is worse than b."""
    m = a.merge(b[["record_id", "y_pred"]], on="record_id", suffixes=("_a", "_b")).merge(
        df[["record_id", GROUP_COL]], on="record_id")
    assert len(m) == len(a) == len(b), "OOF sets do not cover the same sessions"
    idx_by = m.groupby(GROUP_COL).indices; gids = np.array(list(idx_by))
    y, pa, pb = m.y_true.values, m.y_pred_a.values, m.y_pred_b.values
    rs = np.random.default_rng(seed); out = np.empty((n_boot, 2))
    for j in range(n_boot):
        ii = np.concatenate([idx_by[g] for g in rs.choice(gids, len(gids))])
        yy = y[ii]; sst = ((yy - yy.mean()) ** 2).sum()
        out[j] = (np.abs(pa[ii] - yy).mean() - np.abs(pb[ii] - yy).mean(),
                  ((pb[ii] - yy) ** 2).sum() / sst - ((pa[ii] - yy) ** 2).sum() / sst)
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    pval = lambda v: min(1.0, max(1.0 / n_boot, 2 * min((v <= 0).mean(), (v >= 0).mean())))
    pe = m.assign(ea=np.abs(pa - y), eb=np.abs(pb - y)).groupby(GROUP_COL)[["ea", "eb"]].mean()
    return dict(dMAE=out[:, 0].mean(), dMAE_lo=lo[0], dMAE_hi=hi[0], p_boot_MAE=pval(out[:, 0]),
                dR2=out[:, 1].mean(), dR2_lo=lo[1], dR2_hi=hi[1], p_boot_R2=pval(out[:, 1]),
                p_wilcoxon=float(stats.wilcoxon(pe.ea, pe.eb).pvalue))


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); out = np.empty_like(p); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); out[i] = min(1.0, run)
    return out


def compare(df, oofs, reference_name):
    """oofs: {name: OOF frame}. One row per model with pooled metrics, per-fold MAE mean/SD and the paired
    comparison against `reference_name` (Holm-corrected across models)."""
    sex = df.set_index("record_id").sex
    ref = oofs[reference_name]
    rows = []
    for name, o in oofs.items():
        fm = o.groupby("fold").apply(lambda g: np.abs(g.y_pred - g.y_true).mean(), include_groups=False)
        r = dict(model=name, **hb_metrics(o.y_true, o.y_pred, sex.loc[o.record_id].values),
                 fold_mae_mean=fm.mean(), fold_mae_sd=fm.std())
        if name != reference_name:
            r.update(paired_bootstrap(df, o, ref))
        rows.append(r)
    t = pd.DataFrame(rows)
    has = t.p_wilcoxon.notna() if "p_wilcoxon" in t else pd.Series(False, index=t.index)
    if has.sum() > 0:
        t.loc[has, "p_holm_MAE"] = holm(t.loc[has, "p_boot_MAE"])
        t.loc[has, "p_holm_wilcoxon"] = holm(t.loc[has, "p_wilcoxon"])
    return t


def error_by_range(oofs):
    bins = [0, 8, 10, 12, 14, 16, 100]; lab = ["<8", "8-10", "10-12", "12-14", "14-16", ">=16"]
    out = {name: (o.y_pred - o.y_true).abs().groupby(pd.cut(o.y_true, bins, labels=lab, right=False), observed=True).mean()
           for name, o in oofs.items()}
    n = pd.cut(next(iter(oofs.values())).y_true, bins, labels=lab, right=False).value_counts()
    t = pd.DataFrame(out).T
    t.columns = [f"MAE {c} (n={n[c]})" for c in t.columns]
    return t


def collect_oofs(out_root, names):
    """{name: OOF frame} for every run under out_root that has finished all folds."""
    oofs = {}
    for n in names:
        p = Path(out_root) / n / "oof_predictions.csv"
        if p.exists():
            oofs[n] = load_oof(p)
        else:
            print(f"not finished: {n}")
    return oofs
