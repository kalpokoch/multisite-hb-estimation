"""Grad-CAM explanations of the fused Hb prediction, each session explained with the checkpoint of the fold in
which it was held out (out-of-fold).

Steps: select the most and least accurate out-of-fold sessions (all four sites present, one per person), compute
maps, check that the recomputed predictions reproduce the OOF predictions, run a deletion (faithfulness) test and a
model-randomisation test, and draw the figures. --gallery N also writes one input/Grad-CAM image per patient and
site for N patients spread over the Hb range (no TTA).

    python scripts/run_gradcam.py --ckpt-dir outputs/cv/proposed --oof outputs/cv/proposed/oof_predictions.csv
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

import _common  # noqa: F401
from hbfusion.config import ALL_SITES, OUTPUT_ROOT
from hbfusion.data import category_encodings, load_data, load_raw
from hbfusion.gradcam import GradCAM, build_inputs, load_checkpoint_model, occlude, randomised

LABEL = {"eyelid": "Eyelid", "tongue": "Tongue", "palm": "Palm", "fingertips": "Fingertips"}
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})


def session_table(oof_path):
    raw, df = load_raw(), load_data()
    sess = df[["record_id", "fold", "person_id"] + [f"has_{k}" for k in ALL_SITES]].copy()
    for k in ALL_SITES:
        sess[f"path_{k}"] = df[f"full_path_{k}"]
    sess["age"] = raw.age.values
    sess["weight"] = raw.weight.fillna(raw.weight.median()).values
    sess["height"] = raw.height.fillna(raw.height.median()).values
    for c in ("ethnicity", "complexion", "sex"):
        sess[c] = raw[c].values
    oof = pd.read_csv(oof_path, dtype={"record_id": str})[["record_id", "y_true", "mu_fused"]]
    sess = sess.merge(oof, on="record_id", validate="one_to_one")
    sess["abs_err"] = (sess.mu_fused - sess.y_true).abs()
    return sess, category_encodings(raw)


def overlay(disp, cam, cmap, alpha=0.45):
    c = cam / (cam.max() + 1e-12)
    return np.clip((1 - alpha) * disp / 255.0 + alpha * cmap(c)[..., :3], 0, 1)


def figure(results, groups, path_stem, cmap, show_input=True, dpi=600):
    """Rows = sessions, columns = sites (input and Grad-CAM, or Grad-CAM only); 7.2 in wide."""
    per_site = 2 if show_input else 1
    ncol = per_site * len(ALL_SITES)
    W, L, R, gap, site_gap = 7.2, 0.42, 0.03, 0.025, (0.07 if show_input else 0.0)
    cell = (W - L - R - gap * (ncol - 1) - site_gap * (len(ALL_SITES) - 1)) / ncol
    head, group_gap, cbar_h = (0.52 if show_input else 0.38), 0.12, 0.42
    H = sum(head + len(ids) * cell + (len(ids) - 1) * gap for _, ids in groups) + group_gap * (len(groups) - 1) + cbar_h
    fig = plt.figure(figsize=(W, H))
    col_x = [L + c * (cell + gap) + (c // per_site) * site_gap for c in range(ncol)]
    y = H
    for gi, (title, ids) in enumerate(groups):
        fig.text(0.02 / W, (y - 0.02) / H, f"{'abcdefgh'[gi]}   {title}", fontsize=8, fontweight="bold", va="top")
        for si, k in enumerate(ALL_SITES):
            x0, x1 = col_x[si * per_site], col_x[si * per_site + per_site - 1] + cell
            fig.text((x0 + x1) / 2 / W, (y - head + (0.17 if show_input else 0.03)) / H, LABEL[k],
                     ha="center", va="bottom", fontsize=7, fontweight="bold")
            if show_input:
                for j, lab in enumerate(["Input", "Grad-CAM"]):
                    fig.text((col_x[si * per_site + j] + cell / 2) / W, (y - head + 0.03) / H, lab,
                             ha="center", va="bottom", fontsize=6, color="0.3")
        y -= head
        for r, rid in enumerate(ids):
            res = results[rid]
            for c in range(ncol):
                k, j = ALL_SITES[c // per_site], c % per_site
                ax = fig.add_axes([col_x[c] / W, (y - cell) / H, cell / W, cell / H])
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if res["cams"][k] is None:
                    ax.set_facecolor("0.92"); ax.text(.5, .5, "not\ncaptured", ha="center", va="center", fontsize=6)
                elif show_input and j == 0:
                    ax.imshow(res["disp"][k])
                else:
                    ax.imshow(overlay(res["disp"][k], res["cams"][k], cmap))
                    ax.text(0.96, 0.04, f"{res['rec'][f'cam_share_{k}'] * 100:.0f}%", transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=5.5, color="white",
                            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
                if c == 0:
                    ax.set_ylabel(f"Hb {res['rec']['y_true']:.1f}\npred {res['rec']['pred_oof']:.1f}", fontsize=6)
            y -= cell + (gap if r < len(ids) - 1 else 0)
        y -= group_gap
    cax = fig.add_axes([0.3, 0.17 / H, 0.4, 0.07 / H])
    cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(0, 1), cmap), cax=cax, orientation="horizontal")
    cb.set_label("Grad-CAM (normalised per image); corner: site share of the session's CAM mass", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_stem}.{ext}", dpi=dpi)
    plt.close(fig)


def gallery(sess, enc, ckpt_dir, out_dir, n, cmap):
    pool = sess[sess[[f"has_{k}" for k in ALL_SITES]].all(axis=1)]
    pool = pool.sample(frac=1, random_state=2026).drop_duplicates("person_id").sort_values("y_true").reset_index(drop=True)
    chosen = pool.iloc[np.unique(np.round(np.linspace(0, len(pool) - 1, n)).astype(int))]
    for k in ALL_SITES:
        (out_dir / k).mkdir(parents=True, exist_ok=True)
    rows = []
    for fold, g in chosen.groupby("fold"):
        model, ck = load_checkpoint_model(Path(ckpt_dir) / f"fold_{fold}" / "hb_model_sensorfusion_v1_512_best.pth")
        gc = GradCAM(model, ck, use_tta=False)
        for _, row in g.iterrows():
            s = build_inputs(row, ck, enc)
            cams, pred = gc(s)
            name = f"rec{int(row.record_id):04d}_Hb{row.y_true:04.1f}_pred{pred:04.1f}.png"
            for k in ALL_SITES:
                fig = plt.figure(figsize=(6.4, 3.3))
                a1 = fig.add_axes([0.01, 0.02, 0.45, 0.875]); a2 = fig.add_axes([0.47, 0.02, 0.45, 0.875])
                a1.imshow(s["disp"][k]); a2.imshow(overlay(s["disp"][k], cams[k], cmap))
                for ax in (a1, a2):
                    ax.axis("off")
                fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(0, 1), cmap), cax=fig.add_axes([0.935, 0.12, 0.018, 0.64]))
                fig.suptitle(f"True Hb: {row.y_true:.1f} g/dL    Predicted Hb: {pred:.1f} g/dL", fontsize=9, y=0.95)
                fig.savefig(out_dir / k / name, dpi=300); plt.close(fig)
            rows.append(dict(record_id=row.record_id, fold=fold, y_true=row.y_true, pred_no_tta=pred, file=name))
        del model; torch.cuda.empty_cache()
    pd.DataFrame(rows).sort_values("y_true").to_csv(out_dir / "index.csv", index=False)
    print(f"gallery: {len(rows)} patients -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", required=True, help="folder with fold_k/hb_model_sensorfusion_v1_512_best.pth")
    ap.add_argument("--oof", required=True, help="oof_predictions.csv of the same run")
    ap.add_argument("--out", default=str(OUTPUT_ROOT / "gradcam"))
    ap.add_argument("--n-best", type=int, default=6)
    ap.add_argument("--n-worst", type=int, default=6)
    ap.add_argument("--n-main", type=int, default=3, help="sessions per group in the compact figure")
    ap.add_argument("--record-ids", nargs="+", default=None, help="explain these sessions instead")
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="restrict to these folds")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--layer", choices=["stage3", "stage4"], default="stage4")
    ap.add_argument("--deletion-frac", type=float, default=0.20)
    ap.add_argument("--gallery", type=int, default=0, help="also write a per-patient gallery of N patients")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    out = Path(args.out)
    for d in ("figures", "maps"):
        (out / d).mkdir(parents=True, exist_ok=True)
    cmap = mpl.colormaps["jet"]
    sess, enc = session_table(args.oof)
    if args.folds is not None:
        sess = sess[sess.fold.isin(args.folds)]

    if args.record_ids:
        chosen = sess[sess.record_id.isin([str(r) for r in args.record_ids])].assign(group="selected")
    else:
        pool = sess[sess[[f"has_{k}" for k in ALL_SITES]].all(axis=1)]
        pick = lambda n, best: pool.sort_values("abs_err", ascending=best).drop_duplicates("person_id").head(n)
        chosen = pd.concat([pick(args.n_best, True).assign(group="best"), pick(args.n_worst, False).assign(group="worst")])

    records, deletion, rand_rows, results = [], [], [], {}
    for fold, g in chosen.groupby("fold"):
        model, ck = load_checkpoint_model(Path(args.ckpt_dir) / f"fold_{fold}" / "hb_model_sensorfusion_v1_512_best.pth")
        gc = GradCAM(model, ck, use_tta=not args.no_tta, layer=args.layer)
        gr = GradCAM(randomised(model), ck, use_tta=not args.no_tta, layer=args.layer)
        for _, row in g.iterrows():
            s = build_inputs(row, ck, enc)
            cams, pred = gc(s)
            mass = {k: float(c.sum()) if c is not None else 0.0 for k, c in cams.items()}
            tot = sum(mass.values()) or 1.0
            rec = dict(group=row.group, record_id=row.record_id, fold=int(fold), y_true=row.y_true,
                       pred_oof=row.mu_fused, pred_recomputed=pred, **{f"cam_share_{k}": mass[k] / tot for k in ALL_SITES})
            for k in ALL_SITES:
                if cams[k] is None:
                    continue
                _, p_top = gc.predict(s, occlude(s, k, cams[k], args.deletion_frac, True))
                _, p_bot = gc.predict(s, occlude(s, k, cams[k], args.deletion_frac, False))
                deletion.append(dict(record_id=row.record_id, site=k, delta_top=p_top - pred, delta_bottom=p_bot - pred))
            rcams, _ = gr(s)
            for k in ALL_SITES:
                if cams[k] is None:
                    continue
                a = F.avg_pool2d(torch.from_numpy(cams[k])[None, None], 8).ravel().numpy()
                b = F.avg_pool2d(torch.from_numpy(rcams[k])[None, None], 8).ravel().numpy()
                rho = spearmanr(a, b).statistic if a.std() > 0 and b.std() > 0 else np.nan
                rand_rows.append(dict(record_id=row.record_id, site=k, spearman_trained_vs_random=rho))
            records.append(rec); results[row.record_id] = dict(rec=rec, cams=cams, disp=s["disp"])
            np.savez_compressed(out / "maps" / f"rec{row.record_id}_gradcam.npz",
                                **{k: c.astype(np.float32) for k, c in cams.items() if c is not None})
            print(f"[{row.group}] rec {row.record_id} fold {fold}: true {row.y_true:.2f}  OOF {row.mu_fused:.3f}  "
                  f"recomputed {pred:.3f}", flush=True)
        del model, gc, gr; torch.cuda.empty_cache()

    summary = pd.DataFrame(records)
    summary["repro_diff"] = summary.pred_recomputed - summary.pred_oof
    summary.to_csv(out / "gradcam_sessions.csv", index=False)
    dele = pd.DataFrame(deletion); dele.to_csv(out / "faithfulness_deletion.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(out / "sanity_randomisation.csv", index=False)
    print(f"\nmax |recomputed - OOF| = {summary.repro_diff.abs().max():.4f} g/dL")
    print(dele.groupby("site")[["delta_top", "delta_bottom"]].agg(lambda x: x.abs().mean()).round(3)
          .rename(columns={"delta_top": "mean_abs_top", "delta_bottom": "mean_abs_bottom"}))

    ids = lambda grp, n=None: summary[summary.group == grp].record_id.tolist()[:n]
    if args.record_ids:
        figure(results, [("Selected sessions", summary.record_id.tolist())], out / "figures" / "gradcam_selected", cmap)
    else:
        figure(results, [("Most accurate out-of-fold predictions", ids("best")),
                         ("Largest out-of-fold errors", ids("worst"))], out / "figures" / "gradcam_best_worst_full", cmap)
        figure(results, [("Most accurate", ids("best", args.n_main)), ("Largest errors", ids("worst", args.n_main))],
               out / "figures" / "gradcam_main_compact", cmap, show_input=False)
    for rid, r in results.items():
        d = out / "tiles" / f"{r['rec']['group']}_rec{rid}"; d.mkdir(parents=True, exist_ok=True)
        for k in ALL_SITES:
            if r["cams"][k] is not None:
                Image.fromarray(r["disp"][k]).save(d / f"{k}_input.png")
                Image.fromarray((overlay(r["disp"][k], r["cams"][k], cmap) * 255).astype(np.uint8)).save(d / f"{k}_overlay.png")
    if args.gallery:
        gallery(sess, enc, args.ckpt_dir, out / "patient_gallery", args.gallery, cmap)
    print(f"outputs -> {out}")
