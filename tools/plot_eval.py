#!/usr/bin/env python3
"""Figures for one scene's ablation runs (v2 / vis / merged).

Reuses evaluate_gt.py for loading and GT alignment. Writes PNGs to --out:
  1_frame_shares.png     per-frame bad / new share of the merged run vs its thresholds
  2_error_by_label.png   distance to GT mesh for merged ok vs bad_geometry voxels
  3_topdown.png          top view: GT error | merged label | consistency score
  4_roc.png              ROC of each score for finding voxels farther than --err_th from GT
  5_threshold_sweep.png  merged: frames that say YES and bad-label P/R vs bad_threshold

    python tools/plot_eval.py --root runs/room_0_bright --mesh .../mesh.ply \
        --gt_traj .../gt_pose.txt --traj_format tum_index --out runs/room_0_bright/figs
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_gt import LABELS, align_se3, auroc, load_gt_positions, load_run  # noqa: E402

LABEL_COLORS = {"ok": "#4C9F70", "new_space": "#9AA5B1", "bad_geometry": "#D1495B", "unchecked": "#E9C46A"}
RUN_COLORS = {"v2": "#7A7A7A", "vis": "#3A86FF", "merged": "#D1495B"}


def gt_errors(name, root, scene, gt_position):
    import open3d as o3d
    _, frames, voxels = load_run(root)
    est, gt = [], []
    for f in frames:
        g = gt_position(f["frame_id"])
        if g is not None:
            est.append(f["pose"][:3, 3])
            gt.append(g)
    T = align_se3(np.array(est), np.array(gt))
    keys = list(voxels)
    rec = {k: np.array([voxels[key][k] for key in keys]) for k in voxels[keys[0]]}
    points = rec["point"] @ T[:3, :3].T + T[:3, 3]
    err = scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy()
    rec.update(points=points, err=err, label=rec["label"].astype(int))
    return rec, frames, T


def frame_table(root):
    rows = []
    for line in open(Path(root) / "decisions.jsonl"):
        d = json.loads(line)
        g = d.get("geometry_v2", {})
        share = g.get("share") or {}
        rows.append(dict(frame=d["frame_id"], need=d["need_more_observation"],
                         bad=share.get("bad_geometry"), new=share.get("new_space"),
                         region=share.get("largest_bad_region"), artifact=g.get("artifact")))
    return rows


def largest_region(idx, mask):
    if not mask.any():
        return 0
    pts = idx[mask]
    lo = pts.min(0)
    grid = np.zeros(pts.max(0) - lo + 1, bool)
    grid[tuple((pts - lo).T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    return int(np.bincount(lab.ravel())[1:].max()) if n else 0


def sweep(root, settings, thresholds):
    """Re-label checked voxels with consistency >= t and redo the share decision per frame."""
    ok_c, new_c, bad_c = (LABELS.index(k) for k in ("ok", "new_space", "bad_geometry"))
    frames = []
    for row in frame_table(root):
        if not row["artifact"]:
            continue
        with np.load(Path(root) / row["artifact"]) as a:
            lab, idx = a["labels"], a["voxel_indices"]
            c = np.where(a["component_valid"][:, 2], a["component_values"][:, 2], np.nan)
        frames.append((lab, idx, c))
    yes = []
    for t in thresholds:
        n = 0
        for lab, idx, c in frames:
            checked = (lab == ok_c) | (lab == bad_c)
            bad = checked & (c >= t)
            f_new = (lab == new_c).mean()
            f_bad = bad.sum() / checked.sum() if checked.any() else None
            trig = f_new >= settings["p_new"]
            if f_bad is not None:
                trig |= f_bad >= settings["p_bad"] or largest_region(idx, bad) >= settings["min_cluster"]
            n += bool(trig)
        yes.append(n)
    return yes, len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with v2/ vis/ merged/")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--gt_traj", required=True)
    ap.add_argument("--traj_format", default="tum_index")
    ap.add_argument("--err_th", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import open3d as o3d
    import trimesh
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(a.mesh, process=False)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    gt_position = load_gt_positions(a.gt_traj, a.traj_format)
    runs = {n: root / n / "reobserve" for n in ("v2", "vis", "merged") if (root / n / "reobserve").exists()}
    recs = {n: gt_errors(n, r, scene, gt_position)[0] for n, r in runs.items()}
    m = recs["merged"]
    settings = json.loads((runs["merged"] / "geometry_v2_config.json").read_text())["settings"]
    cm = a.err_th * 100

    # 1. per-frame shares
    rows = frame_table(runs["merged"])
    fr = np.array([r["frame"] for r in rows])
    bad = np.array([np.nan if r["bad"] is None else r["bad"] for r in rows])
    new = np.array([r["new"] or 0 for r in rows])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(fr, bad, color=LABEL_COLORS["bad_geometry"], label="bad_geometry share (of checked)")
    ax.plot(fr, new, color=LABEL_COLORS["new_space"], label="new_space share (of all)")
    ax.axhline(settings["p_bad"], color=LABEL_COLORS["bad_geometry"], ls="--", lw=1, label=f"p_bad = {settings['p_bad']}")
    ax.axhline(settings["p_new"], color=LABEL_COLORS["new_space"], ls="--", lw=1, label=f"p_new = {settings['p_new']}")
    ax.set(xlabel="frame", ylabel="share of voxels in view", ylim=(0, 1),
           title=f"Merged: per-frame shares ({sum(r['need'] is True for r in rows)}/{len(rows)} frames YES)")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "1_frame_shares.png", dpi=150)
    plt.close(fig)

    # 2. GT error by label
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(0, 0.08, 41)
    for lab in ("ok", "bad_geometry"):
        sel = m["label"] == LABELS.index(lab)
        e = np.clip(m["err"][sel], 0, bins[-1])
        ax.hist(e, bins=bins, alpha=0.6, color=LABEL_COLORS[lab],
                label=f"{lab} (n={sel.sum()}, median {np.median(m['err'][sel]) * 100:.1f} cm)")
    ax.axvline(a.err_th, color="k", ls="--", lw=1, label=f"error threshold {cm:.0f} cm")
    ax.set(xlabel="distance to GT mesh (m, last bin = beyond)", ylabel="voxels",
           title="Merged: GT error of voxels labeled ok vs bad_geometry")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "2_error_by_label.png", dpi=150)
    plt.close(fig)

    # 3. top-down maps (GT frame; Replica/Habitat: y is up, so plot x vs z)
    p = m["points"]
    up = int(np.argmin(np.ptp(p, axis=0)))
    ax0, ax1 = [i for i in range(3) if i != up]
    order = np.argsort(p[:, up])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    s = axes[0].scatter(p[order, ax0], p[order, ax1], c=np.clip(m["err"][order], 0, 0.05) * 100, s=4, cmap="viridis")
    fig.colorbar(s, ax=axes[0], label="distance to GT mesh (cm, clipped at 5)")
    axes[0].set_title("GT error")
    for lab, col in LABEL_COLORS.items():
        sel = m["label"][order] == LABELS.index(lab)
        axes[1].scatter(p[order][sel, ax0], p[order][sel, ax1], s=4, color=col, label=f"{lab} ({sel.sum()})")
    axes[1].legend(fontsize=8, markerscale=3, frameon=False)
    fig.colorbar(s, ax=axes[1]).ax.set_visible(False)  # keep the three panels the same size
    axes[1].set_title("Merged label")
    s = axes[2].scatter(p[order, ax0], p[order, ax1], c=m["C"][order], s=4, cmap="magma", vmin=0, vmax=1)
    fig.colorbar(s, ax=axes[2], label="consistency score (G, else history C)")
    axes[2].set_title("Consistency score")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel(f"axis {ax0} (m)")
    axes[0].set_ylabel(f"axis {ax1} (m)")
    fig.suptitle("room_0_bright, top view of every voxel's last decision (aligned to GT)")
    fig.tight_layout()
    fig.savefig(out / "3_topdown.png", dpi=150)
    plt.close(fig)

    # 4. ROC
    fig, ax = plt.subplots(figsize=(5, 5))
    curves = [("v2", "lower"), ("merged", "lower"), ("merged", "C"), ("merged", "Q"), ("merged", "M")]
    for run, key in curves:
        r = recs[run]
        judged = r["label"] != LABELS.index("new_space")
        sc, y = r[key][judged], r["err"][judged] > a.err_th
        ok = np.isfinite(sc)
        sc, y = sc[ok], y[ok]
        if not len(sc) or y.all() or not y.any():
            continue
        thr = np.unique(sc)[::-1]
        tpr = [((sc >= t) & y).sum() / y.sum() for t in thr]
        fpr = [((sc >= t) & ~y).sum() / (~y).sum() for t in thr]
        name = "G / C" if key == "C" else key
        ax.plot([0] + fpr, [0] + tpr, label=f"{run} {name} (AUROC {auroc(sc, y):.2f})",
                color=RUN_COLORS[run], ls={"C": "-", "lower": "--"}.get(key, ":"), alpha=1 if key in ("lower", "C") else 0.7)
    ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--")
    ax.set(xlabel="false positive rate", ylabel="true positive rate",
           title=f"Finding voxels > {cm:.0f} cm from GT")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "4_roc.png", dpi=150)
    plt.close(fig)

    # 5. threshold sweep on merged
    ts = np.round(np.arange(0.1, 1.01, 0.1), 2)
    yes, n_frames = sweep(runs["merged"], settings, ts)
    judged = m["label"] != LABELS.index("new_space")
    c, y = m["C"][judged], m["err"][judged] > a.err_th
    prec = [((c >= t) & y).sum() / max((c >= t).sum(), 1) for t in ts]
    rec = [((c >= t) & y).sum() / max(y.sum(), 1) for t in ts]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ts, yes, "o-", color=RUN_COLORS["merged"])
    ax[0].axvline(settings["bad_threshold"], color="k", ls="--", lw=1, label="current")
    ax[0].set(xlabel="bad_threshold on consistency score", ylabel="frames YES",
              ylim=(0, n_frames * 1.05), title=f"Merged: frames that ask to re-observe (of {n_frames})")
    ax[0].legend(frameon=False)
    ax[1].plot(ts, prec, "o-", label="precision")
    ax[1].plot(ts, rec, "s-", label="recall")
    ax[1].axhline(y.mean(), color="gray", ls=":", label=f"share wrong ({y.mean():.2f})")
    ax[1].axvline(settings["bad_threshold"], color="k", ls="--", lw=1)
    ax[1].set(xlabel="bad_threshold on consistency score", ylim=(0, 1),
              title=f"bad_geometry label vs GT (> {cm:.0f} cm)")
    ax[1].legend(frameon=False, fontsize=8)
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "5_threshold_sweep.png", dpi=150)
    plt.close(fig)

    summary = dict(sweep=dict(thresholds=ts.tolist(), frames_yes=yes, precision=prec, recall=rec),
                   error_cm_percentiles={str(q): round(float(np.percentile(m["err"][judged], q) * 100), 2)
                                         for q in (25, 50, 75, 90)})
    (out / "plot_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
