#!/usr/bin/env python3
"""Evaluate re-observation runs against a ground-truth mesh.

For each run (a `reobserve` output folder) this reads every frame's
geometry_voxels artifact, keeps the last decision for each voxel, moves its mean
point into GT coordinates and measures the distance to the GT mesh. A voxel is
"wrong" when that distance is above --err_th (default 2 cm).

Reported per run:
  - AUROC of each per-voxel score for finding wrong voxels (0.5 = chance):
    lower bound, Q, M, C, visibility G, 1 - hit rate. New-space voxels are
    left out because there is no settled surface to measure yet.
  - precision / recall of the bad_geometry label (merged runs only)
  - frame decisions: YES / NO / unknown counts and the reasons used

Several runs can be given (e.g. v2, visibility only, merged) for an ablation.

Alignment: estimated frame positions (final poses in observations.sqlite) are
aligned to GT positions with SE(3) (Umeyama, no scale), using frames matched by
frame_id. Voxel points are stored at decision time; poses optimised later are
not applied to them, which adds a small error after loop closures.

GT trajectory formats (--gt_traj):
  replica  one 4x4 cam->world matrix per line (16 numbers), line index = frame_id
  tum      "t tx ty tz qx qy qz qw" per line, matched to frame_id by nearest t
  tum_index  same columns, but line index = frame_id (e.g. a 30 fps render whose
             frame files are numbered 0, 1, 2, ... while t is in seconds)

    python tools/evaluate_gt.py --mesh room_0/mesh.ply --gt_traj room_0/traj.txt \
        --runs v2:out_v2/reobserve merged:out_merged/reobserve --out eval_room0
"""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import rankdata

LABELS = ("ok", "new_space", "bad_geometry", "unchecked")


def auroc(score, positive):
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    ok = np.isfinite(score)
    s, y = score[ok], positive[ok]
    if not len(s) or y.all() or not y.any():
        return None
    ranks = rankdata(s)
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def align_se3(est, gt):
    """SE(3) (no scale) that maps est positions onto gt positions."""
    mu_e, mu_g = est.mean(0), gt.mean(0)
    U, _, Vt = np.linalg.svd((gt - mu_g).T @ (est - mu_e))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    T = np.eye(4)
    T[:3, :3] = U @ D @ Vt
    T[:3, 3] = mu_g - T[:3, :3] @ mu_e
    return T


def load_gt_positions(path, fmt):
    data = np.loadtxt(path, ndmin=2)
    if fmt == "replica":
        if data.shape[1] != 16:
            raise ValueError("replica format needs 16 numbers per line")
        return lambda fid: data[int(fid)].reshape(4, 4)[:3, 3] if 0 <= int(fid) < len(data) else None
    if data.shape[1] != 8:
        raise ValueError("tum format needs 8 numbers per line")
    if fmt == "tum_index":
        return lambda fid: data[int(fid), 1:4] if 0 <= int(fid) < len(data) else None
    times = data[:, 0]
    return lambda fid: data[int(np.argmin(np.abs(times - fid))), 1:4]


def load_run(root):
    root = Path(root)
    voxel_size = json.loads((root / "voxel_config.json").read_text())["config"]["voxel_size"]
    db = sqlite3.connect(root / "observations.sqlite")
    rows = db.execute("SELECT decision, pose FROM frames ORDER BY rowid").fetchall()
    db.close()
    frames, last = [], {}
    for decision, pose in rows:
        d = json.loads(decision)
        frames.append(dict(frame_id=d["frame_id"], pose=np.array(json.loads(pose)),
                           need=d["need_more_observation"], reasons=d["reasons"],
                           geometry=d.get("geometry_decision", {})))
        art = d.get("geometry_v2", {}).get("artifact")
        if not art:
            continue
        with np.load(root / art) as a:
            idx = a["voxel_indices"]
            n = len(idx)
            comp, valid = a["component_values"], a["component_valid"]
            points = a["voxel_points"] if "voxel_points" in a.files else (idx + 0.5) * voxel_size
            fields = dict(
                lower=a["lower"],
                Q=np.where(valid[:, 0], comp[:, 0], np.nan),
                M=np.where(valid[:, 3], comp[:, 3], np.nan),
                C=np.where(valid[:, 2], comp[:, 2], np.nan),
                G=a["visibility_g"] if "visibility_g" in a.files else np.full(n, np.nan),
                miss=1 - a["hit_rate"] if "hit_rate" in a.files else np.full(n, np.nan),
                label=a["labels"] if "labels" in a.files else np.full(n, -1),
            )
        for i, key in enumerate(map(tuple, idx.tolist())):
            last[key] = dict(point=points[i], **{k: v[i] for k, v in fields.items()})
    return voxel_size, frames, last


def evaluate(name, root, mesh_scene, gt_position, err_th):
    import open3d as o3d
    voxel_size, frames, voxels = load_run(root)
    est, gt = [], []
    for f in frames:
        g = gt_position(f["frame_id"])
        if g is not None:
            est.append(f["pose"][:3, 3])
            gt.append(g)
    if len(est) < 3:
        raise ValueError(f"{name}: fewer than 3 frames matched to the GT trajectory")
    est, gt = np.array(est), np.array(gt)
    T = align_se3(est, gt)
    ate = np.linalg.norm(gt - (est @ T[:3, :3].T + T[:3, 3]), axis=1)
    keys = list(voxels)
    rec = {k: np.array([voxels[key][k] for key in keys]) for k in voxels[keys[0]]} if keys else {}
    result = dict(run=name, root=str(root), voxel_size=voxel_size, frames=len(frames),
                  ate_rmse_m=round(float(np.sqrt((ate ** 2).mean())), 4))
    counts = {"yes": 0, "no": 0, "unknown": 0}
    reasons = {}
    for f in frames:
        counts["yes" if f["need"] is True else "no" if f["need"] is False else "unknown"] += 1
        for r in f["reasons"]:
            reasons[r] = reasons.get(r, 0) + 1
    result.update(decisions=counts, reasons=dict(sorted(reasons.items(), key=lambda x: -x[1])))
    if not keys:
        return result
    points = rec["point"] @ T[:3, :3].T + T[:3, 3]
    finite = np.isfinite(points).all(1)
    err = np.full(len(points), np.nan)
    err[finite] = mesh_scene.compute_distance(
        o3d.core.Tensor(points[finite].astype(np.float32))).numpy()
    label = rec["label"].astype(int)
    judged = finite & (label != LABELS.index("new_space"))
    bad = err > err_th
    result["voxels"] = dict(
        total=len(keys), judged=int(judged.sum()),
        new_space=int((label == LABELS.index("new_space")).sum()),
        error_median_m=round(float(np.nanmedian(err[judged])), 4) if judged.any() else None,
        share_wrong=round(float(bad[judged].mean()), 3) if judged.any() else None)
    result["auroc"] = {k: (None if (v := auroc(rec[k][judged], bad[judged])) is None else round(v, 3))
                       for k in ("lower", "Q", "M", "C", "G", "miss")}
    flagged = label == LABELS.index("bad_geometry")
    if (label >= 0).any():
        result["bad_geometry_label"] = dict(
            flagged=int(flagged.sum()),
            precision=round(float(bad[flagged & judged].mean()), 3) if (flagged & judged).any() else None,
            recall=round(float(flagged[bad & judged].mean()), 3) if (bad & judged).any() else None)
    return result


def main():
    ap = argparse.ArgumentParser(description="Evaluate re-observation runs against a GT mesh.")
    ap.add_argument("--runs", nargs="+", required=True, help="name:path/to/reobserve")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--gt_traj", required=True)
    ap.add_argument("--traj_format", choices=["replica", "tum", "tum_index"], default="replica")
    ap.add_argument("--err_th", type=float, default=0.02, help="distance to GT mesh (m) counted as wrong")
    ap.add_argument("--out", default=None, help="folder for evaluation.json and evaluation.md")
    a = ap.parse_args()
    import open3d as o3d
    import trimesh
    mesh = trimesh.load(a.mesh, process=False)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    gt_position = load_gt_positions(a.gt_traj, a.traj_format)
    results = [evaluate(*spec.split(":", 1), scene, gt_position, a.err_th) for spec in a.runs]
    keys = ("lower", "Q", "M", "C", "G", "miss")
    lines = ["| run | YES / NO / unk | ATE (m) | judged voxels | wrong | " + " | ".join(f"AUROC {k}" for k in keys)
             + " | bad label P / R |", "|" + "---|" * (6 + len(keys))]
    for r in results:
        d, v, au = r["decisions"], r.get("voxels", {}), r.get("auroc", {})
        pr = r.get("bad_geometry_label")
        lines.append(f"| {r['run']} | {d['yes']} / {d['no']} / {d['unknown']} | {r['ate_rmse_m']} | "
                     f"{v.get('judged', '-')} | {v.get('share_wrong', '-')} | "
                     + " | ".join(str(au.get(k, "-")) for k in keys)
                     + f" | {'-' if not pr else str(pr['precision']) + ' / ' + str(pr['recall'])} |")
    table = "\n".join(lines)
    print(json.dumps(results, indent=1))
    print(table)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation.json").write_text(json.dumps(results, indent=1))
        (out / "evaluation.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
