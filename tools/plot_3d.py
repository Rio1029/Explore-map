#!/usr/bin/env python3
"""Interactive 3D view of one run: final voxels over the GT mesh, plus the camera path.

Buttons switch the voxel colouring between distance to the GT mesh, the decision
label (ok / bad_geometry / seen only from far / new_space) and the visibility score G.
Cameras are red where the frame said YES and green where it said NO.

    python tools/plot_3d.py --run runs/room_0_bright/merged_far/reobserve \
        --mesh .../room_0/mesh.ply --gt_traj .../gt_pose.txt --out runs/room_0_bright/figs/3d_merged_far.html
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_gt import LABELS, load_gt_positions, load_run  # noqa: E402
from plot_eval import LABEL_COLORS, gt_errors  # noqa: E402


def far_only_by_voxel(root, keys):
    """Last stored far_only flag of each voxel (False when the run did not record it)."""
    import json
    last = {}
    for line in open(Path(root) / "decisions.jsonl"):
        art = json.loads(line).get("geometry_v2", {}).get("artifact")
        if not art:
            continue
        with np.load(Path(root) / art) as a:
            if "far_only" not in a.files:
                continue
            for key, flag in zip(map(tuple, a["voxel_indices"].tolist()), a["far_only"]):
                last[key] = bool(flag)
    return np.array([last.get(k, False) for k in keys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="reobserve folder of one run")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--gt_traj", required=True)
    ap.add_argument("--traj_format", default="tum_index")
    ap.add_argument("--mesh_faces", type=int, default=60000, help="GT mesh is decimated to this many triangles")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import open3d as o3d
    import plotly.graph_objects as go
    import trimesh

    mesh = trimesh.load(a.mesh, process=False)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    gt_position = load_gt_positions(a.gt_traj, a.traj_format)
    rec, frames, T = gt_errors("run", a.run, scene, gt_position)
    _, _, voxels = load_run(a.run)
    far = far_only_by_voxel(a.run, list(voxels))
    p, err, label, G = rec["points"], rec["err"] * 100, rec["label"], rec["G"].astype(float)

    o3m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))
    small = o3m.simplify_quadric_decimation(a.mesh_faces)
    v, f = np.asarray(small.vertices), np.asarray(small.triangles)
    traces = [go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                        color="#B8BCC2", opacity=0.18, name="GT mesh", hoverinfo="skip", showlegend=True)]
    marker = dict(size=2.6, line=dict(width=0))
    hover = [f"err {e:.1f} cm<br>G {g:.2f}<br>{LABELS[l] if l >= 0 else '?'}{' · far only' if fo else ''}"
             for e, g, l, fo in zip(err, G, label, far)]
    hover = np.array(hover)

    # view 1: GT error
    traces.append(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name="voxels: GT error",
                               text=hover, hoverinfo="text",
                               marker=dict(marker, color=np.clip(err, 0, 5), colorscale="Turbo", cmin=0, cmax=5,
                                           colorbar=dict(title="cm to GT", len=0.6))))
    # view 2: label, one trace per class so the legend explains the colours
    classes = [("ok", (label == LABELS.index("ok")) & ~far, LABEL_COLORS["ok"]),
               ("bad_geometry", label == LABELS.index("bad_geometry"), LABEL_COLORS["bad_geometry"]),
               ("ok, seen only from far", (label == LABELS.index("ok")) & far, "#F4A261"),
               ("new_space / unchecked", np.isin(label, [LABELS.index("new_space"), LABELS.index("unchecked")]),
                LABEL_COLORS["new_space"])]
    for name, m, color in classes:
        traces.append(go.Scatter3d(x=p[m, 0], y=p[m, 1], z=p[m, 2], mode="markers", name=f"{name} ({m.sum()})",
                                   text=hover[m], hoverinfo="text", marker=dict(marker, color=color), visible=False))
    # view 3: G
    traces.append(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name="voxels: G",
                               text=hover, hoverinfo="text", visible=False,
                               marker=dict(marker, color=G, colorscale="Viridis", cmin=0, cmax=1,
                                           colorbar=dict(title="G", len=0.6))))

    cams = np.array([T[:3, :3] @ fr["pose"][:3, 3] + T[:3, 3] for fr in frames])
    yes = np.array([bool(fr["need"]) for fr in frames])
    ids = np.array([fr["frame_id"] for fr in frames])
    gt = np.array([g for g in (gt_position(i) for i in ids) if g is not None])
    path = [go.Scatter3d(x=gt[:, 0], y=gt[:, 1], z=gt[:, 2], mode="lines", name="GT path",
                         line=dict(color="#555", width=3, dash="dash"), hoverinfo="skip"),
            go.Scatter3d(x=cams[:, 0], y=cams[:, 1], z=cams[:, 2], mode="lines", name="estimated path",
                         line=dict(color="#3A86FF", width=4), hoverinfo="skip")]
    for name, m, color in (("frame says YES", yes, "#D1495B"), ("frame says NO", ~yes, "#4C9F70")):
        path.append(go.Scatter3d(x=cams[m, 0], y=cams[m, 1], z=cams[m, 2], mode="markers", name=f"{name} ({m.sum()})",
                                 text=[f"frame {i}" for i in ids[m]], hoverinfo="text",
                                 marker=dict(size=4, color=color, symbol="diamond")))
    traces += path

    n_vox = 1 + len(classes) + 1          # voxel traces after the mesh
    def show(view):
        flags = [True] + [False] * n_vox + [True] * len(path)
        span = {"error": [1], "label": list(range(2, 2 + len(classes))), "G": [2 + len(classes)]}[view]
        for i in span:
            flags[i] = True
        return flags
    buttons = [dict(label=t, method="update", args=[{"visible": show(v)}])
               for t, v in (("GT error", "error"), ("Label", "label"), ("G score", "G"))]
    name = Path(a.run).parent.name
    fig = go.Figure(traces)
    fig.update_layout(
        title=dict(text=f"{name}: final voxels on GT mesh · ATE-aligned cameras (YES red / NO green)", font=dict(size=14)),
        scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)"),
        updatemenus=[dict(type="buttons", direction="right", buttons=buttons, x=0, y=1.06, xanchor="left")],
        legend=dict(itemsizing="constant", x=0, y=0.95), margin=dict(l=0, r=0, t=70, b=0), height=760)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out, include_plotlyjs=True, full_html=True)
    print(f"{out}: {len(p)} voxels, {len(cams)} cameras ({yes.sum()} YES)")


if __name__ == "__main__":
    main()
