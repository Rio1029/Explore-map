# Merged baseline (geometry v2 + sensor-depth visibility)

Builds on `GEOMETRY_V2.md`. All new behaviour is behind options, so the default
run is still the original v2 and the two can be compared on the same data.
`geometry-merged.json` turns everything on.

## What changed

| Part | Option | Code |
| --- | --- | --- |
| Sensor-depth visibility check (G) | `use_visibility` | `visibility.py`, `geometry_v2._update_visibility` |
| G replaces C, history C as fallback | `use_visibility` (+ `use_history_c`) | `geometry_v2._decide` |
| Hit rate mixed into Q | `use_visibility`, `hit_weight` | `geometry_score(hit_rate=...)` |
| Frame decision on the share of flagged voxels, with regions | `aggregation: "share"` | `geometry_v2._decide`, `_label`, `_regions` |
| Semantics only on geometry-reliable voxels | `gate_semantics` | `geometry_v2._decide` |
| GT evaluation | – | `tools/evaluate_gt.py` |

### Visibility check

Each frame projects the mean map point of every stored voxel into its **raw
sensor depth** (`sm.depth_paths`, read with the run's `depth_scale`; not the
MapAnything depth). Per voxel it keeps sums of: views that should see it
(`vis`), views that measured it (`hits`), views within ±`band` (`n_consistent`),
residual sum and squared sum, and see-through views (sensor farther than the
voxel by more than `through`). Sums are stored per frame, so `refresh_poses`
removes and re-adds a frame whose pose changed.

`G = max(min(1, max(spread, |mean residual|) / res_scale), min(1, see-through ratio / through_scale))`,
unknown with fewer than `min_hits` measured views. `|mean|` is included so a
block shifted as a whole is caught, not only noisy residuals.

The sensor intrinsics come from the run (`solver.run(..., intrinsics, depth_scale, depth_max)`)
and are rescaled if the depth image has a different size than the RGB image.
Runs without depth (rgb mode) fall back to the v2 terms.

Sanity check: `geometry_v2.visibility.depth_ratio` in each decision is the
median raw depth / own map point depth for that frame. It should be close to 1.
If it is not, depth scale, intrinsics or poses are wrong, and G will flag
everything.

### Share-based decision

Each observed voxel gets a label:

- `new_space`: fewer than `n_min` measured views
- `bad_geometry`: consistency (G, else history C) ≥ `bad_threshold`
- `ok`
- `unchecked`: enough views but no consistency value

Geometry says YES with reason `bad_geometry` when bad voxels are at least
`p_bad` of the checked voxels, or a 26-connected group of bad voxels has at
least `min_cluster` voxels; with reason `new_space` when new voxels are at least
`p_new` of all voxels. Otherwise NO, or unknown when nothing could be checked.
Regions (size, voxels, centroid) are saved in `geometry_v2.regions` as targets
for view selection.

### Semantic gating

With `gate_semantics`, the original semantic checks run only on `ok` voxels.
When there are none, the semantic decision is unknown
(`no_geometry_reliable_voxels`) instead of `insufficient_semantic_evidence`,
which otherwise fires on every frame that sees new space.

### Artifact fields

`geometry_voxels/*.npz` also contains `labels` (codes in `artifact_label_codes`),
`hit_rate`, `visibility_g`, `support` and `voxel_points` (mean point per voxel at
decision time).

## Run

```bash
bash map_reconstruction/tools/run_combined.sh --scene /path/to/scene --depth_scale 1000 \
  --out /path/to/out_merged --reobserve_config geometry-merged.json
```

Visibility needs a depth mode (`rgb+depth...`) so the solver can pass the raw
intrinsics and depth scale. Resume is not supported with `use_visibility`.

## Evaluate on GT

```bash
python tools/evaluate_gt.py --mesh /path/to/mesh.ply --gt_traj /path/to/traj.txt \
  --runs v2:out_v2/reobserve merged:out_merged/reobserve --out eval
```

Per run: YES/NO/unknown counts and reasons, ATE after SE(3) alignment, share of
voxels more than 2 cm from the GT mesh, AUROC of each score (lower bound, Q, M,
C, G, 1 − hit rate) for finding those voxels, and precision / recall of the
`bad_geometry` label. New-space voxels are left out. For an ablation, run the
same sequence with different options (v2 default; `use_visibility` only;
`geometry-merged.json`) and pass all output folders.

## Limits

- Thresholds are starting values; tune them with `evaluate_gt.py`.
- A frame checks the voxel means as they are when it arrives. Later pose changes
  of *other* frames move those means without rechecking older frames.
- Voxel points are stored at decision time; the evaluation aligns with final poses.
- Every frame projects all stored voxels; fine for room-scale maps, may need a
  spatial filter for large ones.
- `tests/test_merged_baseline.py` covers the logic on synthetic planes only;
  no real-data run has been done yet.
