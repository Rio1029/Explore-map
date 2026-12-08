"""Observation-aware geometry priority, independent of semantic scoring.

Q uses distinct frames as a count proxy and M uses recorded viewing directions.
Optional uncalibrated U and C proxies use MAV confidence and previous frames.
Missing contributions are represented by an interval, never by zero.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage

from ma_slam.visibility import VisibilitySettings, VisibilityStore, depth_intrinsics, load_sensor_depth
from ma_slam.voxel_reobserve import VoxelObservationDatabase

LABELS = ("ok", "new_space", "bad_geometry", "unchecked")


POLICY = "semantic_world_voxel_geometry_v2"
CHI2_1_95 = 3.841458820694124


@dataclass(frozen=True)
class GeometrySettings:
    weight_q: float = 0.25
    weight_u: float = 0.25
    weight_c: float = 0.25
    weight_m: float = 0.25
    n0: float = 5.0
    tau_u: float = 1.0
    eta: float = 0.5
    threshold: float = 0.35
    # Merged baseline (used only when the matching options are enabled).
    hit_weight: float = 0.5      # Q' = (1 - w) Q + w (1 - hit rate)
    n_min: float = 2.0           # measured views before a voxel can be judged
    bad_threshold: float = 0.5   # consistency at or above this = bad geometry
    p_bad: float = 0.10          # share of checked voxels that are bad -> YES
    p_new: float = 0.30          # share of voxels that are new space -> YES
    min_cluster: float = 5.0     # connected bad voxels that trigger YES on their own

    def __post_init__(self):
        values = asdict(self)
        if any(not np.isscalar(v) or isinstance(v, (str, bytes, bool)) or not np.isfinite(v) for v in values.values()):
            raise ValueError("Geometry settings must be finite numbers")
        weights = [self.weight_q, self.weight_u, self.weight_c, self.weight_m]
        if any(w < 0 for w in weights) or not np.isclose(sum(weights), 1.0, atol=1e-9, rtol=0):
            raise ValueError("Geometry weights must be nonnegative and sum to 1")
        if self.n0 <= 0 or self.tau_u <= 0:
            raise ValueError("n0 and tau_u must be positive")
        if not 0 <= self.eta <= 1 or not 0 <= self.threshold <= 1:
            raise ValueError("eta and threshold must be between 0 and 1")
        if not all(0 <= v <= 1 for v in (self.hit_weight, self.bad_threshold, self.p_bad, self.p_new)):
            raise ValueError("hit_weight, bad_threshold, p_bad and p_new must be between 0 and 1")
        if self.n_min < 1 or self.min_cluster < 1:
            raise ValueError("n_min and min_cluster must be at least 1")


def geometry_score(observation_count, direction_counts, *, covariance=None,
                   confidence=None, consistency=None,
                   residuals=None, residual_variances=None, hit_rate=None, settings=None):
    """Score one observed region; missing components remain None.

    Counts are a proxy for effective observations, not a model of statistical
    independence. Residuals must be pre-update point-to-plane residuals with
    their corresponding predicted variances; no residual is inferred here.
    A sensor hit rate, when given, is mixed into Q: views that should have
    measured the voxel but did not count against it.
    """
    cfg = settings or GeometrySettings()
    if not isinstance(cfg, GeometrySettings):
        raise TypeError("settings must be GeometrySettings")
    q = None
    if observation_count is not None:
        if not np.isscalar(observation_count) or not np.isfinite(observation_count) or observation_count < 0:
            raise ValueError("observation_count must be finite and nonnegative")
        q = float(np.exp(-observation_count / cfg.n0))
    if hit_rate is not None:
        if not np.isscalar(hit_rate) or not np.isfinite(hit_rate) or not 0 <= hit_rate <= 1:
            raise ValueError("hit_rate must be between zero and one")
        if q is not None:
            q = float((1 - cfg.hit_weight) * q + cfg.hit_weight * (1 - hit_rate))

    u = None
    if confidence is not None and covariance is not None:
        raise ValueError("Provide covariance or normalized confidence, not both")
    if covariance is not None:
        p = np.asarray(covariance, dtype=np.float64)
        if (p.shape != (3, 3) or not np.isfinite(p).all()
                or not np.allclose(p, p.T, atol=1e-10, rtol=0)
                or np.linalg.eigvalsh(p).min() < -1e-10):
            raise ValueError("covariance must be a finite symmetric PSD 3x3 matrix")
        u = float(np.clip(np.sqrt(max(0.0, np.trace(p))) / cfg.tau_u, 0, 1))
    elif confidence is not None:
        conf = np.asarray(confidence, dtype=np.float64)
        if (conf.ndim != 1 or not len(conf) or not np.isfinite(conf).all()
                or np.any(conf < 0) or np.any(conf > 1)):
            raise ValueError("confidence must be a nonempty 1D array in [0, 1]")
        u = float(1.0 - np.median(conf))

    c = None
    if consistency is not None and (residuals is not None or residual_variances is not None):
        raise ValueError("Provide a consistency proxy or normalized residuals, not both")
    if consistency is not None:
        if not np.isscalar(consistency) or not np.isfinite(consistency) or not 0 <= consistency <= 1:
            raise ValueError("consistency must be between zero and one")
        c = float(consistency)
    if (residuals is None) != (residual_variances is None):
        raise ValueError("residuals and residual_variances must be provided together")
    if residuals is not None:
        nu = np.asarray(residuals, dtype=np.float64)
        variances = np.asarray(residual_variances, dtype=np.float64)
        if (nu.ndim != 1 or nu.shape != variances.shape or not len(nu)
                or not np.isfinite(nu).all() or not np.isfinite(variances).all()
                or np.any(variances <= 0)):
            raise ValueError("residuals require matching finite 1D arrays and positive variances")
        c = float(np.median(np.minimum(1.0, (nu / np.sqrt(variances)) ** 2 / CHI2_1_95)))

    m = None
    if direction_counts is not None:
        counts = np.asarray(direction_counts, dtype=np.float64)
        if counts.ndim != 1 or len(counts) < 2 or not np.isfinite(counts).all() or np.any(counts < 0):
            raise ValueError("direction_counts must be a nonnegative finite 1D histogram with at least two bins")
        if counts.sum() > 0:
            observed = counts[counts > 0]
            probabilities = observed / counts.sum()
            diversity = -float(np.sum(probabilities * np.log(probabilities))) / np.log(len(counts))
            coverage = len(observed) / len(counts)
            m = float(np.clip(1 - (cfg.eta * diversity + (1 - cfg.eta) * coverage), 0, 1))

    components = dict(Q=q, U=u, C=c, M=m)
    weights = dict(Q=cfg.weight_q, U=cfg.weight_u, C=cfg.weight_c, M=cfg.weight_m)
    lower = sum(weights[k] * v for k, v in components.items() if v is not None)
    upper = min(1.0, lower + sum(weights[k] for k, v in components.items() if v is None))
    score = float(lower) if all(v is not None or weights[k] == 0 for k, v in components.items()) else None
    return {**components, "lower": float(lower), "upper": float(upper), "score": score}


class VoxelObservationDatabaseV2(VoxelObservationDatabase):
    """Reuse v1 semantic evidence and replace only the geometry decision."""

    def __init__(self, root, config=None, *, geometry_config=None, resume=False, frame_selection="all"):
        options = dict(geometry_config or {})
        self.use_confidence_u = options.pop("use_confidence_u", False)
        self.use_history_c = options.pop("use_history_c", False)
        # Merged-baseline options; the defaults keep the original v2 behaviour.
        self.use_visibility = options.pop("use_visibility", False)
        self.gate_semantics = options.pop("gate_semantics", False)
        self.aggregation = options.pop("aggregation", "max")
        visibility_options = dict(options.pop("visibility", {}) or {})
        if not all(isinstance(v, bool) for v in (self.use_confidence_u, self.use_history_c,
                                                  self.use_visibility, self.gate_semantics)):
            raise ValueError("Geometry proxy options must be booleans")
        if self.aggregation not in ("max", "share"):
            raise ValueError("aggregation must be 'max' or 'share'")
        if self.use_visibility and resume:
            raise ValueError("Resume is not supported with use_visibility (sensor checks are not stored)")
        self.geometry_settings = GeometrySettings(**options)
        self.visibility_settings = VisibilitySettings(**visibility_options)
        if (config or {}).get("direction_bins", 12) < 2:
            raise ValueError("Geometry v2 requires at least two direction bins")
        metadata = {"policy": POLICY, "settings": asdict(self.geometry_settings)}
        if self.use_confidence_u or self.use_history_c:
            metadata["proxies"] = dict(confidence_u=self.use_confidence_u, history_c=self.use_history_c)
        if self.use_visibility or self.gate_semantics or self.aggregation != "max":
            metadata["merged"] = dict(use_visibility=self.use_visibility, gate_semantics=self.gate_semantics,
                                      aggregation=self.aggregation,
                                      visibility=asdict(self.visibility_settings))
        path = Path(root) / "geometry_v2_config.json"
        if resume and (not path.exists() or json.loads(path.read_text()) != metadata):
            raise ValueError("Cannot resume with different geometry v2 policy/configuration")
        super().__init__(root, config=config, resume=resume, frame_selection=frame_selection)
        self.visibility = (VisibilityStore(self.cfg["voxel_size"], self.visibility_settings)
                           if self.use_visibility else None)
        self.sensor = None
        path.write_text(json.dumps(metadata, indent=2))

    def set_sensor(self, intrinsics, depth_scale=1000.0, depth_max=None):
        """Raw camera intrinsics (RGB resolution) and depth scale for the visibility check."""
        if intrinsics is None:
            self.sensor = None
            return
        K = np.asarray(intrinsics, np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all():
            raise ValueError("intrinsics must be a finite 3x3 matrix")
        self.sensor = dict(K=K, depth_scale=float(depth_scale),
                           depth_max=None if depth_max is None else float(depth_max))

    def add_submap(self, sm, graph, semantic_processor):
        # The base pipeline selects/filters samples and remains responsible for
        # semantic evidence. Keep the un-clipped confidence only for this call.
        self._confidence_sources = {
            str(Path(path).resolve()): (sm.conf[i], float(sm.conf_threshold))
            for i, path in enumerate(sm.image_paths)
        } if self.use_confidence_u else {}
        depth_paths = getattr(sm, "depth_paths", None)
        self._depth_sources = {
            str(Path(path).resolve()): (depth_paths[i], path)
            for i, path in enumerate(sm.image_paths)
        } if self.visibility is not None and depth_paths else {}
        try:
            return super().add_submap(sm, graph, semantic_processor)
        finally:
            self._confidence_sources = {}
            self._depth_sources = {}

    def refresh_poses(self, graph):
        moved = []
        if getattr(self, "visibility", None) is not None:
            moved = [r for r in self.records if r.get("sensor") and not np.allclose(
                np.asarray(graph.get_pose(r["key"]), np.float64), r["pose"], rtol=0, atol=1e-9)]
        super().refresh_poses(graph)
        for record in moved:
            self._update_visibility(record)

    def _update_visibility(self, record):
        """Add this frame's points to the voxel means, then check them against its raw depth."""
        world = record["points"] @ record["pose"][:3, :3].T + record["pose"][:3, 3]
        self.visibility.add_points(record["frame_id"], world)
        sensor = record.get("sensor")
        if sensor is None:
            return "no_depth_for_frame"
        depth_path, image_path = sensor
        try:
            depth = load_sensor_depth(depth_path, self.sensor["depth_scale"], self.sensor["depth_max"])
        except (OSError, ValueError):
            return "depth_unreadable"
        K = depth_intrinsics(self.sensor["K"], depth.shape, image_path)
        self.visibility.add_check(record["frame_id"], depth, record["pose"], K, own_points=world)
        return "checked"

    def _remove_visibility(self, record):
        fid = record["frame_id"]
        if fid in self.visibility.frame_checks:
            self.visibility.remove_check(fid)
        if fid in self.visibility.frame_points:
            self.visibility.remove_points(fid)

    def _confidence_by_voxel(self, record):
        source = getattr(self, "_confidence_sources", {}).get(record["frame"])
        if source is None:
            return {}
        raw, threshold = source
        if not np.isfinite(threshold) or threshold <= 0:
            return {}
        raw = np.asarray(raw).reshape(-1)[record["pixel_indices"]].astype(np.float64)
        keys, _, _ = self._assign(record, record["pose"])
        if not len(raw):
            return {}
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        counts = np.bincount(inverse, minlength=len(unique))
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        result = {}
        for key, start, count in zip(unique, starts, counts):
            values = raw[order[start:start + count]]
            values = values[np.isfinite(values) & (values >= 0)]
            if len(values):
                result[tuple(map(int, key))] = values / (values + threshold)
        return result

    def _write_geometry_voxels(self, record, scored, extras=None):
        """Atomically store every scored voxel; validity masks identify missing values."""
        frame = record["frame"]
        folder = self.root / "geometry_voxels"
        folder.mkdir(exist_ok=True)
        name = hashlib.sha256(str(frame).encode("utf-8")).hexdigest() + ".npz"
        dest = folder / name
        components = ("Q", "U", "C", "M")
        values = np.asarray([[s[k] if s[k] is not None else 0.0 for k in components]
                             for s in scored], dtype=np.float64).reshape(-1, 4)
        valid = np.asarray([[s[k] is not None for k in components]
                            for s in scored], dtype=bool).reshape(-1, 4)
        decision = np.asarray([1 if s["lower"] >= self.geometry_settings.threshold
                               else 0 if s["upper"] < self.geometry_settings.threshold
                               else -1 for s in scored], dtype=np.int8)
        confidence_data = {}
        source = getattr(self, "_confidence_sources", {}).get(frame)
        if self.use_confidence_u and source is not None:
            raw, threshold = source
            confidence_data = dict(
                confidence_raw=np.asarray(raw).reshape(-1)[record["pixel_indices"]],
                confidence_pixel_indices=record["pixel_indices"],
                confidence_threshold=np.asarray(threshold),
            )
        fd, temporary = tempfile.mkstemp(prefix=".geometry_", suffix=".tmp", dir=folder)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(
                    stream,
                    voxel_indices=np.asarray([s["voxel"] for s in scored], dtype=np.int64).reshape(-1, 3),
                    component_values=values, component_valid=valid,
                    pose_at_decision=np.asarray(record["pose"], dtype=np.float64),
                    lower=np.asarray([s["lower"] for s in scored], dtype=np.float64),
                    upper=np.asarray([s["upper"] for s in scored], dtype=np.float64),
                    score_values=np.asarray([s["score"] if s["score"] is not None else 0.0 for s in scored], dtype=np.float64),
                    score_valid=np.asarray([s["score"] is not None for s in scored], dtype=bool),
                    decision=decision,
                    **(extras or {}),
                    **confidence_data,
                )
            os.replace(temporary, dest)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return str(dest.relative_to(self.root)), decision

    def _label(self, n_frames, metrics, consistency):
        """new_space / bad_geometry / ok / unchecked for one voxel."""
        cfg = self.geometry_settings
        measured = metrics["hits"] if metrics is not None else n_frames
        if measured < cfg.n_min:
            return "new_space"
        if consistency is None:
            return "unchecked"
        return "bad_geometry" if consistency >= cfg.bad_threshold else "ok"

    def _regions(self, scored, mask):
        """26-connected groups of flagged voxels among the voxels of this frame."""
        keys = np.array([s["voxel"] for s, m in zip(scored, mask) if m], np.int64).reshape(-1, 3)
        if not len(keys):
            return []
        low = keys.min(0)
        grid = np.zeros(keys.max(0) - low + 1, bool)
        grid[tuple((keys - low).T)] = True
        labelled, count = ndimage.label(grid, structure=np.ones((3, 3, 3)))
        ids = labelled[tuple((keys - low).T)]
        regions = []
        for rid in range(1, count + 1):
            members = keys[ids == rid]
            points = [s["point"] for s, m in zip(scored, mask) if m and tuple(s["voxel"]) in set(map(tuple, members.tolist()))]
            points = [p for p in points if p is not None]
            regions.append(dict(size=int(len(members)), voxels=members.tolist(),
                                centroid=np.mean(points, 0).tolist() if points else None))
        return sorted(regions, key=lambda r: r["size"], reverse=True)

    def _decide(self, record, states):
        cfg = self.geometry_settings
        bin_count = int(self.cfg["direction_bins"])
        visibility_status = None
        if self.visibility is not None:
            record["sensor"] = getattr(self, "_depth_sources", {}).get(record["frame"])
            if self.sensor is None:
                record["sensor"] = None
            visibility_status = self._update_visibility(record)
        confidences = self._confidence_by_voxel(record) if self.use_confidence_u else {}
        if self.use_history_c:
            from ma_slam.historical_consistency import historical_consistency
            consistency = historical_consistency(record, self.records, self.cfg["voxel_size"])
        else:
            consistency = {}
        world = record["points"] @ record["pose"][:3, :3].T + record["pose"][:3, 3]
        own_keys = np.floor(world / self.cfg["voxel_size"]).astype(np.int64)
        scored, labels, c_sources = [], [], dict(visibility=0, history=0, none=0)
        for state in states:
            key = tuple(state["voxel"])
            counts = [len(self.directions[(*key, b)]["frames"])
                      if (*key, b) in self.directions else 0 for b in range(bin_count)]
            n_frames = len(self.voxels[key]["frames"])
            m = self.visibility.metrics(key) if self.visibility is not None else None
            if m is not None and m["G"] is not None:
                c, source = m["G"], "visibility"
            elif consistency.get(key) is not None:
                c, source = consistency[key], "history"
            else:
                c, source = None, "none"
            c_sources[source] += 1
            score = geometry_score(n_frames, counts, confidence=confidences.get(key), consistency=c,
                                   hit_rate=m["hit_rate"] if m is not None else None, settings=cfg)
            if self.visibility is not None and self.visibility.mean_point(key) is not None:
                point = self.visibility.mean_point(key).tolist()
            else:
                inside = (own_keys == key).all(1)
                point = world[inside].mean(0).tolist() if inside.any() else None
            label = self._label(n_frames, m, score["C"])
            labels.append(label)
            scored.append({"voxel": list(key), **score, "label": label, "point": point,
                           "hit_rate": None if m is None else m["hit_rate"],
                           "G": None if m is None else m["G"],
                           "support": None if m is None else m["support"],
                           "near_hits": None if m is None else m["near_hits"],
                           "far_only": m is not None and m["far_only"]})

        # Semantics only on voxels whose geometry is reliable.
        gated = [s for s, label in zip(states, labels) if label == "ok"] if self.gate_semantics else states
        decision = super()._decide(record, gated if gated or not self.gate_semantics else states)
        if self.gate_semantics and not gated:
            unknown = dict(need_more_observation=None, reasons=["no_geometry_reliable_voxels"],
                           evaluable=False, comparison_available=False,
                           evidence_evaluable=False, comparison_reliable=False)
            decision["semantic_decision"] = unknown
            decision["region_decisions"][0]["semantic_decision"] = unknown

        labels_array = np.array([LABELS.index(label) for label in labels], np.int8)
        extras = dict(
            labels=labels_array,
            hit_rate=np.array([np.nan if s["hit_rate"] is None else s["hit_rate"] for s in scored]),
            visibility_g=np.array([np.nan if s["G"] is None else s["G"] for s in scored]),
            support=np.array([-1 if s["support"] is None else s["support"] for s in scored], np.int64),
            near_hits=np.array([-1 if s["near_hits"] is None else s["near_hits"] for s in scored], np.int64),
            far_only=np.array([s["far_only"] for s in scored], bool),
            voxel_points=np.array([[np.nan] * 3 if s["point"] is None else s["point"] for s in scored],
                                  np.float64).reshape(-1, 3),
        )
        try:
            artifact, voxel_decisions = self._write_geometry_voxels(record, scored, extras)
        except Exception:
            # _observe applies this frame before _decide; restore it for a safe retry.
            self._apply(record, -1)
            if self.visibility is not None:
                self._remove_visibility(record)
            raise
        share = None
        regions = []
        if scored:
            lower = float(max(s["lower"] for s in scored))
            upper = float(max(s["upper"] for s in scored))
            complete = all(s["score"] is not None for s in scored)
            score = float(max(s["score"] for s in scored)) if complete else None
            if self.aggregation == "max":
                geom = True if lower >= cfg.threshold else False if upper < cfg.threshold else None
                reason = "geometry_priority_high" if geom is True else "geometry_priority_low" if geom is False else "geometry_priority_indeterminate"
                geom_reasons = [reason]
            else:
                total = len(labels)
                n_new, n_bad, n_ok = (labels.count(k) for k in ("new_space", "bad_geometry", "ok"))
                checked = n_bad + n_ok
                # ok voxels that were only ever seen from far count as needing a closer look
                n_far = sum(1 for s, label in zip(scored, labels) if label == "ok" and s["far_only"])
                f_new = n_new / total
                f_bad = n_bad / checked if checked else None
                f_far = n_far / checked if checked else None
                regions = self._regions(scored, [label == "bad_geometry" for label in labels])
                largest = regions[0]["size"] if regions else 0
                geom_reasons = []
                if f_bad is not None and (f_bad >= cfg.p_bad or largest >= cfg.min_cluster):
                    geom_reasons.append("bad_geometry")
                elif f_bad is not None and n_far and f_bad + f_far >= cfg.p_bad:
                    geom_reasons.append("far_only_geometry")
                if f_new >= cfg.p_new:
                    geom_reasons.append("new_space")
                geom = True if geom_reasons else False if checked else None
                if not geom_reasons:
                    geom_reasons = ["geometry_supported_share"] if geom is False else ["geometry_share_indeterminate"]
                share = dict(new_space=f_new, bad_geometry=f_bad, far_only=f_far, checked_voxels=checked,
                             largest_bad_region=largest)
        else:
            lower = upper = score = None
            geom, geom_reasons = None, ["no_observed_geometry_voxels"]

        components = {}
        for key in ("Q", "U", "C", "M"):
            values = [s[key] for s in scored if s[key] is not None]
            components[key] = float(np.mean(values)) if values else None
        diagnostic_keys = ("voxel", "Q", "U", "C", "M", "lower", "upper", "score",
                           "label", "hit_rate", "G", "support", "near_hits", "far_only")
        info = dict(
            components=components,
            observed_voxels=len(scored),
            artifact=artifact,
            artifact_component_order=["Q", "U", "C", "M"],
            artifact_missing_values="use component_valid and score_valid masks",
            artifact_label_codes=list(LABELS),
            decision_counts=dict(true=int(np.sum(voxel_decisions == 1)),
                                 false=int(np.sum(voxel_decisions == 0)),
                                 unknown=int(np.sum(voxel_decisions == -1))),
            label_counts={k: labels.count(k) for k in LABELS},
            share=share,
            regions=[dict(r, voxels=r["voxels"][:50]) for r in regions[:10]],
            consistency_sources=c_sources,
            visibility=None if self.visibility is None else dict(
                status=visibility_status,
                depth_ratio=self.visibility.depth_ratio.get(record["frame_id"])),
            diagnostic_voxels=[{k: s[k] for k in diagnostic_keys} for s in
                               sorted(scored, key=lambda s: s["lower"], reverse=True)[:int(self.cfg["diagnostic_samples"])]],
            settings=asdict(cfg),
            assumptions=dict(
                calibrated=False,
                q=("distinct_frame_count_proxy_mixed_with_sensor_hit_rate" if self.visibility is not None
                   else "distinct_frame_count_proxy_not_independent_effective_count"),
                m="historical_direction_histogram_without_candidate_occlusion",
                u=("relative_confidence_proxy_raw_over_raw_plus_threshold_after_semantic_and_confidence_filter"
                   if self.use_confidence_u else "unavailable_no_position_covariance"),
                c=("sensor_depth_visibility_G_with_history_fallback" if self.visibility is not None and self.use_history_c
                   else "sensor_depth_visibility_G" if self.visibility is not None
                   else "prior_frame_point_to_plane_proxy_not_variance_calibrated" if self.use_history_c
                   else "unavailable_no_frozen_map_point_to_plane_residual_and_variance"),
                scope="currently_observed_voxels_only",
                aggregation=("share_of_flagged_voxels_with_regions" if self.aggregation == "share"
                             else "max_voxel_priority_bounds"),
                semantics=("geometry_reliable_voxels_only" if self.gate_semantics else "all_observed_voxels"),
            ),
        )
        geometry_decision = dict(need_more_observation=geom, reasons=geom_reasons,
                                 score=score, lower=lower, upper=upper, threshold=cfg.threshold)
        sem = decision["semantic_decision"]["need_more_observation"]
        if sem is True or geom is True:
            final = True
            reasons = (decision["semantic_decision"]["reasons"] if sem is True else []) + (geom_reasons if geom is True else [])
        elif sem is None or geom is None:
            final = None
            reasons = (decision["semantic_decision"]["reasons"] if sem is None else []) + (geom_reasons if geom is None else [])
        else:
            final = False
            reasons = ["semantic_and_geometry_supported"]
        region = decision["region_decisions"][0]
        for result in (decision, region):
            result.update(need_more_observation=final, reasons=reasons,
                          geometry_decision=geometry_decision, geometry_v2=info)
        decision.update(policy=POLICY, status="observe_more" if final is True else "sufficient" if final is False else "unknown")
        return decision
