"""Sensor-depth visibility check for world voxels.

Each frame projects the mean map point of every stored voxel into its own raw
sensor depth (not the MapAnything depth) and records, per voxel:

    vis           frames that should see the voxel (in view, not occluded)
    hits          of those, frames with a valid depth measurement there
    n_consistent  hits whose residual d - z is within +-band
    res_sum/sq    sum and squared sum of those residuals
    through       hits where the sensor sees farther than the voxel (see-through)
    near          hits taken from closer than `near` metres (0 disables)

Everything is stored as per-frame sums, so a frame can be subtracted and
re-added after a pose change, like the semantic evidence. When other frames
move, voxel means change but earlier checks are not recomputed; this keeps the
cost per frame bounded and is a known approximation.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

FIELDS = ("vis", "hits", "n_consistent", "res_sum", "res_sq", "through", "near")


@dataclass(frozen=True)
class VisibilitySettings:
    band: float = 0.10          # residual within this (m) counts as the same surface
    through: float = 0.03       # sensor farther than the voxel by this (m) = see-through
    median_size: int = 5        # depth median filter (pixels)
    edge: float = 0.03          # skip pixels whose neighbourhood depth range > edge * depth
    min_depth: float = 0.1
    max_depth: float = 6.0
    res_scale: float = 0.03     # residual (m) that maps to G = 1
    through_scale: float = 0.3  # see-through ratio that maps to G = 1
    min_hits: int = 2           # fewer hits leave G unknown
    near: float = 0.0           # camera distance (m) that counts as a close view; 0 = off


def load_sensor_depth(path, scale, max_depth=None):
    """Raw depth image in metres; zero means missing."""
    depth = np.asarray(Image.open(path)).astype(np.float32) / float(scale)
    if depth.ndim != 2:
        raise ValueError(f"Depth {path} expected (H, W), got shape {depth.shape}")
    if max_depth is not None:
        depth[depth > max_depth] = 0.0
    return depth


def depth_intrinsics(K, depth_shape, image_path=None):
    """Scale the RGB intrinsics to the depth resolution when the two differ."""
    K = np.asarray(K, np.float64).copy()
    if image_path is None:
        return K
    try:
        with Image.open(image_path) as image:
            width, height = image.size
    except (OSError, ValueError):
        return K
    h, w = depth_shape
    if (w, h) != (width, height):
        K[0] *= w / width
        K[1] *= h / height
    return K


def project(points, pose, K, shape):
    """World points -> pixel (u, v), camera depth z, in-image mask. pose is cam->world."""
    w2c = np.linalg.inv(pose)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(K[0, 0] * cam[:, 0] / z + K[0, 2]).astype(np.int64, copy=False)
        v = np.round(K[1, 1] * cam[:, 1] / z + K[1, 2]).astype(np.int64, copy=False)
    h, w = shape
    ok = np.isfinite(z) & (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, ok


def frame_check(keys, points, depth, pose, K, settings):
    """Compare voxel mean points with one raw depth image.

    Returns (keys, sums) for the voxels this frame says something about;
    sums is an (n, len(FIELDS)) array ordered like FIELDS.
    """
    s = settings
    if not len(keys):
        return keys, np.zeros((0, len(FIELDS)))
    u, v, z, ok = project(points, pose, K, depth.shape)
    ok &= (z >= s.min_depth) & (z <= s.max_depth)
    idx = np.flatnonzero(ok)
    filtered = ndimage.median_filter(depth, size=s.median_size)
    spread = (ndimage.maximum_filter(filtered, size=s.median_size)
              - ndimage.minimum_filter(filtered, size=s.median_size))
    d = filtered[v[idx], u[idx]]
    measured = d > s.min_depth
    smooth = spread[v[idx], u[idx]] < s.edge * np.maximum(d, 0.5)
    # Depth edges are skipped entirely: the projected pixel may belong to either side.
    keep = ~measured | smooth
    idx, d, measured = idx[keep], d[keep], measured[keep]
    r = d - z[idx]
    occluded = measured & (r < -s.band)
    visible = ~occluded
    hit = visible & measured
    same = hit & (np.abs(r) <= s.band)
    sums = np.zeros((len(idx), len(FIELDS)))
    sums[:, 0] = visible
    sums[:, 1] = hit
    sums[:, 2] = same
    sums[:, 3] = np.where(same, r, 0.0)
    sums[:, 4] = np.where(same, r * r, 0.0)
    sums[:, 5] = hit & (r > s.through)
    if s.near > 0:
        dist = np.linalg.norm(points[idx] - pose[:3, 3], axis=1)
        sums[:, 6] = hit & (dist <= s.near)
    nonzero = sums[:, 0] > 0
    return keys[idx[nonzero]], sums[nonzero]


def metrics(sums, settings=None):
    """Per-voxel scores from the stored sums (None when there is no evidence)."""
    s = settings or VisibilitySettings()
    vis, hits, n, res_sum, res_sq, through, near = (float(x) for x in sums)
    hit_rate = hits / vis if vis > 0 else None
    mean = res_sum / n if n > 0 else None
    spread = float(np.sqrt(max(res_sq / n - mean * mean, 0.0))) if n > 0 else None
    through_ratio = through / hits if hits > 0 else None
    G = None
    if hits >= s.min_hits:
        g_res = min(1.0, max(spread, abs(mean)) / s.res_scale) if n > 0 else 1.0
        g_thru = min(1.0, through_ratio / s.through_scale)
        G = float(max(g_res, g_thru))
    # Seen enough, but never from close: depth error grows with distance.
    far_only = s.near > 0 and hits >= s.min_hits and near < 0.5
    return dict(hit_rate=hit_rate, hits=int(hits), support=int(n), residual_mean=mean,
                residual_spread=spread, through_ratio=through_ratio, G=G,
                near_hits=int(near), far_only=far_only)


class VisibilityStore:
    """Per-voxel sums plus the per-frame contributions needed to remove a frame."""

    def __init__(self, voxel_size, settings=None):
        self.voxel_size = float(voxel_size)
        self.settings = settings or VisibilitySettings()
        self.sums = {}          # voxel key -> np.array(6)
        self.points = {}        # voxel key -> [sum xyz (3), count]
        self.frame_checks = {}  # frame_id -> (keys, sums)
        self.frame_points = {}  # frame_id -> (keys, xyz sums, counts)
        self.depth_ratio = {}   # frame_id -> median raw depth / own point depth

    # --- point means -------------------------------------------------------
    def add_points(self, frame_id, world_points):
        if frame_id in self.frame_points:
            self.remove_points(frame_id)
        world_points = world_points[np.isfinite(world_points).all(1)]
        keys = np.floor(world_points / self.voxel_size).astype(np.int64)
        if not len(keys):
            self.frame_points[frame_id] = (keys, np.zeros((0, 3)), np.zeros(0))
            return
        unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        xyz = np.zeros((len(unique), 3))
        np.add.at(xyz, inverse.reshape(-1), world_points)
        self.frame_points[frame_id] = (unique, xyz, counts.astype(np.float64))
        self._apply_points(unique, xyz, counts, 1)

    def remove_points(self, frame_id):
        keys, xyz, counts = self.frame_points.pop(frame_id)
        self._apply_points(keys, xyz, counts, -1)

    def _apply_points(self, keys, xyz, counts, sign):
        for key, p, c in zip(map(tuple, keys.tolist()), xyz, counts):
            state = self.points.setdefault(key, [np.zeros(3), 0.0])
            state[0] += sign * p
            state[1] += sign * c
            if state[1] <= 0.5:
                del self.points[key]

    def means(self):
        if not self.points:
            return np.zeros((0, 3), np.int64), np.zeros((0, 3))
        keys = np.array(list(self.points), np.int64)
        xyz = np.array([s[0] / s[1] for s in self.points.values()])
        return keys, xyz

    def mean_point(self, key):
        state = self.points.get(tuple(key))
        return None if state is None else state[0] / state[1]

    # --- sensor-depth checks ----------------------------------------------
    def add_check(self, frame_id, depth, pose, K, own_points=None):
        if frame_id in self.frame_checks:
            self.remove_check(frame_id)
        keys, xyz = self.means()
        keys, sums = frame_check(keys, xyz, depth, pose, K, self.settings)
        self.frame_checks[frame_id] = (keys, sums)
        self._apply_check(keys, sums, 1)
        if own_points is not None and len(own_points):
            # Sanity check of scale / intrinsics: the frame's own map points should
            # land on its own sensor depth with a ratio close to 1.
            u, v, z, ok = project(own_points, pose, K, depth.shape)
            d = depth[v[ok], u[ok]]
            good = d > self.settings.min_depth
            self.depth_ratio[frame_id] = (float(np.median(d[good] / z[ok][good]))
                                          if good.sum() >= 10 else None)

    def remove_check(self, frame_id):
        keys, sums = self.frame_checks.pop(frame_id)
        self._apply_check(keys, sums, -1)

    def _apply_check(self, keys, sums, sign):
        for key, row in zip(map(tuple, keys.tolist()), sums):
            state = self.sums.setdefault(key, np.zeros(len(FIELDS)))
            state += sign * row
            if state[0] <= 0.5:
                del self.sums[key]

    def get(self, key):
        return self.sums.get(tuple(key))

    def metrics(self, key):
        sums = self.get(key)
        return None if sums is None else metrics(sums, self.settings)
