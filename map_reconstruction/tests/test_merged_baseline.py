"""Merged baseline: sensor-depth visibility, share-based decision, semantic gating."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ma_slam.geometry_v2 import LABELS, VoxelObservationDatabaseV2, geometry_score
from ma_slam.visibility import VisibilitySettings, metrics

K = np.array([[50.0, 0, 40], [0, 50.0, 40], [0, 0, 1]])
MERGED = {"use_visibility": True, "aggregation": "share", "gate_semantics": True}


class VisibilityFormulaTests(unittest.TestCase):
    def test_metrics_from_sums(self):
        # 4 views see the voxel, all measured; 3 agree with +1 cm residual, 1 sees through.
        result = metrics([4, 4, 3, 0.03, 0.0003, 1, 0], VisibilitySettings())
        self.assertEqual(result["hit_rate"], 1.0)
        self.assertEqual(result["support"], 3)
        self.assertAlmostEqual(result["residual_mean"], 0.01)
        self.assertAlmostEqual(result["residual_spread"], 0.0, places=6)
        self.assertAlmostEqual(result["through_ratio"], 0.25)
        self.assertAlmostEqual(result["G"], 0.25 / 0.3)

    def test_too_few_hits_leave_g_unknown(self):
        self.assertIsNone(metrics([3, 1, 1, 0.0, 0.0, 0, 0])["G"])

    def test_far_only_needs_hits_and_no_close_view(self):
        far = VisibilitySettings(near=3.5)
        self.assertTrue(metrics([4, 4, 4, 0.0, 0.0, 0, 0], far)["far_only"])
        self.assertFalse(metrics([4, 4, 4, 0.0, 0.0, 0, 1], far)["far_only"])
        self.assertFalse(metrics([3, 1, 1, 0.0, 0.0, 0, 0], far)["far_only"])
        self.assertFalse(metrics([4, 4, 4, 0.0, 0.0, 0, 0])["far_only"])

    def test_hit_rate_mixes_into_q(self):
        result = geometry_score(5, [1, 1], hit_rate=0.0)
        self.assertAlmostEqual(result["Q"], 0.5 * math.exp(-1) + 0.5)
        self.assertAlmostEqual(geometry_score(5, [1, 1])["Q"], math.exp(-1))


class MergedIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.graph = SimpleNamespace(poses={})
        self.graph.get_pose = lambda key: self.graph.poses[key]
        self.processor = SimpleNamespace(observation_paths={})
        self.dbs = []

    def tearDown(self):
        for db in self.dbs:
            db.close()
        self.tmp.cleanup()

    def database(self, name, options):
        db = VoxelObservationDatabaseV2(self.root / name, geometry_config=dict(options))
        db.set_sensor(K, depth_scale=1000.0)
        self.dbs.append(db)
        return db

    def make_submap(self, fid, *, depth=1.02, xs=None, pose=None):
        """64 samples on the plane z = 1.02 m in front of the camera; raw depth is `depth`."""
        pose = np.eye(4) if pose is None else pose.copy()
        self.graph.poses[fid] = pose.copy()
        path = str(self.root / f"frame_{fid:05d}.png")
        depth_path = self.root / f"depth_{fid:05d}.png"
        Image.fromarray(np.full((80, 80), round(depth * 1000), np.uint16)).save(depth_path)
        source = self.root / f"sem_{fid}.npz"
        np.savez(source, pixel_indices=np.arange(64),
                 probabilities=np.tile([.99, .005, .005], (64, 1)), class_ids=np.ones((8, 8), np.uint16))
        self.processor.observation_paths[path] = source
        points = np.tile(np.array([.02, .02, 1.02]), (1, 8, 8, 1))
        if xs is not None:
            points[0, :, :, 0] = np.asarray(xs).reshape(8, 8)
        return SimpleNamespace(base_id=fid * 10, image_paths=[path], depth_paths=[str(depth_path)],
            frame_ids=[fid], points=points, conf=np.ones((1, 8, 8)), conf_threshold=.5,
            colors=np.zeros((1, 8, 8, 3), np.uint8), poses_local=pose[None], mask=None,
            key=lambda i: fid)

    def add(self, db, sm):
        return db.add_submap(sm, self.graph, self.processor)[0]

    def test_consistent_depth_is_new_then_supported(self):
        db = self.database("consistent", MERGED)
        first = self.add(db, self.make_submap(0))
        self.assertIs(first["geometry_decision"]["need_more_observation"], True)
        self.assertEqual(first["geometry_decision"]["reasons"], ["new_space"])
        second = self.add(db, self.make_submap(1))
        info = second["geometry_v2"]
        self.assertIs(second["geometry_decision"]["need_more_observation"], False)
        self.assertEqual(info["label_counts"]["ok"], 1)
        self.assertEqual(info["consistency_sources"]["visibility"], 1)
        self.assertAlmostEqual(info["visibility"]["depth_ratio"], 1.0, places=2)
        self.assertEqual(info["visibility"]["status"], "checked")

    def test_few_new_voxels_do_not_trigger_share_but_do_trigger_max(self):
        base_xs = .02 + .1 * (np.arange(64) % 8)
        results = {}
        for name, options in (("share", MERGED), ("max", {"use_visibility": True})):
            db = self.database(name, options)
            for fid in range(10):
                xs = base_xs.copy()
                if fid == 9:
                    xs[-1] = .92   # one new voxel at the edge
                row = self.add(db, self.make_submap(700 + fid, xs=xs))
            results[name] = row
        share = results["share"]["geometry_v2"]
        self.assertEqual(share["observed_voxels"], 9)
        self.assertEqual(share["label_counts"]["new_space"], 1)
        self.assertIs(results["share"]["geometry_decision"]["need_more_observation"], False)
        self.assertIs(results["max"]["geometry_decision"]["need_more_observation"], True)

    def test_sensor_disagreement_is_bad_geometry_with_region(self):
        db = self.database("bad", MERGED)
        xs = .02 + .1 * (np.arange(64) % 8)
        for fid in range(3):
            # The sensor sees the wall 8 cm behind the mapped surface.
            row = self.add(db, self.make_submap(800 + fid, depth=1.10, xs=xs))
        info = row["geometry_v2"]
        self.assertIs(row["geometry_decision"]["need_more_observation"], True)
        self.assertIn("bad_geometry", row["geometry_decision"]["reasons"])
        self.assertEqual(info["label_counts"]["bad_geometry"], 8)
        self.assertEqual(info["regions"][0]["size"], 8)
        self.assertAlmostEqual(info["visibility"]["depth_ratio"], 1.10 / 1.02, places=2)
        with np.load(db.root / info["artifact"]) as data:
            self.assertTrue((data["labels"] == LABELS.index("bad_geometry")).all())
            self.assertTrue(np.isfinite(data["voxel_points"]).all())
            self.assertTrue((data["visibility_g"] >= 0.5).all())

    def test_far_only_voxels_trigger_closer_look(self):
        # The plane is 1.02 m away: a close view with near = 2 m, far-only with near = 0.5 m.
        rows = {}
        for near in (2.0, 0.5):
            db = self.database(f"far_{near}", {**MERGED, "visibility": {"near": near}})
            for fid in range(3):
                rows[near] = (db, self.add(db, self.make_submap(900 + fid)))
        db, close = rows[2.0]
        self.assertIs(close["geometry_decision"]["need_more_observation"], False)
        self.assertEqual(close["geometry_v2"]["share"]["far_only"], 0.0)
        db, far = rows[0.5]
        info = far["geometry_v2"]
        self.assertEqual(info["label_counts"]["ok"], 1)
        self.assertIs(far["geometry_decision"]["need_more_observation"], True)
        self.assertEqual(far["geometry_decision"]["reasons"], ["far_only_geometry"])
        self.assertEqual(info["share"]["far_only"], 1.0)
        with np.load(db.root / info["artifact"]) as data:
            self.assertTrue(data["far_only"].all())
            self.assertTrue((data["near_hits"] == 0).all())

    def test_pose_refresh_moves_points_and_checks(self):
        db = self.database("refresh", MERGED)
        self.add(db, self.make_submap(900))
        old = set(db.visibility.points)
        pose = np.eye(4)
        pose[0, 3] = 0.1
        self.graph.poses[900] = pose
        db.refresh_poses(self.graph)
        new = set(db.visibility.points)
        self.assertEqual({(k[0] + 1, *k[1:]) for k in old}, new)
        self.assertEqual(sum(c for _, c in db.visibility.points.values()), 64)
        self.assertEqual(set(db.visibility.sums), new)
        self.assertEqual(db.visibility.sums[next(iter(new))][0], 1)

    def test_gating_leaves_semantics_unknown_on_new_space(self):
        gated = self.add(self.database("gated", MERGED), self.make_submap(1000))
        plain = self.add(self.database("plain", {"use_visibility": True, "aggregation": "share"}),
                         self.make_submap(1001))
        self.assertIsNone(gated["semantic_decision"]["need_more_observation"])
        self.assertEqual(gated["semantic_decision"]["reasons"], ["no_geometry_reliable_voxels"])
        self.assertEqual(plain["semantic_decision"]["reasons"], ["insufficient_semantic_evidence"])

    def test_missing_sensor_falls_back_without_crashing(self):
        db = VoxelObservationDatabaseV2(self.root / "nosensor", geometry_config=MERGED)
        self.dbs.append(db)
        row = self.add(db, self.make_submap(1100))
        self.assertEqual(row["geometry_v2"]["visibility"]["status"], "no_depth_for_frame")
        self.assertEqual(row["geometry_v2"]["consistency_sources"]["visibility"], 0)

    def test_gt_evaluation_end_to_end(self):
        import trimesh
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        from evaluate_gt import evaluate, load_gt_positions
        import open3d as o3d
        db = self.database("eval", MERGED)
        xs = .02 + .1 * (np.arange(64) % 8)
        poses = []
        for i, shift in enumerate(([0, 0, 0], [.1, 0, 0], [0, .1, 0])):
            pose = np.eye(4)
            pose[:3, 3] = shift
            poses.append(pose)
            self.add(db, self.make_submap(i, depth=1.10, xs=xs, pose=pose))
        # GT wall at z = 1.10: every mapped voxel (z = 1.02) is 8 cm off.
        mesh = trimesh.Trimesh(vertices=[[-5, -5, 1.10], [5, -5, 1.10], [5, 5, 1.10], [-5, 5, 1.10]],
                               faces=[[0, 1, 2], [0, 2, 3]])
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                            o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
        traj = self.root / "traj.txt"
        np.savetxt(traj, np.array([p.reshape(-1) for p in poses]))
        db.close()
        self.dbs.remove(db)
        result = evaluate("merged", db.root, scene, load_gt_positions(traj, "replica"), 0.02)
        self.assertEqual(result["frames"], 3)
        self.assertLess(result["ate_rmse_m"], 1e-6)
        self.assertEqual(result["voxels"]["share_wrong"], 1.0)
        self.assertAlmostEqual(result["voxels"]["error_median_m"], 0.08, places=3)
        self.assertEqual(result["bad_geometry_label"]["precision"], 1.0)
        self.assertEqual(result["bad_geometry_label"]["recall"], 1.0)

    def test_invalid_options_rejected(self):
        with self.assertRaises(ValueError):
            VoxelObservationDatabaseV2(self.root / "bad1", geometry_config={"aggregation": "mean"})
        with self.assertRaises(ValueError):
            VoxelObservationDatabaseV2(self.root / "bad2", geometry_config={"use_visibility": True},
                                       resume=True)


if __name__ == "__main__":
    unittest.main()
