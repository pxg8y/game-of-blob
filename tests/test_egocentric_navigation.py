"""Unit tests for egocentric reference frame navigation, sensor transformation, and kinematics."""

import math
import unittest
import numpy as np

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.entities import Blob, FoodItem, Genes
from blob_sim.neural import BlobBrain, INPUT_DIM, OUTPUT_DIM
from blob_sim.spatial import (
    apply_kinematics_and_metabolism_batch_numba,
    transform_observations_to_egocentric_numba,
)
from blob_sim.world import SimulationWorld


class TestEgocentricNavigation(unittest.TestCase):
    """Test suite for egocentric reference frame navigation and differential drive kinematics."""

    def test_rotational_invariance(self) -> None:
        """
        Rotationsinvarianz-Test:
        Platziere einen Blob nacheinander mit heading in [0.0, pi/2, pi, -pi/2].
        Platziere ein Futterstueck relativ vor/rechts vom Blob.
        Pruefe, dass obs_batch[0, 0] (> 0) und obs_batch[0, 1] (> 0) in allen 4 Richtungen übereinstimmen.
        """
        headings = [0.0, math.pi / 2.0, math.pi, -math.pi / 2.0]
        results = []

        bx, by = 1200.0, 1200.0
        net_cfg = NetworkConfig(depth=2, width=24)
        for hd in headings:
            cfg = WorldConfig(initial_blobs=0)
            world = SimulationWorld(world_cfg=cfg, seed=123)
            world.obstacles.clear()
            world._rebuild_obstacle_arrays()
            world.foods.clear()

            brain = BlobBrain(config=net_cfg, rng=np.random.default_rng(123))
            blob = Blob(
                blob_id=1,
                x=bx,
                y=by,
                brain=brain,
                genes=Genes(),
            )
            blob.heading = float(hd)
            world.blobs = [blob]
            world._register_blob(blob)
            world._sync_static_blob_kin_arrays(world.blobs)

            fx = bx + 100.0 * math.cos(hd) - 50.0 * math.sin(hd)
            fy = by + 100.0 * math.sin(hd) + 50.0 * math.cos(hd)
            world.foods.append(FoodItem(id=1, x=fx, y=fy, nutrition=1.0))
            world._sync_food_arrays()

            (
                food_vecs,
                peer_vecs,
                min_p_idxs,
                _min_p_dists,
                soil_dx,
                soil_dy,
                soil_fert,
                feeler_vecs,
            ) = world._compute_spatial_perception([blob])

            obs_batch, _ = world._prepare_step_observations(
                [blob],
                food_vecs,
                peer_vecs,
                min_p_idxs,
                soil_dx,
                soil_dy,
                soil_fert,
                feeler_vecs,
                tod=0.2,
                repro_target=2.0,
                dt=1,
            )

            ego_fx = float(obs_batch[0, 0])
            ego_fy = float(obs_batch[0, 1])
            self.assertGreater(ego_fx, 0.0, f"Forward food vector must be positive, got {ego_fx}")
            self.assertGreater(ego_fy, 0.0, f"Lateral food vector must be positive, got {ego_fy}")
            results.append((ego_fx, ego_fy))

        ref_fx, ref_fy = results[0]
        for idx, (efx, efy) in enumerate(results[1:], start=1):
            np.testing.assert_allclose(
                efx, ref_fx, atol=1e-5,
                err_msg=f"Forward food component mismatch at heading index {idx}: {efx} vs {ref_fx}"
            )
            np.testing.assert_allclose(
                efy, ref_fy, atol=1e-5,
                err_msg=f"Lateral food component mismatch at heading index {idx}: {efy} vs {ref_fy}"
            )

    def test_raw_transform_observations_isolated(self) -> None:
        """Test isolated execution of transform_observations_to_egocentric_numba on the 21-input tensor."""
        obs = np.zeros((1, INPUT_DIM), dtype=np.float32)
        # 3 unrotated world spatial vector pairs rotated by transform_observations_to_egocentric_numba:
        # (0, 1): Food (100, 50)
        # (3, 4): Peer (0, 80)
        # (14, 15): Spatial memory (10, -20)
        obs[0, 0], obs[0, 1] = 100.0, 50.0
        obs[0, 3], obs[0, 4] = 0.0, 80.0
        obs[0, 14], obs[0, 15] = 10.0, -20.0

        hd = np.array([math.pi / 2.0], dtype=np.float32)
        transform_observations_to_egocentric_numba(obs, hd)

        # At theta = pi/2: forward = dy, right = -dx
        np.testing.assert_allclose(obs[0, 0], 50.0, atol=1e-5)
        np.testing.assert_allclose(obs[0, 1], -100.0, atol=1e-5)
        np.testing.assert_allclose(obs[0, 3], 80.0, atol=1e-5)
        np.testing.assert_allclose(obs[0, 4], 0.0, atol=1e-5)
        np.testing.assert_allclose(obs[0, 14], -20.0, atol=1e-5)
        np.testing.assert_allclose(obs[0, 15], -10.0, atol=1e-5)

    def test_differential_drive_thrust_and_yaw_kinematics(self) -> None:
        """Verify forward thrust propels along heading and yaw rotates heading across angles."""
        n = 2
        xs = np.array([1000.0, 1000.0], dtype=np.float64)
        ys = np.array([1000.0, 1000.0], dtype=np.float64)
        vxs = np.zeros(n, dtype=np.float64)
        vys = np.zeros(n, dtype=np.float64)
        headings = np.array([0.0, math.pi / 2.0], dtype=np.float32)
        energies = np.array([80.0, 80.0], dtype=np.float32)
        in_swamps = np.zeros(n, dtype=np.bool_)
        max_speeds = np.full(n, 4.2, dtype=np.float32)
        body_radii = np.full(n, 7.5, dtype=np.float32)
        basal_costs = np.full(n, 0.01, dtype=np.float32)
        actions = np.zeros((n, OUTPUT_DIM), dtype=np.float32)
        actions[0, 0] = 1.0  # Pure forward thrust at heading=0 (+x)
        actions[1, 0] = 1.0  # Pure forward thrust at heading=pi/2 (+y)
        actions[1, 1] = 0.8  # Positive yaw rotation

        empty_f32 = np.empty(0, dtype=np.float32)
        hit_rocks = np.zeros(n, dtype=np.uint8)
        speed_norms = np.zeros(n, dtype=np.float32)

        apply_kinematics_and_metabolism_batch_numba(
            xs, ys, vxs, vys, headings, energies, in_swamps,
            max_speeds, body_radii, basal_costs, actions,
            empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
            empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
            8000.0, 6000.0, 600.0, 1.0, 1.0, False, hit_rocks, speed_norms,
        )

        self.assertGreater(xs[0], 1001.0)
        self.assertAlmostEqual(float(ys[0]), 1000.0, places=4)
        self.assertGreater(ys[1], 1001.0)
        self.assertGreater(float(headings[1]), math.pi / 2.0)
        self.assertLess(float(energies[0]), 80.0)
        self.assertLess(float(energies[1]), 80.0)

    def test_trained_food_steering_approaches_target(self) -> None:
        """
        Verify a Blob whose controller couples food forward (ch 0) -> thrust (out 0)
        and food right (ch 1) -> yaw (out 1) steers toward a lateral-ahead food item.
        """
        cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0)
        world = SimulationWorld(world_cfg=cfg, seed=42)
        world.obstacles.clear()
        world._rebuild_obstacle_arrays()
        world.foods.clear()

        bx, by = 2000.0, 1800.0
        net_cfg = NetworkConfig(depth=1, width=8, activation="tanh")
        brain = BlobBrain(config=net_cfg, rng=np.random.default_rng(123))
        # Wire clean feedforward steering reflex on a linear-active path:
        # obs[0] (food forward) -> hidden[0] -> out[0] (thrust)
        # obs[1] (food right)   -> hidden[1] -> out[1] (yaw)
        brain.weights[0].fill(0.0)
        brain.biases[0].fill(0.0)
        brain.weights[1].fill(0.0)
        brain.biases[1].fill(0.0)
        brain.weights[0][0, 0] = 2.0
        brain.weights[0][1, 1] = 2.0
        brain.weights[1][0, 0] = 2.5
        brain.weights[1][1, 1] = 2.5

        blob = Blob(blob_id=1, x=bx, y=by, brain=brain, genes=Genes())
        blob.heading = 0.0
        world.blobs = [blob]
        world._register_blob(blob)
        world._sync_static_blob_kin_arrays(world.blobs)

        fx, fy = bx + 90.0, by + 45.0
        world.foods.append(FoodItem(id=1, x=fx, y=fy, nutrition=1.0))
        world._sync_food_arrays()

        init_dist = math.hypot(blob.x - fx, blob.y - fy)
        for _ in range(25):
            world.step(1)

        final_dist = math.hypot(blob.x - fx, blob.y - fy)
        self.assertGreater(
            init_dist - final_dist,
            init_dist * 0.35,
            f"Food steering failed to approach target: init={init_dist:.2f}, final={final_dist:.2f}",
        )


if __name__ == "__main__":
    unittest.main()
