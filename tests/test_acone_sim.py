"""Unit and live simulator integration tests for the zero-copy ARX-ACONE RoboTwin bridge."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from deploy.acone_sim import (  # noqa: E402
    SimACOne,
    ensure_qwen3_5_patch,
    infer_gripper_mode,
    list_tasks,
    motor_state,
    resolve_robotwin_root,
    simulation_targets,
    stage_acone_embodiment,
    validate_acone_assets,
)


class CalibrationAndStagingTests(unittest.TestCase):
    def test_motor_and_simulation_mappings(self):
        q = np.zeros(14, dtype=np.float64)
        q[[6, 13]] = [1.0, 0.5]

        # Default 'binary' mapping: g > -1.5 -> 0.0 (closed), g <= -1.5 -> 1.0 (open);
        # state maps real physical finger travel linearly via measured_s * -3.4
        q_bin = np.zeros(14, dtype=np.float64)
        q_bin[[6, 13]] = [1.0, 0.045]
        bin_motor = motor_state(q_bin, mode="binary")
        np.testing.assert_allclose(bin_motor[[6, 13]], [-3.4, 0.045 * -3.4], atol=1e-6)
        bin_cmds = np.zeros((3, 14), dtype=np.float32)
        bin_cmds[:, 6] = [-1.85, -1.50, -1.49]
        np.testing.assert_allclose(simulation_targets(bin_cmds, "binary")[:, 6], [1.0, 1.0, 0.0], atol=1e-6)

        # Continuous linear mapping
        motor = motor_state(q, mode="linear")
        np.testing.assert_allclose(motor[[6, 13]], [-3.4, -1.7])
        np.testing.assert_allclose(simulation_targets(motor[None], "linear")[0], q)

        # Normalized [0, 1] pass-through for simulator-native checkpoints
        norm_q = motor_state(q, mode="normalized")
        np.testing.assert_allclose(norm_q[[6, 13]], [1.0, 0.5])
        np.testing.assert_allclose(simulation_targets(norm_q[None], "normalized")[0], q)

        with self.assertRaises(ValueError):
            simulation_targets(np.full((1, 14), np.nan), "linear")

    def test_auto_gripper_mode_detection(self):
        self.assertEqual(infer_gripper_mode("auto", [-2.3, -2.4]), "binary")
        self.assertEqual(infer_gripper_mode("auto", [0.45, 0.52]), "normalized")
        self.assertEqual(infer_gripper_mode("linear", [0.5, 0.5]), "linear")

    def test_staging_isolated_in_temp_cache(self):
        self.assertEqual(len(list_tasks()), 50)
        self.assertGreaterEqual(validate_acone_assets(), 10)
        with tempfile.TemporaryDirectory() as tmp_cache:
            staged = stage_acone_embodiment(Path(tmp_cache))
            self.assertTrue((staged / "acone.urdf").is_file())
            self.assertTrue((staged / "curobo_left.yml").is_file())
            self.assertTrue((staged / "curobo_right.yml").is_file())


class OfficialDeployPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["HF_HUB_OFFLINE"] = "1"
        cls.replacement = ensure_qwen3_5_patch(REPO_ROOT)
        import deploy.infer_sagevla_a2 as deploy_entry
        from lerobot.policies.sagevla_a2 import SageVLAA2Config

        cls.deploy = deploy_entry
        cls.cfg = SageVLAA2Config()

    def test_qwen_patch_and_schema_pipeline(self):
        d = self.deploy
        self.assertIn("acone_sim", d.ROBOTS)
        qwen_mod = sys.modules["transformers.models.qwen3_5.modeling_qwen3_5"]
        self.assertEqual(Path(qwen_mod.__file__).resolve(), self.replacement)
        self.assertNotIn("rclpy", sys.modules)

        schema = d.get_schema("arx_acone")
        self.assertEqual(schema.action_mask.tolist(), ([True] * 6 + [False]) * 2)

        q = np.arange(14, dtype=np.float32) * 0.01
        q[[6, 13]] = [1.0, 0.5]
        obs_qpos = motor_state(q, mode="linear")
        raw_stats = {
            name: {"mean": [0.0] * dim, "std": [1.0] * dim}
            for key in (d.ACTION, d.OBS_STATE)
            for name, dim in zip(schema.feature_mapping[key], [6, 1, 6, 1], strict=True)
        }
        state_stat = d.composed_stats(raw_stats, schema.feature_mapping[d.OBS_STATE])
        resize = d.ResizeImagesToLongSideFn(long_side=self.cfg.image_resize_long_side, mapping=schema.image_mapping)
        transforms = d.compose([
            resize,
            d.RemapImageKeyTransformFn(mapping=schema.image_mapping),
            d.NormalizeTransformFn(selected_keys=[d.OBS_STATE], mode="mean_std", norm_stats={d.OBS_STATE: state_stat}),
        ])
        reorder = d.ReorderStateActionTransform(state_reorder=schema.state_reorder)
        sample = {
            key: d.to_chw_float(np.full((48, 64, 3), i * 50, dtype=np.uint8))
            for i, key in enumerate(SimACOne.raw_image_keys, 1)
        }
        sample[d.OBS_STATE] = d.torch.from_numpy(obs_qpos)
        sample = transforms(sample)
        sample[d.OBS_STATE] = d.F.pad(sample[d.OBS_STATE], (0, self.cfg.max_state_dim - 14))
        sample = reorder(sample)
        self.assertEqual(tuple(sample[d.OBS_STATE].shape), (32,))
        np.testing.assert_allclose(sample[d.OBS_STATE][[6, 7, 14, 15]].numpy(), [0.0, -3.4, 0.0, -1.7], atol=1e-4)

        generate, order = d.resolve_reasoning_config(
            SimpleNamespace(reasoning_mode="text", generate=None, inference_order=None)
        )
        self.assertEqual(generate, ("Memory", "Scene", "Subtask"))
        self.assertEqual(order, "action_first")

    def test_deploy_cli_help(self):
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "deploy" / "infer_sagevla_a2.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("acone_sim", res.stdout)
        self.assertIn("--sim-task", res.stdout)
        self.assertIn("--robot-type", res.stdout)


def _has_local_robotwin() -> bool:
    try:
        resolve_robotwin_root()
        return True
    except FileNotFoundError:
        return False


@unittest.skipUnless(_has_local_robotwin(), "Local RoboTwin checkout not found; skipping live SAPIEN test")
class LiveSimACOneIntegrationTests(unittest.TestCase):
    def test_multi_episode_and_task_switch_with_video(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "demo.mp4"
            robot = SimACOne(sim_task="click_bell", seed=0, steps=5, video_path=video_path)
            try:
                robot.configure_from_action_stats({"mean": np.array([0.0] * 6 + [-1.7] + [0.0] * 6 + [-1.7])})
                warmup_obs = robot.get_observation()
                self.assertEqual(warmup_obs["qpos"].shape, (14,))
                self.assertLess(warmup_obs["qpos"][6], -3.0)

                robot.reset()
                while not robot.episode_done:
                    obs = robot.get_observation()
                    head_before = obs["images"]["head"]
                    robot.step(obs["qpos"])
                    # Verify grab_head_frame returns the pre-step frame for exact HistoryBuffer alignment.
                    self.assertIs(robot.grab_head_frame(), head_before)

                self.assertEqual(robot.episode_info["result"], "truncated")
                saved = robot.finalize_episode_video(total_episodes=1)
                self.assertIsNotNone(saved)
                self.assertTrue(saved.is_file() and saved.stat().st_size > 1000)

                # Switch to another RoboTwin task inside the same persistent worker process!
                robot.video_path = None
                robot.reset(seed=0, sim_task="stack_bowls_two")
                obs2 = robot.get_observation()
                self.assertEqual(obs2["images"]["head"].shape, (480, 640, 3))
            finally:
                robot.close()


if __name__ == "__main__":
    unittest.main()
