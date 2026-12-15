"""Unit and protocol verification tests for the RoboDojo SageVLA_A2 XPolicyLab adapter."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBODOJO_POLICY_DIR = REPO_ROOT / "evaluation" / "RoboDojo" / "SageVLA_A2"
for entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from deploy.acone_sim.calibration import (  # noqa: E402
    DEFAULT_MOTOR_CLOSE,
    DEFAULT_MOTOR_OPEN,
    infer_gripper_mode,
    motor_state,
    simulation_targets,
)
from evaluation.RoboDojo.SageVLA_A2 import deploy as robodojo_deploy  # noqa: E402


class _MockClient:
    def __init__(self, chunk_size: int = 4):
        self.chunk_size = chunk_size
        self.calls: list[tuple[str, object]] = []

    def call(self, func_name: str, obs=None):
        self.calls.append((func_name, obs))
        if func_name == "get_action":
            return [{"step": i} for i in range(self.chunk_size)]
        if func_name == "get_action_batch":
            return [[{"env": env_idx, "step": i} for i in range(self.chunk_size)] for env_idx in obs]
        return None


class _MockSingleEnv:
    def __init__(self, total_steps: int = 7, image_key: str = "color"):
        self.total_steps = total_steps
        self.image_key = image_key
        self.step = 0

    def is_episode_end(self) -> bool:
        return self.step >= self.total_steps

    def get_obs(self) -> dict:
        frame = np.full((4, 4, 3), self.step, dtype=np.uint8)
        return {"vision": {"cam_head": {self.image_key: frame}}}

    def take_action(self, action: dict) -> None:
        self.step += 1


class _MockBatchEnv:
    def __init__(self):
        self.limits = {0: 2, 1: 6}
        self.steps = {0: 0, 1: 0}

    def get_running_env_idx_list(self) -> list[int]:
        return [idx for idx, s in self.steps.items() if s < self.limits[idx]]

    def is_episode_end(self) -> bool:
        return not self.get_running_env_idx_list()

    def get_obs_batch(self, env_idx_list: list[int]) -> list[dict]:
        out = []
        for idx in env_idx_list:
            frame = np.full((4, 4, 3), idx * 100 + self.steps[idx], dtype=np.uint8)
            out.append({"env_idx": idx, "vision": {"cam_head": {"color": frame}}})
        return out

    def take_action_batch(self, actions: list[dict], env_idx_list: list[int]) -> None:
        for idx in env_idx_list:
            self.steps[idx] += 1


class TestRoboDojoDeployClient(unittest.TestCase):
    def test_single_env_ctx_frames_continuity(self) -> None:
        env = _MockSingleEnv(total_steps=7, image_key="rgb")
        client = _MockClient(chunk_size=4)
        robodojo_deploy.eval_one_episode(env, client)

        updates = [obs for name, obs in client.calls if name == "update_obs"]
        self.assertEqual(len(updates), 2)
        # First chunk: observed at step 0, no prior ctx_frames.
        self.assertEqual(len(updates[0]["ctx_frames"]), 0)
        self.assertEqual(int(updates[0]["vision"]["cam_head"]["rgb"][0, 0, 0]), 0)
        # Second chunk: observed at step 4, carrying intermediate frames 1, 2, 3 (no duplicate frame 4).
        ctx_vals = [int(f[0, 0, 0]) for f in updates[1]["ctx_frames"]]
        self.assertEqual(ctx_vals, [1, 2, 3])
        self.assertEqual(int(updates[1]["vision"]["cam_head"]["rgb"][0, 0, 0]), 4)

    def test_batch_env_early_termination_and_ctx_frames(self) -> None:
        env = _MockBatchEnv()
        client = _MockClient(chunk_size=4)
        robodojo_deploy.eval_one_episode_batch(env, client)

        batch_updates = [obs_list for name, obs_list in client.calls if name == "update_obs_batch"]
        self.assertEqual(len(batch_updates), 2)
        self.assertEqual([o["env_idx"] for o in batch_updates[0]], [0, 1])
        # Env 0 finishes at step 2; second replan only updates env 1 with intermediate frames 101, 102, 103.
        self.assertEqual([o["env_idx"] for o in batch_updates[1]], [1])
        ctx_vals = [int(f[0, 0, 0]) for f in batch_updates[1][0]["ctx_frames"]]
        self.assertEqual(ctx_vals, [101, 102, 103])
        self.assertEqual(int(batch_updates[1][0]["vision"]["cam_head"]["color"][0, 0, 0]), 104)


class TestRoboDojoModelCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        robodojo = Path(os.environ.get("ROBODOJO_ROOT", REPO_ROOT.parent / "RoboDojo"))
        if not (robodojo / "XPolicyLab" / "model_template.py").is_file():
            raise unittest.SkipTest(f"RoboDojo checkout not found at {robodojo}")
        os.environ["ROBODOJO_ROOT"] = str(robodojo)
        from evaluation.RoboDojo.SageVLA_A2 import model as robodojo_model

        cls.m = robodojo_model

    def _dummy_instance(self, **cfg):
        inst = self.m.Model.__new__(self.m.Model)
        inst.cfg = cfg
        return inst

    def test_optional_bool_parsing(self) -> None:
        fn = self.m._as_optional_bool
        self.assertIsNone(fn(None))
        self.assertIsNone(fn("auto"))
        self.assertFalse(fn("false"))
        self.assertFalse(fn("0"))
        self.assertTrue(fn("true"))
        self.assertTrue(fn(True))

    def test_auto_resolution_for_acone_and_unified_robot(self) -> None:
        m_auto = self._dummy_instance(stats_key="auto", action_mode="auto", reasoning_mode="auto")

        # Zero-shot SageVLA-A2-base (stats.json has arx_acone)
        key_acone = m_auto._resolve_stats_key({"arx_acone": {}})
        self.assertEqual(key_acone, "arx_acone")
        self.assertEqual(m_auto._resolve_action_mode(Path("/nonexistent"), key_acone), "delta")
        self.assertEqual(
            m_auto._resolve_reasoning(key_acone),
            (("Memory", "Scene", "Subtask"), "action_first"),
        )

        # Fine-tuned SageVLA-A2-RoboDojo (stats.json has unified_robot)
        key_uni = m_auto._resolve_stats_key({"unified_robot": {}, "arx_acone": {}})
        self.assertEqual(key_uni, "unified_robot")
        self.assertEqual(m_auto._resolve_action_mode(Path("/nonexistent"), key_uni), "abs")
        self.assertEqual(m_auto._resolve_reasoning(key_uni), ((), "action_first"))

    def test_acone_native_embodiment_no_arm_swap(self) -> None:
        from evaluation.RoboDojo.acone_embodiment.overlay import ACONE_ACTION_DIM_INFO

        # On native arx_acone in RoboDojo, left_arm is physical left and right_arm is physical right -> no swap.
        obs = {
            "state": {
                "left_arm_joint_state": np.array([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6], dtype=np.float32),
                "left_ee_joint_state": np.array([1.0], dtype=np.float32),
                "right_arm_joint_state": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32),
                "right_ee_joint_state": np.array([0.046], dtype=np.float32),
            }
        }
        sim_state = np.asarray(
            self.m.pack_robot_state(obs, "joint", ACONE_ACTION_DIM_INFO, source_type="obs"),
            dtype=np.float32,
        )
        mode = infer_gripper_mode("auto", np.array([-2.3, -2.1], dtype=np.float32))
        self.assertEqual(mode, "binary")
        policy_qpos = motor_state(
            sim_state,
            mode=mode,
            motor_open=DEFAULT_MOTOR_OPEN,
            motor_close=self.m.ROBODOJO_DEFAULT_GRIPPER_CLOSE,
        )
        self.assertAlmostEqual(self.m.ROBODOJO_DEFAULT_GRIPPER_CLOSE, -1.8, places=5)
        self.assertAlmostEqual(float(policy_qpos[6]), -3.4, places=5)
        self.assertAlmostEqual(float(policy_qpos[13]), 0.046 * -3.4, places=5)

        pred = np.tile(policy_qpos, (2, 1))
        pred[:, 6] = -1.85  # <= -1.8 stays open (1.0)
        pred[:, 13] = -1.70  # > -1.8 closes (0.0)
        sim_targets = simulation_targets(
            pred,
            mode=mode,
            motor_open=DEFAULT_MOTOR_OPEN,
            motor_close=self.m.ROBODOJO_DEFAULT_GRIPPER_CLOSE,
        )
        unpacked = self.m.unpack_robot_state(sim_targets, "joint", ACONE_ACTION_DIM_INFO, source_type="obs")
        np.testing.assert_allclose(unpacked[0]["left_ee_joint_state"], [1.0])
        np.testing.assert_allclose(unpacked[0]["right_ee_joint_state"], [0.0])

    def test_acone_gripper_and_arm_swap_roundtrip_on_arx_x5(self) -> None:
        dim_info = self.m.get_robot_action_dim_info("arx_x5")
        # RoboDojo "left" = image-right = real ACOne right arm (holding cup at 0.046 opening);
        # RoboDojo "right" = image-left = real ACOne left arm (fully open at 1.0).
        obs = {
            "state": {
                "left_arm_joint_state": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32),
                "left_ee_joint_state": np.array([0.046], dtype=np.float32),
                "right_arm_joint_state": np.array([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6], dtype=np.float32),
                "right_ee_joint_state": np.array([1.0], dtype=np.float32),
            }
        }
        sim_state = np.asarray(
            self.m.pack_robot_state(obs, "joint", dim_info, source_type="obs"),
            dtype=np.float32,
        )
        swapped = sim_state[self.m.ARM_SWAP]
        mode = infer_gripper_mode("auto", np.array([-2.3, -2.1], dtype=np.float32))
        self.assertEqual(mode, "binary")

        policy_qpos = motor_state(
            swapped,
            mode=mode,
            motor_open=DEFAULT_MOTOR_OPEN,
            motor_close=DEFAULT_MOTOR_CLOSE,
        )
        # Policy left gripper = 1.0 * -3.4 = -3.4; policy right gripper = 0.046 * -3.4 = -0.1564.
        self.assertAlmostEqual(float(policy_qpos[6]), -3.4, places=5)
        self.assertAlmostEqual(float(policy_qpos[13]), 0.046 * -3.4, places=5)

        # Policy outputs idle spring-rest -1.85 on left arm (<= -1.5 -> stays 1.0 open)
        # and grasping -0.20 on right arm (> -1.5 -> closes to 0.0).
        pred = np.tile(policy_qpos, (2, 1))
        pred[:, 6] = -1.85
        pred[:, 13] = -0.20

        sim_targets = simulation_targets(
            pred,
            mode=mode,
            motor_open=DEFAULT_MOTOR_OPEN,
            motor_close=DEFAULT_MOTOR_CLOSE,
        )
        self.assertTrue(np.all(sim_targets[:, 6] == 1.0))
        self.assertTrue(np.all(sim_targets[:, 13] == 0.0))

        # Swap arms back to RoboDojo ordering: RoboDojo "left" (real right) closes to 0.0,
        # RoboDojo "right" (real left) stays open at 1.0.
        robodojo_actions = sim_targets[:, self.m.ARM_SWAP]
        unpacked = self.m.unpack_robot_state(robodojo_actions, "joint", dim_info, source_type="obs")
        self.assertEqual(len(unpacked), 2)
        np.testing.assert_allclose(unpacked[0]["left_ee_joint_state"], [0.0])
        np.testing.assert_allclose(unpacked[0]["right_ee_joint_state"], [1.0])
        np.testing.assert_allclose(unpacked[0]["left_arm_joint_state"], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        np.testing.assert_allclose(unpacked[0]["right_arm_joint_state"], [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6])

    def test_encoded_image_decoding(self) -> None:
        from XPolicyLab.utils.process_data import encode_image_bit

        rgb = np.zeros((16, 24, 3), dtype=np.uint8)
        rgb[:, :, 0] = 220
        rgb[:, :, 2] = 30
        encoded = encode_image_bit(rgb)

        decoded_bytes = self.m._hwc_uint8(encoded)
        decoded_arr = self.m._hwc_uint8(np.frombuffer(encoded, dtype=np.uint8))
        self.assertEqual(decoded_bytes.shape, (16, 24, 3))
        self.assertEqual(decoded_arr.shape, (16, 24, 3))
        # Red channel stays dominant (no RGB<->BGR flip).
        self.assertGreater(int(decoded_bytes[8, 12, 0]), 180)
        self.assertLess(int(decoded_bytes[8, 12, 2]), 80)


if __name__ == "__main__":
    unittest.main()
