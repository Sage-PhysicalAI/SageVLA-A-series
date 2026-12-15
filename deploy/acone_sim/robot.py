"""SimACOne: Drop-in robot backend connecting SageVLA-A2 deployment/evaluation to RoboTwin."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from multiprocessing import Pipe
from pathlib import Path

import numpy as np

from .calibration import (
    DEFAULT_MOTOR_CLOSE,
    DEFAULT_MOTOR_OPEN,
    VIEWS,
    infer_gripper_mode,
    motor_state,
    simulation_targets,
)
from .staging import (
    PACKAGE_ROOT,
    ensure_vulkan_icd,
    get_task_default_instruction,
    list_tasks,
    resolve_robotwin_root,
    resolve_sim_python,
)

FRAME_SHAPE = (480, 640, 3)


class SimSession:
    """Parent-side IPC client managing one persistent ``sim_worker.py`` subprocess."""

    def __init__(self, *, robotwin_root: str | Path | None = None, sim_python: str | Path | None = None):
        self.robotwin_root = resolve_robotwin_root(robotwin_root)
        self.sim_python = resolve_sim_python(sim_python)
        self._conn = None
        self._proc = None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        parent, child = Pipe(duplex=True)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["PATH"] = str(self.sim_python.parent) + os.pathsep + env.get("PATH", "")
        if (self.sim_python.parent.parent / "conda-meta").exists():
            env["CONDA_PREFIX"] = str(self.sim_python.parent.parent)
        ensure_vulkan_icd(env)

        worker_script = PACKAGE_ROOT / "sim_worker.py"
        cmd = [str(self.sim_python), "-B", "-u", str(worker_script), str(child.fileno())]
        self._proc = subprocess.Popen(
            cmd,
            pass_fds=(child.fileno(),),
            cwd=str(self.robotwin_root),
            env=env,
        )
        child.close()
        self._conn = parent

    def _recv_response(self) -> tuple[dict, dict | None]:
        assert self._conn is not None
        try:
            info = json.loads(self._conn.recv_bytes().decode("utf-8"))
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            rc = self._proc.poll() if self._proc else None
            raise RuntimeError(
                f"RoboTwin simulator subprocess exited unexpectedly (returncode={rc}). "
                f"Check simulator traceback above and verify --sim-python ({self.sim_python})."
            ) from exc

        if not info.get("ok", False):
            tb = info.get("traceback", "")
            raise RuntimeError(f"RoboTwin simulator error: {info.get('error')}\n{tb}".rstrip())

        if info.get("result") != "running":
            return info, None

        state = np.frombuffer(self._conn.recv_bytes(), dtype="<f4").copy()
        images = {
            view: np.frombuffer(self._conn.recv_bytes(), dtype=np.uint8).reshape(FRAME_SHAPE).copy()
            for view in VIEWS
        }
        return info, {"step": info["step"], "step_lim": info["step_lim"], "state": state, "images": images}

    def check(self) -> dict:
        self.start()
        self._conn.send_bytes(json.dumps({"cmd": "check", "robotwin": str(self.robotwin_root)}).encode("utf-8"))
        info, _ = self._recv_response()
        return info

    def reset(
        self,
        task: str,
        *,
        seed: int = 0,
        renderer: str = "raster",
        steps: int | None = None,
        auto_skip_unstable: bool = True,
    ) -> tuple[dict, dict | None]:
        self.start()
        payload = {
            "cmd": "reset",
            "robotwin": str(self.robotwin_root),
            "task": task,
            "seed": int(seed),
            "renderer": renderer,
            "steps": steps,
            "auto_skip_unstable": auto_skip_unstable,
        }
        self._conn.send_bytes(json.dumps(payload).encode("utf-8"))
        return self._recv_response()

    def step(self, sim_target_14d: np.ndarray) -> tuple[dict, dict | None]:
        assert self._conn is not None
        self._conn.send_bytes(b'{"cmd":"step"}')
        self._conn.send_bytes(np.asarray(sim_target_14d, dtype="<f4").tobytes())
        return self._recv_response()

    def close(self) -> None:
        conn, proc = self._conn, self._proc
        self._conn, self._proc = None, None
        if conn is not None:
            try:
                conn.send_bytes(b'{"cmd":"close"}')
                conn.recv_bytes()
            except Exception:  # noqa: BLE001
                pass
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        if proc is not None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def __enter__(self) -> SimSession:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class SimACOne:
    """ARX-ACONE in RoboTwin SAPIEN simulation, matching ``deploy/infer_sagevla_a2.py``'s ``ACOne`` interface."""

    robot_type = "arx_acone"
    config_path = None
    raw_image_keys = ("images.rgb.head", "images.rgb.hand_left", "images.rgb.hand_right")
    home_left = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.4]
    home_right = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.4]
    realtime = False
    handles_rate_limit = True

    def __init__(
        self,
        *,
        sim_task: str,
        robotwin_root: str | Path | None = None,
        sim_python: str | Path | None = None,
        seed: int = 0,
        steps: int | None = None,
        renderer: str = "raster",
        gripper_mode: str = "auto",
        gripper_open: float = DEFAULT_MOTOR_OPEN,
        gripper_close: float = DEFAULT_MOTOR_CLOSE,
        video_path: str | Path | None = None,
        fps: int = 30,
        auto_skip_unstable: bool = True,
    ):
        valid_tasks = list_tasks()
        if sim_task not in valid_tasks:
            raise ValueError(f"Unknown --sim-task {sim_task!r}. Choose from {len(valid_tasks)} tasks in list-tasks.")
        self.sim_task = sim_task
        self.seed = int(seed)
        self.steps = steps
        self.renderer = renderer
        self.requested_gripper_mode = gripper_mode
        self.gripper_mode = "binary" if gripper_mode == "auto" else gripper_mode
        self.gripper_open = float(gripper_open)
        self.gripper_close = float(gripper_close)
        self.video_path = Path(video_path) if video_path is not None else None
        self.fps = fps
        self.auto_skip_unstable = auto_skip_unstable

        self.session = SimSession(robotwin_root=robotwin_root, sim_python=sim_python)
        self._obs: dict | None = None
        self._last_stepped_head: np.ndarray | None = None
        self.episode_info: dict = {}
        self.episode_index = 0
        self._frames: list[np.ndarray] = []
        self._warmed_up = False
        self._update_home_pose()

    def _update_home_pose(self) -> None:
        open_val = 1.0 if self.gripper_mode == "normalized" else self.gripper_open
        self.home_left = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, open_val]
        self.home_right = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, open_val]

    def configure_from_action_stats(self, action_stat: dict) -> str:
        """Auto-detect whether the loaded checkpoint predicts motor grippers [-3.4, 0] or normalized [0, 1]."""
        mean_vec = np.asarray(action_stat["mean"], dtype=np.float32)
        gripper_mean = mean_vec[[6, 13]] if mean_vec.shape[0] >= 14 else None
        resolved = infer_gripper_mode(self.requested_gripper_mode, gripper_mean)
        self.gripper_mode = resolved
        self._update_home_pose()
        extra = f", threshold={self.gripper_close}, state_scale={self.gripper_open}" if resolved == "binary" else ""
        logging.info("SimACOne gripper mapping: %s (requested=%s%s)", self.gripper_mode, self.requested_gripper_mode, extra)
        return resolved

    def default_instruction(self) -> str:
        return get_task_default_instruction(self.sim_task, self.session.robotwin_root)

    def ensure_ready(self) -> dict:
        """Ensure a valid initial observation is loaded (used during policy warmup before the first episode reset)."""
        if self._obs is None:
            info, obs = self.session.reset(
                self.sim_task,
                seed=self.seed,
                renderer=self.renderer,
                steps=self.steps,
                auto_skip_unstable=self.auto_skip_unstable,
            )
            self.episode_info = info
            self._obs = obs
            self._warmed_up = True
        return self.get_observation()

    @property
    def episode_done(self) -> bool:
        return self._obs is None and self.episode_info.get("result") in ("success", "failure", "truncated")

    def reset(self, *, seed: int | None = None, sim_task: str | None = None) -> None:
        if sim_task is not None:
            if sim_task not in list_tasks():
                raise ValueError(f"Unknown RoboTwin task: {sim_task!r}")
            self.sim_task = sim_task
        if seed is not None:
            self.seed = int(seed)

        # Reuse the untouched warmup reset for episode 1 so we don't pay scene construction twice!
        if self._warmed_up and self._obs is not None and self._obs.get("step", 0) == 0 and seed is None and sim_task is None:
            self._warmed_up = False
        else:
            self._warmed_up = False
            info, obs = self.session.reset(
                self.sim_task,
                seed=self.seed,
                renderer=self.renderer,
                steps=self.steps,
                auto_skip_unstable=self.auto_skip_unstable,
            )
            self.episode_info = info
            self._obs = obs
            self.seed = int(info.get("seed", self.seed))

        self.episode_index += 1
        self._frames = []
        if self._obs is not None and self.video_path is not None:
            self._frames.append(self._obs["images"]["head"].copy())

    def get_observation(self) -> dict:
        if self._obs is None:
            return self.ensure_ready()
        return {
            "qpos": motor_state(
                self._obs["state"],
                mode=self.gripper_mode,
                motor_open=self.gripper_open,
                motor_close=self.gripper_close,
            ),
            "images": self._obs["images"],
            "step": self._obs["step"],
            "step_lim": self._obs["step_lim"],
        }

    def grab_head_frame(self) -> np.ndarray | None:
        return self._last_stepped_head

    def step(self, action: np.ndarray) -> None:
        if self._obs is None:
            return
        # Save pre-step head frame so HistoryBuffer records frame t for action step t (exact training alignment).
        self._last_stepped_head = self._obs["images"]["head"]
        sim_target = simulation_targets(
            np.asarray(action, dtype=np.float32)[None],
            mode=self.gripper_mode,
            motor_open=self.gripper_open,
            motor_close=self.gripper_close,
        )[0]
        info, next_obs = self.session.step(sim_target)
        self.episode_info = info
        self._obs = next_obs
        if next_obs is not None and self.video_path is not None:
            self._frames.append(next_obs["images"]["head"].copy())

    def finalize_episode_video(self, *, total_episodes: int = 1) -> Path | None:
        if self.video_path is None or not self._frames:
            return None
        import imageio.v2 as imageio

        result = self.episode_info.get("result", "done")
        if self.video_path.suffix.lower() == ".mp4" and total_episodes == 1 and self.episode_index == 1:
            out = self.video_path
        elif self.video_path.suffix.lower() == ".mp4":
            out = self.video_path.with_name(
                f"{self.video_path.stem}_ep{self.episode_index:02d}_{result}_seed{self.seed}.mp4"
            )
        else:
            out = self.video_path / f"{result}_{self.episode_index}.mp4"

        out.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(str(out), fps=self.fps) as writer:
            for frame in self._frames:
                writer.append_data(frame)
        self._frames = []
        return out

    def close(self) -> None:
        self.session.close()
