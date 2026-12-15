"""ACOne digital-twin embodiment and gym-style Environment wrapper for RoboTwin."""

from __future__ import annotations

import os
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as Options

import numpy as np

from ..staging import OVERLAY_CONFIG_DIR, list_tasks, load_yaml, resolve_robotwin_root, stage_acone_embodiment
from .controller import execute_action


@contextmanager
def chdir(directory: Path):
    previous = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)


def _hands(robot):
    for name in ("left", "right"):
        joints = tuple(item[0] for item in getattr(robot, name + "_gripper"))
        if len(joints) != 2:
            raise ValueError(f"{name} gripper requires two sliding joints")
        yield name, getattr(robot, name + "_entity"), joints


def _configure_cameras(env, settings) -> None:
    if not env.cameras.collect_wrist_camera:
        return
    for side in ("left", "right"):
        cam = getattr(env.cameras, side + "_camera")
        near = settings.near_m
        if not (0.0 < near < cam.far):
            raise ValueError("Invalid wrist clipping plane")
        if not settings.fit or list(settings.size_px) != [cam.width, cam.height]:
            cam.set_near(near)
            continue
        fx, fy, cx, cy = getattr(settings, side + "_px")
        cam.set_perspective_parameters(near, cam.far, fx, fy, cx, cy, settings.skew_px)


def _setup_grippers(robot, scene, cfg, *, eval_drives: bool) -> None:
    for _, body, joints in _hands(robot):
        for joint in joints:
            for collider in joint.child_link.get_collision_shapes():
                collider.set_physical_material(
                    scene.create_physical_material(
                        cfg.static_friction,
                        cfg.dynamic_friction,
                        collider.physical_material.restitution,
                    )
                )
            if eval_drives:
                joint.set_drive_properties(
                    cfg.eval_stiffness_n_m,
                    cfg.eval_damping_ns_m,
                    force_limit=cfg.eval_force_limit_n,
                )
        a, b = joints
        weights = list(cfg.tendon_coefficients)
        body.create_fixed_tendon(
            [a.parent_link, b.child_link, a.child_link],
            weights,
            weights,
            stiffness=cfg.tendon_stiffness_n_m,
            rest_length=cfg.tendon_rest_m,
        )


def _apply_lighting(env, settings) -> None:
    env.scene.set_ambient_light(list(settings.ambient_rgb))
    for lamps, rgb in (
        (env.direction_light_lst, settings.directional_rgb),
        (env.point_light_lst, settings.point_rgb),
    ):
        for light in lamps:
            light.set_color(list(rgb))


def read_state(env, observation) -> np.ndarray:
    """Expose physical arm + finger travel feedback in RoboTwin's observation dict and flat 14D state vector."""
    state = np.empty((2, 7), dtype=np.float64)
    fields = observation["joint_action"]
    for row, (name, body, pair) in zip(state, _hands(env.robot), strict=True):
        row[:6] = getattr(env.robot, f"get_{name}_arm_real_jointState")()[:6]
        joints = body.get_active_joints()
        positions = body.get_qpos()
        low, high = getattr(env.robot, name + "_gripper_scale")
        travel = np.mean([positions[joints.index(j)] for j in pair])
        row[6] = np.clip((travel - low) / (high - low), 0.0, 1.0)
        fields[name + "_arm"] = row[:6].tolist()
        fields[name + "_gripper"] = float(row[6])
        if observation.get("endpose"):
            observation["endpose"][name + "_gripper"] = float(row[6])
    fields["vector"] = state.ravel()
    return fields["vector"]


class Embodiment:
    read_state = staticmethod(read_state)

    def __init__(self, directory, options):
        physics = load_yaml(Path(directory) / "physics.yml")
        self.finger = Options(**physics["finger"])
        self.control = Options(**physics["control"])
        self.wrist = Options(**load_yaml(Path(directory) / "calibration.yml"))
        self.renderer = options["renderer"]
        if self.renderer not in ("rt", "raster"):
            raise ValueError("renderer must be 'rt' or 'raster'")
        self.eval_drives = bool(options.get("eval_drives", True))
        self.min_step_lim = int(options.get("min_step_lim", 1200) or 0)
        self.lighting = Options(**options["lighting"]) if options.get("lighting") is not None else None

    def after_reset(self, env):
        _configure_cameras(env, self.wrist)
        _setup_grippers(env.robot, env.scene, self.finger, eval_drives=self.eval_drives)
        if self.lighting is not None:
            _apply_lighting(env, self.lighting)
        if self.min_step_lim > 0 and getattr(env, "step_lim", None) is not None:
            env.step_lim = max(int(env.step_lim), self.min_step_lim)

    def execute(self, env, action):
        execute_action(env, action, self.control)


def initialize_success_fields(task):
    """Populate fields that some RoboTwin tasks only set inside ``play_once``."""
    from envs.utils import ArmTag, get_face_prod

    if task.task_name == "open_laptop" and getattr(task, "arm_tag", None) is None:
        facing = get_face_prod(task.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        task.arm_tag = ArmTag("left" if facing > 0 else "right")
    if task.task_name in ("place_object_scale", "put_object_cabinet"):
        position = task.object.get_pose().p
        if getattr(task, "arm_tag", None) is None:
            task.arm_tag = ArmTag("right" if position[0] > 0 else "left")
        if task.task_name == "put_object_cabinet" and not hasattr(task, "origin_z"):
            task.origin_z = position[2]


def task_args(name: str, staged_robot_dir: Path, renderer: str | None = None) -> dict:
    if name not in list_tasks():
        raise ValueError(f"Unknown task {name!r}. Run `list-tasks` to inspect valid RoboTwin task names.")
    args = load_yaml(OVERLAY_CONFIG_DIR / "arx-acone_clean.yml")
    config = load_yaml(staged_robot_dir / "config.yml")
    camera = load_yaml(OVERLAY_CONFIG_DIR / "_camera_config.yml")[args["camera"]["head_camera_type"]]
    args.update(
        task_name=name,
        task_config="arx-acone_clean",
        eval_mode=True,
        need_plan=False,
        dual_arm_embodied=True,
        left_robot_file=str(staged_robot_dir),
        right_robot_file=str(staged_robot_dir),
        left_embodiment_config=deepcopy(config),
        right_embodiment_config=deepcopy(config),
        head_camera_h=camera["h"],
        head_camera_w=camera["w"],
    )
    if renderer is not None:
        args["acone"]["renderer"] = renderer
    return args


class Environment:
    """Single-process ACOne RoboTwin wrapper using zero-copy overlay hooks."""

    def __init__(self, name: str, *, robotwin_root: str | Path | None = None, renderer: str | None = None):
        from .hooks import install_acone_hooks

        self.robotwin_root = resolve_robotwin_root(robotwin_root)
        install_acone_hooks(self.robotwin_root)
        self.staged_robot_dir = stage_acone_embodiment()
        self.args = task_args(name, self.staged_robot_dir, renderer)
        self.raw = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.raw is not None:
            raw, self.raw = self.raw, None
            with chdir(self.robotwin_root):
                try:
                    raw.close_env(clear_cache=True)
                except TypeError:
                    raw.close_env()

    def reset(self, seed: int = 0) -> dict:
        self.close()
        with chdir(self.robotwin_root):
            name = self.args["task_name"]
            self.raw = getattr(import_module("envs." + name), name)()
            try:
                self.raw.setup_demo(now_ep_num=0, seed=seed, is_test=True, **deepcopy(self.args))
                if getattr(self.raw, "_acone", None) is None:
                    raise RuntimeError("ACOne runtime hooks were not activated on Base_Task")
                return self.get_obs()
            except BaseException:
                self.close()
                raise

    @property
    def done(self) -> bool:
        return self.raw is None or self.raw.eval_success or self.raw.take_action_cnt >= self.raw.step_lim

    def get_obs(self) -> dict:
        if self.raw is None:
            raise RuntimeError("Call reset() before get_obs()")
        with chdir(self.robotwin_root):
            obs = self.raw.get_obs()
        views = obs["observation"]
        return {
            "state": obs["joint_action"]["vector"].copy(),
            "step": self.raw.take_action_cnt,
            "step_lim": self.raw.step_lim,
            "images": {
                "head": views["head_camera"]["rgb"],
                "left_wrist": views["left_camera"]["rgb"],
                "right_wrist": views["right_camera"]["rgb"],
            },
        }

    def step(self, action) -> bool:
        if self.done:
            raise RuntimeError("Episode is done; call reset() before stepping again")
        with chdir(self.robotwin_root):
            self.raw.take_action(action, action_type="qpos")
        return bool(self.raw.eval_success)


def make(name: str, **kwargs) -> Environment:
    return Environment(name, **kwargs)
