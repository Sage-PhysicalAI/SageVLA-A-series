"""Pure-Python runtime overlay hooks for upstream RoboTwin (no disk writes to RoboTwin)."""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from ..staging import OVERLAY_CONFIG_DIR, load_yaml


_OVERLAY_CAMERAS = load_yaml(OVERLAY_CONFIG_DIR / "_camera_config.yml") or {}


def _merged_camera_configs(configs_path: str) -> dict:
    upstream_path = Path(configs_path) / "_camera_config.yml"
    data = {}
    if upstream_path.is_file():
        data.update(yaml.safe_load(upstream_path.read_text(encoding="utf-8")) or {})
    data.update(_OVERLAY_CAMERAS)
    return data


def install_acone_hooks(robotwin_root: str | Path) -> Path:
    """Import upstream RoboTwin from ``robotwin_root`` and install non-intrusive ACOne hooks."""
    root = Path(robotwin_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from importlib import util as importlib_util
    from types import ModuleType

    class _GripperOnlyPlanner:
        """Lightweight gripper interpolator for closed-loop policy evaluation (no cuRobo needed)."""

        def __init__(self, *args, **kwargs):
            pass

        @staticmethod
        def plan_grippers(now_val, target_val):
            num_step = 200
            vals = np.linspace(now_val, target_val, num_step)
            return {"num_step": num_step, "per_step": (target_val - now_val) / num_step, "result": vals}

        @staticmethod
        def plan_path(*args, **kwargs):
            raise RuntimeError(
                "Motion planning called with need_plan=False (or without cuRobo installed). "
                "Closed-loop policy inference uses direct qpos actions; install cuRobo and set need_plan=True for expert planning."
            )

        plan_batch = plan_path

    # Allow cuRobo-less RoboTwin Python environments to run closed-loop policy evaluation cleanly.
    if importlib_util.find_spec("curobo") is None and "curobo" not in sys.modules:
        for mod_name in (
            "curobo",
            "curobo.types",
            "curobo.types.math",
            "curobo.types.robot",
            "curobo.wrap",
            "curobo.wrap.reacher",
            "curobo.wrap.reacher.motion_gen",
            "curobo.util",
        ):
            stub = ModuleType(mod_name)
            def _stub_getattr(attr: str):
                if attr.startswith("__"):
                    raise AttributeError(attr)
                return _GripperOnlyPlanner

            stub.__getattr__ = _stub_getattr  # type: ignore[method-assign]
            sys.modules[mod_name] = stub

    from . import Embodiment, chdir, initialize_success_fields

    with chdir(root):
        import envs
        import envs._base_task as base_task_mod
        import envs.camera.camera as camera_mod
        import envs.robot.robot as robot_mod
        import envs.utils as utils_mod
        import envs.utils.get_camera_config as get_cam_mod
        import sapien.core as sapien
        import transforms3d as t3d

    loaded_envs_dir = Path(envs.__file__).resolve().parent
    if loaded_envs_dir != root / "envs":
        raise ImportError(
            f"Loaded 'envs' from {loaded_envs_dir}, expected {root / 'envs'}. "
            "Run in a clean process without another RoboTwin on PYTHONPATH."
        )

    Base_Task = base_task_mod.Base_Task
    if getattr(Base_Task, "_acone_hooks_installed", False):
        return root

    # 1. Patch get_camera_config to include D405 / D405_ACOne_* entries.
    def patched_get_camera_config(camera_type):
        camera_args = _merged_camera_configs(get_cam_mod.CONFIGS_PATH)
        if camera_type not in camera_args:
            raise ValueError(f"Camera type {camera_type} not supported")
        return camera_args[camera_type]

    get_cam_mod.get_camera_config = patched_get_camera_config
    utils_mod.get_camera_config = patched_get_camera_config

    # 2. Patch Camera.load_camera to support URDF ``optical_link`` mounts while keeping non-ACOne behavior identical.
    orig_load_camera = camera_mod.Camera.load_camera

    def hooked_load_camera(self, scene):
        has_optical = any("optical_link" in info for info in (self.static_camera_info_list or []))
        uses_acone_cam = (
            getattr(self, "head_camera_type", None) in _OVERLAY_CAMERAS
            or getattr(self, "wrist_camera_type", None) in _OVERLAY_CAMERAS
        )
        if not has_optical and not uses_acone_cam:
            return orig_load_camera(self, scene)

        near, far = 0.1, 100
        camera_args = _merged_camera_configs(camera_mod.CONFIGS_PATH)

        def create_camera(camera_info, random_head_camera_dis=0):
            if camera_info["type"] not in camera_args:
                raise ValueError(f"Camera type {camera_info['type']} not supported")
            camera_config = camera_args[camera_info["type"]]
            # Always advance RNG identically to upstream RoboTwin so scene sampling remains seed-consistent.
            vector = np.random.randn(3)
            random_dir = vector / np.linalg.norm(vector)
            position_jitter = random_dir * np.random.uniform(low=0, high=random_head_camera_dis)

            optical_link = camera_info.get("optical_link")
            if optical_link is not None:
                mounts = [e for e in scene.get_entities() if e.name == optical_link]
                if len(mounts) != 1:
                    raise ValueError(f"Expected one camera optical link named {optical_link!r}, found {len(mounts)}")
                # SAPIEN camera axes (forward, left, up) in optical frame (right, down, forward).
                local_pose = sapien.Pose(q=t3d.quaternions.mat2quat(np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])))
                offset = camera_config.get("optical_pose")
                if offset is not None:
                    local_pose = sapien.Pose(offset[:3], offset[3:]) * local_pose
                camera = scene.add_mounted_camera(
                    camera_info["name"],
                    mounts[0],
                    local_pose,
                    camera_config["w"],
                    camera_config["h"],
                    np.deg2rad(camera_config["fovy"]),
                    near,
                    far,
                )
                return camera, camera_config

            info = dict(camera_info)
            if info.get("forward") is None:
                info["forward"] = (-1 * np.array(info["position"])).tolist()
            if info.get("left") is None:
                info["left"] = [-info["forward"][1], info["forward"][0], 0]
            cam_pos = np.array(info["position"]) + position_jitter
            cam_forward = np.array(info["forward"]) / np.linalg.norm(np.array(info["forward"]))
            cam_left = np.array(info["left"]) / np.linalg.norm(np.array(info["left"]))
            up = np.cross(cam_forward, cam_left)
            mat44 = np.eye(4)
            mat44[:3, :3] = np.stack([cam_forward, cam_left, up], axis=1)
            mat44[:3, 3] = cam_pos
            camera = scene.add_camera(
                name=info["name"],
                width=camera_config["w"],
                height=camera_config["h"],
                fovy=np.deg2rad(camera_config["fovy"]),
                near=near,
                far=far,
            )
            camera.entity.set_pose(sapien.Pose(mat44))
            return camera, camera_config

        if self.collect_wrist_camera:
            wrist_camera_config = camera_args[self.wrist_camera_type]
            self.left_camera = scene.add_camera(
                name="left_camera",
                width=wrist_camera_config["w"],
                height=wrist_camera_config["h"],
                fovy=np.deg2rad(wrist_camera_config["fovy"]),
                near=near,
                far=far,
            )
            self.right_camera = scene.add_camera(
                name="right_camera",
                width=wrist_camera_config["w"],
                height=wrist_camera_config["h"],
                fovy=np.deg2rad(wrist_camera_config["fovy"]),
                near=near,
                far=far,
            )

        self.head_camera_id = None
        self.static_camera_list = []
        self.static_camera_name = []
        for i, camera_info in enumerate(self.static_camera_info_list):
            if camera_info["name"] == "head_camera":
                if self.collect_head_camera:
                    self.head_camera_id = i
                    camera_info = dict(camera_info, type=self.head_camera_type)
                    camera, camera_config = create_camera(
                        camera_info, random_head_camera_dis=self.random_head_camera_dis
                    )
                    self.static_camera_list.append(camera)
                    self.static_camera_name.append(camera_info["name"])
                    self.static_camera_config.append(camera_config)
            else:
                camera, camera_config = create_camera(camera_info)
                self.static_camera_list.append(camera)
                self.static_camera_name.append(camera_info["name"])
                self.static_camera_config.append(camera_config)

    camera_mod.Camera.load_camera = hooked_load_camera

    # 3. Patch Base_Task lifecycle hooks for arx-acone.
    orig_init_task_env = Base_Task._init_task_env_
    orig_setup_scene = Base_Task.setup_scene
    orig_get_obs = Base_Task.get_obs
    orig_take_action = Base_Task.take_action

    def hooked_init_task_env(self, *args, **kwags):
        self._acone = None
        if list(kwags.get("embodiment") or []) == ["arx-acone"] and "acone" in kwags:
            self._acone = Embodiment(kwags["left_robot_file"], kwags["acone"])
        skip_curobo = self._acone is not None and not kwags.get("need_plan", True)
        orig_set_planner = robot_mod.Robot.set_planner
        if skip_curobo:
            def fast_set_planner(robot_self, scene=None):
                robot_self.communication_flag = False
                robot_self.left_planner = _GripperOnlyPlanner()
                robot_self.right_planner = _GripperOnlyPlanner()

            robot_mod.Robot.set_planner = fast_set_planner
        try:
            orig_init_task_env(self, *args, **kwags)
        finally:
            if skip_curobo:
                robot_mod.Robot.set_planner = orig_set_planner
        if self._acone is not None:
            self._acone.after_reset(self)
            if self.eval_mode:
                initialize_success_fields(self)

    def hooked_setup_scene(self, **kwargs):
        acone = getattr(self, "_acone", None)
        render_device = os.getenv("ROBOTWIN_RENDER_DEVICE", "").strip()
        if acone is None and not render_device:
            return orig_setup_scene(self, **kwargs)

        orig_sapien_renderer = sapien.SapienRenderer
        orig_set_shader = sapien.render.set_camera_shader_dir

        def custom_renderer(*args, **r_kwargs):
            if render_device and not args and not r_kwargs:
                return sapien.render.SapienRenderer(sapien.Device(render_device))
            return orig_sapien_renderer(*args, **r_kwargs)

        def custom_set_shader(shader_dir):
            if acone is not None and acone.renderer == "raster" and shader_dir == "rt":
                shader_dir = "default"
            return orig_set_shader(shader_dir)

        sapien.SapienRenderer = custom_renderer
        sapien.render.set_camera_shader_dir = custom_set_shader
        try:
            return orig_setup_scene(self, **kwargs)
        finally:
            sapien.SapienRenderer = orig_sapien_renderer
            sapien.render.set_camera_shader_dir = orig_set_shader

    def hooked_get_obs(self):
        pkl_dic = orig_get_obs(self)
        if getattr(self, "_acone", None) is not None and self.data_type.get("qpos", False):
            self._acone.read_state(self, pkl_dic)
            self.now_obs = deepcopy(pkl_dic)
        return pkl_dic

    def hooked_take_action(self, action, action_type="qpos"):
        if getattr(self, "_acone", None) is not None and action_type == "qpos":
            if self.take_action_cnt == self.step_lim or self.eval_success:
                return
            if self.eval_video_path is not None:
                self.eval_video_ffmpeg.stdin.write(self.now_obs["observation"]["head_camera"]["rgb"].tobytes())
            self._acone.execute(self, action)
            if self.render_freq:
                self._update_render()
                self.viewer.render()
            return
        return orig_take_action(self, action, action_type=action_type)

    Base_Task._init_task_env_ = hooked_init_task_env
    Base_Task.setup_scene = hooked_setup_scene
    Base_Task.get_obs = hooked_get_obs
    Base_Task.take_action = hooked_take_action
    Base_Task._acone_hooks_installed = True
    return root
