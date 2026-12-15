"""Runtime registration of the ARX-ACONE embodiment inside RoboDojo without modifying RoboDojo sources."""

from __future__ import annotations

import hashlib
import importlib.abc
import math
import os
import sys
from pathlib import Path
from types import ModuleType

THIS_DIR = Path(__file__).resolve().parent
SAGE_REPO_ROOT = Path(os.environ.get("SAGE_REPO_ROOT", THIS_DIR.parents[2])).resolve()
ACONE_ASSETS_DIR = SAGE_REPO_ROOT / "deploy" / "acone_sim" / "assets" / "embodiments" / "arx-acone"
ACONE_CAM_CFG_PATH = SAGE_REPO_ROOT / "deploy" / "acone_sim" / "overlay" / "configs" / "_camera_config.yml"
ACONE_CALIB_PATH = ACONE_ASSETS_DIR / "calibration.yml"
ACONE_PHYSICS_PATH = ACONE_ASSETS_DIR / "physics.yml"
ACONE_ENV_CFG_DIR = THIS_DIR / "env_cfg"

ACONE_ACTION_DIM_INFO = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
_USD_SCHEMA_VERSION = "acone_robodojo_usd_v3"

# OpenCV optical frame (+X right, +Y down, +Z forward) -> USD camera frame (+X right, +Y up, -Z forward).
_OPTICAL_TO_USD_QUAT = (0.0, 1.0, 0.0, 0.0)


def _quat_mul_wxyz(q1: tuple[float, ...] | list[float], q2: tuple[float, ...] | list[float]) -> list[float]:
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _load_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _mat3_to_quat_wxyz(m: list[list[float]]) -> list[float]:
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m[2][1] - m[1][2]) * s
        y = (m[0][2] - m[2][0]) * s
        z = (m[1][0] - m[0][1]) * s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return [w / norm, x / norm, y / norm, z / norm]


def _principal_point_usd_quat(w_px: int, h_px: int, fx: float, fy: float, cx: float, cy: float) -> list[float]:
    """Compensate off-center ``(cx, cy)`` via optical orientation rather than USD ``ApertureOffset``.

    Omniverse Replicator's ``render_product_tiled`` (used by RoboDojo when ``num_envs >= 2``) corrupts tile
    frustums whenever ``horizontalApertureOffset`` or ``verticalApertureOffset`` is non-zero. Aiming the
    centered pinhole camera along the calibrated principal ray preserves framing across all ``num_envs``.
    """
    dx = (0.5 * w_px - cx) / fx
    dy = (0.5 * h_px - cy) / fy
    zn = math.sqrt(dx * dx + dy * dy + 1.0)
    zx, zy, zz = dx / zn, dy / zn, 1.0 / zn
    xn = math.sqrt(zz * zz + zx * zx)
    xx, xy, xz = zz / xn, 0.0, -zx / xn
    yx = zy * xz - zz * xy
    yy = zz * xx - zx * xz
    yz = zx * xy - zy * xx
    q_opt = _mat3_to_quat_wxyz([[xx, yx, zx], [xy, yy, zy], [xz, yz, zz]])
    return _quat_mul_wxyz(q_opt, _OPTICAL_TO_USD_QUAT)


def _build_camera_templates() -> tuple[dict[str, dict], list[float], list[float], dict[str, list[float]]]:
    cam_cfgs = _load_yaml(ACONE_CAM_CFG_PATH)
    head_spec = cam_cfgs["D405_ACOne_standard_start_forward_1cm"]
    calib = _load_yaml(ACONE_CALIB_PATH)

    focal_mm = 10.0
    w_head, h_head = int(head_spec["w"]), int(head_spec["h"])
    fovy_rad = math.radians(float(head_spec["fovy"]))
    v_ap_head = 2.0 * focal_mm * math.tan(fovy_rad / 2.0)
    h_ap_head = v_ap_head * (w_head / h_head)

    opt_pose = head_spec["optical_pose"]
    head_pos = [float(opt_pose[0]), float(opt_pose[1]), float(opt_pose[2])]
    head_ori = _quat_mul_wxyz(opt_pose[3:7], _OPTICAL_TO_USD_QUAT)

    w_wrist, h_wrist = [int(v) for v in calib["size_px"]]
    near_m = float(calib.get("near_m", 0.01))
    left_fx, left_fy, left_cx, left_cy = [float(v) for v in calib["left_px"]]
    right_fx, right_fy, right_cx, right_cy = [float(v) for v in calib["right_px"]]

    left_h_ap = w_wrist * focal_mm / left_fx
    left_v_ap = left_h_ap * (h_wrist / w_wrist)
    right_h_ap = w_wrist * focal_mm / right_fx
    right_v_ap = right_h_ap * (h_wrist / w_wrist)

    templates = {
        "acone_head": {
            "resolution": (w_head, h_head),
            "focal_length": focal_mm,
            "horizontal_aperture": h_ap_head,
            "vertical_aperture": v_ap_head,
            "clipping_range": (0.01, 10.0),
        },
        "acone_left_wrist": {
            "resolution": (w_wrist, h_wrist),
            "focal_length": focal_mm,
            "horizontal_aperture": left_h_ap,
            "vertical_aperture": left_v_ap,
            "clipping_range": (near_m, 10.0),
            "cx_offset_norm": (left_cx - w_wrist * 0.5) / w_wrist,
            "cy_offset_norm": (left_cy - h_wrist * 0.5) / h_wrist,
        },
        "acone_right_wrist": {
            "resolution": (w_wrist, h_wrist),
            "focal_length": focal_mm,
            "horizontal_aperture": right_h_ap,
            "vertical_aperture": right_v_ap,
            "clipping_range": (near_m, 10.0),
            "cx_offset_norm": (right_cx - w_wrist * 0.5) / w_wrist,
            "cy_offset_norm": (right_cy - h_wrist * 0.5) / h_wrist,
        },
    }
    wrist_oris = {
        "left": _principal_point_usd_quat(w_wrist, h_wrist, left_fx, left_fy, left_cx, left_cy),
        "right": _principal_point_usd_quat(w_wrist, h_wrist, right_fx, right_fy, right_cx, right_cy),
    }
    return templates, head_pos, head_ori, wrist_oris


def ensure_acone_usd(cache_dir: str | Path | None = None) -> Path:
    """Convert ``acone.urdf`` + ``.glb`` meshes to a cached Isaac Sim USD once and return its path."""
    urdf_path = ACONE_ASSETS_DIR / "acone.urdf"
    if not urdf_path.is_file():
        raise FileNotFoundError(f"ARX-ACONE URDF not found at {urdf_path}")

    base_cache = Path(cache_dir or os.environ.get("SAGEVLA_CACHE_DIR", Path.home() / ".cache" / "sagevla"))
    usd_dir = base_cache.expanduser().resolve() / "robodojo_acone"
    usd_path = usd_dir / "acone.usd"
    stamp_path = usd_dir / ".urdf_sha256"

    hasher = hashlib.sha256()
    hasher.update(urdf_path.read_bytes())
    for mesh_file in sorted((ACONE_ASSETS_DIR / "meshes").rglob("*")):
        if mesh_file.is_file():
            hasher.update(str(mesh_file.relative_to(ACONE_ASSETS_DIR)).encode("utf-8"))
            hasher.update(mesh_file.read_bytes())
    digest = f"{hasher.hexdigest()}:{_USD_SCHEMA_VERSION}"
    if (
        usd_path.is_file()
        and (usd_dir / "configuration" / "acone_base.usd").is_file()
        and stamp_path.is_file()
        and stamp_path.read_text(encoding="utf-8").strip() == digest
    ):
        return usd_path

    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    usd_dir.mkdir(parents=True, exist_ok=True)
    converter = UrdfConverter(
        UrdfConverterCfg(
            asset_path=str(urdf_path),
            usd_dir=str(usd_dir),
            usd_file_name="acone.usd",
            force_usd_conversion=True,
            make_instanceable=False,
            fix_base=True,
            root_link_name="base_link",
            merge_fixed_joints=False,
            self_collision=False,
            collider_type="convex_decomposition",
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=1000.0, damping=100.0),
            ),
        )
    )
    _apply_finger_physics_material(usd_dir)
    stamp_path.write_text(digest + "\n", encoding="utf-8")
    return Path(converter.usd_path).resolve()


def _apply_finger_physics_material(usd_dir: Path) -> None:
    """Bind calibrated finger friction (from ``physics.yml``) to gripper finger colliders in ``acone_physics.usd``."""
    physics_usd = usd_dir / "configuration" / "acone_physics.usd"
    if not physics_usd.is_file():
        return
    physics_cfg = _load_yaml(ACONE_PHYSICS_PATH).get("finger", {})
    static_mu = float(physics_cfg.get("static_friction", 1.0))
    dynamic_mu = float(physics_cfg.get("dynamic_friction", 1.0))

    from pxr import Usd, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(physics_usd))
    root_prim = stage.GetDefaultPrim()
    if not root_prim or not root_prim.IsValid():
        return
    mat_path = root_prim.GetPath().AppendChild("FingerPhysicsMaterial")
    shade_mat = UsdShade.Material.Define(stage, mat_path)
    phys_mat = UsdPhysics.MaterialAPI.Apply(shade_mat.GetPrim())
    phys_mat.CreateStaticFrictionAttr(static_mu)
    phys_mat.CreateDynamicFrictionAttr(dynamic_mu)
    phys_mat.CreateRestitutionAttr(0.0)

    for link_name in ("left_link7", "left_link8", "right_link7", "right_link8"):
        col_prim = stage.GetPrimAtPath(root_prim.GetPath().AppendChild(link_name).AppendChild("collisions"))
        if col_prim and col_prim.IsValid():
            binding = UsdShade.MaterialBindingAPI.Apply(col_prim)
            binding.Bind(shade_mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()


class _ACOneSide:
    """Per-arm descriptor matching RoboDojo's ``RobotManager`` coupled dual-arm contract."""

    side: str = "left"

    def __init__(self, cfg: dict):
        import numpy as np

        _, head_pos, head_ori, _ = _build_camera_templates()
        prefix = self.side
        self.robot_type = cfg.get("robot_type", "arm")
        self.robot_name = cfg.get("robot_name", "acone")
        self.is_coupled = bool(cfg.get("coupled", True))
        self.default_root_pos = list(cfg.get("default_root_pos", [0.0, -0.45, 0.895]))
        self.default_root_rot = list(cfg.get("default_root_rot", [0.70710678, 0.0, 0.0, 0.70710678]))
        self.grasp_perfect_direction = cfg.get(
            "grasp_perfect_direction",
            "front_right" if prefix == "left" else "front_left",
        )
        self.SceneCfg = None
        self.static_camera_list = None

        self.robot_file = str(ACONE_ASSETS_DIR)
        self.urdf_path = str(ACONE_ASSETS_DIR / "acone.urdf")
        self.srdf_path = ""
        self.curobo_yml_path = ""
        self.ee_joint_name = f"{prefix}_joint6"
        self.ee_link_name = f"{prefix}_link6"
        self.arm_joints_name = [f"{prefix}_joint{i}" for i in range(1, 7)]
        self.gripper_joints_name = [f"{prefix}_gripper_joint", f"{prefix}_joint8"]
        self.save_gripper_joints_name = [*self.arm_joints_name, *self.gripper_joints_name]
        self.gripper_move = {
            "base": f"{prefix}_gripper_joint",
            "sign": 1.0,
            "mimic": [f"{prefix}_joint8", 1.0, 0.0],
        }
        self.gripper_bias = 0.1424
        self.gripper_scale = [0.0, 0.044]
        self.base_link = "base_link"
        self.delta_matrix = np.eye(3, dtype=np.float64)
        self.inv_delta_matrix = np.eye(3, dtype=np.float64)
        self.global_trans_matrix = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        self.grasp_camera_reference_axis = [1, 0, 0]
        self.ee_type = "gripper"
        self.rotate_lim = [0, 1]
        self.entity_origin_pose = self.default_root_pos + self.default_root_rot
        self.mesh_dir = str(ACONE_ASSETS_DIR)

        wrist_cam = {
            "link": f"{prefix}_camera_optical",
            "name": "cam_wrist",
            "type": f"acone_{prefix}_wrist",
            "mesh": "pinhole",
            "pos": [0.0, 0.0, 0.0],
            "ori": list(_OPTICAL_TO_USD_QUAT),
        }
        if prefix == "left":
            head_cam = {
                "link": "head_camera",
                "name": "cam_head",
                "type": "acone_head",
                "mesh": "pinhole",
                "pos": head_pos,
                "ori": head_ori,
            }
            self.camera = [head_cam, wrist_cam]
        else:
            self.camera = [wrist_cam]


class ACOneLeft(_ACOneSide):
    side = "left"


class ACOneRight(_ACOneSide):
    side = "right"


def build_acone_articulation_cfg():
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets.articulation import ArticulationCfg
    import isaaclab.sim as sim_utils

    finger_cfg = _load_yaml(ACONE_PHYSICS_PATH).get("finger", {})
    finger_force_limit = float(finger_cfg.get("eval_force_limit_n", 25.0))
    finger_stiffness = float(finger_cfg.get("eval_stiffness_n_m", 10000.0))
    usd_path = str(ensure_acone_usd())

    joint_pos = {f"left_joint{i}": 0.0 for i in range(1, 7)}
    joint_pos.update({f"right_joint{i}": 0.0 for i in range(1, 7)})
    joint_pos.update(
        {
            "left_gripper_joint": 0.044,
            "left_joint8": 0.044,
            "right_gripper_joint": 0.044,
            "right_joint8": 0.044,
        }
    )

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=joint_pos,
            pos=(0.0, -0.45, 0.895),
            rot=(0.70710678, 0.0, 0.0, 0.70710678),
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["left_joint[1-6]", "right_joint[1-6]"],
                effort_limit_sim=100.0,
                velocity_limit_sim=5.0,
                stiffness=4400.0,
                damping=40.0,
                armature=0.01,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=[
                    "left_gripper_joint",
                    "left_joint8",
                    "right_gripper_joint",
                    "right_joint8",
                ],
                effort_limit_sim=finger_force_limit,
                stiffness=finger_stiffness,
                damping=200.0,
            ),
        },
    )


# ---------------------------------------------------------------------------
# Module-level non-intrusive monkeypatches
# ---------------------------------------------------------------------------


def _patch_xpl_process_data(mod: ModuleType) -> None:
    if getattr(mod, "_acone_patched", False):
        return
    orig_get_info = mod.get_robot_action_dim_info
    orig_get_dim = mod.get_action_dim

    def patched_get_info(env_cfg_type):
        if str(env_cfg_type) in ("arx_acone", "acone"):
            return dict(ACONE_ACTION_DIM_INFO)
        return orig_get_info(env_cfg_type)

    def patched_get_dim(env_cfg_type):
        if str(env_cfg_type) in ("arx_acone", "acone"):
            return 14
        return orig_get_dim(env_cfg_type)

    mod.get_robot_action_dim_info = patched_get_info
    mod.get_action_dim = patched_get_dim
    mod._acone_patched = True


def _patch_pipeline_utils(mod: ModuleType) -> None:
    if getattr(mod, "_acone_patched", False):
        return
    orig_get_info = mod.get_robot_action_dim_info
    orig_process_config = mod.process_config

    def patched_get_info(env_cfg):
        robot_name = (env_cfg.get("config") or {}).get("robot")
        if str(robot_name) in ("acone", "arx_acone"):
            return dict(ACONE_ACTION_DIM_INFO)
        return orig_get_info(env_cfg)

    def patched_process_config(env_cfg, task_name):
        is_acone = str((env_cfg.get("eval_cfg", {}).get("config") or {}).get("robot", "")) == "acone"
        env_cfg, eval_num = orig_process_config(env_cfg, task_name)
        if is_acone:
            # If a competition task replaced `acone` with `dual_x5_and_franka_competition`, swap in ACOne + Franka.
            robots = list(env_cfg.robot.get("robots", []))
            if any(r.get("robot_name") == "franka" for r in robots) and any(r.get("robot_name") == "x5" for r in robots):
                comp_cfg = _load_yaml(ACONE_ENV_CFG_DIR / "robot" / "acone_and_franka_competition.yml")
                env_cfg.robot = comp_cfg
            # Strip external X5 camera_stand at [0, -0.47, 0.715] so it does not intersect ACOne's central body/pillar.
            if "scene" in env_cfg and "Geometry" in env_cfg.scene and env_cfg.scene.Geometry:
                kept = []
                for entry in env_cfg.scene.Geometry:
                    labels = list((entry.get("select_mode") or {}).get("label") or [])
                    if labels == ["camera_stand"]:
                        continue
                    kept.append(entry)
                env_cfg.scene.Geometry = kept
        return env_cfg, eval_num

    mod.get_robot_action_dim_info = patched_get_info
    mod.process_config = patched_process_config
    # Refresh any `from utils.pipeline_utils import *` bindings already imported in main/eval_env.
    for loaded_name in ("__main__", "src.eval_client.main", "src.eval_client.eval_env"):
        target = sys.modules.get(loaded_name)
        if target is not None:
            if hasattr(target, "get_robot_action_dim_info"):
                target.get_robot_action_dim_info = patched_get_info
            if hasattr(target, "process_config"):
                target.process_config = patched_process_config
    mod._acone_patched = True


def _patch_camera_manager(mod: ModuleType) -> None:
    if getattr(mod, "_acone_patched", False):
        return
    templates, _, _, wrist_oris = _build_camera_templates()
    mod.REAL_MAP.update(templates)

    orig_create_cameras = mod.CameraManager.create_cameras

    def patched_create_cameras(self):
        # In multi-env tiled mode, Omniverse Replicator's render_product_tiled requires zero ApertureOffset,
        # so aim wrist cameras along their calibrated principal ray before spawning USD camera prims.
        if self.num_envs > 1:
            for cam_name, side in (("cam_left_wrist", "left"), ("cam_right_wrist", "right")):
                if cam_name in self.camera_config and self.camera_config[cam_name].camera.type == f"acone_{side}_wrist":
                    self.camera_config[cam_name].camera.ori = list(wrist_oris[side])
        orig_create_cameras(self)
        if self.num_envs == 1:
            from pxr import UsdGeom

            for cam_name, cam in zip(self.camera_names[0], self.cameras[0]):
                spec = templates.get(self.camera_config[cam_name].camera.type)
                if not spec:
                    continue
                cx_norm = float(spec.get("cx_offset_norm", 0.0))
                cy_norm = float(spec.get("cy_offset_norm", 0.0))
                if cx_norm == 0.0 and cy_norm == 0.0:
                    continue
                ucam = UsdGeom.Camera(cam.prim)
                h_ap = float(ucam.GetHorizontalApertureAttr().Get())
                v_ap = float(ucam.GetVerticalApertureAttr().Get())
                ucam.GetHorizontalApertureOffsetAttr().Set(-cx_norm * h_ap)
                ucam.GetVerticalApertureOffsetAttr().Set(cy_norm * v_ap)

    mod.CameraManager.create_cameras = patched_create_cameras
    mod._acone_patched = True


def _patch_robot_manager(mod: ModuleType) -> None:
    if getattr(mod, "_acone_patched", False):
        return

    class_mod = ModuleType("env.robot_manager.robot_class.acone")
    class_mod.ACOneLeft = ACOneLeft
    class_mod.ACOneRight = ACOneRight
    sys.modules["env.robot_manager.robot_class.acone"] = class_mod

    cfg_mod = ModuleType("env.robot_manager.robot_config.acone")
    cfg_mod.get_robot_config = build_acone_articulation_cfg
    sys.modules["env.robot_manager.robot_config.acone"] = cfg_mod

    mod.ROBOT_CLASS_REGISTRY["acone"] = {
        "module": "acone",
        "classes": ("ACOneLeft", "ACOneRight"),
    }
    mod.ROBOT_CONFIG_REGISTRY["acone"] = "acone"

    orig_setup_robot_key = mod.RobotManager._setup_robot_key

    def patched_setup_robot_key(self):
        orig_setup_robot_key(self)
        # Enforce exact URDF joint ordering (joint1..joint6, gripper_joint, joint8) regardless of PhysX traversal order.
        for idx, robot in enumerate(self.robot_list):
            if getattr(robot, "robot_name", None) == "acone":
                prefix = "left" if idx == 0 or robot.arm_name.startswith("left") else "right"
                ordered_arm = [f"{prefix}_joint{i}" for i in range(1, 7)]
                ordered_grip = [f"{prefix}_gripper_joint", f"{prefix}_joint8"]
                robot.arm_joint_indices, robot.arm_joints_name = self.robot_key[idx].find_joints(
                    ordered_arm, preserve_order=True
                )
                robot.gripper_joint_indices, robot.gripper_joints_name = self.robot_key[idx].find_joints(
                    ordered_grip, preserve_order=True
                )
                robot.action_dim = len(robot.arm_joint_indices)

    mod.RobotManager._setup_robot_key = patched_setup_robot_key
    mod._acone_patched = True


def _patch_obs_manager(mod: ModuleType) -> None:
    if getattr(mod, "_acone_patched", False):
        return
    orig_get_obs = mod.ObsManager.get_obs

    def patched_get_obs(self, env_idx_list=None):
        import numpy as np

        obs = orig_get_obs(self, env_idx_list=env_idx_list)
        rm = getattr(self, "robot_manager", None)
        if rm is None or not self.robot_cfg.get("joint_states", False):
            return obs
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        else:
            env_idx_list = list(env_idx_list)

        for robot in rm.robot_list:
            if getattr(robot, "type", None) != "target" or getattr(robot, "robot_name", None) != "acone":
                continue
            real_vals = rm.get_end_effector_real_val(robot=robot, env_idx_list=env_idx_list)
            low, high = float(robot.gripper_scale[0]), float(robot.gripper_scale[1])
            span = max(high - low, 1e-6)
            ee_key = rm.process_name(robot.gripper_name)
            for env_idx in env_idx_list:
                fingers = np.asarray(real_vals[env_idx], dtype=np.float32).reshape(-1)
                measured_s = float(np.clip((float(fingers.mean()) - low) / span, 0.0, 1.0))
                obs[env_idx]["state"][ee_key] = [measured_s]
                obs[env_idx]["action"][ee_key] = [measured_s]
        return obs

    mod.ObsManager.get_obs = patched_get_obs
    mod._acone_patched = True


def _patch_seed_manager(mod: ModuleType) -> None:
    if getattr(mod, "_acone_patched", False):
        return
    orig_init_eval = mod.SeedManager.init_eval

    def patched_init_eval(self, completed_layout_ids=None, abandoned_layout_ids=None):
        layout_root = Path(mod.ASSETS_PATH, "Eval_Layout", mod.BENCHMARK, self.config_name)
        if not layout_root.is_dir() and self.config_name in ("arx_acone", "acone"):
            saved = self.config_name
            self.config_name = "arx_x5"
            try:
                return orig_init_eval(
                    self,
                    completed_layout_ids=completed_layout_ids,
                    abandoned_layout_ids=abandoned_layout_ids,
                )
            finally:
                self.config_name = saved
        return orig_init_eval(
            self,
            completed_layout_ids=completed_layout_ids,
            abandoned_layout_ids=abandoned_layout_ids,
        )

    mod.SeedManager.init_eval = patched_init_eval
    mod._acone_patched = True


DEFAULT_ZERO_SHOT_MIN_STEP_LIM = 1200


def _patch_task_registry(mod: ModuleType) -> None:
    if getattr(mod, "_acone_step_lim_patched", False):
        return
    orig_load = mod.load_task_class

    def patched_load_task_class(task_name: str):
        name, cls = orig_load(task_name)
        if not getattr(cls, "_acone_step_lim_wrapped", False):
            orig_init = cls.__init__

            def wrapped_init(self, config, app, *args, **kwargs):
                orig_init(self, config, app, *args, **kwargs)
                step_lim_raw = os.environ.get("ROBODOJO_STEP_LIM", "").strip()
                if step_lim_raw:
                    if step_lim_raw.lower() in ("native", "default", "0"):
                        return
                    self.step_lim = int(step_lim_raw)
                    return
                eval_cfg = getattr(config, "eval_cfg", None) or {}
                cfg_name = str(eval_cfg.get("config_name") or "")
                robot_name = str((eval_cfg.get("config") or {}).get("robot") or "")
                if cfg_name in ("arx_acone", "acone") or robot_name in ("arx_acone", "acone"):
                    min_raw = os.environ.get("ROBODOJO_MIN_STEP_LIM", str(DEFAULT_ZERO_SHOT_MIN_STEP_LIM)).strip()
                    min_lim = 0 if min_raw.lower() in ("native", "default", "") else int(min_raw)
                    if min_lim > 0 and getattr(self, "step_lim", None) is not None and self.step_lim < min_lim:
                        self.step_lim = min_lim

            cls.__init__ = wrapped_init
            cls._acone_step_lim_wrapped = True
        return name, cls

    mod.load_task_class = patched_load_task_class
    mod._acone_step_lim_patched = True


_TARGET_HOOKS = {
    "XPolicyLab.utils.process_data": _patch_xpl_process_data,
    "utils.pipeline_utils": _patch_pipeline_utils,
    "env.camera_manager.camera_manager": _patch_camera_manager,
    "env.robot_manager.robot_manager": _patch_robot_manager,
    "env.observation_manager.obs_manager": _patch_obs_manager,
    "env.seed_manager.seed_manager": _patch_seed_manager,
    "task.RoboDojo.task_registry": _patch_task_registry,
}


class _WrappingLoader(importlib.abc.Loader):
    def __init__(self, loader: importlib.abc.Loader, hook):
        self._loader = loader
        self._hook = hook

    def create_module(self, spec):
        if hasattr(self._loader, "create_module"):
            return self._loader.create_module(spec)
        return None

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._hook(module)


class _ACOneMetaPathFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._active: set[str] = set()

    def find_spec(self, fullname, path, target=None):
        hook = _TARGET_HOOKS.get(fullname)
        if hook is None or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        finally:
            self._active.discard(fullname)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _WrappingLoader(spec.loader, hook)
        return spec


_INSTALLED = False


def install_robodojo_acone_hooks() -> None:
    """Install lazy import hooks for RoboDojo's ACOne embodiment (idempotent, safe before ``AppLauncher``)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    sys.meta_path.insert(0, _ACOneMetaPathFinder())
    for mod_name, hook in _TARGET_HOOKS.items():
        already = sys.modules.get(mod_name)
        if already is not None:
            hook(already)
