"""Zero-copy RoboTwin path resolution, headless Vulkan helper, and ACOne cache staging."""

from __future__ import annotations

import ctypes.util
import fcntl
import hashlib
import json
import os
import sys
from importlib import util as importlib_util
from pathlib import Path
from xml.etree import ElementTree

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
OVERLAY_CONFIG_DIR = PACKAGE_ROOT / "overlay" / "configs"
EMBODIMENT_SRC_DIR = PACKAGE_ROOT / "assets" / "embodiments" / "arx-acone"


def load_yaml(path: Path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def list_tasks() -> tuple[str, ...]:
    return tuple(load_yaml(OVERLAY_CONFIG_DIR / "_eval_step_limit.yml"))


def get_task_default_instruction(task_name: str, robotwin_root: Path | None = None) -> str:
    """Return RoboTwin's canonical ``full_description`` for ``task_name`` when available."""
    if robotwin_root is not None:
        desc_file = Path(robotwin_root) / "description" / "task_instruction" / f"{task_name}.json"
        if desc_file.is_file():
            try:
                desc = str(json.loads(desc_file.read_text(encoding="utf-8")).get("full_description") or "").strip()
                if desc:
                    return desc
            except (OSError, ValueError):
                pass
    return task_name.replace("_", " ")


def resolve_robotwin_root(explicit: str | Path | None = None) -> Path:
    """Locate an existing RoboTwin checkout containing ``envs/`` and ``assets/objects/``."""
    candidates: list[Path] = []
    for raw in (explicit, os.getenv("ROBOTWIN_ROOT")):
        if raw:
            candidates.append(Path(os.path.expandvars(str(raw))).expanduser().resolve())
    if not candidates:
        candidates.extend([
            (REPO_ROOT / "third_party" / "RoboTwin").resolve(),
            (REPO_ROOT.parent / "RoboTwin").resolve(),
        ])

    for candidate in candidates:
        objects_dir = candidate / "assets" / "objects"
        if (candidate / "envs" / "_base_task.py").is_file() and objects_dir.is_dir() and any(objects_dir.iterdir()):
            return candidate

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find a populated RoboTwin checkout (expected envs/_base_task.py and non-empty assets/objects/). "
        f"Searched: {searched}. Pass --robotwin /path/to/RoboTwin or export ROBOTWIN_ROOT=/path/to/RoboTwin."
    )


def resolve_sim_python(explicit: str | Path | None = None) -> Path:
    """Locate the Python executable for the RoboTwin (SAPIEN 3) environment."""
    for raw in (explicit, os.getenv("ROBOTWIN_PYTHON")):
        if raw:
            path = Path(os.path.expandvars(str(raw))).expanduser().absolute()
            if not path.is_file() or not os.access(path, os.X_OK):
                raise FileNotFoundError(f"Invalid RoboTwin Python executable: {path}")
            return path

    exe = Path(sys.executable).absolute()
    if importlib_util.find_spec("sapien") is not None:
        return exe

    possible_envs: list[Path] = []
    if len(exe.parents) >= 3 and exe.parents[2].name == "envs":
        possible_envs.append(exe.parents[2] / "robotwin" / "bin" / "python")
    if len(exe.parents) >= 2:
        possible_envs.append(exe.parents[1] / "envs" / "robotwin" / "bin" / "python")
    if conda_prefix := os.getenv("CONDA_PREFIX"):
        cp = Path(conda_prefix)
        possible_envs.extend([cp.parent / "robotwin" / "bin" / "python", cp / "envs" / "robotwin" / "bin" / "python"])
    possible_envs.extend([
        Path.home() / "miniconda3" / "envs" / "robotwin" / "bin" / "python",
        Path.home() / "anaconda3" / "envs" / "robotwin" / "bin" / "python",
        REPO_ROOT.parent / "miniconda3" / "envs" / "robotwin" / "bin" / "python",
    ])
    for candidate in possible_envs:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.absolute()
    return exe


def validate_acone_assets() -> int:
    """Validate bundled ACOne URDF, meshes, and 640x480 camera definitions."""
    cfg = load_yaml(EMBODIMENT_SRC_DIR / "config.yml")
    urdf_path = EMBODIMENT_SRC_DIR / cfg["urdf_path"]
    if not urdf_path.is_file():
        raise FileNotFoundError(f"Missing ACOne URDF: {urdf_path}")
    model = ElementTree.parse(urdf_path)
    meshes = {mesh.attrib["filename"] for mesh in model.iter("mesh")}
    for name in meshes:
        if not (EMBODIMENT_SRC_DIR / name).is_file():
            raise FileNotFoundError(f"Missing ACOne mesh: {EMBODIMENT_SRC_DIR / name}")
    if not any(link.get("name") == "head_camera" for link in model.iter("link")):
        raise RuntimeError("ACOne URDF is missing the 'head_camera' link")

    task_cfg = load_yaml(OVERLAY_CONFIG_DIR / "arx-acone_clean.yml")
    cameras = load_yaml(OVERLAY_CONFIG_DIR / "_camera_config.yml")
    for key in ("head_camera_type", "wrist_camera_type"):
        cam = cameras[task_cfg["camera"][key]]
        if (cam["w"], cam["h"]) != (640, 480):
            raise RuntimeError(f"Unexpected camera dimensions for {key}: {(cam['w'], cam['h'])}")
    return len(meshes)


def stage_acone_embodiment(cache_root: Path | None = None) -> Path:
    """Stage ACOne assets + rendered cuRobo configs into a user cache dir without modifying RoboTwin."""
    validate_acone_assets()
    base = Path(cache_root or os.getenv("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    digest = hashlib.sha256(str(EMBODIMENT_SRC_DIR.resolve()).encode("utf-8")).hexdigest()[:12]
    staged = (base / "sagevla" / "acone_embodiment" / digest).resolve()
    staged.mkdir(parents=True, exist_ok=True)

    with (staged / ".stage.lock").open("a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        for item in EMBODIMENT_SRC_DIR.iterdir():
            if item.name.endswith("_tmp.yml"):
                continue
            dest = staged / item.name
            target = item.resolve()
            if dest.is_symlink():
                if dest.resolve() == target:
                    continue
                dest.unlink()
            elif dest.exists():
                continue
            dest.symlink_to(target, target_is_directory=target.is_dir())

        placeholder = "${ASSETS_PATH}/assets/embodiments/arx-acone"
        for side in ("left", "right"):
            rendered = (EMBODIMENT_SRC_DIR / f"curobo_{side}_tmp.yml").read_text(encoding="utf-8").replace(
                placeholder, str(staged)
            )
            parsed = yaml.safe_load(rendered)["robot_cfg"]["kinematics"]
            for key in ("urdf_path", "collision_spheres"):
                if not Path(parsed[key]).is_file():
                    raise FileNotFoundError(f"Invalid staged planning asset {key}: {parsed[key]}")
            out_file = staged / f"curobo_{side}.yml"
            if not out_file.is_file() or out_file.read_text(encoding="utf-8") != rendered:
                out_file.write_text(rendered, encoding="utf-8")
    return staged


def ensure_vulkan_icd(env: dict[str, str]) -> None:
    """Provide a fallback NVIDIA Vulkan ICD in headless containers when missing on the host."""
    if env.get("VK_ICD_FILENAMES") or env.get("VK_DRIVER_FILES"):
        return
    for d in (Path("/etc/vulkan/icd.d"), Path("/usr/share/vulkan/icd.d")):
        if d.is_dir():
            for json_file in d.glob("*.json"):
                try:
                    if json_file.stat().st_size > 10 and "ICD" in json_file.read_text(encoding="utf-8"):
                        return
                except OSError:
                    continue
    if not (
        ctypes.util.find_library("GLX_nvidia")
        or Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0").is_file()
        or Path("/usr/lib64/libGLX_nvidia.so.0").is_file()
    ):
        return

    icd_path = (Path(os.getenv("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "sagevla" / "nvidia_vulkan_icd.json")
    icd_path.parent.mkdir(parents=True, exist_ok=True)
    if not icd_path.is_file():
        icd_path.write_text(
            json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}),
            encoding="utf-8",
        )
    env["VK_ICD_FILENAMES"] = str(icd_path)
