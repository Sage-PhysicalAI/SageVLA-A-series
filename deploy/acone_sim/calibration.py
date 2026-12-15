"""ACOne motor-to-simulation gripper calibration, checkpoint resolution, and Qwen3.5 runtime patch."""

from __future__ import annotations

import os
import sys
from importlib import metadata, util
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
DEFAULT_PRETRAINED_CKPT = "InternRobotics/SageVLA-A2-base"
VIEWS = ("head", "left_wrist", "right_wrist")
FINGERS = [6, 13]
GRIPPER_MODES = ("auto", "binary", "linear", "normalized")
DEFAULT_MOTOR_OPEN = -3.4
DEFAULT_MOTOR_CLOSE = -1.5


def infer_gripper_mode(requested_mode: str, gripper_stat_mean=None) -> str:
    """Resolve ``auto`` gripper mapping from checkpoint action statistics.

    Real ARX-ACONE logs gripper motor travel in ``[-3.4, 0.0]`` (mean around ``-2.3``),
    whereas simulator-native datasets log normalized openings in ``[0.0, 1.0]``.
    """
    if requested_mode not in GRIPPER_MODES:
        raise ValueError(f"Unknown gripper mode {requested_mode!r}; expected one of {GRIPPER_MODES}")
    if requested_mode != "auto":
        return requested_mode
    if gripper_stat_mean is not None:
        mean_val = float(np.mean(np.asarray(gripper_stat_mean, dtype=np.float32)))
        if mean_val >= -0.2:
            return "normalized"
    return "binary"


def motor_state(
    state,
    mode: str = "binary",
    *,
    motor_open: float = DEFAULT_MOTOR_OPEN,
    motor_close: float = DEFAULT_MOTOR_CLOSE,  # noqa: ARG001 - kept for symmetric call sites
) -> np.ndarray:
    """Convert simulator 14D state (measured finger travel normalized to ``[0, 1]``) into motor units.

    * ``binary`` / ``linear``: scales measured ``[0, 1]`` finger travel by ``motor_open`` (``-3.4``),
      preserving physical object-thickness feedback when clamped on objects.
    * ``normalized``: passes ``[0, 1]`` through unchanged.
    """
    q = np.array(state, dtype=np.float32, copy=True)
    if q.shape != (14,) or not np.isfinite(q).all() or np.any((q[FINGERS] < -1e-4) | (q[FINGERS] > 1.0 + 1e-4)):
        raise ValueError("Expected 14 finite measured values with normalized gripper openings in [0, 1]")
    q[FINGERS] = np.clip(q[FINGERS], 0.0, 1.0)
    if mode in ("binary", "linear"):
        q[FINGERS] *= np.float32(motor_open)
    elif mode != "normalized":
        raise ValueError(f"Unsupported gripper mode: {mode!r}")
    return q


def simulation_targets(
    motor_commands,
    mode: str = "binary",
    *,
    motor_open: float = DEFAULT_MOTOR_OPEN,
    motor_close: float = DEFAULT_MOTOR_CLOSE,
) -> np.ndarray:
    """Convert policy ``[T, 14]`` commands into simulator 14D targets (normalized ``[0, 1]`` grippers).

    * ``binary`` (default): ``0.0`` (closed) when ``g > motor_close``, else ``1.0`` (open).
    * ``linear``: continuous ``clip(g / motor_open, 0, 1)``.
    * ``normalized``: ``clip(g, 0, 1)``.
    """
    a = np.array(motor_commands, dtype=np.float32, copy=True)
    if a.ndim != 2 or a.shape[1] != 14 or not np.isfinite(a).all():
        raise ValueError("Expected finite [T, 14] action commands")
    g = a[:, FINGERS]
    if mode == "binary":
        a[:, FINGERS] = np.where(g > np.float32(motor_close), np.float32(0.0), np.float32(1.0))
    elif mode == "linear":
        a[:, FINGERS] = np.clip(g / np.float32(motor_open), 0.0, 1.0)
    elif mode == "normalized":
        a[:, FINGERS] = np.clip(g, 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported gripper mode: {mode!r}")
    return a


class _QwenReplacementFinder:
    """Process-local import hook so simulation works even if site-packages transformers wasn't overwritten."""

    target_module = "transformers.models.qwen3_5.modeling_qwen3_5"

    def __init__(self, replacement_path: Path):
        self.replacement_path = replacement_path

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.target_module:
            return util.spec_from_file_location(fullname, self.replacement_path)
        return None


_INSTALLED_FINDER: _QwenReplacementFinder | None = None


def ensure_qwen3_5_patch(repo_root: str | Path | None = None) -> Path:
    """Ensure the repository's patched ``modeling_qwen3_5.py`` is active in this Python process."""
    global _INSTALLED_FINDER
    repo = Path(repo_root or REPO_ROOT).resolve()
    src = repo / "src"
    replacement = src / "lerobot/policies/sagevla_a2/transformers_replace/models/qwen3_5/modeling_qwen3_5.py"
    if not replacement.is_file():
        raise FileNotFoundError(f"Missing official Qwen3.5 replacement file: {replacement}")

    for entry in (str(repo), str(src)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    tf_ver = metadata.version("transformers")
    if tf_ver != "5.2.0":
        raise RuntimeError(f"SageVLA-A2 requires transformers==5.2.0, found transformers=={tf_ver}")

    mod_name = _QwenReplacementFinder.target_module
    if mod_name in sys.modules:
        loaded = Path(getattr(sys.modules[mod_name], "__file__", "")).resolve()
        if loaded != replacement and loaded.read_bytes() != replacement.read_bytes():
            raise RuntimeError(
                f"{mod_name} was already imported from an unpatched file ({loaded}). "
                "Call ensure_qwen3_5_patch() before importing transformers Qwen3.5 or copy transformers_replace."
            )
        return loaded

    if _INSTALLED_FINDER is None:
        _INSTALLED_FINDER = _QwenReplacementFinder(replacement)
        sys.meta_path.insert(0, _INSTALLED_FINDER)
    return replacement


def resolve_checkpoint_dir(ckpt: str | Path = DEFAULT_PRETRAINED_CKPT, *, local_files_only: bool = False) -> Path:
    """Resolve a local checkpoint folder (or training run root) or HuggingFace repo ID to a local directory."""
    raw = os.path.expandvars(str(ckpt))
    candidate = Path(raw).expanduser()
    if not candidate.exists() and raw == DEFAULT_PRETRAINED_CKPT:
        local_default = REPO_ROOT / "checkpoints" / "SageVLA-A2-base"
        if (local_default / "config.json").is_file():
            return local_default.resolve()
    if candidate.exists():
        path = candidate.resolve()
        if (path / "config.json").is_file():
            return path
        if (path / "pretrained_model" / "config.json").is_file():
            return path / "pretrained_model"
        steps = sorted(p for p in (path / "checkpoints").glob("*/pretrained_model") if (p / "config.json").is_file())
        if steps:
            return steps[-1]
        raise FileNotFoundError(f"No config.json found under {path}")

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=raw, local_files_only=local_files_only)).resolve()
