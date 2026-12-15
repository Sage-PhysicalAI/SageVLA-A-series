"""Stage lightweight symlinks for ``arx_acone`` and ``SageVLA_A2`` into a RoboDojo checkout (no tracked edits)."""

from __future__ import annotations

import os
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROBO_EVAL_DIR = THIS_DIR.parent
ENV_CFG_SRC = THIS_DIR / "env_cfg"


def _ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        return
    os.symlink(src, dst)


def stage_robodojo_acone(robodojo_root: str | Path) -> Path:
    root = Path(robodojo_root).expanduser().resolve()
    if not (root / "XPolicyLab" / "setup_policy_server.py").is_file():
        raise FileNotFoundError(f"Invalid RoboDojo root (missing XPolicyLab/setup_policy_server.py): {root}")

    _ensure_symlink(ROBO_EVAL_DIR / "SageVLA_A2", root / "XPolicyLab" / "policy" / "SageVLA_A2")
    _ensure_symlink(ENV_CFG_SRC / "arx_acone.yml", root / "env_cfg" / "arx_acone.yml")
    _ensure_symlink(ENV_CFG_SRC / "robot" / "acone.yml", root / "env_cfg" / "robot" / "acone.yml")
    _ensure_symlink(
        ENV_CFG_SRC / "robot" / "acone_and_franka_competition.yml",
        root / "env_cfg" / "robot" / "acone_and_franka_competition.yml",
    )
    _ensure_symlink(
        ENV_CFG_SRC / "camera" / "acone_camera_config.yml",
        root / "env_cfg" / "camera" / "acone_camera_config.yml",
    )
    return root


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m evaluation.RoboDojo.acone_embodiment.staging /path/to/RoboDojo")
    stage_robodojo_acone(sys.argv[1])
