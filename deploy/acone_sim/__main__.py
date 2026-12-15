"""CLI utilities for the ACOne RoboTwin simulator: list-tasks, check, and smoke."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .calibration import ensure_qwen3_5_patch, resolve_checkpoint_dir
from .robot import SimSession
from .staging import (
    get_task_default_instruction,
    list_tasks,
    resolve_robotwin_root,
    resolve_sim_python,
)


def _cmd_list_tasks(args: argparse.Namespace) -> None:
    rt_root = None
    if args.descriptions:
        try:
            rt_root = resolve_robotwin_root(args.robotwin)
        except FileNotFoundError:
            rt_root = None
    for idx, task in enumerate(list_tasks(), 1):
        if args.descriptions:
            desc = get_task_default_instruction(task, rt_root)
            print(f"{idx:2d}. {task:<28s}  {desc}")
        else:
            print(task)


def _cmd_check(args: argparse.Namespace) -> None:
    rt_root = resolve_robotwin_root(args.robotwin)
    sim_py = resolve_sim_python(args.sim_python)
    print(f"[1/3] RoboTwin root:   {rt_root}")
    print(f"      Sim Python:      {sim_py}")
    with SimSession(robotwin_root=rt_root, sim_python=sim_py) as session:
        info = session.check()
    print(f"[2/3] Simulator OK:    {info['meshes']} ACOne meshes | staged cuRobo cache -> {info['staged_dir']}")

    if not args.sim_only:
        replacement = ensure_qwen3_5_patch()
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.dataset_schemas import get_schema
        from lerobot.datasets.utils import load_json
        from lerobot.policies.sagevla_a2 import SageVLAA2Config  # noqa: F401 -- registers 'sagevla_a2' in draccus

        if not torch.cuda.is_available():
            raise SystemExit("Policy Python cannot access CUDA")
        msg = f"[3/3] Policy env OK:   torch={torch.__version__} (CUDA) | Qwen3.5 patch -> {replacement}"
        if args.ckpt:
            ckpt_dir = resolve_checkpoint_dir(args.ckpt, local_files_only=args.offline)
            cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
            stats = load_json(ckpt_dir / "stats.json")
            robot_type = args.robot_type or ("arx_acone" if "arx_acone" in stats else next(iter(stats)))
            if robot_type not in stats:
                raise SystemExit(
                    f"Checkpoint stats.json keys {list(stats)} do not contain {robot_type!r}. "
                    "Pass --robot-type <key> matching your checkpoint."
                )
            get_schema(robot_type)
            msg += f"\n      Checkpoint OK:   {ckpt_dir} (policy={cfg.type}, robot_type={robot_type})"
        print(msg)
    print("All checks passed.")


def _cmd_smoke(args: argparse.Namespace) -> None:
    from PIL import Image

    with SimSession(robotwin_root=args.robotwin, sim_python=args.sim_python) as session:
        info, obs = session.reset(
            args.task,
            seed=args.seed,
            renderer=args.renderer,
        )
        if obs is None:
            raise RuntimeError(f"Episode terminated immediately on reset: {info}")
        frames = [obs["images"][k] for k in ("head", "left_wrist", "right_wrist")]
        for frame in frames:
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8 or frame.std() <= 1.0:
                raise RuntimeError(f"Invalid rendered camera view: shape={frame.shape}, std={frame.std():.2f}")
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.concatenate(frames, axis=1)).save(args.save, format="PNG")
            print(f"Saved 3-camera view (head | left_wrist | right_wrist) -> {args.save}")

        hold = obs["state"].copy()
        steps_run = 0
        for _ in range(args.steps):
            if obs is None:
                break
            state = obs["state"]
            if state.shape != (14,) or not np.isfinite(state).all():
                raise RuntimeError(f"Invalid 14D state vector: {state}")
            if not np.all((state[[6, 13]] >= 0.0) & (state[[6, 13]] <= 1.0)):
                raise RuntimeError(f"Gripper opening outside [0, 1]: {state[[6, 13]]}")
            info, obs = session.step(hold)
            steps_run += 1
        final_state = hold if obs is None else obs["state"]
        print(
            f"SMOKE PASS | task={args.task} | seed={info.get('seed', args.seed)} | "
            f"steps={steps_run} | state={np.round(final_state, 4).tolist()}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m deploy.acone_sim",
        description="ARX-ACONE RoboTwin digital-twin helper (zero-copy overlay).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-tasks", help="List the 50 supported RoboTwin tasks")
    p_list.add_argument("--descriptions", action="store_true", help="Include canonical task descriptions")
    p_list.add_argument("--robotwin", help="Optional RoboTwin root for canonical descriptions")
    p_list.set_defaults(func=_cmd_list_tasks)

    p_check = sub.add_parser("check", help="Validate RoboTwin overlay, cuRobo cache, CUDA, and optional checkpoint")
    p_check.add_argument("--robotwin", help="Path to RoboTwin checkout (or set ROBOTWIN_ROOT)")
    p_check.add_argument("--sim-python", help="Path to RoboTwin Python binary (or set ROBOTWIN_PYTHON)")
    p_check.add_argument("--sim-only", action="store_true", help="Check only the simulator subprocess")
    p_check.add_argument("--ckpt", help="Optional checkpoint dir or HuggingFace repo ID to validate")
    p_check.add_argument("--robot-type", help="Optional stats.json / schema key override")
    p_check.add_argument("--offline", action="store_true", help="Resolve HuggingFace cache offline only")
    p_check.set_defaults(func=_cmd_check)

    p_smoke = sub.add_parser("smoke", help="Render 3 ACOne cameras and step 30 ticks without any model weights")
    p_smoke.add_argument("task", choices=list_tasks(), help="RoboTwin task name")
    p_smoke.add_argument("--robotwin", help="Path to RoboTwin checkout (or set ROBOTWIN_ROOT)")
    p_smoke.add_argument("--sim-python", help="Path to RoboTwin Python binary (or set ROBOTWIN_PYTHON)")
    p_smoke.add_argument("--renderer", choices=("raster", "rt"), default="raster")
    p_smoke.add_argument("--seed", type=int, default=0)
    p_smoke.add_argument("--steps", type=int, default=30)
    p_smoke.add_argument("--save", type=Path, help="Optional PNG path for concatenated 3-camera snapshot")
    p_smoke.set_defaults(func=_cmd_smoke)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
