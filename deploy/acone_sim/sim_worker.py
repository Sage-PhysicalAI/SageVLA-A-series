"""Isolated RoboTwin SAPIEN subprocess worker communicating over a binary multiprocessing Pipe."""

from __future__ import annotations

import json
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

# Ensure package imports work when invoked directly as a script in sim_python.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.acone_sim.staging import resolve_robotwin_root, stage_acone_embodiment, validate_acone_assets

VIEWS = ("head", "left_wrist", "right_wrist")
FRAME_SHAPE = (480, 640, 3)


def _send_obs_payload(conn: Connection, info: dict, obs: dict | None) -> None:
    conn.send_bytes(json.dumps(info).encode("utf-8"))
    if obs is None:
        return
    conn.send_bytes(np.asarray(obs["state"], dtype="<f4").tobytes())
    for view in VIEWS:
        rgb = obs["images"][view]
        if rgb.dtype != np.uint8 or rgb.shape != FRAME_SHAPE:
            raise ValueError(f"Unexpected frame format for {view}: dtype={rgb.dtype}, shape={rgb.shape}")
        conn.send_bytes(np.ascontiguousarray(rgb).tobytes())


def _compute_status(env, step_cap: int | None) -> str:
    n = env.raw.take_action_cnt
    if env.raw.eval_success:
        return "success"
    if env.done:
        return "failure"
    if step_cap and n >= step_cap:
        return "truncated"
    return "running"


def serve(conn: Connection) -> None:
    env = None
    current_task_key = None
    step_cap = None

    try:
        while True:
            try:
                raw_msg = conn.recv_bytes()
            except EOFError:
                break

            req = json.loads(raw_msg.decode("utf-8"))
            cmd = req.get("cmd")

            try:
                if cmd == "check":
                    rt_root = resolve_robotwin_root(req.get("robotwin"))
                    mesh_count = validate_acone_assets()
                    staged_dir = stage_acone_embodiment()
                    from deploy.acone_sim.overlay.hooks import install_acone_hooks

                    install_acone_hooks(rt_root)
                    from importlib import util as importlib_util
                    import sapien  # noqa: F401
                    import torch
                    from envs._base_task import Base_Task  # noqa: F401

                    if not torch.cuda.is_available():
                        raise RuntimeError("RoboTwin simulator Python cannot access CUDA")
                    has_curobo = importlib_util.find_spec("curobo") is not None
                    _send_obs_payload(
                        conn,
                        {
                            "ok": True,
                            "result": "checked",
                            "robotwin": str(rt_root),
                            "staged_dir": str(staged_dir),
                            "meshes": mesh_count,
                            "curobo": has_curobo,
                        },
                        None,
                    )

                elif cmd == "reset":
                    from deploy.acone_sim.overlay import make

                    rt_root = resolve_robotwin_root(req.get("robotwin"))
                    task = req["task"]
                    renderer = req.get("renderer", "raster")
                    seed = int(req.get("seed", 0))
                    step_cap = req.get("steps")
                    auto_skip = bool(req.get("auto_skip_unstable", True))
                    max_tries = int(req.get("max_seed_tries", 20))

                    task_key = (str(rt_root), task, renderer)
                    if env is None or current_task_key != task_key:
                        if env is not None:
                            env.close()
                        env = make(task, robotwin_root=rt_root, renderer=renderer)
                        current_task_key = task_key

                    from envs.utils.create_actor import UnStableError

                    chosen_seed = seed
                    obs = None
                    for attempt in range(max(1, max_tries if auto_skip else 1)):
                        try:
                            obs = env.reset(chosen_seed)
                            break
                        except UnStableError:
                            if not auto_skip or attempt + 1 >= max_tries:
                                raise
                            chosen_seed += 1

                    if step_cap is not None and int(step_cap) > env.raw.step_lim:
                        env.raw.step_lim = int(step_cap)
                        obs["step_lim"] = env.raw.step_lim

                    status = _compute_status(env, step_cap)
                    info = {
                        "ok": True,
                        "result": status,
                        "step": obs["step"],
                        "step_lim": obs["step_lim"],
                        "seed": chosen_seed,
                        "task": task,
                    }
                    _send_obs_payload(conn, info, obs if status == "running" else None)

                elif cmd == "step":
                    action_bytes = conn.recv_bytes(14 * 4)
                    if env is None:
                        raise RuntimeError("Simulator received 'step' before 'reset'")
                    action = np.frombuffer(action_bytes, dtype="<f4").copy()
                    env.step(action)
                    status = _compute_status(env, step_cap)
                    n = env.raw.take_action_cnt
                    step_lim = env.raw.step_lim
                    obs = env.get_obs() if status == "running" else None
                    _send_obs_payload(
                        conn,
                        {
                            "ok": True,
                            "result": status,
                            "step": n,
                            "step_lim": step_lim,
                        },
                        obs,
                    )

                elif cmd == "close":
                    if env is not None:
                        env.close()
                        env = None
                    _send_obs_payload(conn, {"ok": True, "result": "closed"}, None)
                    break

                else:
                    raise ValueError(f"Unknown simulator worker command: {cmd!r}")

            except Exception as exc:  # noqa: BLE001
                _send_obs_payload(
                    conn,
                    {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    },
                    None,
                )
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe_conn:
        serve(pipe_conn)
