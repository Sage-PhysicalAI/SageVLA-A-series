"""RoboDojo simulator client rollout loop for ``SageVLA_A2``.

Runs inside the simulator's Python environment (no PyTorch or LeRobot imports).
The policy's history buffer requires one head-camera frame per environment step,
whereas the WebSocket client requests a full action chunk once every ``infer_horizon``
steps. Intermediate head-camera frames observed while executing the chunk are attached
to the next observation under ``obs["ctx_frames"]`` (oldest first).
"""

from __future__ import annotations

_HEAD_CAMERAS = ("cam_head", "cam_high", "head_camera")


def _head_frame(obs: dict):
    vision = obs["vision"]
    for name in _HEAD_CAMERAS:
        if name in vision:
            image = vision[name]
            if isinstance(image, dict):
                for key in ("color", "rgb"):
                    if key in image:
                        return image[key]
            else:
                return image
    raise KeyError(f"No head camera among {_HEAD_CAMERAS}; got {sorted(vision)}")


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    pending = []

    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        obs["ctx_frames"] = pending
        pending = []
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break
            obs = TASK_ENV.get_obs()
            pending.append(_head_frame(obs))


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    pending = {}

    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        for env_idx, obs in zip(env_idx_list, obs_list):
            obs["ctx_frames"] = pending.pop(env_idx, [])
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)

        chunk_size = len(actions[0])
        for action_idx in range(chunk_size):
            TASK_ENV.take_action_batch([env_actions[action_idx] for env_actions in actions], env_idx_list)
            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break
            running = set(TASK_ENV.get_running_env_idx_list())
            active = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running]
            actions = [actions[i] for i in active]
            env_idx_list = [env_idx_list[i] for i in active]
            obs_list = TASK_ENV.get_obs_batch(env_idx_list)
            for env_idx, obs in zip(env_idx_list, obs_list):
                pending.setdefault(env_idx, []).append(_head_frame(obs))
