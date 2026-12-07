#!/usr/bin/env python
"""RoboTwin 2.0 closed-loop evaluation of SageVLA-A2 (one task per call, see eval_sagevla_a2.sh).

Automatically inspects the checkpoint's ``config.json``, ``train_config.json`` (when present), and
``stats.json`` to resolve and validate ``action_mode``, ``norm_mode``, ``language_mode`` (Subtask /
Scene / action-only), ``inference_order``, ``num_inference_steps``, history clip settings, and ALOHA
statistics before launching the simulator.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import shutil
import sys
import traceback
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOTWIN_ROOT = REPO_ROOT / "third_party" / "RoboTwin"

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

TASK_NAMES = [
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
]

NORM_FIELDS = {
    "mean_std": ("mean", "std"),
    "min_max": ("min", "max"),
    "q01_q99": ("q01", "q99"),
}
CONTEXT_CAMERAS = ("head_camera", "left_camera", "right_camera")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RoboTwin evaluation for SageVLA-A2 policies.")
    parser.add_argument(
        "--ckpt-path",
        type=str,
        required=True,
        help="Local checkpoint directory (step dir or pretrained_model dir) or Hugging Face repo id.",
    )
    parser.add_argument("--video-dir", type=Path, default=Path("outputs/robotwin/sagevla_a2"))
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--task-idx", type=int, default=0)
    parser.add_argument("--instruction-type", choices=("seen", "unseen"), default="unseen")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-key", default="aloha")
    parser.add_argument(
        "--action-mode",
        choices=("auto", "delta", "abs"),
        default="auto",
        help="Action space mode (auto infers from checkpoint train_config.json, falling back to delta).",
    )
    parser.add_argument(
        "--norm-mode",
        choices=("auto", "mean_std", "min_max", "q01_q99"),
        default="auto",
        help="Normalization mode (auto infers from checkpoint train_config.json, falling back to mean_std).",
    )
    parser.add_argument(
        "--language-mode",
        choices=("auto", "subtask", "scene_subtask", "action_only"),
        default="auto",
        help="Text reasoning fields to decode per chunk (auto follows checkpoint config.json).",
    )
    parser.add_argument(
        "--inference-order",
        choices=("auto", "action_first", "future_first"),
        default="auto",
        help="Sampling order (auto follows checkpoint config.json).",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("auto", "flash_attention_2", "sdpa", "eager"),
        default="sdpa",
        help="Attention backend override (default: sdpa; auto uses checkpoint config.json).",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="Flow-matching Euler steps (default: read from checkpoint config.json).",
    )
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--infer-horizon", type=int, default=25)
    parser.add_argument("--no-history", action="store_true", help="Evaluate without the history clip.")
    parser.add_argument("--vlm-path", type=str, default=None, help="Optional override for vlm_model_name_or_path.")
    parser.add_argument("--ibq-path", type=str, default=None, help="Optional override for ibq_model_name_or_path.")
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Analyze the checkpoint metadata, print the resolved evaluation protocol as JSON, and exit.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def resolve_checkpoint_dir(ckpt_path: str) -> Path:
    """Resolve a local step/pretrained_model directory or download a Hugging Face repo snapshot."""
    candidate = Path(ckpt_path).expanduser()
    if candidate.is_dir():
        if (candidate / "config.json").is_file():
            return candidate.resolve()
        nested = candidate / "pretrained_model"
        if (nested / "config.json").is_file():
            return nested.resolve()
        raise FileNotFoundError(
            f"Missing config.json under {candidate} or {nested}; pass a valid SageVLA-A2 checkpoint directory."
        )

    is_hf_repo = "/" in ckpt_path and not ckpt_path.startswith(("/", ".", "~"))
    if is_hf_repo:
        from huggingface_hub import snapshot_download

        snapshot_dir = Path(snapshot_download(repo_id=ckpt_path))
        if (snapshot_dir / "config.json").is_file():
            return snapshot_dir.resolve()
        nested = snapshot_dir / "pretrained_model"
        if (nested / "config.json").is_file():
            return nested.resolve()
        raise FileNotFoundError(f"Downloaded snapshot for {ckpt_path!r} does not contain config.json.")

    raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")


def resolve_language_fields(config: dict, language_mode: str = "auto") -> tuple[str, ...]:
    """Determine stateless language fields to decode per chunk at RoboTwin evaluation time."""
    mode = (language_mode or "auto").strip().lower()
    if mode == "action_only":
        return ()
    if mode not in {"auto", "subtask", "scene_subtask"}:
        raise ValueError(f"Unsupported language_mode={language_mode!r}")

    generate_subtask = bool(config.get("generate_subtask", False))
    if not generate_subtask:
        if mode != "auto":
            raise ValueError(f"--language-mode={mode!r} requires a checkpoint trained with generate_subtask=True.")
        return ()

    if mode == "subtask":
        return ("Subtask",)
    if mode == "scene_subtask":
        return ("Scene", "Subtask")

    memory_prob = float(config.get("memory_probability", 0.0))
    scene_prob = float(config.get("scene_probability", 0.0))
    subtask_prob = float(config.get("subtask_probability", 1.0))
    if memory_prob >= 1.0:
        raise ValueError(
            "Checkpoint was trained with memory_probability=1.0, while RoboTwin evaluation does not track "
            "closed-loop Memory; pass --language-mode subtask or --language-mode action_only explicitly."
        )

    fields: list[str] = []
    if scene_prob >= 1.0:
        fields.append("Scene")
    if subtask_prob > 0.0:
        fields.append("Subtask")
    if not fields and scene_prob > 0.0:
        fields.append("Scene")
    if not fields:
        raise ValueError("generate_subtask=True requires positive subtask_probability or scene_probability.")
    return tuple(fields)


def analyze_checkpoint(args: argparse.Namespace) -> dict:
    """Inspect checkpoint config, train_config, and stats to resolve and validate eval settings."""
    ckpt_dir = resolve_checkpoint_dir(args.ckpt_path)
    for filename in ("config.json", "stats.json"):
        if not (ckpt_dir / filename).is_file():
            raise FileNotFoundError(f"Incomplete checkpoint at {ckpt_dir}: missing {filename}")

    config = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    policy_type = config.get("type")
    if policy_type != "sagevla_a2":
        raise ValueError(f"Checkpoint policy.type must be 'sagevla_a2', got {policy_type!r}.")

    train_config_path = ckpt_dir / "train_config.json"
    train_dataset = (
        json.loads(train_config_path.read_text(encoding="utf-8")).get("dataset", {})
        if train_config_path.is_file()
        else {}
    )

    saved_action_mode = train_dataset.get("action_mode")
    if args.action_mode == "auto":
        if saved_action_mode in {"delta", "abs"}:
            action_mode = saved_action_mode
        else:
            action_mode = "delta"
            logging.info(
                "train_config.json does not specify dataset.action_mode; defaulting action_mode=%s.",
                action_mode,
            )
    else:
        if saved_action_mode in {"delta", "abs"} and saved_action_mode != args.action_mode:
            raise ValueError(
                f"Requested --action-mode={args.action_mode!r}, but checkpoint train_config.json specifies "
                f"dataset.action_mode={saved_action_mode!r}."
            )
        action_mode = args.action_mode

    saved_norm_mode = train_dataset.get("norm_mode")
    if args.norm_mode == "auto":
        norm_mode = saved_norm_mode if saved_norm_mode in NORM_FIELDS else "mean_std"
    else:
        if saved_norm_mode in NORM_FIELDS and saved_norm_mode != args.norm_mode:
            raise ValueError(
                f"Requested --norm-mode={args.norm_mode!r}, but checkpoint train_config.json specifies "
                f"dataset.norm_mode={saved_norm_mode!r}."
            )
        norm_mode = args.norm_mode

    if train_dataset.get("pad_keys"):
        raise ValueError(
            f"This dual-arm RoboTwin evaluator does not support training pad_keys={train_dataset['pad_keys']!r}."
        )

    stats = json.loads((ckpt_dir / "stats.json").read_text(encoding="utf-8"))
    if args.stats_key not in stats:
        raise ValueError(
            f"stats_key={args.stats_key!r} not found in {ckpt_dir / 'stats.json'}; available keys: {list(stats)}"
        )
    stat_fields = NORM_FIELDS[norm_mode]
    for feature in ("observation.state", "action"):
        entry = stats[args.stats_key].get(feature)
        if not isinstance(entry, dict):
            raise ValueError(f"stats.json[{args.stats_key!r}] is missing {feature!r}.")
        for field_name in stat_fields:
            values = entry.get(field_name)
            if not isinstance(values, list) or len(values) != 14:
                raise ValueError(
                    f"RoboTwin ALOHA requires 14-dim {feature}.{field_name} statistics in stats.json."
                )

    language_fields = resolve_language_fields(config, args.language_mode)

    inference_order = (
        config.get("inference_order", "action_first")
        if args.inference_order == "auto"
        else args.inference_order
    )
    if inference_order not in {"action_first", "future_first"}:
        raise ValueError(f"Unsupported inference_order={inference_order!r}")
    if inference_order == "future_first" and not config.get("predict_future_images", False):
        raise ValueError("future_first requires a checkpoint trained with predict_future_images=True.")

    attn_implementation = (
        config.get("attn_implementation", "sdpa")
        if args.attn_implementation == "auto"
        else args.attn_implementation
    )

    chunk_size = int(config.get("chunk_size", 50))
    if not 0 < args.infer_horizon <= chunk_size:
        raise ValueError(f"--infer-horizon must be in [1, {chunk_size}], got {args.infer_horizon}")

    num_inference_steps = (
        int(config.get("num_inference_steps", 10))
        if args.num_inference_steps is None
        else int(args.num_inference_steps)
    )
    if num_inference_steps <= 0:
        raise ValueError(f"--num-inference-steps must be positive, got {num_inference_steps}")

    context_view_index = int(config.get("context_view_index", 0))
    if not 0 <= context_view_index < len(CONTEXT_CAMERAS):
        raise ValueError(f"Unsupported context_view_index={context_view_index}")
    use_history = (not args.no_history) and float(config.get("hist_probability", 1.0)) > 0.0

    return {
        "ckpt_dir": ckpt_dir,
        "policy_type": policy_type,
        "vlm_model_name_or_path": args.vlm_path or config.get("vlm_model_name_or_path"),
        "ibq_model_name_or_path": args.ibq_path or config.get("ibq_model_name_or_path"),
        "action_mode": action_mode,
        "norm_mode": norm_mode,
        "stats_key": args.stats_key,
        "generate_subtask": bool(config.get("generate_subtask", False)),
        "language_mode": args.language_mode,
        "language_fields": language_fields,
        "inference_order": inference_order,
        "predict_future_images": bool(config.get("predict_future_images", False)),
        "attn_implementation": attn_implementation,
        "chunk_size": chunk_size,
        "infer_horizon": args.infer_horizon,
        "num_inference_steps": num_inference_steps,
        "use_history": use_history,
        "context_camera": CONTEXT_CAMERAS[context_view_index],
        "context_slot_count": int(config.get("context_slot_count", 32)),
        "context_slot_stride": int(config.get("context_slot_stride", 15)),
        "pin_first_frame": bool(config.get("pin_first_frame", False)),
        "train_config_found": train_config_path.is_file(),
    }


def require_robotwin():
    if not (ROBOTWIN_ROOT / "envs").exists():
        raise RuntimeError(
            "RoboTwin is not initialized. Run `git submodule update --init third_party/RoboTwin` "
            "and install RoboTwin dependencies first."
        )

    for path in [
        ROBOTWIN_ROOT,
        ROBOTWIN_ROOT / "policy",
        ROBOTWIN_ROOT / "description" / "utils",
    ]:
        if str(path) not in sys.path:
            sys.path.append(str(path))

    from envs import CONFIGS_PATH
    from envs.utils.create_actor import UnStableError
    from generate_episode_instructions import generate_episode_descriptions

    return CONFIGS_PATH, UnStableError, generate_episode_descriptions


def get_embodiment_config(robot_file: str):
    from omegaconf import OmegaConf

    robot_config_file = Path(robot_file) / "config.yml"
    with open(robot_config_file, "r", encoding="utf-8") as f:
        return OmegaConf.load(f)


def make_env(task_name: str):
    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    return env_class()


def build_task_args(task_config: str, task_name: str, configs_path: str):
    from omegaconf import OmegaConf

    with open(ROBOTWIN_ROOT / "task_config" / f"{task_config}.yml", "r", encoding="utf-8") as f:
        task_args = OmegaConf.to_container(OmegaConf.load(f), resolve=True)

    with open(configs_path + "_embodiment_config.yml", "r", encoding="utf-8") as f:
        embodiment_types = OmegaConf.to_container(OmegaConf.load(f), resolve=True)
    with open(configs_path + "_camera_config.yml", "r", encoding="utf-8") as f:
        camera_cfg = OmegaConf.to_container(OmegaConf.load(f), resolve=True)

    def get_embodiment_file(embodiment_type):
        robot_file = embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise RuntimeError(f"No embodiment file for {embodiment_type}")
        return robot_file

    embodiment_type = task_args["embodiment"]
    head_camera_type = task_args["camera"]["head_camera_type"]
    task_args["head_camera_h"] = camera_cfg[head_camera_type]["h"]
    task_args["head_camera_w"] = camera_cfg[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        robot_file = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[0]))
        task_args["left_robot_file"] = robot_file
        task_args["right_robot_file"] = robot_file
        task_args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        task_args["left_robot_file"] = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[0]))
        task_args["right_robot_file"] = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[1]))
        task_args["embodiment_dis"] = embodiment_type[2]
        task_args["dual_arm_embodied"] = False
    else:
        raise RuntimeError("RoboTwin embodiment list must contain 1 or 3 items.")

    task_args["left_embodiment_config"] = get_embodiment_config(task_args["left_robot_file"])
    task_args["right_embodiment_config"] = get_embodiment_config(task_args["right_robot_file"])
    task_args["task_name"] = task_name
    task_args["task_config"] = task_config
    task_args["eval_mode"] = True
    return task_args


class SageVLAA2Controller:
    """Observation -> action for one RoboTwin episode: history clip, optional Subtask reasoning, and expert chunk."""

    def __init__(self, args: argparse.Namespace, protocol: dict):
        import numpy as np
        import torch

        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.dataset_schemas import get_schema
        from lerobot.datasets.utils import load_json
        from lerobot.policies.sagevla_a2 import SageVLAA2Config, SageVLAA2Policy
        from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import make_processor_transform
        from lerobot.transforms.core import (
            NormalizeTransformFn,
            PadStateAndActionTransformFn,
            RemapImageKeyTransformFn,
            ReorderStateActionTransform,
            ResizeImagesToLongSideFn,
            UnNormalizeTransformFn,
            compose,
        )
        from lerobot.utils.constants import ACTION, OBS_STATE

        ckpt_dir = protocol["ckpt_dir"]
        config = PreTrainedConfig.from_pretrained(ckpt_dir)
        if not isinstance(config, SageVLAA2Config):
            raise ValueError(f"Checkpoint policy.type must be 'sagevla_a2', got {config.type!r}.")
        config.device = None
        config.attn_implementation = protocol["attn_implementation"]
        config.inference_order = protocol["inference_order"]
        config.num_inference_steps = protocol["num_inference_steps"]
        if args.vlm_path:
            config.vlm_model_name_or_path = args.vlm_path
        if args.ibq_path:
            config.ibq_model_name_or_path = args.ibq_path

        self.device = torch.device("cuda")
        self.policy = SageVLAA2Policy.from_pretrained(ckpt_dir, config=config).to(self.device).eval()
        self.config, self.args, self.protocol = config, args, protocol
        self.schema = schema = get_schema(protocol["stats_key"])

        norm_fields = NORM_FIELDS[protocol["norm_mode"]]
        raw_stats = load_json(ckpt_dir / "stats.json")[protocol["stats_key"]]
        stats = {
            key: {name: np.asarray(raw_stats[key][name], dtype=np.float32) for name in norm_fields}
            for key in (OBS_STATE, ACTION)
        }
        self.input_transforms = compose([
            ResizeImagesToLongSideFn(long_side=config.image_resize_long_side, mapping=schema.image_mapping),
            RemapImageKeyTransformFn(mapping=schema.image_mapping),
            NormalizeTransformFn(selected_keys=[OBS_STATE], mode=protocol["norm_mode"], norm_stats=stats),
            PadStateAndActionTransformFn(max_state_dim=config.max_state_dim, max_action_dim=config.max_action_dim),
            ReorderStateActionTransform(state_reorder=schema.state_reorder, action_reorder=schema.action_reorder),
        ])
        self.unnormalize = UnNormalizeTransformFn(
            selected_keys=[ACTION], mode=protocol["norm_mode"], norm_stats=stats
        )
        self.processor = make_processor_transform(config)
        self.processor.action_mode = schema.action_mode
        self.clip_long_side = config.context_resize_long_side or config.image_resize_long_side
        self.reset(args.seed)

    def reset(self, seed: int | None = None):
        import torch

        self.policy.reset()
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        self.plan = deque()
        self.history = {}  # step -> resized context-camera frame
        self.last_language = ""

    def observe(self, observation: dict, step: int):
        """Record the context camera frame of every control step for the history clip."""
        if self.protocol["use_history"]:
            from lerobot.transforms.utils import resize_to_long_side

            image = image_chw(observation["observation"][self.protocol["context_camera"]]["rgb"])
            self.history[step] = resize_to_long_side(image, self.clip_long_side, "bilinear")

    def _log_language(self, subtask_ids, step: int):
        if not subtask_ids:
            return
        text = self.policy.model.decode_subtasks(subtask_ids)[0].strip()
        if text and text != self.last_language:
            self.last_language = text
            logging.info("step=%d | %s", step, text)

    def action(self, observation: dict, instruction: str, step: int):
        import numpy as np
        import torch

        from lerobot.policies.sagevla_a2.context_sampling_sagevla_a2 import hist_slot_indices
        from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import ContextSlot
        from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

        if not self.plan:
            sample = {
                OBS_STATE: torch.from_numpy(np.asarray(observation["joint_action"]["vector"])).float(),
                ACTION: torch.zeros(self.config.chunk_size, 14),
                "task": instruction,
            }
            for name, camera in (("cam_high", "head_camera"), ("cam_left_wrist", "left_camera"),
                                 ("cam_right_wrist", "right_camera")):
                sample[f"{OBS_IMAGES}.{name}"] = image_chw(observation["observation"][camera]["rgb"])
            sample = self.input_transforms(sample)
            sample.pop(ACTION)  # only lets the shared pad/reorder transforms run
            indices = [] if not self.protocol["use_history"] else hist_slot_indices(
                step, 0, count=self.config.context_slot_count, stride=self.config.context_slot_stride,
                pin_first_frame=self.config.pin_first_frame,
            )
            history = [ContextSlot(image=self.history[index], frame_index=index) for index in indices]
            language_fields = self.protocol["language_fields"]
            model_input = self.processor.build_inference(
                sample,
                history=history,
                inference_order=self.protocol["inference_order"],
                generate=language_fields,
            )
            batch = {key: value.unsqueeze(0).to(self.device) for key, value in model_input.items()}
            with torch.no_grad():
                if language_fields:
                    actions, subtask_ids = self.policy.model.sample_actions(
                        batch,
                        num_steps=self.protocol["num_inference_steps"],
                        inference_order=self.protocol["inference_order"],
                        return_subtask_ids=True,
                    )
                    predicted = actions[0, : self.protocol["infer_horizon"]].float().cpu()
                    self._log_language(subtask_ids, step)
                else:
                    predicted = self.policy.model.sample_actions(
                        batch,
                        num_steps=self.protocol["num_inference_steps"],
                        inference_order=self.protocol["inference_order"],
                    )[0, : self.protocol["infer_horizon"]].float().cpu()
            predicted = inverse_reorder(predicted, self.schema.action_reorder, 14)
            predicted = self.unnormalize({ACTION: predicted})[ACTION]
            if self.protocol["action_mode"] == "delta":  # arm joints are deltas to the chunk's initial state
                current = torch.from_numpy(np.asarray(observation["joint_action"]["vector"])).float()
                current[6] = current[13] = 0.0
                predicted = predicted + current
            if not torch.isfinite(predicted).all():
                raise RuntimeError("Policy produced non-finite joint commands.")
            self.plan.extend(predicted.numpy())
        action = self.plan.popleft()
        action[6] = np.clip(action[6], 0, 1)
        action[13] = np.clip(action[13], 0, 1)
        return action


def image_chw(rgb):
    import torch

    return torch.as_tensor(rgb).permute(2, 0, 1).contiguous().float() / 255.0


def inverse_reorder(actions, reorder, width: int):
    """Undo ``ReorderStateActionTransform``: dst slices back to their src positions."""
    if not reorder:
        return actions[..., :width]
    restored = actions.new_zeros((*actions.shape[:-1], width))
    for src_start, src_end, dst_start, dst_end in reorder:
        restored[..., src_start:src_end] = actions[..., dst_start:dst_end]
    return restored


def save_replay_video(video_path: Path, replay_images: list, fps: int):
    import imageio

    video_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(video_path, replay_images, fps=fps)


def maybe_close_env(task_env, *, clear_cache: bool = False):
    try:
        task_env.close_env(clear_cache=clear_cache)
    except TypeError:
        task_env.close_env()
    except Exception:
        logging.debug("Failed to close RoboTwin env cleanly.", exc_info=True)


def infer_once(args: argparse.Namespace, protocol: dict):
    import numpy as np

    if not 0 <= args.task_idx < len(TASK_NAMES):
        raise IndexError(f"task_idx must be in [0, {len(TASK_NAMES) - 1}], got {args.task_idx}")

    configs_path, unstable_error, generate_episode_descriptions = require_robotwin()
    task_name = TASK_NAMES[args.task_idx]
    task_args = build_task_args(args.task_config, task_name, configs_path)
    task_env = make_env(task_name)
    controller = SageVLAA2Controller(args, protocol)

    task_env.suc = 0
    task_env.test_num = 0
    np.random.seed(args.seed)

    seed_start = 100000 * (1 + args.seed)
    seed_cursor = seed_start
    episode_id = 0
    clear_cache_freq = task_args["clear_cache_freq"]
    successful_seed_count = 0

    while successful_seed_count < args.num_episodes:
        render_freq = task_args["render_freq"]
        task_args["render_freq"] = 0
        seed_value = seed_cursor

        try:
            task_env.setup_demo(now_ep_num=episode_id, seed=seed_value, is_test=True, **task_args)
            episode_info = task_env.play_once()
            maybe_close_env(task_env)
        except unstable_error as exc:
            logging.warning("Skipping unstable seed for task=%s seed=%s: %s", task_name, seed_value, exc)
            maybe_close_env(task_env)
            seed_cursor += 1
            task_args["render_freq"] = render_freq
            continue
        except Exception:
            logging.error("Expert rollout failed for task=%s seed=%s", task_name, seed_value)
            logging.error(traceback.format_exc())
            maybe_close_env(task_env)
            seed_cursor += 1
            task_args["render_freq"] = render_freq
            continue

        task_args["render_freq"] = render_freq
        if not (task_env.plan_success and task_env.check_success()):
            seed_cursor += 1
            continue
        successful_seed_count += 1
        task_env.setup_demo(now_ep_num=episode_id, seed=seed_value, is_test=True, **task_args)

        descriptions = generate_episode_descriptions(task_name, [episode_info["info"]], args.num_episodes)
        instruction = str(np.random.choice(descriptions[0][args.instruction_type]))
        task_env.set_instruction(instruction=instruction)

        controller.reset(seed_value)
        replay_images = []
        success, step = False, 0
        while task_env.take_action_cnt < task_env.step_lim:
            observation = task_env.get_obs()
            controller.observe(observation, step)
            replay_images.append(observation["observation"]["head_camera"]["rgb"])
            task_env.take_action(controller.action(observation, task_env.get_instruction(), step), action_type="qpos")
            step += 1
            if task_env.eval_success:
                success = True
                break

        if success:
            task_env.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        suffix = "success" if success else "failure"
        save_replay_video(args.video_dir / f"{suffix}_{successful_seed_count}.mp4", replay_images, args.fps)

        episode_id += 1
        maybe_close_env(task_env, clear_cache=((successful_seed_count + 1) % clear_cache_freq == 0))
        if getattr(task_env, "render_freq", 0):
            task_env.viewer.close()

        task_env.test_num += 1
        print(
            f"\033[93m{task_name}\033[0m | \033[92m{task_args['task_config']}\033[0m\n"
            f"Success rate: \033[96m{task_env.suc}/{task_env.test_num}\033[0m => "
            f"\033[95m{round(task_env.suc / task_env.test_num * 100, 1)}%\033[0m, "
            f"current seed: \033[90m{seed_cursor}\033[0m\n"
        )
        seed_cursor += 1


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )
    logging.getLogger("curobo").setLevel(logging.WARNING)

    protocol = analyze_checkpoint(args)
    printable_protocol = {
        key: (str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value)
        for key, value in protocol.items()
    }
    if args.inspect_only:
        print(json.dumps(printable_protocol, indent=2))
        return

    if args.video_dir.exists():
        shutil.rmtree(args.video_dir)
    args.video_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Starting RoboTwin inference for SageVLA-A2.")
    logging.info(
        "task_idx=%s output=%s | ckpt=%s | action_mode=%s norm_mode=%s language=%s order=%s "
        "horizon=%s steps=%s history=%s(%sx%s) attn=%s",
        args.task_idx,
        args.video_dir,
        protocol["ckpt_dir"],
        protocol["action_mode"],
        protocol["norm_mode"],
        protocol["language_fields"] or "action_only",
        protocol["inference_order"],
        protocol["infer_horizon"],
        protocol["num_inference_steps"],
        protocol["use_history"],
        protocol["context_slot_count"],
        protocol["context_slot_stride"],
        protocol["attn_implementation"],
    )
    infer_once(args, protocol)


if __name__ == "__main__":
    main()
