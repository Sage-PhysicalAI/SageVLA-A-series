"""XPolicyLab WebSocket ``Model`` for SageVLA-A2 on RoboDojo.

Defaults to zero-shot ``InternRobotics/SageVLA-A2-base`` on the ``arx_acone`` embodiment
(``stats_key="arx_acone"``, ``delta``, physical state feedback ``measured_s * -3.4`` + ``-1.8`` binary gripper control),
and also supports ``InternRobotics/SageVLA-A2-RoboDojo`` (``stats_key="unified_robot"``, ``abs``, normalized grippers).
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

_REAL_DIR = Path(__file__).resolve().parent
_SAGE_ROOT = Path(os.environ.get("SAGE_REPO_ROOT", _REAL_DIR.parents[2])).resolve()
_SAGE_SRC = _SAGE_ROOT / "src"


def _discover_robodojo_root() -> Path:
    if os.environ.get("ROBODOJO_ROOT"):
        return Path(os.environ["ROBODOJO_ROOT"]).expanduser().resolve()
    logical = Path(__file__).parent
    for parent in (logical.parent.parent.parent, _SAGE_ROOT / "third_party" / "RoboDojo", _SAGE_ROOT.parent / "RoboDojo"):
        if (parent / "XPolicyLab" / "model_template.py").is_file():
            return parent.resolve()
    raise FileNotFoundError(
        "Cannot locate RoboDojo root (expected XPolicyLab/model_template.py). Export ROBODOJO_ROOT=/path/to/RoboDojo."
    )


_ROBODOJO_ROOT = _discover_robodojo_root()
for _entry in (str(_ROBODOJO_ROOT), str(_ROBODOJO_ROOT / "XPolicyLab"), str(_SAGE_ROOT), str(_SAGE_SRC)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from deploy.acone_sim.calibration import (  # noqa: E402
    DEFAULT_MOTOR_OPEN,
    DEFAULT_PRETRAINED_CKPT,
    ensure_qwen3_5_patch,
    infer_gripper_mode,
    motor_state,
    resolve_checkpoint_dir,
    simulation_targets,
)

ensure_qwen3_5_patch(_SAGE_ROOT)

from XPolicyLab.model_template import ModelTemplate  # noqa: E402
from XPolicyLab.utils.process_data import (  # noqa: E402
    decode_image_bit,
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.dataset_schemas import get_schema  # noqa: E402
from lerobot.datasets.utils import load_json  # noqa: E402
from lerobot.policies.sagevla_a2 import SageVLAA2Config, SageVLAA2Policy  # noqa: E402, F401
from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import make_processor_transform  # noqa: E402
from lerobot.policies.sagevla_a2.context_sampling_sagevla_a2 import hist_slot_indices  # noqa: E402
from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import (  # noqa: E402
    LANGUAGE_FIELDS,
    ContextSlot,
    resolve_local_snapshot,
)
from lerobot.policies.sagevla_a2.transform_sagevla_a2 import parse_language_segment  # noqa: E402
from lerobot.transforms.core import (  # noqa: E402
    NormalizeTransformFn,
    RemapImageKeyTransformFn,
    ReorderStateActionTransform,
    ResizeImagesToLongSideFn,
    UnNormalizeTransformFn,
    compose,
)
from lerobot.transforms.utils import resize_to_long_side  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.hasHandlers():
    logger.addHandler(logging.StreamHandler())

CAMERAS = (
    ("cam_head", "cam_high", "head_camera"),
    ("cam_left_wrist", "left_camera"),
    ("cam_right_wrist", "right_camera"),
)
GRIPPER_DIMS = [6, 13]
ROBODOJO_DEFAULT_GRIPPER_CLOSE = -1.8
# RoboDojo's arx_x5 names the arm on the head camera's image-right "left" (arm_0 / cam_left_wrist),
# whereas real ARX-ACONE data puts the left arm on the image-left.
ARM_SWAP = [*range(7, 14), *range(0, 7)]
STAT_KEYS = ("min", "max", "mean", "std", "q01", "q99")


def _vision_image(vision: dict, names: tuple[str, ...]) -> Any:
    for name in names:
        if name in vision:
            image = vision[name]
            if isinstance(image, dict):
                for key in ("color", "rgb"):
                    if key in image:
                        return image[key]
            else:
                return image
    raise KeyError(f"No camera among {names}; got {sorted(vision)}")


def _hwc_uint8(image: Any) -> np.ndarray:
    if isinstance(image, (bytes, bytearray, memoryview)):
        image = decode_image_bit(image)
    image = np.asarray(image)
    if image.ndim == 1 and image.dtype == np.uint8:
        image = decode_image_bit(image)
    if image.ndim != 3:
        raise ValueError(f"Expected HWC image, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        image = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    elif image.dtype != np.uint8:
        image = image.astype(np.uint8)
    if image.shape[-1] not in (1, 3) and image.shape[0] in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    return np.ascontiguousarray(image[..., :3])


def _chw_float(image_hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image_hwc).permute(2, 0, 1).contiguous().float().div_(255.0)


def _prompt(obs: dict, default: str | None) -> str:
    for key in ("instruction", "prompt", "task", "language_instruction"):
        value = obs.get(key)
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        if isinstance(value, (list, tuple)) and value:
            value = value[0]
        if isinstance(value, str) and value.strip():
            return value.strip()
    if default:
        return str(default)
    raise ValueError("Observation carries no instruction and deploy.yml sets no prompt/instruction")


def _composed_stats(raw_stats: dict, schema, feature: str) -> dict[str, np.ndarray]:
    if feature in raw_stats and "mean" in raw_stats[feature]:
        entry = raw_stats[feature]
        return {k: np.atleast_1d(np.asarray(entry[k], dtype=np.float32)) for k in STAT_KEYS if k in entry}
    sub_keys = schema.feature_mapping[feature]
    return {
        stat_key: np.concatenate([np.atleast_1d(np.asarray(raw_stats[k][stat_key], dtype=np.float32)) for k in sub_keys])
        for stat_key in STAT_KEYS
        if all(stat_key in raw_stats[k] for k in sub_keys)
    }


def _inverse_reorder(actions: torch.Tensor, reorder_spec, width: int) -> torch.Tensor:
    if not reorder_spec:
        return actions[..., :width]
    restored = actions.new_zeros((*actions.shape[:-1], width))
    for src_start, src_end, dst_start, dst_end in reorder_spec:
        restored[..., src_start:src_end] = actions[..., dst_start:dst_end]
    return restored


def _as_optional_bool(val: Any) -> bool | None:
    if val is None or isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("", "auto", "none", "null"):
        return None
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"Expected boolean or 'auto', got {val!r}")


@dataclass
class _EnvState:
    step: int = -1
    frames: dict[int, torch.Tensor] = field(default_factory=dict)
    sample: dict | None = None
    policy_state: torch.Tensor | None = None
    language: dict[str, str] = field(default_factory=dict)
    subtask: str | None = None
    memory: str | None = None
    replan_count: int = 0


class Model(ModelTemplate):
    """Unified XPolicyLab WebSocket Model for SageVLA-A2 on RoboDojo."""

    def __init__(self, model_cfg: dict):
        self.cfg = dict(model_cfg)
        self.offline = bool(_as_optional_bool(self.cfg.get("offline")) or False)
        if self.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self.action_type = self.cfg.get("action_type") or "joint"
        if self.action_type != "joint":
            raise ValueError(
                f"SageVLA_A2 RoboDojo policy expects action_type='joint' "
                f"(pass --action-type joint to robodojo.sh), got {self.action_type!r}"
            )
        self.env_cfg_type = self.cfg.get("env_cfg_type") or "arx_acone"
        if str(self.env_cfg_type) in ("arx_acone", "acone"):
            self.robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
        else:
            self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.default_prompt = self.cfg.get("prompt") or self.cfg.get("task_name")
        self.instruction_override = self.cfg.get("instruction")

        self.infer_horizon = int(self.cfg.get("infer_horizon", 50))
        self.use_history = bool(_as_optional_bool(self.cfg.get("use_history")) is not False)
        self.pin_first_frame = _as_optional_bool(self.cfg.get("pin_first_frame"))
        self.include_task = bool(_as_optional_bool(self.cfg.get("include_task")) is not False)
        self.track_memory = bool(_as_optional_bool(self.cfg.get("track_memory")) or False)
        self.gripper_open = float(self.cfg.get("gripper_open", DEFAULT_MOTOR_OPEN))
        self.gripper_close = float(self.cfg.get("gripper_close", ROBODOJO_DEFAULT_GRIPPER_CLOSE))
        save_future = self.cfg.get("save_future_dir")
        self.save_future_dir = Path(save_future) if save_future else None

        torch.manual_seed(int(self.cfg.get("seed") or 0))
        self._build()
        self.model = self.policy
        self.reset()

    def _resolve_stats_key(self, all_stats: dict) -> str:
        req = self.cfg.get("stats_key")
        if req and str(req).strip().lower() not in ("auto", "none", "null"):
            key = str(req).strip()
            if key not in all_stats:
                raise KeyError(f"stats_key={key!r} not found in stats.json (available: {list(all_stats)})")
            return key
        for preferred in ("unified_robot", "arx_acone", "arx_x5"):
            if preferred in all_stats:
                return preferred
        if len(all_stats) == 1:
            return next(iter(all_stats))
        raise ValueError(f"Cannot auto-select stats_key from {list(all_stats)}; set stats_key explicitly.")

    def _resolve_action_mode(self, ckpt_dir: Path, stats_key: str) -> str:
        req = self.cfg.get("action_mode")
        if req and str(req).strip().lower() not in ("auto", "none", "null"):
            mode = str(req).strip().lower()
            if mode not in ("abs", "delta"):
                raise ValueError(f"action_mode must be 'abs', 'delta', or 'auto'; got {req!r}")
            return mode
        train_cfg_file = ckpt_dir / "train_config.json"
        if train_cfg_file.is_file():
            try:
                mode = load_json(train_cfg_file).get("dataset", {}).get("action_mode")
                if mode in ("abs", "delta"):
                    return mode
            except Exception:  # noqa: BLE001
                pass
        return "abs" if stats_key == "unified_robot" else "delta"

    def _resolve_reasoning(self, stats_key: str) -> tuple[tuple[str, ...], str]:
        raw_mode = str(self.cfg.get("reasoning_mode") or "auto").strip().lower()
        if raw_mode in ("auto", "null"):
            reasoning_mode = "text" if stats_key == "arx_acone" else "none"
        elif raw_mode in ("text", "text_image", "none"):
            reasoning_mode = raw_mode
        else:
            raise ValueError(f"Unknown reasoning_mode {raw_mode!r}; expected auto, text, text_image, or none")

        generate: tuple[str, ...] = () if reasoning_mode == "none" else ("Memory", "Scene", "Subtask")
        order = "future_first" if reasoning_mode == "text_image" else "action_first"

        explicit_gen = self.cfg.get("generate_language")
        if explicit_gen is not None and str(explicit_gen).strip().lower() not in ("", "null", "none"):
            items = (
                [x.strip() for x in explicit_gen.split(",") if x.strip()]
                if isinstance(explicit_gen, str)
                else [str(x).strip() for x in explicit_gen if str(x).strip()]
            )
            unknown = sorted(set(items) - set(LANGUAGE_FIELDS))
            if unknown:
                raise ValueError(f"Unknown generate_language fields {unknown}; expected subset of {LANGUAGE_FIELDS}")
            generate = tuple(f for f in LANGUAGE_FIELDS if f in items)

        explicit_order = self.cfg.get("inference_order")
        if explicit_order and str(explicit_order).strip().lower() not in ("auto", "null", "none"):
            order = str(explicit_order).strip().lower()
        if order not in ("action_first", "future_first"):
            raise ValueError(f"inference_order must be 'action_first' or 'future_first', got {order!r}")
        return generate, order

    def _build(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("SageVLA-A2 RoboDojo policy server requires CUDA")
        self.device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True

        self.ckpt_dir = resolve_checkpoint_dir(
            self.cfg.get("ckpt_path") or DEFAULT_PRETRAINED_CKPT, local_files_only=self.offline
        )
        all_stats = load_json(self.ckpt_dir / "stats.json")
        self.stats_key = self._resolve_stats_key(all_stats)
        self.action_mode = self._resolve_action_mode(self.ckpt_dir, self.stats_key)
        self.generate_language, self.inference_order = self._resolve_reasoning(self.stats_key)
        if self.track_memory and "Subtask" not in self.generate_language:
            raise ValueError("track_memory=true requires Subtask in generate_language (e.g. reasoning_mode='text')")

        swap_opt = _as_optional_bool(self.cfg.get("swap_arms"))
        self.swap_arms = (
            (self.stats_key == "arx_acone" and str(self.env_cfg_type) == "arx_x5") if swap_opt is None else swap_opt
        )

        config = PreTrainedConfig.from_pretrained(self.ckpt_dir)
        if self.pin_first_frame is None:
            self.pin_first_frame = config.pin_first_frame
        config.pin_first_frame = self.pin_first_frame

        self.inference_action_type = str(self.cfg.get("inference_action_type") or "fm").strip().lower()
        if self.inference_action_type not in ("fm", "fast"):
            raise ValueError(f"inference_action_type must be 'fm' or 'fast', got {self.inference_action_type!r}")

        def _try_resolve_local(repo_or_path: str, *, required: bool) -> str:
            try:
                return str(resolve_local_snapshot(repo_or_path))
            except Exception:  # noqa: BLE001
                if hf_home := os.environ.get("HF_HOME"):
                    alt = Path(hf_home).expanduser() / "hub" / repo_or_path
                    if alt.is_dir():
                        return str(alt.resolve())
                if self.offline and required:
                    raise
                return repo_or_path

        config.vlm_model_name_or_path = _try_resolve_local(
            str(self.cfg.get("qwen_path") or config.vlm_model_name_or_path), required=True
        )
        if getattr(config, "action_tokenizer_name", None):
            config.action_tokenizer_name = _try_resolve_local(
                str(config.action_tokenizer_name), required=(self.inference_action_type == "fast")
            )
        if getattr(config, "ibq_model_name_or_path", None):
            config.ibq_model_name_or_path = _try_resolve_local(
                str(config.ibq_model_name_or_path),
                required=(self.inference_order == "future_first" and self.save_future_dir is not None),
            )

        config.device, config.dtype, config.attn_implementation = None, "bfloat16", "sdpa"
        config.inference_order = self.inference_order
        config.future_first_probability = 1.0 if self.inference_order == "future_first" else 0.0
        if self.cfg.get("num_inference_steps"):
            config.num_inference_steps = int(self.cfg["num_inference_steps"])
        self.config = config
        self.infer_horizon = min(self.infer_horizon, config.chunk_size)

        logger.info("Loading SageVLA-A2 checkpoint from %s ...", self.ckpt_dir)
        self.policy = SageVLAA2Policy.from_pretrained(self.ckpt_dir, config=config).to(self.device).eval()

        schema = get_schema(self.stats_key)
        if len(schema.image_mapping) != 3:
            raise RuntimeError(f"Schema {self.stats_key!r} maps {len(schema.image_mapping)} cameras; expected 3")
        self.schema = schema
        self.image_keys = sorted(schema.image_mapping, key=schema.image_mapping.get)
        self.head_key = self.image_keys[config.context_view_index]

        raw_stats = all_stats[self.stats_key]
        state_stats = _composed_stats(raw_stats, schema, OBS_STATE)
        action_stats = _composed_stats(raw_stats, schema, ACTION)
        self.action_dim = int(action_stats["mean"].shape[-1])
        if self.action_dim != 14 or state_stats["mean"].shape[-1] != 14:
            raise ValueError(f"Schema {self.stats_key!r} must have 14-D dual-arm state/action, got {self.action_dim}")

        req_gripper_mode = str(self.cfg.get("gripper_mode") or "auto").strip().lower()
        self.gripper_mode = infer_gripper_mode(req_gripper_mode, action_stats["mean"][GRIPPER_DIMS])
        self.action_mask = schema.action_mask.to(torch.bool)
        if self.action_mask.numel() == 0:
            self.action_mask = torch.tensor(([True] * 6 + [False]) * 2, dtype=torch.bool)

        self.clip_long_side = config.context_resize_long_side or config.image_resize_long_side
        self.input_transforms = compose([
            ResizeImagesToLongSideFn(long_side=config.image_resize_long_side, mapping=schema.image_mapping),
            RemapImageKeyTransformFn(mapping=schema.image_mapping),
            NormalizeTransformFn(selected_keys=[OBS_STATE], mode="mean_std", norm_stats={OBS_STATE: state_stats}),
        ])
        self.reorder_state = ReorderStateActionTransform(state_reorder=schema.state_reorder)
        self.unnormalize = UnNormalizeTransformFn(
            selected_keys=[ACTION], mode="mean_std", norm_stats={ACTION: action_stats}
        )
        self.processor = make_processor_transform(config)
        self.processor.action_mode = schema.action_mode
        self.future_view_indices = (
            tuple(config.future_image_indices[:2])
            if self.inference_order == "future_first"
            else (config.context_view_index,)
        )
        self.hist_count = config.context_slot_count if self.use_history else 0
        self.hist_stride = config.context_slot_stride

        logger.info(
            "SageVLA_A2 Ready | stats_key=%s | action_mode=%s | gripper_mode=%s (open=%.1f, close=%.2f) | "
            "swap_arms=%s | order=%s | generate=%s | horizon=%d | history=%dx%d",
            self.stats_key,
            self.action_mode,
            self.gripper_mode,
            self.gripper_open,
            self.gripper_close,
            self.swap_arms,
            self.inference_order,
            self.generate_language or "none",
            self.infer_horizon,
            self.hist_count,
            self.hist_stride,
        )

    # ------------------------------------------------------------------ XPolicyLab API
    def reset(self) -> None:
        self.policy.reset()
        self._envs: dict[int, _EnvState] = {}
        self._latest_env = 0
        self._latest_batch: list[int] = [0]

    def update_obs(self, obs: dict) -> None:
        env_idx = int(obs.get("env_idx", 0))
        env = self._envs.setdefault(env_idx, _EnvState())
        for frame in obs.get("ctx_frames") or ():
            self._push_frame(env, _hwc_uint8(frame))

        vision = obs["vision"]
        cameras = (CAMERAS[0], CAMERAS[2], CAMERAS[1]) if self.swap_arms else CAMERAS
        images = {
            key: _hwc_uint8(_vision_image(vision, names)) for key, names in zip(self.image_keys, cameras, strict=True)
        }
        self._push_frame(env, images[self.head_key])

        sim_state = np.asarray(
            pack_robot_state(obs, self.action_type, self.robot_action_dim_info, source_type="obs"),
            dtype=np.float32,
        )
        if self.swap_arms:
            sim_state = sim_state[ARM_SWAP]
        sim_state[GRIPPER_DIMS] = np.clip(sim_state[GRIPPER_DIMS], 0.0, 1.0)

        policy_qpos = motor_state(
            sim_state,
            mode=self.gripper_mode,
            motor_open=self.gripper_open,
            motor_close=self.gripper_close,
        )
        policy_state_tensor = torch.from_numpy(policy_qpos)

        sample = {key: _chw_float(image) for key, image in images.items()}
        sample[OBS_STATE] = policy_state_tensor.clone()
        sample["task"] = str(self.instruction_override or _prompt(obs, self.default_prompt))
        sample = self.input_transforms(sample)
        sample[OBS_STATE] = F.pad(sample[OBS_STATE], (0, self.config.max_state_dim - sample[OBS_STATE].shape[-1]))
        sample = self.reorder_state(sample)

        env.sample = sample
        env.policy_state = policy_state_tensor
        self._latest_env = env_idx

    def update_obs_batch(self, obs_list: list[dict]) -> None:
        self._latest_batch = []
        for i, obs in enumerate(obs_list):
            obs.setdefault("env_idx", i)
            self.update_obs(obs)
            self._latest_batch.append(int(obs["env_idx"]))

    def get_action(self, **kwargs) -> list[dict]:
        return self._infer(self._latest_env)

    def get_action_batch(self, env_idx_list=None, **kwargs) -> list[list[dict]]:
        return [self._infer(int(i)) for i in (env_idx_list or self._latest_batch)]

    # ------------------------------------------------------------------ internals
    def _push_frame(self, env: _EnvState, image_hwc: np.ndarray) -> None:
        env.step += 1
        if self.hist_count == 0:
            return
        frame = resize_to_long_side(_chw_float(image_hwc), self.clip_long_side, "bilinear")
        env.frames[env.step] = frame.mul(255.0).round().clamp(0, 255).to(torch.uint8)
        oldest = env.step - self.hist_count * self.hist_stride
        for old in [i for i in env.frames if i < oldest and not (self.pin_first_frame and i == 0)]:
            del env.frames[old]

    def _history(self, env: _EnvState) -> list[ContextSlot]:
        if self.hist_count == 0 or env.step < 0:
            return []
        indices = hist_slot_indices(
            env.step,
            0,
            count=self.hist_count,
            stride=self.hist_stride,
            pin_first_frame=bool(self.pin_first_frame),
        )
        return [ContextSlot(image=env.frames[i].float().div(255.0), frame_index=i) for i in indices if i in env.frames]

    @torch.inference_mode()
    def _infer(self, env_idx: int) -> list[dict]:
        env = self._envs.get(env_idx)
        if env is None or env.sample is None or env.policy_state is None:
            raise AssertionError(f"update_obs must be called before get_action (env {env_idx})")

        given = {"Memory": env.memory} if (self.track_memory and env.memory) else {}
        generate = tuple(name for name in self.generate_language if name not in given)
        model_input = self.processor.build_inference(
            env.sample,
            history=self._history(env),
            include_task=self.include_task,
            inference_order=self.inference_order,
            view_indices=self.future_view_indices,
            language=given,
            generate=generate,
        )
        batch = {
            key: (t.to(torch.bfloat16) if (t := torch.as_tensor(val).unsqueeze(0).to(self.device)).is_floating_point() else t)
            for key, val in model_input.items()
        }

        if self.inference_action_type == "fm":
            need_future = self.save_future_dir is not None and self.inference_order == "future_first"
            raw_out = self.policy.model.sample_actions(
                batch,
                inference_order=self.inference_order,
                return_future_tokens=need_future,
                return_subtask_ids=bool(generate),
            )
            if need_future and generate:
                chunk_tensor, future_tokens, subtask_ids = raw_out
            elif need_future:
                chunk_tensor, future_tokens, subtask_ids = raw_out[0], raw_out[1], None
            elif generate:
                chunk_tensor, future_tokens, subtask_ids = raw_out[0], None, raw_out[1]
            else:
                chunk_tensor, future_tokens, subtask_ids = raw_out, None, None

            if subtask_ids is not None:
                segment = parse_language_segment(self.policy.model.decode_subtasks(subtask_ids)[0])
                subtask = segment.get("Subtask")
                if segment != env.language:
                    logger.info("env=%d step=%d language=%s", env_idx, env.step, segment)
                    env.language = segment
                if subtask and subtask != env.subtask:
                    if self.track_memory and env.subtask:
                        env.memory = env.subtask
                    env.subtask = subtask

            if future_tokens and self.save_future_dir is not None:
                from PIL import Image

                self.save_future_dir.mkdir(parents=True, exist_ok=True)
                for cam_idx, img in self.policy.model.decode_future_images(future_tokens).items():
                    arr = (img[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    Image.fromarray(arr).save(
                        self.save_future_dir / f"env{env_idx}_replan{env.replan_count:04d}_cam{cam_idx}.png"
                    )

            restored = _inverse_reorder(chunk_tensor[0].float().cpu(), self.schema.action_reorder, self.action_dim)
        else:
            try:
                restored = self.policy.predict_action_chunk(batch)[0].float().cpu()[..., : self.action_dim]
            except RuntimeError as exc:
                logger.warning("FAST decode failed (%s); holding current state", exc)
                restored = torch.zeros(self.config.chunk_size, self.action_dim)

        env.replan_count += 1
        unnorm_actions = self.unnormalize({ACTION: restored[: self.infer_horizon]})[ACTION]
        if self.action_mode == "delta":
            unnorm_actions = unnorm_actions + torch.where(
                self.action_mask, env.policy_state[: self.action_dim], torch.zeros_like(env.policy_state[: self.action_dim])
            )

        sim_actions = simulation_targets(
            unnorm_actions.numpy(),
            mode=self.gripper_mode,
            motor_open=self.gripper_open,
            motor_close=self.gripper_close,
        )
        if self.swap_arms:
            sim_actions = sim_actions[:, ARM_SWAP]
        return unpack_robot_state(sim_actions, self.action_type, self.robot_action_dim_info, source_type="obs")
