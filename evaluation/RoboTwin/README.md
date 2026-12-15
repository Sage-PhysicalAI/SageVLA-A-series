# RoboTwin Evaluation

RoboTwin is the only bundled open evaluation entry.

## Setup

```bash
git submodule update --init third_party/RoboTwin
cp evaluation/RoboTwin/requirements.txt third_party/RoboTwin/script/requirements.txt
cd third_party/RoboTwin
bash script/_install.sh
bash script/_download_assets.sh
cd ../..
```

Follow the official RoboTwin documentation if your machine needs additional rendering dependencies.

## Run

```bash
bash evaluation/RoboTwin/eval.sh /path/to/checkpoint outputs/robotwin/internvla_a1_5 demo_clean 0 abs 50
```

Arguments:

- `checkpoint`: local checkpoint directory or Hugging Face repo id.
- `output_path`: directory where replay videos are saved.
- `task_config`: RoboTwin task config, such as `demo_clean` or `demo_randomized`.
- `task_idx`: index into `TASK_NAMES` in `evaluation/RoboTwin/inference.py`.
- `action_type`: `delta` or `abs`.
- `horizon`: number of predicted actions to enqueue per policy call.

Select a policy with the `POLICY_TYPE` environment variable:

```bash
POLICY_TYPE=pi05 bash evaluation/RoboTwin/eval.sh /path/to/pi05/checkpoint outputs/robotwin/pi05 demo_clean 0
```

Supported values are `pi0`, `pi0_fast`, `pi05`, and `internvla_a1_5`.

For `internvla_a1_5`, the inference entry defaults to `--action-loss-only`, which skips WAN weight loading. Use `--no-action-loss-only` only when the checkpoint and WAN assets are available.

### SageVLA-A2

```bash
bash evaluation/RoboTwin/eval_sagevla_a2.sh /path/to/checkpoint outputs/robotwin/sagevla_a2 demo_clean 0
```

Same positional arguments as above (`checkpoint`, `output_path`, `task_config`, `task_idx`). [`inference_sagevla_a2.py`](inference_sagevla_a2.py) automatically inspects the checkpoint's `config.json`, `train_config.json`, and `stats.json` to resolve `action_mode`, `norm_mode`, `language_mode` (`Subtask` / `Scene` / `action_only`), `inference_order`, `num_inference_steps`, and history clip settings (`INFER_HORIZON` defaults to `25`; override via `ACTION_MODE`, `LANGUAGE_MODE`, `INFERENCE_ORDER`, `INFER_HORIZON`, `NUM_INFERENCE_STEPS`, or `--no-history`). Pass `--inspect-only` to print the auto-detected protocol without launching the simulator. The checkpoint's `stats.json` must contain the `aloha` entry, i.e. a RoboTwin fine-tune.

### SageVLA-A2 Zero-Shot on ARX-ACONE

Play with or evaluate **[`InternRobotics/SageVLA-A2-base`](https://huggingface.co/InternRobotics/SageVLA-A2-base)** zero-shot on the calibrated `arx-acone` embodiment across RoboTwin's 50 tasks (no asset copying or `cuRobo` compilation required):

```bash
# Interactive task & prompt playground (defaults to InternRobotics/SageVLA-A2-base)
python deploy/infer_sagevla_a2.py --robot acone_sim

# 10-episode batch evaluation on a specific task
bash evaluation/RoboTwin/eval_acone_sagevla_a2.sh place_empty_cup
```

See **[Zero-Shot Deployment Tutorial](../../tutorials/deploy.md)** for interactive mode, custom prompts, and video recording options.

## Results

### SageVLA-A2 (RoboTwin 2.0)

Evaluated across all 50 RoboTwin 2.0 tasks (100 episodes per task, `seed=42`, `unseen` instructions, `delta` actions, `INFER_HORIZON=25`, `num_inference_steps=10`, `LANGUAGE_MODE=subtask`):

| Model | `demo_clean` | `demo_randomized` | Average |
|-------|--------------|-------------------|---------|
| **SageVLA-A2** | **94.82%** (4741/5000) | **94.60%** (4730/5000) | **94.71%** (9471/10000) |

Replay videos are written as `success_<id>.mp4` or `failure_<id>.mp4`.

To summarize a completed evaluation directory:

```bash
python util_scripts/robotwin_result_stats.py outputs/robotwin/internvla_a1_5
```
