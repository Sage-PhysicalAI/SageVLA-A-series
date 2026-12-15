#!/usr/bin/env bash
# Play with or evaluate SageVLA-A2-base on the ARX-ACONE digital twin in RoboTwin 2.0.
#
# Usage:
#   bash evaluation/RoboTwin/eval_acone_sagevla_a2.sh [task_name]
#   bash evaluation/RoboTwin/eval_acone_sagevla_a2.sh [checkpoint] [output_dir] [task_name_or_1based_idx] [num_episodes]
#
# Examples:
#   # Quick 10-episode evaluation on place_empty_cup with default InternRobotics/SageVLA-A2-base:
#   bash evaluation/RoboTwin/eval_acone_sagevla_a2.sh place_empty_cup
#
#   # Explicit checkpoint, output folder, task, and episode count:
#   bash evaluation/RoboTwin/eval_acone_sagevla_a2.sh \
#       InternRobotics/SageVLA-A2-base outputs/robotwin_acone/place_empty_cup place_empty_cup 10

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -n "${CONDA_ENV:-}" ]]; then
  CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
  # shellcheck disable=SC1091
  source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

DEFAULT_CKPT="${PRETRAINED_CKPT:-InternRobotics/SageVLA-A2-base}"
if [[ $# -eq 1 && ! -e "$1" && "$1" != */* ]]; then
  PRETRAINED_CKPT="${DEFAULT_CKPT}"
  TASK_SPEC="$1"
  NUM_EPISODES="${NUM_EPISODES:-10}"
  OUTPUT_PATH="${OUTPUT_PATH:-outputs/robotwin_acone/${TASK_SPEC}}"
else
  PRETRAINED_CKPT="${1:-${DEFAULT_CKPT}}"
  TASK_SPEC="${3:-${SIM_TASK:-place_empty_cup}}"
  NUM_EPISODES="${4:-${NUM_EPISODES:-10}}"
  OUTPUT_PATH="${2:-${OUTPUT_PATH:-outputs/robotwin_acone/${TASK_SPEC}}}"
fi

ACTION_MODE="${ACTION_MODE:-delta}"
REASONING_MODE="${REASONING_MODE:-text}"
INFER_HORIZON="${INFER_HORIZON:-50}"
SIM_SEED="${SIM_SEED:-0}"
SIM_RENDERER="${SIM_RENDERER:-raster}"
SIM_GRIPPER="${SIM_GRIPPER:-auto}"
TASK_PROMPT="${TASK_PROMPT:-auto}"

mkdir -p "${OUTPUT_PATH}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

EXTRA_ARGS=()
[[ -n "${SIM_STEPS:-}" ]] && EXTRA_ARGS+=(--sim-steps "${SIM_STEPS}")
[[ -n "${ROBOT_TYPE:-}" ]] && EXTRA_ARGS+=(--robot-type "${ROBOT_TYPE}")
[[ -n "${ROBOTWIN_ROOT:-}" ]] && EXTRA_ARGS+=(--robotwin "${ROBOTWIN_ROOT}")
[[ -n "${ROBOTWIN_PYTHON:-}" ]] && EXTRA_ARGS+=(--sim-python "${ROBOTWIN_PYTHON}")
[[ "${TRACK_MEMORY:-0}" == "1" ]] && EXTRA_ARGS+=(--track-memory)
[[ "${NO_HISTORY:-0}" == "1" ]] && EXTRA_ARGS+=(--no-history)

cd "${REPO_ROOT}"
python deploy/infer_sagevla_a2.py \
  --robot acone_sim \
  --ckpt "${PRETRAINED_CKPT}" \
  --sim-task "${TASK_SPEC}" \
  --task "${TASK_PROMPT}" \
  --sim-episodes "${NUM_EPISODES}" \
  --sim-seed "${SIM_SEED}" \
  --sim-renderer "${SIM_RENDERER}" \
  --sim-gripper "${SIM_GRIPPER}" \
  --sim-video "${OUTPUT_PATH}" \
  --action-mode "${ACTION_MODE}" \
  --reasoning-mode "${REASONING_MODE}" \
  --n-exec-steps "${INFER_HORIZON}" \
  "${EXTRA_ARGS[@]}"
