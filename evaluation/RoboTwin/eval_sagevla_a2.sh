#!/usr/bin/env bash
set -euo pipefail

###############################################################################
################################# ENV config ##################################

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-sagevla}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
  source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

###############################################################################

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PRETRAINED_CKPT="${1:-${PRETRAINED_CKPT:-InternRobotics/SageVLA-A2-RoboTwin}}"
TASK_CONFIG="${3:-${TASK_CONFIG:-demo_clean}}"
TASK_IDX="${4:-${TASK_IDX:-44}}"
OUTPUT_PATH="${2:-${OUTPUT_PATH:-outputs/robotwin/sagevla_a2/${TASK_CONFIG}/${TASK_IDX}}}"
ACTION_MODE="${ACTION_MODE:-auto}"
NORM_MODE="${NORM_MODE:-auto}"
LANGUAGE_MODE="${LANGUAGE_MODE:-auto}"
INFERENCE_ORDER="${INFERENCE_ORDER:-auto}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
INFER_HORIZON="${INFER_HORIZON:-25}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-}"
NUM_EPISODES="${NUM_EPISODES:-100}"
SEED="${SEED:-42}"
VLM_PATH="${VLM_PATH:-}"
IBQ_PATH="${IBQ_PATH:-}"

if [[ -z "${PRETRAINED_CKPT}" ]]; then
  echo "Usage: bash evaluation/RoboTwin/eval_sagevla_a2.sh <checkpoint> [output_path] [task_config] [task_idx]" >&2
  exit 2
fi

if [[ -d "${PRETRAINED_CKPT}" ]]; then
  PRETRAINED_CKPT="$(cd "${PRETRAINED_CKPT}" && pwd)"
elif [[ -e "${PRETRAINED_CKPT}" ]]; then
  PRETRAINED_CKPT="$(cd "$(dirname "${PRETRAINED_CKPT}")" && pwd)/$(basename "${PRETRAINED_CKPT}")"
fi

if [[ "${OUTPUT_PATH}" != /* ]]; then
  OUTPUT_PATH="${PWD}/${OUTPUT_PATH}"
fi

EXTRA_ARGS=()
if [[ -n "${NUM_INFERENCE_STEPS}" ]]; then
  EXTRA_ARGS+=(--num-inference-steps "${NUM_INFERENCE_STEPS}")
fi
if [[ -n "${VLM_PATH}" ]]; then
  EXTRA_ARGS+=(--vlm-path "${VLM_PATH}")
fi
if [[ -n "${IBQ_PATH}" ]]; then
  EXTRA_ARGS+=(--ibq-path "${IBQ_PATH}")
fi
if [[ $# -gt 4 ]]; then
  EXTRA_ARGS+=("${@:5}")
fi

CMD=(
  python "${SCRIPT_DIR}/inference_sagevla_a2.py"
  --ckpt-path "${PRETRAINED_CKPT}"
  --video-dir "${OUTPUT_PATH}"
  --task-config "${TASK_CONFIG}"
  --task-idx "${TASK_IDX}"
  --action-mode "${ACTION_MODE}"
  --norm-mode "${NORM_MODE}"
  --language-mode "${LANGUAGE_MODE}"
  --inference-order "${INFERENCE_ORDER}"
  --attn-implementation "${ATTN_IMPLEMENTATION}"
  --infer-horizon "${INFER_HORIZON}"
  --num-episodes "${NUM_EPISODES}"
  --seed "${SEED}"
  "${EXTRA_ARGS[@]}"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "${OUTPUT_PATH}"

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/third_party/RoboTwin:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ -d "${REPO_ROOT}/third_party/RoboTwin" ]]; then
  cd "${REPO_ROOT}/third_party/RoboTwin"
fi

"${CMD[@]}"
