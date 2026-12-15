#!/usr/bin/env bash
set -euo pipefail

# RoboTwin 2.0 fine-tuning recipe for SageVLA-A2:
#   - 50 tasks x (aloha-agilex_clean_50 + aloha-agilex_randomized_500), joint delta actions
#   - Initialized from InternRobotics/SageVLA-A2-base (Qwen3.5-4B, DeepSpeed ZeRO-2 + Muon, K=4)
#   - 32x15 head-camera history clip, IBQ future-image prediction (future_first_probability=0.5),
#     frame-proportional distributed weighted sampling (dist_loading_strategy=weighted), and
#     Subtask co-training (ROBOTWIN_TEXT_MODE=co_train -> subtask_probability=0.5, no Memory/Scene)
#   - Default 100,000 steps (warmup 2,000, save every 20,000) at 2 nodes x 8 GPUs x BATCH_SIZE=8
#     (global batch 128); override NODE_COUNT / PROC_PER_NODE / STEPS for your cluster.
#
# Set DRY_RUN=1 to print the resolved launch command without activating Conda or starting training.

###############################################################################
################################# ENV config ##################################

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-sagevla}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    source "${CONDA_ROOT}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"

    if [[ -n "${WANDB_TOKEN:-}" ]]; then
        wandb login "${WANDB_TOKEN}"
    fi
fi

###############################################################################

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export MASTER_PORT=${MASTER_PORT:-6379}
echo "MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}"

PROC_PER_NODE="${PROC_PER_NODE:-8}"
NODE_COUNT="${NODE_COUNT:-1}"
NODE_RANK="${NODE_RANK:-0}"
NUM_PROCESSES=$((NODE_COUNT * PROC_PER_NODE))

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"
fi

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

export WANDB_ENABLE="${WANDB_ENABLE:-true}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

###############################################################################
############################## TRAINING config ################################

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
echo "SCRIPT_DIR = ${SCRIPT_DIR}"
echo "PROJ_ROOT  = ${PROJ_ROOT}"

cd "${PROJ_ROOT}"

# 1. policy config
POLICY="sagevla_a2"
PRETRAINED_PATH="${PRETRAINED_PATH:-InternRobotics/SageVLA-A2-base}"
VLM_MODEL_PATH="${VLM_MODEL_PATH:-Qwen/Qwen3.5-4B}"

ROBOTWIN_TEXT_MODE="${ROBOTWIN_TEXT_MODE:-co_train}"
case "${ROBOTWIN_TEXT_MODE}" in
    co_train)
        GENERATE_SUBTASK=true
        MEMORY_PROBABILITY=0
        SCENE_PROBABILITY=0
        SUBTASK_PROBABILITY=0.5
        ;;
    subtask_only)
        GENERATE_SUBTASK=true
        MEMORY_PROBABILITY=0
        SCENE_PROBABILITY=0
        SUBTASK_PROBABILITY=1
        ;;
    no_text)
        GENERATE_SUBTASK=false
        MEMORY_PROBABILITY=0
        SCENE_PROBABILITY=0
        SUBTASK_PROBABILITY=0
        ;;
    *)
        echo "ERROR: ROBOTWIN_TEXT_MODE must be co_train, subtask_only, or no_text (got ${ROBOTWIN_TEXT_MODE})" >&2
        exit 2
        ;;
esac

# 2. dataset config: the aloha-agilex clean + randomized splits of every RoboTwin 2.0 task
DATA_ROOT="${DATA_ROOT:-data}"
if [[ ! -d "${DATA_ROOT}/robotwin" && -d "${HF_HOME}/lerobot/robotwin" ]]; then
    DATA_ROOT="${HF_HOME}/lerobot"
fi
if [[ "${DATA_ROOT}" != "data" ]]; then
    export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${DATA_ROOT}}"
fi
if [[ -z "${DATASET_REPO_ID:-}" ]]; then
    DATASET_REPO_ID="$(
      find -L "${DATA_ROOT}/robotwin" -mindepth 2 -maxdepth 2 -type d -name "aloha-agilex*" 2>/dev/null \
      | while read -r d; do
            if [[ -d "$d/meta" && -d "$d/videos" ]]; then
                echo "${d#"${DATA_ROOT}/"}"
            fi
        done \
      | sort -u
    )"
fi

ACTION_TYPE="${ACTION_TYPE:-delta}"                      # abs | delta
if [[ "${ACTION_TYPE}" != "delta" && "${ACTION_TYPE}" != "abs" ]]; then
    echo "ERROR: ACTION_TYPE must be delta or abs (got ${ACTION_TYPE})" >&2
    exit 2
fi

USE_EXTERNAL_STATS="${USE_EXTERNAL_STATS:-true}"         # true | false
EXTERNAL_STATS_PATH="${EXTERNAL_STATS_PATH:-${HF_LEROBOT_HOME:-${HF_HOME}/lerobot}/stats/aloha/${ACTION_TYPE}/stats.json}"
DIST_LOADING_STRATEGY="${DIST_LOADING_STRATEGY:-weighted}" # weighted | lpt
WEIGHT_RULES_PATH="${WEIGHT_RULES_PATH:-}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    if [[ -z "${DATASET_REPO_ID}" ]]; then
        echo "ERROR: no RoboTwin aloha-agilex* datasets found under ${DATA_ROOT}/robotwin" >&2
        exit 2
    fi
    if [[ "${USE_EXTERNAL_STATS}" == "true" && ! -f "${EXTERNAL_STATS_PATH}" ]]; then
        echo "ERROR: missing external stats file at ${EXTERNAL_STATS_PATH}" >&2
        exit 2
    fi
    if [[ -n "${WEIGHT_RULES_PATH}" && ! -f "${WEIGHT_RULES_PATH}" ]]; then
        echo "ERROR: missing WEIGHT_RULES_PATH=${WEIGHT_RULES_PATH}" >&2
        exit 2
    fi
fi

# 3. optimization & output config
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_FLOW_MATCHING_SAMPLES="${NUM_FLOW_MATCHING_SAMPLES:-4}"
STEPS="${STEPS:-100000}"
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
SAVE_FREQ="${SAVE_FREQ:-20000}"
LOG_FREQ="${LOG_FREQ:-100}"
OPTIMIZER_LR="${OPTIMIZER_LR:-5e-5}"
DECAY_LR="${DECAY_LR:-5e-6}"

BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-outputs/${POLICY}}"
JOB_NAME="${JOB_NAME:-$(date +'%Y_%m_%d_%H_%M_%S')-${POLICY}-robotwin-${ACTION_TYPE}-${ROBOTWIN_TEXT_MODE}-finetune}"
OUTPUT_DIR="${OUTPUT_DIR:-${BASE_OUTPUT_DIR}/${JOB_NAME}}"

WEIGHT_ARGS=()
if [[ -n "${WEIGHT_RULES_PATH}" ]]; then
    WEIGHT_ARGS=(--dataset.weight_rules_path="${WEIGHT_RULES_PATH}")
fi

ARGS=(
    # ---- Accelerate / DeepSpeed ZeRO-2 (BF16 working weights, FP32 masters and optimizer states) ----
    --use_deepspeed
    --deepspeed_config_file=configs/deepspeed/zero2.json
    --deepspeed_multinode_launcher=standard
    --zero3_init_flag=false
    --num_processes="${NUM_PROCESSES}"
    --num_machines="${NODE_COUNT}"
    --machine_rank="${NODE_RANK}"
    --main_process_ip="${MASTER_ADDR}"
    --main_process_port="${MASTER_PORT}"
    src/lerobot/scripts/lerobot_train.py

    # ---- Output ----
    --output_dir="${OUTPUT_DIR}"
    --num_workers=8
    --job_name="${JOB_NAME}"

    # ---- Policy ----
    --policy.type="${POLICY}"
    --policy.repo_id="lerobot_lab/${POLICY}"
    --policy.pretrained_path="${PRETRAINED_PATH}"
    --policy.push_to_hub=false
    --policy.vlm_model_name_or_path="${VLM_MODEL_PATH}"
    --policy.dtype=bfloat16
    --policy.gradient_checkpointing=true
    --policy.gradient_checkpointing_decoder_uncheckpointed_full_layers=8
    --policy.context_fps=30
    --policy.context_slot_count=32
    --policy.context_slot_stride=15
    --policy.chunk_size=50
    --policy.n_action_steps=50
    --policy.num_flow_matching_samples="${NUM_FLOW_MATCHING_SAMPLES}"
    --policy.predict_future_images=true
    --policy.future_first_probability=0.5
    --policy.generate_subtask="${GENERATE_SUBTASK}"
    --policy.memory_probability="${MEMORY_PROBABILITY}"
    --policy.scene_probability="${SCENE_PROBABILITY}"
    --policy.subtask_probability="${SUBTASK_PROBABILITY}"
    --policy.max_subtask_tokens=128
    --policy.optimizer_type=muon
    --policy.optimizer_lr="${OPTIMIZER_LR}"
    --policy.scheduler_warmup_steps="${WARMUP_STEPS}"
    --policy.scheduler_decay_steps="${STEPS}"
    --policy.scheduler_decay_lr="${DECAY_LR}"

    # ---- Dataset ----
    --dataset.type="${POLICY}"
    --dataset.repo_id="${DATASET_REPO_ID}"
    --dataset.action_mode="${ACTION_TYPE}"
    --dataset.use_external_stats="${USE_EXTERNAL_STATS}"
    --dataset.external_stats_path="${EXTERNAL_STATS_PATH}"
    --dataset.dist_loading=true
    --dataset.dist_loading_strategy="${DIST_LOADING_STRATEGY}"
    "${WEIGHT_ARGS[@]}"

    # ---- Training ----
    --seed=42
    --batch_size="${BATCH_SIZE}"
    --steps="${STEPS}"
    --save_freq="${SAVE_FREQ}"
    --log_freq="${LOG_FREQ}"

    # ---- Logging ----
    --wandb.enable="${WANDB_ENABLE}"
    --wandb.project="${POLICY}"
    --wandb.mode="${WANDB_MODE}"
    --wandb.disable_artifact=true
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'accelerate launch'
    printf ' %q' "${ARGS[@]}" "$@"
    printf '\n'
    exit 0
fi

accelerate launch "${ARGS[@]}" "$@"
