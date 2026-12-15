#!/usr/bin/env bash
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_conda_env=$8
policy_server_port=$9
policy_server_host=${10:-"localhost"}

LOGIC_DIR="$(cd -L "$(dirname "${BASH_SOURCE[0]}")" && pwd -L)"
REAL_DIR="$(cd -P "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
SAGE_REPO_ROOT="${SAGE_REPO_ROOT:-$(cd -P "${REAL_DIR}/../../.." && pwd -P)}"
# shellcheck source=_common.sh
source "${REAL_DIR}/_common.sh"

BENCH_ROOT="$(resolve_robodojo_root "${LOGIC_DIR}" "${SAGE_REPO_ROOT}")"
prepare_acone_robodojo_env "${SAGE_REPO_ROOT}" "${BENCH_ROOT}"

XPL_ROOT="${BENCH_ROOT}/XPolicyLab"
policy_name="$(basename "${REAL_DIR}")"
yaml_file="${REAL_DIR}/deploy.yml"

if [[ "${env_cfg_type}" == "arx_acone" || "${env_cfg_type}" == "acone" ]]; then
    action_dim=14
else
    action_dim="$(bash "${XPL_ROOT}/utils/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}")"
fi

echo "[SERVER] policy=${policy_name}, task=${task_name}, env_cfg=${env_cfg_type}, port=${policy_server_port}, action_type=${action_type}, action_dim=${action_dim}"

server_overrides=(
    port="${policy_server_port}"
    host="${policy_server_host}"
    bench_name="${bench_name}"
    task_name="${task_name}"
    ckpt_name="${ckpt_name}"
    env_cfg_type="${env_cfg_type}"
    seed="${seed}"
    policy_name="${policy_name}"
    action_type="${action_type}"
    action_dim="${action_dim}"
)

ckpt_override="${SAGEVLA_CKPT_PATH:-${CKPT_PATH:-}}"
if [[ -z "${ckpt_override}" && ( -e "${ckpt_name}" || "${ckpt_name}" == */* ) ]]; then
    ckpt_override="${ckpt_name}"
fi
if [[ -n "${ckpt_override}" ]]; then
    server_overrides+=(ckpt_path="${ckpt_override}")
    echo "[SERVER] ckpt_path=${ckpt_override}"
fi

for mapping in \
    "STATS_KEY:stats_key" \
    "ACTION_MODE:action_mode" \
    "GRIPPER_MODE:gripper_mode" \
    "GRIPPER_OPEN:gripper_open" \
    "GRIPPER_CLOSE:gripper_close" \
    "SWAP_ARMS:swap_arms" \
    "REASONING_MODE:reasoning_mode" \
    "INFERENCE_ACTION_TYPE:inference_action_type" \
    "INFER_HORIZON:infer_horizon" \
    "NUM_INFERENCE_STEPS:num_inference_steps" \
    "TRACK_MEMORY:track_memory" \
    "USE_HISTORY:use_history" \
    "PIN_FIRST_FRAME:pin_first_frame" \
    "INSTRUCTION:instruction" \
    "SAVE_FUTURE_DIR:save_future_dir" \
    "QWEN_PATH:qwen_path" \
    "OFFLINE:offline"; do
    env_var="${mapping%%:*}"
    cfg_key="${mapping#*:}"
    val="${!env_var:-}"
    [[ -n "${val}" ]] && server_overrides+=("${cfg_key}=${val}")
done

export PYTHONPATH="${BOOTSTRAP_DIR}:${BENCH_ROOT}:${XPL_ROOT}:${SAGE_REPO_ROOT}:${SAGE_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -x "${policy_conda_env}/bin/python" ]]; then
    export PATH="${policy_conda_env}/bin:${PATH}"
else
    conda_sh="$(resolve_conda_sh "${SAGE_REPO_ROOT}")" || {
        echo "[SERVER] Cannot locate conda.sh for '${policy_conda_env}'. Export CONDA_ROOT or pass env prefix path." >&2
        exit 1
    }
    export CONDA_SH="${conda_sh}"
    # shellcheck disable=SC1090
    source "${conda_sh}"
    conda activate "${policy_conda_env}"
fi

exec env \
    PYTHONWARNINGS=ignore::UserWarning \
    TOKENIZERS_PARALLELISM=false \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    python "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides "${server_overrides[@]}"
