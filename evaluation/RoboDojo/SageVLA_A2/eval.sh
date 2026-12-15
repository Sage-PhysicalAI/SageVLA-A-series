#!/usr/bin/env bash
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
env_gpu_id=$8
policy_conda_env=$9
eval_env_conda_env=${10}

LOGIC_DIR="$(cd -L "$(dirname "${BASH_SOURCE[0]}")" && pwd -L)"
REAL_DIR="$(cd -P "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
SAGE_REPO_ROOT="${SAGE_REPO_ROOT:-$(cd -P "${REAL_DIR}/../../.." && pwd -P)}"
# shellcheck source=_common.sh
source "${REAL_DIR}/_common.sh"

BENCH_ROOT="$(resolve_robodojo_root "${LOGIC_DIR}" "${SAGE_REPO_ROOT}")"
export ROBODOJO_ROOT="${BENCH_ROOT}"
export SAGE_REPO_ROOT

UTILS_DIR="${BENCH_ROOT}/XPolicyLab/utils"
policy_server_port="$(bash "${UTILS_DIR}/get_free_port.sh")"
policy_server_ip="localhost"
additional_info="ckpt_name=${ckpt_name},action_type=${action_type}"

_kill_tree() {
    local pid=$1 sig=${2:-TERM} child
    while read -r child; do
        [[ -n "${child}" ]] && _kill_tree "${child}" "${sig}"
    done < <(pgrep -P "${pid}" 2>/dev/null || true)
    kill "-${sig}" "${pid}" 2>/dev/null || true
}

cleanup() {
    trap '' EXIT INT TERM
    if [[ -n "${SERVER_PID:-}" ]]; then
        echo "[MAIN] stopping policy server (${SERVER_PID})"
        _kill_tree "${SERVER_PID}" TERM
        sleep 0.5
        _kill_tree "${SERVER_PID}" KILL
        SERVER_PID=""
    fi
}
trap cleanup EXIT INT TERM

echo "[MAIN] start server on ${policy_server_ip}:${policy_server_port}"
bash "${REAL_DIR}/setup_eval_policy_server.sh" \
    "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
    "${action_type}" "${seed}" "${policy_gpu_id}" "${policy_conda_env}" \
    "${policy_server_port}" &
SERVER_PID=$!

bash "${UTILS_DIR}/wait_for_policy_server.sh" "${policy_server_ip}" "${policy_server_port}" "${SERVER_PID}" "Policy server" 600

echo "[MAIN] start simulator client -> ${policy_server_ip}:${policy_server_port}"
bash "${REAL_DIR}/setup_eval_env_client.sh" \
    "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
    "${action_type}" "${seed}" "${env_gpu_id}" "${eval_env_conda_env}" \
    "${additional_info}" "${policy_server_port}" "${policy_server_ip}"

echo "[MAIN] eval finished"
