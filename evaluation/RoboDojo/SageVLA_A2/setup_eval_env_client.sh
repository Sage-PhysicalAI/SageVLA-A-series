#!/usr/bin/env bash
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
env_gpu_id=$7
eval_env_conda_env=$8
additional_info=$9
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

LOGIC_DIR="$(cd -L "$(dirname "${BASH_SOURCE[0]}")" && pwd -L)"
REAL_DIR="$(cd -P "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
SAGE_REPO_ROOT="${SAGE_REPO_ROOT:-$(cd -P "${REAL_DIR}/../../.." && pwd -P)}"
# shellcheck source=_common.sh
source "${REAL_DIR}/_common.sh"

BENCH_ROOT="$(resolve_robodojo_root "${LOGIC_DIR}" "${SAGE_REPO_ROOT}")"
prepare_acone_robodojo_env "${SAGE_REPO_ROOT}" "${BENCH_ROOT}"

XPL_ROOT="${BENCH_ROOT}/XPolicyLab"
UTILS_DIR="${XPL_ROOT}/utils"
policy_name="$(basename "${REAL_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

if conda_sh="$(resolve_conda_sh "${SAGE_REPO_ROOT}")"; then
    export CONDA_SH="${conda_sh}"
fi
export PYTHONPATH="${BOOTSTRAP_DIR}:${SAGE_REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, env_cfg=${env_cfg_type}, server=${policy_server_ip}:${policy_server_port}"

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" "${yaml_file}" "${eval_env_conda_env}" "${policy_server_port}" \
    "${bench_name}" "${task_name}" "${env_cfg_type}" "${policy_name}" \
    "${additional_info}" "${BENCH_ROOT}" "${seed}" "${env_gpu_id}" "${policy_server_ip}"
