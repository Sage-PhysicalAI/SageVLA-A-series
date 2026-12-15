#!/usr/bin/env bash
# Play with or evaluate SageVLA-A2-base on the ARX-ACONE digital twin (arx_acone) in RoboDojo.
#
# Usage:
#   bash evaluation/RoboDojo/eval_sagevla_a2.sh [task_or_checkpoint] [space_separated_tasks]
#
# Examples:
#   # 1. Play 1 episode on stack_bowls with default InternRobotics/SageVLA-A2-base on ARX-ACONE:
#   bash evaluation/RoboDojo/eval_sagevla_a2.sh stack_bowls
#
#   # 2. Try a custom natural-language instruction:
#   INSTRUCTION="Use the right arm to pick up the middle white bowl and stack it into the right white bowl" \
#   bash evaluation/RoboDojo/eval_sagevla_a2.sh stack_bowls
#
#   # 3. Multi-episode evaluation with an explicit local or HuggingFace checkpoint:
#   EVAL_NUM=10 bash evaluation/RoboDojo/eval_sagevla_a2.sh InternRobotics/SageVLA-A2-base "stack_bowls push_T"

set -euo pipefail

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SAGE_REPO_ROOT="$(cd -P "${SCRIPT_DIR}/../.." && pwd -P)"
# shellcheck source=SageVLA_A2/_common.sh
source "${SCRIPT_DIR}/SageVLA_A2/_common.sh"

ROBODOJO_ROOT="$(resolve_robodojo_root "" "${SAGE_REPO_ROOT}")"
prepare_acone_robodojo_env "${SAGE_REPO_ROOT}" "${ROBODOJO_ROOT}"

DEFAULT_CKPT="${SAGEVLA_CKPT_PATH:-${CKPT_PATH:-InternRobotics/SageVLA-A2-base}}"
if [[ $# -eq 1 && ! -e "$1" && "$1" != */* ]]; then
    PRETRAINED_CKPT="${DEFAULT_CKPT}"
    TASK_NAMES="$1"
else
    PRETRAINED_CKPT="${1:-${DEFAULT_CKPT}}"
    TASK_NAMES="${2:-${TASK_NAMES:-stack_bowls}}"
fi

ENV_CFG="${ENV_CFG:-arx_acone}"
ACTION_TYPE="${ACTION_TYPE:-joint}"
SEED="${SEED:-0}"
EVAL_NUM="${EVAL_NUM:-1}"
POLICY_GPU="${POLICY_GPU:-0}"
ENV_GPU="${ENV_GPU:-${POLICY_GPU}}"
EVAL_CONDA_ENV="${EVAL_CONDA_ENV:-RoboDojo}"

if [[ -z "${POLICY_CONDA_ENV:-}" ]]; then
    if [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV}" != "base" && "${CONDA_DEFAULT_ENV}" != "${EVAL_CONDA_ENV}" ]]; then
        POLICY_CONDA_ENV="${CONDA_DEFAULT_ENV}"
    else
        POLICY_CONDA_ENV="sagevla"
    fi
fi

CKPT_LABEL="${CKPT_LABEL:-$(basename "${PRETRAINED_CKPT%/}")}"
CKPT_LABEL="${CKPT_LABEL//[^A-Za-z0-9._-]/_}"

export PYTHONPATH="${BOOTSTRAP_DIR}:${SAGE_REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export SAGEVLA_CKPT_PATH="${PRETRAINED_CKPT}"

EXTRA_ROBODOJO_ARGS=(--eval-num "${EVAL_NUM}")
[[ "${DRY_RUN:-false}" == "true" ]] && EXTRA_ROBODOJO_ARGS+=(--dry-run)

for task in ${TASK_NAMES}; do
    echo "[RoboDojo] Running ckpt=${PRETRAINED_CKPT} on env=${ENV_CFG} task=${task} (episodes=${EVAL_NUM}, policy_env=${POLICY_CONDA_ENV})"
    bash "${ROBODOJO_ROOT}/scripts/robodojo.sh" eval \
        --policy-dir "${ROBODOJO_ROOT}/XPolicyLab/policy/SageVLA_A2" \
        --task "${task}" \
        --ckpt "${CKPT_LABEL}" \
        --env-cfg "${ENV_CFG}" \
        --action-type "${ACTION_TYPE}" \
        --seed "${SEED}" \
        --policy-gpu "${POLICY_GPU}" \
        --env-gpu "${ENV_GPU}" \
        --policy-env "${POLICY_CONDA_ENV}" \
        --eval-env "${EVAL_CONDA_ENV}" \
        "${EXTRA_ROBODOJO_ARGS[@]}"
done
