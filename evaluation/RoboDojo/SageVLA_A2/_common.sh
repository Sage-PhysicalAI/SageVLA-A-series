#!/usr/bin/env bash
# Shared RoboDojo root discovery, Conda activation helper, and ACOne overlay bootstrap.

resolve_robodojo_root() {
    local logic_dir="$1"
    local sage_root="$2"
    if [[ -n "${ROBODOJO_ROOT:-}" ]]; then
        (cd -P "${ROBODOJO_ROOT}" && pwd -P)
    elif [[ -n "${logic_dir}" && -f "${logic_dir}/../../setup_policy_server.py" ]]; then
        (cd -L "${logic_dir}/../../.." && pwd -P)
    elif [[ -f "${sage_root}/third_party/RoboDojo/XPolicyLab/setup_policy_server.py" ]]; then
        (cd -P "${sage_root}/third_party/RoboDojo" && pwd -P)
    elif [[ -f "${sage_root}/../RoboDojo/XPolicyLab/setup_policy_server.py" ]]; then
        (cd -P "${sage_root}/../RoboDojo" && pwd -P)
    else
        echo "[RoboDojo] Cannot locate RoboDojo checkout. Export ROBODOJO_ROOT=/path/to/RoboDojo." >&2
        return 1
    fi
}

resolve_conda_sh() {
    local sage_root="${1:-}"
    if [[ -n "${CONDA_SH:-}" && -f "${CONDA_SH}" ]]; then
        printf '%s\n' "${CONDA_SH}"
        return 0
    fi
    if command -v conda >/dev/null 2>&1; then
        local base
        base="$(conda info --base 2>/dev/null || true)"
        if [[ -n "${base}" && -f "${base}/etc/profile.d/conda.sh" ]]; then
            printf '%s\n' "${base}/etc/profile.d/conda.sh"
            return 0
        fi
    fi
    local py_bin=""
    py_bin="$(command -v python3 2>/dev/null || true)"
    local candidate
    for candidate in \
        "${CONDA_ROOT:-}" \
        "${CONDA_EXE:+$(dirname "$(dirname "${CONDA_EXE}")")}" \
        "${CONDA_PREFIX:+$(dirname "$(dirname "${CONDA_PREFIX}")")}" \
        "${CONDA_PREFIX:-}" \
        "${py_bin:+$(dirname "$(dirname "$(dirname "$(dirname "${py_bin}")")")")}" \
        "${py_bin:+$(dirname "$(dirname "${py_bin}")")}" \
        "${HOME}/miniconda3" \
        "${HOME}/miniforge3" \
        "${HOME}/anaconda3" \
        "/opt/conda" \
        "${sage_root:+${sage_root}/../miniconda3}"; do
        if [[ -n "${candidate}" && -f "${candidate}/etc/profile.d/conda.sh" ]]; then
            printf '%s\n' "$(cd -P "${candidate}" && pwd -P)/etc/profile.d/conda.sh"
            return 0
        fi
    done
    return 1
}

prepare_acone_robodojo_env() {
    local sage_root="$1"
    local bench_root="$2"
    BOOTSTRAP_DIR="${sage_root}/evaluation/RoboDojo/acone_embodiment/bootstrap"
    python3 "${sage_root}/evaluation/RoboDojo/acone_embodiment/staging.py" "${bench_root}"
    export SAGE_REPO_ROOT="${sage_root}"
    export ROBODOJO_ROOT="${bench_root}"
    export ROBODOJO_ACONE_OVERLAY="${ROBODOJO_ACONE_OVERLAY:-1}"
    export NO_PROXY="localhost,127.0.0.1,::1${NO_PROXY:+,${NO_PROXY}}"
    export no_proxy="${NO_PROXY}"
}
