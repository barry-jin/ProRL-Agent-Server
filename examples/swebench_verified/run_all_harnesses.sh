#!/bin/bash
# run_all_harnesses.sh -- Run all 7 harnesses against a running serve job.
#
# Usage:
#   nohup bash run_all_harnesses.sh <RESULTS_DIR> [--max-tasks N] &
#
# The script discovers topology from the serve job's results dir,
# iterates all 7 harnesses, and skips already-completed instances.
# Safe for nohup/tmux -- writes progress to a master log file.
#
# Example:
#   bash run_all_harnesses.sh /path/to/results/Qwen3-Coder-30B_12345
#
# With POLAR_WORKSPACE set (same as slurm_serve.sh), venv/SIF default under $POLAR_WORKSPACE/polar/.

set -euo pipefail

RESULTS_DIR="${1:?Usage: run_all_harnesses.sh <RESULTS_DIR> [--max-tasks N]}"
shift
MAX_TASKS="${2:--1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_DIR="${POLAR_REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
WORKSPACE="${POLAR_WORKSPACE:-}"
if [ -n "${WORKSPACE}" ]; then
    VENV_DIR="${POLAR_VENV:-${WORKSPACE}/polar/.venv}"
    SIF_DIR="${POLAR_SIF_DIR:-${WORKSPACE}/polar/sif_images}"
else
    VENV_DIR="${POLAR_VENV:-${REPO_DIR}/.venv}"
    SIF_DIR="${POLAR_SIF_DIR:-${REPO_DIR}/sif_images}"
fi

TOPOLOGY="${RESULTS_DIR}/topology.yaml"
if [ ! -f "${TOPOLOGY}" ]; then
    echo "ERROR: No topology.yaml at ${TOPOLOGY}"
    exit 1
fi

# Activate venv
source "${VENV_DIR}/bin/activate"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

HARNESSES=(qwen_code codex claude_code opencode gemini_cli swe_agent openhands_sdk)
MODEL_SHORT=$(basename "${RESULTS_DIR}" | sed 's/_[0-9]*$//')
MASTER_LOG="${RESULTS_DIR}/run_all.log"

log() { echo "[$(date -u '+%H:%M:%S')] $*" | tee -a "${MASTER_LOG}"; }

log "=== run_all_harnesses.sh ==="
log "Results: ${RESULTS_DIR}"
log "Model: ${MODEL_SHORT}"
log "Topology: ${TOPOLOGY}"
log "Max tasks: ${MAX_TASKS}"

for HARNESS in "${HARNESSES[@]}"; do
    log ""
    log "=== Harness: ${HARNESS} ==="

    HARNESS_DIR="${RESULTS_DIR}/tasks/${HARNESS}"
    HARNESS_LOG="${RESULTS_DIR}/harness_${HARNESS}.log"

    # Count already completed
    COMPLETED=0
    if [ -d "${HARNESS_DIR}" ]; then
        COMPLETED=$(find -L "${HARNESS_DIR}" -name "response.json" -type f 2>/dev/null | wc -l)
    fi
    log "Already completed: ${COMPLETED}"

    TARGET=500
    if [ "${MAX_TASKS}" -gt 0 ] 2>/dev/null; then
        TARGET=${MAX_TASKS}
    fi

    if [ "${COMPLETED}" -ge "${TARGET}" ]; then
        log "SKIP: ${HARNESS} already has ${COMPLETED} >= ${TARGET} responses"
        continue
    fi

    log "Submitting ${HARNESS} (target=${TARGET})..."

    cd "${REPO_DIR}/examples/swebench_verified"
    python3 submit_swebench_tasks.py \
        --harness "${HARNESS}" \
        --topology "${TOPOLOGY}" \
        --runtime-backend apptainer \
        --sif-dir "${SIF_DIR}" \
        --output-dir "${HARNESS_DIR}" \
        --max-tasks "${MAX_TASKS}" \
        --max-concurrent 16 \
        --timeout-seconds 3600 \
        "$@" \
        2>&1 | tee -a "${HARNESS_LOG}"

    # Count results after run
    NEW_COMPLETED=$(find -L "${HARNESS_DIR}" -name "response.json" -type f 2>/dev/null | wc -l)
    log "Completed: ${NEW_COMPLETED}"
done

log ""
log "=== All harnesses done ==="
log "Finished: $(date -u)"

# Print summary
python3 "${REPO_DIR}/examples/swebench_verified/collect_results.py" "${RESULTS_DIR}" 2>/dev/null || true
