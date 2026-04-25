#!/bin/bash
#SBATCH --job-name=polar-serve
#SBATCH --output=serve_%j.out
#SBATCH --error=serve_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --gres=gpu:8
#SBATCH --time=04:00:00
#SBATCH --partition=PARTITION
##SBATCH --account=YOUR_SLURM_ACCOUNT

# Optional POLAR_WORKSPACE: site prefix (polar/.venv, polar/sif_images, apptainer, cuda). If unset, uses repo-local .venv and sif_images.
WORKSPACE="${POLAR_WORKSPACE:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_DIR="${POLAR_REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MODEL_SHORT=$(echo "${POLAR_MODEL_NAME:-Qwen3-Coder-30B}" | sed 's|.*/||; s|-Instruct||')
RESULTS_DIR="${POLAR_RESULTS_DIR:-${REPO_DIR}/results/${MODEL_SHORT}_${SLURM_JOB_ID}}"
if [ -n "${WORKSPACE}" ]; then
    VENV_DIR="${POLAR_VENV:-${WORKSPACE}/polar/.venv}"
    SIF_DIR="${POLAR_SIF_DIR:-${WORKSPACE}/polar/sif_images}"
else
    VENV_DIR="${POLAR_VENV:-${REPO_DIR}/.venv}"
    SIF_DIR="${POLAR_SIF_DIR:-${REPO_DIR}/sif_images}"
fi

# Model settings
MODEL_NAME="${POLAR_MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
TP_SIZE="${POLAR_TP_SIZE:-2}"
MAX_MODEL_LEN="${POLAR_MAX_MODEL_LEN:-32768}"
TOOL_CALL_PARSER="${POLAR_TOOL_CALL_PARSER:-qwen3_coder}"

# Ports
SGLANG_PORT=18000
ROLLOUT_PORT=18080
GATEWAY_PORT=18100

# HuggingFace cache (offline, pre-downloaded)
export HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1
# Point to shared lustre cache so all compute nodes can find model weights
export HF_HOME="${POLAR_HF_HOME:-${HOME}/.cache/huggingface}"

if [ -n "${WORKSPACE}" ]; then
    export PATH=${WORKSPACE}/apptainer/usr/bin:$PATH
    export APPTAINER_CACHEDIR=${WORKSPACE}/polar/apptainer_cache
    export CUDA_HOME=${WORKSPACE}/cuda-12.6.3
    export PATH=${CUDA_HOME}/bin:${PATH}
    export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}
fi

NODE_HOSTNAME=$(hostname)

echo "[polar-serve] Job ${SLURM_JOB_ID} on ${NODE_HOSTNAME}"
echo "[polar-serve] Model: ${MODEL_NAME}"
echo "[polar-serve] TP: ${TP_SIZE}"
echo "[polar-serve] Parser: ${TOOL_CALL_PARSER}"

mkdir -p "${RESULTS_DIR}"

if [ -d "${VENV_DIR}" ]; then
    # shellcheck source=/dev/null
    source "${VENV_DIR}/bin/activate"
    export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
    echo "[polar-serve] Using venv at ${VENV_DIR}"
    echo "[polar-serve] PYTHONPATH=${PYTHONPATH}"
else
    echo "[polar-serve] ERROR: No venv found at ${VENV_DIR}"
    echo "[polar-serve] Set POLAR_VENV or POLAR_WORKSPACE (see script header)"
    exit 1
fi

DATASET_CACHE="${HOME}/.cache/polar/swebench_verified.json"
if [ ! -f "${DATASET_CACHE}" ] && [ -n "${WORKSPACE}" ]; then
    EXISTING_CACHE="${WORKSPACE}/polar/.cache/swebench_verified.json"
    if [ -f "${EXISTING_CACHE}" ]; then
        mkdir -p "$(dirname "${DATASET_CACHE}")"
        cp "${EXISTING_CACHE}" "${DATASET_CACHE}"
        echo "[polar-serve] Copied dataset cache from ${EXISTING_CACHE}"
    fi
fi
if [ ! -f "${DATASET_CACHE}" ]; then
    echo "[polar-serve] WARNING: No dataset cache found at ${DATASET_CACHE}"
    echo "[polar-serve] Will try to load from HuggingFace (may fail offline)"
fi

# --- Write topology.yaml ---
TOPOLOGY_FILE="${RESULTS_DIR}/topology.yaml"
NUM_ENGINES=$((8 / TP_SIZE))

cat > "${TOPOLOGY_FILE}" << EOF
rollout:
  host: 0.0.0.0
  port: ${ROLLOUT_PORT}
  public_url: http://${NODE_HOSTNAME}:${ROLLOUT_PORT}
  save_dir: ${RESULTS_DIR}/rollout_results

gateway:
  heartbeat_interval_seconds: 15
  rollout_server_url: http://${NODE_HOSTNAME}:${ROLLOUT_PORT}
  nodes:
    - id: node-00
      host: 0.0.0.0
      port: ${GATEWAY_PORT}
      public_url: http://${NODE_HOSTNAME}:${GATEWAY_PORT}
      max_init_workers: 16
      max_run_workers: 8
      max_postrun_workers: 8
      model_served: ${MODEL_NAME}
      sglang:
        base_url: http://127.0.0.1:${SGLANG_PORT}
EOF

echo "[polar-serve] Topology written to ${TOPOLOGY_FILE}"

# --- Start SGLang ---
echo "[polar-serve] Starting SGLang on port ${SGLANG_PORT}..."

python3 -m sglang.launch_server \
    --model-path "${MODEL_NAME}" \
    --port ${SGLANG_PORT} \
    --tp ${TP_SIZE} \
    --dp $((NUM_ENGINES)) \
    --mem-fraction-static 0.90 \
    --max-running-requests 64 \
    --context-length ${MAX_MODEL_LEN} \
    --tool-call-parser "${TOOL_CALL_PARSER}" \
    --enable-metrics \
    --host 0.0.0.0 \
    --log-level warning \
    > "${RESULTS_DIR}/sglang.log" 2>&1 &

SGLANG_PID=$!
echo "[polar-serve] SGLang PID: ${SGLANG_PID}"

# Wait for SGLang to be ready
echo "[polar-serve] Waiting for SGLang..."
for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:${SGLANG_PORT}/health > /dev/null 2>&1; then
        echo "[polar-serve] SGLang ready after ${i} attempts"
        break
    fi
    if ! kill -0 ${SGLANG_PID} 2>/dev/null; then
        echo "[polar-serve] SGLang process died!"
        cat "${RESULTS_DIR}/sglang.log" | tail -30
        exit 1
    fi
    sleep 5
done

if ! curl -sf http://127.0.0.1:${SGLANG_PORT}/health > /dev/null 2>&1; then
    echo "[polar-serve] SGLang failed to start within timeout"
    cat "${RESULTS_DIR}/sglang.log" | tail -30
    exit 1
fi

# --- Start Rollout Server ---
echo "[polar-serve] Starting rollout server on port ${ROLLOUT_PORT}..."
python3 -m polar.cli serve_rollout -c "${TOPOLOGY_FILE}" \
    > "${RESULTS_DIR}/rollout.log" 2>&1 &
ROLLOUT_PID=$!

sleep 3

# --- Start Gateway Server ---
echo "[polar-serve] Starting gateway on port ${GATEWAY_PORT}..."
python3 -m polar.cli serve_gateway -c "${TOPOLOGY_FILE}" --node-id node-00 \
    > "${RESULTS_DIR}/gateway.log" 2>&1 &
GATEWAY_PID=$!

sleep 5

# Wait for services to be healthy
echo "[polar-serve] Waiting for services..."
for i in $(seq 1 60); do
    if curl -sf http://127.0.0.1:${ROLLOUT_PORT}/health > /dev/null 2>&1; then
        echo "[polar-serve] All services ready!"
        break
    fi
    sleep 2
done

# Write sentinel
touch "${RESULTS_DIR}/.services_ready"

echo "[polar-serve] === READY ==="
echo "[polar-serve] Topology: ${TOPOLOGY_FILE}"
echo "[polar-serve] SIF dir: ${SIF_DIR}"
echo "[polar-serve] Submit tasks with:"
echo "  cd ${REPO_DIR}/examples/swebench_verified && \\"
echo "  PYTHONPATH=${REPO_DIR}/src python3 submit_swebench_tasks.py \\"
echo "    --harness qwen_code \\"
echo "    --topology ${TOPOLOGY_FILE} \\"
echo "    --runtime-backend apptainer \\"
echo "    --sif-dir ${SIF_DIR} \\"
echo "    --max-tasks 100"

# Wait forever
echo "[polar-serve] Waiting indefinitely (scancel ${SLURM_JOB_ID} to stop)"
wait
