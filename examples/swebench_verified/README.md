# SWE-bench Verified Example

Evaluate Polar agent harnesses on the full [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) benchmark (500 human-validated tasks).

Each task runs an agent inside a per-instance container with the repo at `base_commit`, then grades the resulting patch via `swebench.harness.grading`.


## Installation

```bash
uv venv
uv pip install -e ".[swebench]"
uv pip install --prerelease=allow sglang==0.5.10
bash scripts/patch/patch_sglang.sh
```

## Quick Start

### 1. Start SGLang backends

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run python -m sglang.launch_server \
   --model-path Qwen/Qwen3.5-4B \
   --host 0.0.0.0 \
   --port 8000 \
   --tp-size 2 \
   --tool-call-parser qwen3_coder \
   --reasoning-parser qwen3 \
   --mem-fraction-static 0.7 \
   --context-length 262144 \
   --trust-remote-code

CUDA_VISIBLE_DEVICES=2,3 uv run python -m sglang.launch_server \
   --model-path Qwen/Qwen3.5-4B \
   --host 0.0.0.0 \
   --port 8001 \
   --tp-size 2 \
   --tool-call-parser qwen3_coder \
   --reasoning-parser qwen3 \
   --mem-fraction-static 0.7 \
   --context-length 262144 \
   --trust-remote-code
```

### 2. Start Polar services

```bash
uv run polar serve_rollout -c examples/swebench_verified/topology.yaml
uv run polar serve_gateway -c examples/swebench_verified/topology.yaml --node-id localhost-node-01
uv run polar serve_gateway -c examples/swebench_verified/topology.yaml --node-id localhost-node-02
```

### 3. Build runtime images

```bash
# Build all 500
uv run python examples/swebench_verified/build_images.py

# Or build a subset
uv run python examples/swebench_verified/build_images.py --max-tasks 10
```

### 4. Submit tasks

```bash
# Run all 500 tasks for pass@1
uv run python examples/swebench_verified/submit_swebench_tasks.py \
  --harness claude_code \
  --topology examples/swebench_verified/topology.yaml \
  --runtime-backend docker \
  --num-samples 1 \
  --max-tasks 10

# pass@8 for first 10 tasks
uv run python examples/swebench_verified/submit_swebench_tasks.py \
  --harness claude_code \
  --topology examples/swebench_verified/topology.yaml \
  --runtime-backend docker \
  --num-samples 8 \
  --max-tasks 10
```

---

## SLURM + Apptainer

Set `POLAR_WORKSPACE` before `sbatch` if venv/SIF/apptainer live under a shared prefix (see `slurm_serve.sh`); otherwise defaults use `<repo>/.venv` and `<repo>/sif_images`. Edit `#SBATCH` partition/account in `slurm_serve.sh` for your site.

### Prerequisites

- GPU node(s), SGLang venv, SIFs as `swebench-{harness}-{sanitized_id}.sif`, HF cache if offline, `~/.cache/polar/swebench_verified.json`

### Model Configuration

| Model | HF ID | TP | DP | MaxLen | Parser |
|-------|--------|----|----|--------|--------|
| Qwen3-Coder-30B | Qwen/Qwen3-Coder-30B-A3B-Instruct | 2 | 4 | 32768 | qwen3_coder |
| Qwen3.5-4B | Qwen/Qwen3.5-4B | 1 | 8 | 32768 | qwen3_coder |
| Qwen3.5-35B-A3B | Qwen/Qwen3.5-35B-A3B | 2 | 4 | 32768 | qwen3_coder |

### Harness Versions (pinned in SIF images)

| Harness | Package | Version |
|---------|---------|---------|
| codex | @openai/codex | 0.122.0 |
| opencode | opencode-ai | 1.14.19 |
| claude_code | @anthropic-ai/claude-code | 2.1.116 |
| gemini_cli | @google/gemini-cli | 0.38.1 |
| qwen_code | @qwen-code/qwen-code | 0.14.5 |
| swe_agent | sweagent | 1.0.0 |
| openhands_sdk | openhands-sdk | 1.18.0 |

### Step 1: Build SIF images (one-time)

```bash
# Optional: POLAR_SIF_DIR, POLAR_SRUN_ARGS, APPTAINER_CACHEDIR, POLAR_APPTAINER_BIN
python3 scripts/build_sifs_parallel.py \
    --harness codex,claude_code,qwen_code,opencode,gemini_cli,swe_agent,openhands_sdk \
    --parallel 16
```

### Step 2: Start serve job

```bash
cd /path/to/ProRL-Agent-Server-Orig
POLAR_MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct POLAR_TP_SIZE=2 POLAR_TOOL_CALL_PARSER=qwen3_coder \
  sbatch examples/swebench_verified/slurm_serve.sh
squeue -u $USER
RESULTS_DIR=/path/to/ProRL-Agent-Server-Orig/results/Qwen3-Coder-30B-A3B_${SLURM_JOB_ID}
ls -la $RESULTS_DIR/.services_ready
```

### Step 3: Submit Evaluations

**Option A: Run all 7 harnesses automatically:**

```bash
nohup bash examples/swebench_verified/run_all_harnesses.sh \
    $RESULTS_DIR &
```

**Option B: Run a single harness:**

```bash
source /path/to/ProRL-Agent-Server-Orig/.venv/bin/activate
export PYTHONPATH=/path/to/ProRL-Agent-Server-Orig/src:$PYTHONPATH

python3 examples/swebench_verified/submit_swebench_tasks.py \
    --harness qwen_code \
    --topology $RESULTS_DIR/topology.yaml \
    --runtime-backend apptainer \
    --sif-dir /path/to/sif_images \
    --output-dir $RESULTS_DIR/tasks/qwen_code \
    --max-tasks 500 \
    --max-concurrent 16
```

**Resume support:** Re-running the same command skips already-completed instances (those with `response.json`).

### Step 4: Collect Results

```bash
python3 examples/swebench_verified/collect_results.py $RESULTS_DIR
```

Output format:
```
| Model                             | Harness         |                Score |  Error |
|-------------------------------------|-----------------|----------------------|--------|
| Qwen3-Coder-30B-A3B                | qwen_code       |  184/500 = 36.8%     |      0 |
```

### Managing wall time

The sample job script uses a four-hour limit. One allocation often finishes one to three harnesses:
- **Fast** (single-turn): codex (~15 min for 500), gemini_cli
- **Medium**: qwen_code (~45 min for 500), opencode
- **Slow** (multi-turn): claude_code (~2h for 500), swe_agent, openhands_sdk

When a job expires, resubmit and re-run `run_all_harnesses.sh` — it automatically skips completed harnesses/instances.

### Troubleshooting

**`npm install` fails (offline node):** The prepare command skips install if the binary already exists in the SIF. If you see `rc=1` on Step 0, check that the SIF image has the correct package version pre-installed.

**`No auth type is selected`:** Ensure `model_name: "openai/gpt-4o"` is in the agent config of the task request. This sets `OPENAI_MODEL` env var needed by qwen-code CLI.

**`cd: /polar/session/workspace: No such file or directory`:** The prepare step failed. Check gateway logs for Step 0 return code.

**SIF version mismatch:** Versions in `submit_swebench_tasks.py` must match the SIF images. Check with:
```bash
apptainer exec $SIF npm list -g $PKG
```
