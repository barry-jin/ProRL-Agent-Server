#!/usr/bin/env python3
"""Build SWE-bench Verified SIF images in parallel.

Login node example (each build under ``srun`` when ``POLAR_SRUN_ARGS`` is set):

    POLAR_SIF_DIR=./sif_images \\
    POLAR_SRUN_ARGS="--partition=cpu --time=00:30:00 --cpus-per-task=8 --mem=32G" \\
    python3 scripts/build_sifs_parallel.py \\
        --harness codex,claude_code,qwen_code,opencode,gemini_cli,swe_agent,openhands_sdk \\
        --parallel 16

Also honors ``APPTAINER_CACHEDIR`` and ``POLAR_APPTAINER_BIN`` (directory prepended to PATH).
Unset ``POLAR_SRUN_ARGS`` to run ``apptainer build`` locally.

Requires ``~/.cache/polar/swebench_verified.json`` or ``--instance-file``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def sanitize_instance_id(instance_id: str) -> str:
    normalized = instance_id.strip().lower()
    normalized = re.sub(r"[^a-z0-9_.-]+", "-", normalized.replace("__", "--"))
    normalized = re.sub(r"-{2,}", "-", normalized)
    return normalized.strip("-")


def swebench_base_image(instance_id: str) -> str:
    suffix = instance_id.replace("__", "_s_").lower()
    return f"docker.io/xingyaoww/sweb.eval.x86_64.{suffix}:latest"


# ── Harness definitions (pinned versions) ────────────────────────────────────

_NODE_INSTALL = (
    "apt-get update && "
    "apt-get install -y --no-install-recommends ca-certificates curl gnupg && "
    "curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && "
    "apt-get install -y --no-install-recommends nodejs && "
    "apt-get clean && rm -rf /var/lib/apt/lists/*"
)

HARNESS_DEFS: dict[str, list[str]] = {
    "opencode": [
        _NODE_INSTALL,
        "npm install -g opencode-ai@1.14.19",
    ],
    "codex": [
        _NODE_INSTALL,
        "npm install -g @openai/codex@0.122.0",
    ],
    "claude_code": [
        _NODE_INSTALL,
        "npm install -g @anthropic-ai/claude-code@2.1.116",
    ],
    "gemini_cli": [
        _NODE_INSTALL,
        "npm install -g @google/gemini-cli@0.38.1",
    ],
    "qwen_code": [
        _NODE_INSTALL,
        "npm install -g @qwen-code/qwen-code@0.14.5",
    ],
    "pi": [
        _NODE_INSTALL,
        "npm install -g @mariozechner/pi-coding-agent@0.67.68",
    ],
    "swe_agent": [
        "apt-get update && apt-get install -y --no-install-recommends "
        "bash ca-certificates curl git build-essential && rm -rf /var/lib/apt/lists/*",
        "/opt/miniconda3/bin/conda create -y -n polar-sweagent python=3.11 pip",
        "git clone --depth 1 --branch v1.0.0 https://github.com/SWE-agent/SWE-agent.git /tmp/swe-agent-src && "
        "/opt/miniconda3/envs/polar-sweagent/bin/python -m pip install --no-cache-dir /tmp/swe-agent-src",
        "/opt/miniconda3/envs/polar-sweagent/bin/python -m pip install --no-cache-dir "
        "tree-sitter==0.21.3 tree-sitter-languages==1.10.2",
        "SITE=$(/opt/miniconda3/envs/polar-sweagent/bin/python -c "
        "\"import site; print(site.getsitepackages()[0])\") && "
        "cp -r /tmp/swe-agent-src/config $SITE/config && "
        "cp -r /tmp/swe-agent-src/tools $SITE/tools && "
        "mkdir -p $SITE/trajectories && "
        "/opt/miniconda3/bin/conda clean -afy && "
        "rm -rf /tmp/swe-agent-src",
    ],
    "openhands_sdk": [
        "apt-get update && apt-get install -y --no-install-recommends "
        "bash ca-certificates curl git && rm -rf /var/lib/apt/lists/*",
        "/opt/miniconda3/bin/conda create -y -n polar-openhands python=3.12 pip",
        "/opt/miniconda3/envs/polar-openhands/bin/python -m pip install --no-cache-dir "
        "openhands-sdk==1.18.0 openhands-tools==1.18.0",
        "/opt/miniconda3/bin/conda clean -afy",
    ],
}


def generate_def(harness: str, instance_id: str) -> str | None:
    spec = HARNESS_DEFS.get(harness)
    if spec is None:
        return None
    base_image = swebench_base_image(instance_id)
    post = "\n    ".join(spec)

    path_parts = ["/opt/miniconda3/envs/testbed/bin"]
    if harness == "swe_agent":
        path_parts.insert(0, "/opt/miniconda3/envs/polar-sweagent/bin")
    elif harness == "openhands_sdk":
        path_parts.insert(0, "/opt/miniconda3/envs/polar-openhands/bin")
    path_env = ":".join(path_parts)

    return (
        f"Bootstrap: docker\n"
        f"From: {base_image}\n"
        f"\n"
        f"%post\n"
        f"    {post}\n"
        f"    mkdir -p /polar/session/workspace /polar/session/logs/agent\n"
        f"\n"
        f"%environment\n"
        f"    export DEBIAN_FRONTEND=noninteractive\n"
        f"    export PATH={path_env}:$PATH\n"
        f"\n"
        f"%labels\n"
        f"    io.polar.example swebench_verified\n"
        f"    io.polar.harness {harness}\n"
        f"    io.polar.instance_id {instance_id}\n"
    )


def build_one(
    harness: str,
    instance_id: str,
    *,
    sif_dir: Path,
    apptainer_cache: Path,
    apptainer_bin_prefix: str,
    srun_argv: list[str],
    force: bool = False,
) -> tuple[str, bool, str]:
    sanitized = sanitize_instance_id(instance_id)
    sif_name = f"swebench-{harness}-{sanitized}.sif"
    sif_path = sif_dir / sif_name
    key = f"{harness}/{sanitized}"

    if not force and sif_path.exists():
        return key, True, "exists"

    def_content = generate_def(harness, instance_id)
    if def_content is None:
        return key, False, "no def"

    def_dir = sif_dir.parent / "tmp_defs"
    def_dir.mkdir(parents=True, exist_ok=True)
    def_path = def_dir / f"{sif_name}.def"
    def_path.write_text(def_content)

    bin_prefix = apptainer_bin_prefix.strip()
    path_export = f"export PATH='{bin_prefix}':$PATH && " if bin_prefix else ""
    cache = str(apptainer_cache)
    sif_abs = str(sif_path.resolve())
    def_abs = str(def_path.resolve())
    build_cmd = (
        f"{path_export}"
        f"export APPTAINER_CACHEDIR='{cache}' && mkdir -p '{cache}' && "
        f"apptainer build '{sif_abs}' '{def_abs}'"
    )
    if srun_argv:
        cmd: list[str] = [*srun_argv, "bash", "-c", build_cmd]
        label = "srun"
    else:
        cmd = ["bash", "-c", build_cmd]
        label = "local"
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if sif_path.exists():
            def_path.unlink(missing_ok=True)
            return key, True, "built"
        else:
            err = (result.stderr or "")[-200:]
            return key, False, f"{label} rc={result.returncode}: {err}"
    except subprocess.TimeoutExpired:
        return key, False, "timeout"
    except Exception as e:
        return key, False, f"exception: {e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", required=True, help="Comma-separated harness names")
    parser.add_argument("--parallel", type=int, default=8, help="Parallel builds")
    parser.add_argument("--force", action="store_true", help="Rebuild existing SIFs")
    parser.add_argument("--instance-file", default=None, help="JSON file with instances")
    parser.add_argument(
        "--sif-dir",
        default=os.environ.get("POLAR_SIF_DIR", "sif_images"),
        help="Output .sif directory (default: $POLAR_SIF_DIR or ./sif_images)",
    )
    args = parser.parse_args()

    sif_dir = Path(args.sif_dir).expanduser().resolve()
    raw_cache = os.environ.get("APPTAINER_CACHEDIR")
    apptainer_cache = (
        Path(raw_cache).expanduser().resolve()
        if raw_cache
        else sif_dir / ".apptainer_cache"
    )
    apptainer_bin_prefix = os.environ.get("POLAR_APPTAINER_BIN", "")
    srun_line = os.environ.get("POLAR_SRUN_ARGS", "")
    srun_argv = ["srun", *shlex.split(srun_line)] if srun_line.strip() else []

    harnesses = [h.strip() for h in args.harness.split(",")]

    cache_path = Path.home() / ".cache" / "polar" / "swebench_verified.json"
    if args.instance_file:
        cache_path = Path(args.instance_file)
    if not cache_path.exists():
        print(f"ERROR: {cache_path} not found")
        return 1
    all_instances = json.loads(cache_path.read_text())
    instance_ids = sorted({str(i["instance_id"]) for i in all_instances})
    print(f"Loaded {len(instance_ids)} instances")

    sif_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(h, iid) for h in harnesses for iid in instance_ids]
    need_build = [
        (h, iid)
        for h, iid in jobs
        if args.force
        or not (sif_dir / f"swebench-{h}-{sanitize_instance_id(iid)}.sif").exists()
    ]

    print(f"Total: {len(jobs)}, need build: {len(need_build)}, exist: {len(jobs) - len(need_build)}")
    if srun_argv:
        print(f"Build wrapper: {' '.join(srun_argv)} bash -c '...'")
    else:
        print("Build wrapper: local apptainer (no srun)")
    if not need_build:
        print("Nothing to build!")
        return 0

    done = built = failed = 0
    failed_list: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {
            pool.submit(
                build_one,
                h,
                iid,
                sif_dir=sif_dir,
                apptainer_cache=apptainer_cache,
                apptainer_bin_prefix=apptainer_bin_prefix,
                srun_argv=srun_argv,
                force=args.force,
            ): (h, iid)
            for h, iid in need_build
        }
        for future in as_completed(futures):
            done += 1
            key, success, msg = future.result()
            if success:
                if msg != "exists":
                    built += 1
            else:
                failed += 1
                failed_list.append((key, msg))
                if failed <= 5:
                    print(f"  FAIL: {key}: {msg}")
            if done % 25 == 0 or done == len(need_build):
                print(f"[{done}/{len(need_build)}] built={built} failed={failed}")

    print(f"\nDone: {built} built, {failed} failed out of {len(need_build)}")
    if failed_list:
        print(f"\nFailed ({len(failed_list)}):")
        for key, msg in failed_list[:20]:
            print(f"  {key}: {msg}")

    for h in harnesses:
        count = len(list(sif_dir.glob(f"swebench-{h}-*.sif")))
        print(f"  {h}: {count} SIFs")

    return 0


if __name__ == "__main__":
    exit(main())
