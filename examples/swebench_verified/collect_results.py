#!/usr/bin/env python3
"""Collect SWE-bench Verified results across models and harnesses.

Usage:
    # Single model results dir:
    python collect_results.py /path/to/results/Qwen3-Coder-30B_4115362

    # Parent results dir (scans all model subdirs):
    python collect_results.py /path/to/results/

    # CSV export:
    python collect_results.py /path/to/results/ --csv results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

HARNESS_ORDER = [
    "qwen_code", "codex", "claude_code", "opencode",
    "gemini_cli", "swe_agent", "openhands_sdk",
]


def parse_response(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {"status": "error", "resolved": False, "error": True}

    results = data.get("results") or []
    if not results:
        return {"status": "no_results", "resolved": False, "error": True}

    sess = results[0]
    traj = sess.get("trajectory") or {}
    traces = traj.get("traces") or []

    # Check resolved from reward
    resolved = False
    if traces and traces[-1].get("reward") == 1.0:
        resolved = True

    has_error = bool(sess.get("error") or traj.get("error"))

    return {
        "status": sess.get("status", "unknown"),
        "resolved": resolved,
        "error": has_error,
        "traces": len(traces),
    }


def collect_harness_results(harness_dir: Path) -> dict[str, Any]:
    total = 0
    resolved = 0
    errors = 0
    for resp in harness_dir.glob("*/response.json"):
        total += 1
        r = parse_response(resp)
        if r["resolved"]:
            resolved += 1
        if r["error"]:
            errors += 1
    return {
        "total": total,
        "resolved": resolved,
        "errors": errors,
    }


def find_model_dirs(results_root: Path) -> list[tuple[str, Path]]:
    """Find model results directories. Supports two layouts:
    1. results_root/tasks/{harness}/ — single model dir
    2. results_root/{model_name}_{jobid}/tasks/{harness}/ — multi-model
    """
    tasks_dir = results_root / "tasks"
    if tasks_dir.is_dir():
        # Single model dir
        model_name = results_root.name.rsplit("_", 1)[0]
        return [(model_name, results_root)]

    # Multi-model: scan subdirs
    model_dirs = []
    for d in sorted(results_root.iterdir()):
        if d.is_dir() and (d / "tasks").is_dir():
            model_name = d.name.rsplit("_", 1)[0]
            model_dirs.append((model_name, d))
        # Also support legacy serve_JOBID layout
        elif d.is_dir() and d.name.startswith("serve_") and (d / "tasks").is_dir():
            model_dirs.append(("unknown", d))
    return model_dirs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", help="Results directory (single model or parent)")
    parser.add_argument("--csv", default=None, help="Export to CSV file")
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    if not results_root.is_dir():
        print(f"ERROR: {results_root} is not a directory", file=sys.stderr)
        return 1

    model_dirs = find_model_dirs(results_root)
    if not model_dirs:
        print(f"ERROR: No model results found in {results_root}", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []

    for model_name, model_dir in model_dirs:
        tasks_dir = model_dir / "tasks"
        for harness in HARNESS_ORDER:
            harness_dir = tasks_dir / harness
            if not harness_dir.is_dir():
                continue
            r = collect_harness_results(harness_dir)
            if r["total"] == 0:
                continue
            rows.append({
                "model": model_name,
                "harness": harness,
                "resolved": r["resolved"],
                "total": r["total"],
                "errors": r["errors"],
            })

    if not rows:
        print("No results found.")
        return 0

    # Print markdown table
    print(f"\n| {'Model':<35} | {'Harness':<15} | {'Score':>20} | {'Error':>6} |")
    print(f"|{'-'*37}|{'-'*17}|{'-'*22}|{'-'*8}|")
    for row in rows:
        pct = 100 * row["resolved"] / max(row["total"], 1)
        score = f"{row['resolved']}/{row['total']} = {pct:.1f}%"
        print(f"| {row['model']:<35} | {row['harness']:<15} | {score:>20} | {row['errors']:>6} |")
    print()

    # CSV export
    if args.csv:
        csv_path = Path(args.csv)
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "harness", "resolved", "total", "errors", "rate"])
            writer.writeheader()
            for row in rows:
                row["rate"] = f"{100 * row['resolved'] / max(row['total'], 1):.1f}%"
                writer.writerow(row)
        print(f"CSV written to {csv_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
