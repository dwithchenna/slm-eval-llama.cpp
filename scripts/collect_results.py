#!/usr/bin/env python3
"""Build the consolidated CSV from the evaluation logs and GGUF files."""

import csv
import os
from pathlib import Path
import re
import subprocess
from typing import Dict, List, Optional, Pattern, Tuple


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"
OUTPUT = ROOT / "all-model-results.csv"
FIELDS = [
    "model",
    "checkpoint_revision",
    "llama_cpp_commit",
    "format",
    "imatrix",
    "bytes",
    "mib",
    "size_reduction_percent",
    "ppl",
    "ppl_uncertainty",
    "ppl_delta",
    "ppl_increase_percent",
    "ppl_chunks",
    "ppl_context_tokens",
    "mmlu_accuracy_percent",
    "mmlu_uncertainty",
    "mmlu_delta_points",
    "mmlu_tasks",
]
VARIANTS = ["f16", "q8_0", "q4_k_m", "q4_k_m-imatrix", "iq3_s", "iq2_xs"]
MODELS = [
    {
        "key": "qwen",
        "name": "Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "prefix": "qwen2.5-1.5b-instruct",
        "ppl_prefix": "qwen",
        "mmlu_prefix": "qwen",
    },
    {
        "key": "phi",
        "name": "Phi-4-mini-Instruct",
        "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "prefix": "phi-4-mini-instruct",
        "ppl_prefix": "phi",
        "mmlu_prefix": "phi",
    },
    {
        "key": "llama",
        "name": "Llama-3.2-1B-Instruct",
        "revision": "9213176726f574b556790deb65791e0c5aa438b6",
        "prefix": "llama-3.2-1b-instruct",
        "ppl_prefix": "llama-3.2-1b-instruct",
        "mmlu_prefix": "llama-3.2-1b-instruct",
    },
]
PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")
MMLU_RE = re.compile(r"Final result: ([0-9.]+) \+/- ([0-9.]+)")


def format_name(variant: str) -> str:
    if variant == "f16":
        return "F16"
    if variant.startswith("q4_k_m"):
        return "Q4_K_M"
    return variant.upper()


def log_tag(prefix: str, variant: str, metric: str) -> str:
    if prefix == "phi" and variant != "f16" and metric == "mmlu":
        return "phi-4-mini-instruct-" + variant
    return prefix + "-" + variant


def read_metric(path: Path, pattern: Pattern[str], required: bool) -> Optional[Tuple[float, float]]:
    if not path.exists():
        if required:
            raise FileNotFoundError("Missing result log: " + str(path))
        return None
    match = pattern.search(path.read_text(errors="replace"))
    if not match:
        if required:
            raise ValueError("No completed result in log: " + str(path))
        return None
    return float(match.group(1)), float(match.group(2))


def git_commit() -> str:
    override = os.environ.get("LLAMA_CPP_COMMIT")
    if override:
        return override
    try:
        llama_cpp_dir = Path(os.environ.get("LLAMA_CPP_DIR", str(ROOT.parent / "llama.cpp")))
        return subprocess.check_output(
            ["git", "-C", str(llama_cpp_dir), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_rows() -> List[Dict[str, object]]:
    rows = []
    commit = git_commit()
    for model in MODELS:
        sizes = {}
        metrics = []
        for variant in VARIANTS:
            file_tag = model["prefix"] + "-" + variant
            if variant == "f16":
                file_tag = model["prefix"] + "-f16"
            model_file = MODEL_DIR / (file_tag + ".gguf")
            if not model_file.is_file():
                raise FileNotFoundError("Missing GGUF model: " + str(model_file))
            size_bytes = model_file.stat().st_size
            sizes[variant] = size_bytes

            ppl_tag = log_tag(model["ppl_prefix"], variant, "ppl")
            mmlu_tag = log_tag(model["mmlu_prefix"], variant, "mmlu")
            ppl = read_metric(LOG_DIR / (ppl_tag + "-ppl-100.log"), PPL_RE, True)
            skip_qwen_plain_q4 = model["key"] == "qwen" and variant == "q4_k_m"
            mmlu = read_metric(
                LOG_DIR / (mmlu_tag + "-mmlu-1000.log"),
                MMLU_RE,
                not skip_qwen_plain_q4,
            )
            metrics.append((variant, size_bytes, ppl, mmlu))

        base_ppl = metrics[0][2][0]
        base_mmlu = metrics[0][3][0]
        base_size = sizes["f16"]
        for variant, size_bytes, ppl, mmlu in metrics:
            ppl_value, ppl_error = ppl
            mmlu_value, mmlu_error = mmlu if mmlu else (None, None)
            rows.append(
                {
                    "model": model["name"],
                    "checkpoint_revision": model["revision"],
                    "llama_cpp_commit": commit,
                    "format": format_name(variant),
                    "imatrix": "yes" if variant in ("q4_k_m-imatrix", "iq3_s", "iq2_xs") else "no",
                    "bytes": size_bytes,
                    "mib": f"{size_bytes / 1048576:.2f}",
                    "size_reduction_percent": f"{(1 - size_bytes / base_size) * 100:.2f}",
                    "ppl": f"{ppl_value:.4f}",
                    "ppl_uncertainty": f"{ppl_error:.5f}",
                    "ppl_delta": f"{ppl_value - base_ppl:.4f}",
                    "ppl_increase_percent": f"{(ppl_value / base_ppl - 1) * 100:.2f}",
                    "ppl_chunks": os.environ.get("PPL_CHUNKS", "100"),
                    "ppl_context_tokens": 512,
                    "mmlu_accuracy_percent": "" if mmlu_value is None else f"{mmlu_value:.2f}",
                    "mmlu_uncertainty": "" if mmlu_error is None else f"{mmlu_error:.4f}",
                    "mmlu_delta_points": "" if mmlu_value is None else f"{mmlu_value - base_mmlu:.2f}",
                    "mmlu_tasks": "" if mmlu_value is None else os.environ.get("MMLU_TASKS", "1000"),
                }
            )
    return rows


def main() -> int:
    rows = build_rows()
    with OUTPUT.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote " + str(OUTPUT) + " with " + str(len(rows)) + " model-format rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
