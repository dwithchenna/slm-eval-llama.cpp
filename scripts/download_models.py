#!/usr/bin/env python3
"""Download the pinned Hugging Face checkpoints used by this evaluation."""

from pathlib import Path
import sys

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen": {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "directory": "Qwen2.5-1.5B-Instruct-hf",
    },
    "phi": {
        "repo_id": "microsoft/Phi-4-mini-instruct",
        "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "directory": "Phi-4-mini-instruct-hf",
    },
    "llama": {
        "repo_id": "meta-llama/Llama-3.2-1B-Instruct",
        "revision": "9213176726f574b556790deb65791e0c5aa438b6",
        "directory": "Llama-3.2-1B-Instruct-hf",
    },
}


def main() -> int:
    selected = sys.argv[1:] or list(MODELS)
    unknown = sorted(set(selected) - set(MODELS))
    if unknown:
        print("Unknown model key(s): " + ", ".join(unknown), file=sys.stderr)
        print("Choose from: " + ", ".join(MODELS), file=sys.stderr)
        return 2

    for key in selected:
        model = MODELS[key]
        destination = ROOT / "models" / model["directory"]
        print("Downloading " + model["repo_id"] + " at " + model["revision"])
        snapshot_download(
            repo_id=model["repo_id"],
            revision=model["revision"],
            local_dir=str(destination),
            token=True,
        )
        print("Saved checkpoint to " + str(destination))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
