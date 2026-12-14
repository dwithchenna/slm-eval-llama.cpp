#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ -n "${LLAMA_CPP_DIR:-}" ]]; then
    REPO_ROOT="$LLAMA_CPP_DIR"
elif [[ -d "$RESULT_DIR/../llama.cpp" ]]; then
    REPO_ROOT="$RESULT_DIR/../llama.cpp"
else
    printf 'Set LLAMA_CPP_DIR to a llama.cpp checkout.\n' >&2
    exit 1
fi
REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"
DATA_DIR="$RESULT_DIR/data"
WIKI_DIR="$DATA_DIR/wikitext-2-raw"
MMLU_FILE="$DATA_DIR/mmlu-test.bin"
MMLU_REVISION="37884b81b4957f1950a53b6ff48d77c8dd5e430c"
MMLU_URL="https://huggingface.co/datasets/ikawrakow/validation-datasets-for-llama.cpp/resolve/$MMLU_REVISION/mmlu-test.bin"

mkdir -p "$DATA_DIR"

if [[ ! -s "$WIKI_DIR/wiki.train.raw" || ! -s "$WIKI_DIR/wiki.test.raw" ]]; then
    if [[ ! -s "$WIKI_DIR/wiki.test.raw" ]]; then
        (cd "$DATA_DIR" && sh "$REPO_ROOT/scripts/get-wikitext-2.sh")
    else
        WIKI_ZIP="$DATA_DIR/wikitext-2-raw-v1.zip"
        curl --fail --location --retry 3 \
            "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip" \
            --output "$WIKI_ZIP"
        unzip -o "$WIKI_ZIP" -d "$DATA_DIR"
        rm "$WIKI_ZIP"
    fi
fi

if [[ ! -s "$MMLU_FILE" ]]; then
    PARTIAL="$MMLU_FILE.partial.$$"
    curl --fail --location --retry 3 --output "$PARTIAL" "$MMLU_URL"
    mv "$PARTIAL" "$MMLU_FILE"
fi

check_sha256() {
    expected="$1"
    file="$2"
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    if [[ "$actual" != "$expected" ]]; then
        printf 'SHA-256 mismatch for %s\nExpected: %s\nActual:   %s\n' "$file" "$expected" "$actual" >&2
        return 1
    fi
}

check_sha256 6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57 "$WIKI_DIR/wiki.train.raw"
check_sha256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08 "$WIKI_DIR/wiki.test.raw"
check_sha256 88bbb0b99f0ac75dc63b82017d301be2e6b1b922b6a6eb508df41e5ac4396b5c "$MMLU_FILE"

printf 'Datasets are present and match the recorded SHA-256 hashes.\n'
