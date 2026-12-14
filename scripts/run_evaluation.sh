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
export LLAMA_CPP_DIR="$REPO_ROOT"
MODEL_DIR="$RESULT_DIR/models"
DATA_DIR="$RESULT_DIR/data"
LOG_DIR="$RESULT_DIR/logs"
FORCE="${FORCE:-0}"

if [[ -n "${LLAMA_CPP_BIN_DIR:-}" ]]; then
    BIN_DIR="$LLAMA_CPP_BIN_DIR"
elif [[ -d "$REPO_ROOT/build-bench/bin" ]]; then
    BIN_DIR="$REPO_ROOT/build-bench/bin"
else
    BIN_DIR="$REPO_ROOT/build/bin"
fi
if [[ "$BIN_DIR" != /* ]]; then
    BIN_DIR="$REPO_ROOT/$BIN_DIR"
fi

IMATRIX="$BIN_DIR/llama-imatrix"
QUANTIZE="$BIN_DIR/llama-quantize"
PERPLEXITY="$BIN_DIR/llama-perplexity"
CONVERTER="$REPO_ROOT/convert_hf_to_gguf.py"
mkdir -p "$LOG_DIR"

for tool in "$IMATRIX" "$QUANTIZE" "$PERPLEXITY"; do
    if [[ ! -x "$tool" ]]; then
        printf 'Missing executable: %s\nBuild llama-imatrix, llama-quantize, and llama-perplexity first.\n' "$tool" >&2
        exit 1
    fi
done
if [[ ! -f "$CONVERTER" ]]; then
    printf 'Missing converter: %s\n' "$CONVERTER" >&2
    exit 1
fi
if [[ ! -s "$DATA_DIR/wikitext-2-raw/wiki.train.raw" || ! -s "$DATA_DIR/wikitext-2-raw/wiki.test.raw" || ! -s "$DATA_DIR/mmlu-test.bin" ]]; then
    printf 'Evaluation data is missing. Run scripts/prepare_data.sh first.\n' >&2
    exit 1
fi

run_logged() {
    local label="$1"
    local log="$2"
    local marker="$3"
    local partial
    local status
    shift 3

    if [[ "$FORCE" != 1 && -s "$log" ]] && grep -q "$marker" "$log"; then
        printf 'Using completed %s (%s)\n' "$label" "$log"
        return 0
    fi

    partial="$log.partial.$$"
    printf 'Running %s\n' "$label"
    if "$@" >"$partial" 2>&1; then
        mv "$partial" "$log"
    else
        status=$?
        printf 'Failed: %s. Partial log: %s\n' "$label" "$partial" >&2
        return "$status"
    fi
}

run_quantize() {
    local label="$1"
    local input="$2"
    local output="$3"
    local log="$4"
    local format="$5"
    local matrix="$6"
    local partial_output="$output.partial.$$"
    local partial_log="$log.partial.$$"
    local status

    printf 'Running %s\n' "$label"
    if [[ -n "$matrix" ]]; then
        if "$QUANTIZE" --imatrix "$matrix" "$input" "$partial_output" "$format" >"$partial_log" 2>&1; then
            mv "$partial_output" "$output"
            mv "$partial_log" "$log"
        else
            status=$?
            printf 'Failed: %s. Partial log: %s\n' "$label" "$partial_log" >&2
            return "$status"
        fi
    elif "$QUANTIZE" "$input" "$partial_output" "$format" >"$partial_log" 2>&1; then
        mv "$partial_output" "$output"
        mv "$partial_log" "$log"
    else
        status=$?
        printf 'Failed: %s. Partial log: %s\n' "$label" "$partial_log" >&2
        return "$status"
    fi
}

run_imatrix() {
    local input="$1"
    local output="$2"
    local log="$3"
    local dataset="$4"
    local partial_output="$output.partial.$$"
    local partial_log="$log.partial.$$"
    local status

    printf 'Creating importance matrix for %s\n' "$input"
    if "$IMATRIX" -m "$input" -f "$dataset" -o "$partial_output" \
        --ctx-size 512 --chunks 200 --no-ppl -ngl 99 >"$partial_log" 2>&1; then
        mv "$partial_output" "$output"
        mv "$partial_log" "$log"
    else
        status=$?
        printf 'Importance matrix failed. Partial log: %s\n' "$partial_log" >&2
        return "$status"
    fi
}

prepare_model() {
    local key="$1"
    local prefix="$2"
    local hf_directory="$3"
    local f16="$MODEL_DIR/$prefix-f16.gguf"
    local imatrix="$MODEL_DIR/$prefix-imatrix.gguf"
    local hf_path="$MODEL_DIR/$hf_directory"
    local output
    local partial
    local log
    local log_partial
    local status
    local variant

    if [[ ! -d "$hf_path" ]]; then
        printf 'Missing Hugging Face snapshot: %s. Run scripts/download_models.py first.\n' "$hf_path" >&2
        return 1
    fi

    if [[ "$FORCE" == 1 || ! -s "$f16" ]]; then
        partial="$f16.partial.$$"
        log_partial="$LOG_DIR/$prefix-convert-f16.log.partial.$$"
        printf 'Converting %s to F16 GGUF\n' "$key"
        if python3 "$CONVERTER" "$hf_path" --outfile "$partial" --outtype f16 >"$log_partial" 2>&1; then
            mv "$partial" "$f16"
            mv "$log_partial" "$LOG_DIR/$prefix-convert-f16.log"
        else
            status=$?
            printf 'Conversion failed. Partial log: %s\n' "$log_partial" >&2
            return "$status"
        fi
    fi

    if [[ "$FORCE" == 1 || ! -s "$imatrix" ]]; then
        run_imatrix "$f16" "$imatrix" "$LOG_DIR/$prefix-imatrix.log" \
            "$DATA_DIR/wikitext-2-raw/wiki.train.raw"
    fi

    for variant in q8_0 q4_k_m q4_k_m-imatrix iq3_s iq2_xs; do
        output="$MODEL_DIR/$prefix-$variant.gguf"
        if [[ "$FORCE" != 1 && -s "$output" ]]; then
            continue
        fi
        log="$LOG_DIR/$prefix-quantize-$variant.log"
        case "$variant" in
            q8_0)
                run_quantize "$key $variant quantization" "$f16" "$output" "$log" Q8_0 ""
                ;;
            q4_k_m)
                run_quantize "$key $variant quantization" "$f16" "$output" "$log" Q4_K_M ""
                ;;
            q4_k_m-imatrix)
                run_quantize "$key $variant quantization" "$f16" "$output" "$log" Q4_K_M "$imatrix"
                ;;
            iq3_s)
                run_quantize "$key $variant quantization" "$f16" "$output" "$log" IQ3_S "$imatrix"
                ;;
            iq2_xs)
                run_quantize "$key $variant quantization" "$f16" "$output" "$log" IQ2_XS "$imatrix"
                ;;
        esac
    done

    evaluate_model "$key" "$prefix"
}

evaluate_model() {
    local key="$1"
    local prefix="$2"
    local variant
    local model
    local ppl_tag
    local mmlu_tag

    for variant in f16 q8_0 q4_k_m q4_k_m-imatrix iq3_s iq2_xs; do
        model="$MODEL_DIR/$prefix-$variant.gguf"
        if [[ "$variant" == f16 ]]; then
            model="$MODEL_DIR/$prefix-f16.gguf"
        fi
        if [[ "$key" == qwen && "$variant" == q4_k_m ]]; then
            continue
        fi

        ppl_tag="$prefix-$variant"
        mmlu_tag="$prefix-$variant"
        if [[ "$key" == qwen ]]; then
            ppl_tag="qwen-$variant"
            mmlu_tag="qwen-$variant"
        elif [[ "$key" == phi ]]; then
            ppl_tag="phi-$variant"
            if [[ "$variant" != f16 ]]; then
                mmlu_tag="phi-4-mini-instruct-$variant"
            else
                mmlu_tag="phi-f16"
            fi
        fi

        run_logged "$key $variant PPL" "$LOG_DIR/$ppl_tag-ppl-100.log" "Final estimate:" \
            "$PERPLEXITY" -m "$model" -f "$DATA_DIR/wikitext-2-raw/wiki.test.raw" \
            --chunks 100 -c 512 -b 2048 -ub 512 -ngl 99

        run_logged "$key $variant MMLU" "$LOG_DIR/$mmlu_tag-mmlu-1000.log" "Final result:" \
            "$PERPLEXITY" -m "$model" -f "$DATA_DIR/mmlu-test.bin" --multiple-choice \
            --multiple-choice-tasks 1000 -c 512 -b 2048 -ub 512 -ngl 99
    done
}

prepare_model qwen qwen2.5-1.5b-instruct Qwen2.5-1.5B-Instruct-hf
prepare_model phi phi-4-mini-instruct Phi-4-mini-instruct-hf
prepare_model llama llama-3.2-1b-instruct Llama-3.2-1B-Instruct-hf

LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-$(git -C "$REPO_ROOT" rev-parse --short HEAD)}" \
    python3 "$SCRIPT_DIR/collect_results.py"
