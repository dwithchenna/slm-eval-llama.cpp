# Small language model quantization results

This repository contains scripts and preliminary llama.cpp quantization results for Qwen2.5-1.5B-Instruct, Phi-4-mini-Instruct, and Llama-3.2-1B-Instruct. The comparison covers model file size, WikiText-2 perplexity, and MMLU accuracy. Inference speed and peak memory were outside the scope of this experiment.

## Summary

- Q8_0 stayed close to the F16 baseline for all three models while reducing file size by about 47%.
- Q4_K_M reduced file size by about 67-68%. Its PPL and MMLU changes were modest relative to the evaluation uncertainty in these runs.
- IQ3_S reduced file size by about 74-75%. Results varied by model; its PPL was higher than Q4_K_M for each model.
- IQ2_XS reduced file size by about 81-82%, with a clear increase in PPL and a drop in MMLU accuracy for all three models.
- Imatrix did not improve every metric for every model. Its effect should be read from the per-model results below.

## Reproduce the evaluation

The scripts in `scripts/` download the pinned Hugging Face checkpoints, prepare the datasets, convert checkpoints to F16 GGUF, generate importance matrices, quantize the models, run PPL and MMLU, and rebuild the results CSV. This repository uses a separate llama.cpp checkout for its converter, data helper, and command-line tools.

### Requirements

- A separate llama.cpp checkout with the `llama-imatrix`, `llama-quantize`, and `llama-perplexity` binaries built.
- Python 3.11 is recommended for the Hugging Face downloader and `convert_hf_to_gguf.py` dependencies.
- `curl`, `unzip`, and `shasum` for data preparation.
- Allow at least 60 GB of free disk space for model snapshots, GGUF outputs, and temporary files. Setting `FORCE=1` while outputs already exist needs additional temporary space.
- Access to the gated `meta-llama/Llama-3.2-1B-Instruct` Hugging Face repository.

### Set up Python and Hugging Face access

Set `LLAMA_CPP_DIR` to the path of your llama.cpp checkout. The default is `../llama.cpp`, next to this repository. To create that checkout at the version used for these results, run these commands from this repository root:

```sh
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout 46eb1742d
export LLAMA_CPP_DIR="../llama.cpp"
python3.11 -m venv .venv-quant
source .venv-quant/bin/activate
python -m pip install -r "$LLAMA_CPP_DIR/requirements/requirements-convert_hf_to_gguf.txt"
python -m pip install "huggingface_hub[cli]>=0.34,<1.0"
hf auth login
```

The converter requirements include Transformers, which requires `huggingface_hub` below 1.0. Keep that constraint when installing the Hugging Face CLI. Alternatively, set `HF_TOKEN` in the environment instead of using `hf auth login`. The Llama download works only after Meta grants the account access.

### Build the evaluation tools

On an Apple Silicon Mac with Metal, build the tools in the llama.cpp checkout:

```sh
cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build-quant" -DGGML_METAL=ON
cmake --build "$LLAMA_CPP_DIR/build-quant" --config Release --parallel 8 --target llama-imatrix llama-quantize llama-perplexity
```

For another backend, use its normal llama.cpp build options. The metrics may differ from the recorded Apple M4/Metal run.

### Download inputs and run

```sh
python scripts/download_models.py
bash scripts/prepare_data.sh
LLAMA_CPP_BIN_DIR="$LLAMA_CPP_DIR/build-quant/bin" bash scripts/run_evaluation.sh
```

The model downloader accepts optional keys `qwen`, `phi`, or `llama`; without a key it downloads all three pinned revisions. `prepare_data.sh` uses llama.cpp's WikiText-2 helper and downloads the MMLU binary at a pinned dataset revision. It verifies all three input files against the SHA-256 values recorded by this experiment.

`run_evaluation.sh` performs these steps for each model:

1. Convert the Hugging Face snapshot to F16 GGUF if the file is missing.
2. Create an importance matrix from 200 WikiText-2 training chunks at context 512.
3. Quantize to Q8_0, Q4_K_M, Q4_K_M with imatrix, IQ3_S with imatrix, and IQ2_XS with imatrix.
4. Evaluate PPL on 100 WikiText-2 test chunks and MMLU on 1,000 tasks, using context 512, batch 2048, micro-batch 512, and 99 GPU layers.
5. Regenerate `all-model-results.csv` from the final logs and actual GGUF file sizes.

Completed GGUF outputs and evaluation logs are reused. Set `FORCE=1` to rerun conversions, quantization, and evaluations. Qwen plain Q4_K_M MMLU remains omitted to match the recorded evaluation. Set `LLAMA_CPP_COMMIT` only when the binaries were built from a different llama.cpp commit than the checkout in `LLAMA_CPP_DIR`.

The download inputs, GGUF files, and logs stay local and are excluded by `.gitignore`. The scripts and their output summary are the tracked reproducibility artifacts.

## Results

PPL is from the first 100 WikiText-2 test chunks. MMLU is from a deterministic 1,000-task subset. Values show the reported uncertainty from each run.

| Model | Format | Size (MiB) | Reduction | WikiText-2 PPL | MMLU accuracy |
|---|---|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct | F16 | 2950.35 | 0.00% | 10.1753 +/- 0.16816 | 35.70% +/- 1.5159 |
| Qwen2.5-1.5B-Instruct | Q8_0 | 1570.29 | 46.78% | 10.1753 +/- 0.16809 | 35.30% +/- 1.5120 |
| Qwen2.5-1.5B-Instruct | Q4_K_M | 940.37 | 68.13% | 10.6504 +/- 0.17819 | Not run |
| Qwen2.5-1.5B-Instruct | Q4_K_M + imatrix | 940.37 | 68.13% | 10.4205 +/- 0.17324 | 34.20% +/- 1.5009 |
| Qwen2.5-1.5B-Instruct | IQ3_S + imatrix | 727.09 | 75.36% | 11.4070 +/- 0.18986 | 36.00% +/- 1.5187 |
| Qwen2.5-1.5B-Instruct | IQ2_XS + imatrix | 524.83 | 82.21% | 19.7275 +/- 0.34448 | 31.00% +/- 1.4633 |
| Phi-4-mini-Instruct | F16 | 7324.88 | 0.00% | 10.0792 +/- 0.16601 | 38.90% +/- 1.5425 |
| Phi-4-mini-Instruct | Q8_0 | 3895.39 | 46.82% | 10.1182 +/- 0.16703 | 38.60% +/- 1.5403 |
| Phi-4-mini-Instruct | Q4_K_M | 2378.31 | 67.53% | 10.7522 +/- 0.18115 | 37.90% +/- 1.5349 |
| Phi-4-mini-Instruct | Q4_K_M + imatrix | 2378.31 | 67.53% | 10.8030 +/- 0.18191 | 38.40% +/- 1.5388 |
| Phi-4-mini-Instruct | IQ3_S + imatrix | 1809.44 | 75.30% | 11.7568 +/- 0.19661 | 37.70% +/- 1.5333 |
| Phi-4-mini-Instruct | IQ2_XS + imatrix | 1322.09 | 81.95% | 23.2428 +/- 0.43578 | 33.30% +/- 1.4911 |
| Llama-3.2-1B-Instruct | F16 | 2364.73 | 0.00% | 15.1326 +/- 0.26710 | 33.00% +/- 1.4877 |
| Llama-3.2-1B-Instruct | Q8_0 | 1259.88 | 46.72% | 15.1355 +/- 0.26723 | 33.10% +/- 1.4888 |
| Llama-3.2-1B-Instruct | Q4_K_M | 770.28 | 67.43% | 15.5581 +/- 0.27361 | 32.80% +/- 1.4854 |
| Llama-3.2-1B-Instruct | Q4_K_M + imatrix | 770.28 | 67.43% | 15.6306 +/- 0.27738 | 32.60% +/- 1.4831 |
| Llama-3.2-1B-Instruct | IQ3_S + imatrix | 614.09 | 74.03% | 17.4738 +/- 0.30675 | 33.00% +/- 1.4877 |
| Llama-3.2-1B-Instruct | IQ2_XS + imatrix | 453.82 | 80.81% | 36.1960 +/- 0.65326 | 29.30% +/- 1.4400 |

## Method

- llama.cpp commit: `46eb1742d`
- Host: Apple arm64 with Apple M4; backend: Metal
- Each F16 checkpoint was quantized to Q8_0, Q4_K_M, Q4_K_M with imatrix, IQ3_S with imatrix, and IQ2_XS with imatrix.
- Importance matrices used 200 chunks from the WikiText-2 raw training split with a context size of 512 tokens.
- PPL used the first 100 chunks of the WikiText-2 raw test split with a context size of 512 tokens.
- MMLU used 1,000 tasks from `mmlu-test.bin` with `llama-perplexity --multiple-choice`.
- Qwen plain Q4_K_M was not evaluated on MMLU in this sweep.

## Interpretation limits

- These are subset results, not full WikiText-2 or full MMLU evaluations.
- MMLU uncertainty is about 1.5 percentage points. Treat differences around that size as inconclusive.
- Compare PPL values within a model checkpoint; PPL values are not directly comparable across model families.
- Phi-4-mini runs reported SWA disabled, which may make those results suboptimal.
- No inference speed or peak memory measurements were collected.

## Files

- [`all-model-results.csv`](all-model-results.csv): consolidated results, checkpoint revisions, sizes, and deltas from each model's F16 baseline.
- [`methodology.txt`](methodology.txt): experiment configuration and detailed caveats.
- [`scripts/download_models.py`](scripts/download_models.py): fetch pinned Hugging Face snapshots.
- [`scripts/prepare_data.sh`](scripts/prepare_data.sh): prepare and verify evaluation datasets.
- [`scripts/run_evaluation.sh`](scripts/run_evaluation.sh): convert, quantize, and evaluate all models.
- [`scripts/collect_results.py`](scripts/collect_results.py): regenerate the consolidated CSV.
- `data/`, `models/`, and `logs/`: local, ignored experiment inputs and outputs.

## Results summary

Reduction is relative to each model's F16 GGUF file size. Q8_0 preserved baseline PPL and MMLU within measurement uncertainty while cutting file size by about 47%. Q4_K_M cut size by about 67-68% with a moderate PPL increase. IQ3_S saved about 74-75%; IQ2_XS saved about 81-82% but caused the largest PPL and MMLU losses. Imatrix effects varied by model and metric, so it should not be described as a guaranteed accuracy improvement.
