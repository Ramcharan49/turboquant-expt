# TurboQuant on a Laptop

Small, reproducible TurboQuant-style KV-cache experiments for a normal laptop.

This repo is built around one practical goal: understand the TurboQuant idea from the paper, implement a paper-grounded approximation in Python, and evaluate it on a tiny local LLM without custom kernels, `vllm`, or a heavy systems stack.

## What This Repo Does

- Extracts real KV-cache tensors from `Qwen/Qwen2.5-0.5B-Instruct`
- Applies an offline TurboQuant-style compression pipeline to those tensors
- Runs a live local benchmark with standard and quantized KV-cache modes
- Produces merged reports that keep offline compression analysis separate from live runtime behavior

## What This Repo Is Not

- Not a production TurboQuant serving backend
- Not an official Google implementation
- Not a custom CUDA / fused-kernel project
- Not a large-model throughput benchmark

## Core Idea

The offline compressor in this repo follows the high-level TurboQuant logic:

1. Rotate KV vectors into a friendlier coordinate system
2. Quantize the rotated coordinates with a low-bit scalar codebook
3. Add a cheap residual sketch
4. Reconstruct and measure how much important geometry was preserved

The live benchmark is separate. It measures real runtime behavior on your machine and is explicitly treated as a proxy, not as exact TurboQuant serving.

## Why `Qwen2.5-0.5B`

- official Hugging Face model exists
- small enough for a modest Windows laptop
- long-context capable enough to make KV-cache effects measurable
- usable both in `transformers` and in fallback `llama.cpp` workflows

## Repository Layout

```text
configs/                 Experiment presets
src/turboquant/          Core implementation
tests/                   Pytest suite
results/                 Generated outputs at runtime (gitignored)
```

## Requirements

- Python 3.9+
- Windows is supported and was the target environment
- Enough RAM to load `Qwen/Qwen2.5-0.5B-Instruct`

Optional:
- `quanto` or `hqq` for Transformers quantized-cache runs
- prebuilt `llama.cpp` binaries if you want the fallback live path

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Benchmark Presets

- `configs/benchmark_smoke.yaml`
  - fastest validation run
  - use this first
- `configs/benchmark_balanced.yaml`
  - recommended real laptop benchmark
  - more meaningful than smoke, still bounded
- `configs/default_experiment.yaml`
  - full matrix
  - slowest option

## How To Run

### 1. Offline TurboQuant-style evaluation

```powershell
python -m turboquant.offline_eval --config configs/benchmark_smoke.yaml
```

Writes:
- `results/.../offline_eval.json`
- `results/.../offline_layerwise.csv`
- `results/.../paper_note.txt`

### 2. Live Transformers evaluation

```powershell
python -m turboquant.live_eval_transformers --config configs/benchmark_smoke.yaml
```

Writes:
- `results/.../live_eval_transformers.json`

### 3. Optional llama.cpp fallback

```powershell
python -m turboquant.live_eval_llamacpp --config configs/benchmark_smoke.yaml --llama-cli C:\path\to\llama-cli.exe
```

Writes:
- `results/.../live_eval_llamacpp.json`

### 4. Merge reports

```powershell
python -m turboquant.compare_results --config configs/benchmark_smoke.yaml
```

Writes:
- `results/.../comparison_table.csv`
- `results/.../plots/*.png`
- `results/.../summary.md`

## Recommended Order

```powershell
python -m turboquant.offline_eval --config configs/benchmark_smoke.yaml
python -m turboquant.live_eval_transformers --config configs/benchmark_smoke.yaml
python -m turboquant.compare_results --config configs/benchmark_smoke.yaml
```

If that looks healthy, repeat with:

```powershell
python -m turboquant.offline_eval --config configs/benchmark_balanced.yaml
python -m turboquant.live_eval_transformers --config configs/benchmark_balanced.yaml
python -m turboquant.compare_results --config configs/benchmark_balanced.yaml
```

## How To Read The Results

### Offline results

These are the most paper-grounded outputs in the repo. They tell you things like:
- estimated raw KV bytes
- estimated compressed KV bytes
- compression ratio
- distortion metrics such as `mse`, `attention_dot_mae`, `attention_dot_nmae`, and cosine similarity

### Live results

These tell you what happened on your machine:
- peak process RSS
- wall-clock time
- generated answer text
- whether the generated continuation actually matched the expected answer

Important: the live benchmark now scores only the generated continuation, not the prompt text. That avoids false positives.

### Comparison results

These join the offline and live runs by the same prompt case and preserve the distinction:
- offline = exact offline compression experiment
- live = runtime proxy

## Interpretation Caveats

- This repo uses a TurboQuant-style approximation, not an official implementation.
- The offline path is more trustworthy for compression analysis than the live path.
- The live path is useful for laptop behavior, but it is still a proxy benchmark.
- Small smoke runs are for validation, not for strong claims.

## Testing

```powershell
venv\Scripts\python.exe -m pytest -q
```

## License / Source Notes

This repo is an independent experiment based on public descriptions of TurboQuant and related ideas. If you publish results, state clearly that this is a reproduction-style approximation and not an official Google release.
