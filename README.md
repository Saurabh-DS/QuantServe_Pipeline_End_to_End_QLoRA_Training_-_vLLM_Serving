# QuantServe - End-to-End QLoRA Fine-Tuning and vLLM Serving

> Fine-tune Llama-3.1-8B on Quantitative Finance code generation using QLoRA,
> serve base and fine-tuned models simultaneously via vLLM Multi-LoRA,
> and compare them live in a Streamlit dashboard - all on a single 8 GB GPU.

---

## Overview

| Stage | Technology | Output |
|---|---|---|
| Fine-tuning | Unsloth + QLoRA (4-bit NF4) | LoRA adapter, 41.9M trainable params (0.52%) |
| Serving | vLLM OpenAI-compatible API | Base + fine-tuned on one GPU via Multi-LoRA |
| Dashboard | Streamlit | 4-tab UI: Inference, Benchmarks, Training, Evaluation |
| Evaluation | LLM-as-a-Judge (GEval) | Code Quality + Financial Accuracy scores (1-5) |

The fine-tuned model produces direct, production-ready Python code for quant finance tasks.
The base model produces verbose textbook prose. The difference is demonstrable on every question.

---

## Quick Start

### Prerequisites

- Docker Desktop with WSL2 backend and GPU passthrough enabled
- NVIDIA GPU with 8 GB VRAM minimum (RTX 3070 / 4060 class or better)
- NVIDIA Container Toolkit installed

### 1. Start serving and dashboard

```bash
docker compose up -d
```

Wait ~60 seconds for vLLM to load the model. Open **http://localhost:8501**.

At first launch, there is no LoRA adapter yet. The serve container runs the base model
only. You can query it immediately from the Inference tab.

### 2. Fine-tune the model

```bash
# From WSL or Git Bash - stops serve, trains, restarts serve automatically
./train.sh
```

Or step by step in PowerShell:

```powershell
docker compose stop serve
docker compose --profile train run --rm train
docker compose up -d serve
```

Training time: approximately 3 minutes on 8 GB VRAM (20 examples, 5 epochs, 25 steps).

### 3. Monitor training

```bash
./scripts/monitor_training.sh   # live training logs
./scripts/monitor_gpu.sh        # VRAM and GPU utilisation
./scripts/monitor_services.sh   # container and endpoint health checks
```

---

## Dashboard

### Inference Tab

Ask any quantitative finance question. Both models run sequentially (base first,
then fine-tuned) for accurate, unqueued timing. Results appear progressively.

Head-to-head comparison shows:
- Base model: TTFT, TPS, Total Time, Tokens
- Fine-tuned: same metrics with signed delta arrows vs base
- Summary table: Metric | Base | Fine-Tuned | Delta

### Benchmarks Tab

Six pre-loaded quant finance questions that show a clear quality delta:

| Question | Why it shows the difference |
|---|---|
| Sharpe and Sortino Ratio | Fine-tuned returns a callable function with annualisation |
| Black-Scholes + Greeks | Fine-tuned uses correct d1/d2 with norm.cdf from scipy |
| Historical VaR and CVaR | Fine-tuned includes the sub-additivity note and numpy percentile |
| Markowitz Optimisation | Fine-tuned sets up the full scipy.optimize QP |
| Pairs Trading (Cointegration) | Fine-tuned handles Engle-Granger, OLS, and z-score in one function |
| HMM Regime Detection | Fine-tuned returns working hmmlearn GaussianHMM code |

### Training Tab

- Artifact location table (container path and host path for every file)
- Adapter status read from adapter_config.json
- Training command reference
- PowerShell flag-file watcher for automated training trigger
- Live loss curve from trainer_state.json

### Evaluation Tab

Runs 3 quant finance prompts through both models. The fine-tuned model judges
each response on Code Quality and Financial Accuracy (1-5 scale). Shows a
per-prompt scorecard and average scores table.

> **Note:** The judge is the same fine-tuned model being evaluated. This is a PoC
> trade-off due to 8 GB VRAM constraints. For production, replace with a 70B+ model.
> See `eval/deepeval_tests.py` for a DeepEval G-Eval implementation.

---

## Project Structure

```
QuantServe/
+-- core/
|   +-- training_script.py       QLoRA fine-tuning via Unsloth + SFTTrainer
|   +-- training_monitor.py      read_trainer_state(), get_adapter_info() - used by dashboard
+-- data/
|   +-- train.jsonl              20 quant finance ChatML-formatted training examples
+-- configs/
|   +-- training_args.yaml       All hyperparameters (LoRA rank, epochs, LR, sequence length)
+-- ui/
|   +-- comparison_dashboard.py  4-tab Streamlit dashboard
+-- eval/
|   +-- deepeval_tests.py        DeepEval G-Eval standalone evaluation script
+-- scripts/
|   +-- monitor_training.sh      Live training log streamer
|   +-- monitor_gpu.sh           VRAM and GPU utilisation monitor
|   +-- monitor_services.sh      Health checks for all containers and endpoints
+-- serve/
|   +-- vllm_config.sh           Standalone vLLM launch reference (non-Docker)
+-- docker-compose.yml           Orchestrates train (profile), serve, dashboard
+-- dashboard.Dockerfile         python:3.11-slim, no CUDA required (~370 MB)
+-- train.sh                     Stop serve, train, restart serve in one command
+-- watch_training.ps1           PowerShell flag-file watcher for automated training
+-- .streamlit/config.toml       Dark purple theme
+-- requirements.txt             Dashboard dependencies: streamlit, openai, pynvml, pandas
```

---

## Configuration Reference

### Training (`configs/training_args.yaml`)

| Parameter | Value | Rationale |
|---|---|---|
| `max_seq_length` | 512 | Quant examples avg ~150 tokens; 512 is 3x headroom at much less VRAM than 2048 |
| `r` (LoRA rank) | 16 | Good expressiveness for code generation without overshooting 8 GB budget |
| `lora_alpha` | 16 | Standard 1:1 ratio with rank (scaling factor = 1.0) |
| `num_train_epochs` | 5 | 5 epochs over 20 examples = 25 optimiser steps |
| `gradient_accumulation_steps` | 4 | Effective batch size = 4 on single GPU |
| `optim` | `adamw_8bit` | 8-bit AdamW saves ~1 GB VRAM vs standard AdamW |

### Serving (`docker-compose.yml`)

| Flag | Value | Rationale |
|---|---|---|
| `--gpu-memory-utilization` | 0.86 | Leaves ~1.1 GB for Windows driver reservation |
| `--max-model-len` | 512 | Prompt + response fits within 512 tokens |
| `--kv-cache-dtype` | fp8 | Halves KV cache vs fp16 (16 MB at 512 context) |
| `--enforce-eager` | - | No CUDA graph compilation spike on boot |
| `--swap-space` | 0 | No 4 GB CPU pin_memory crash on WSL |
| `--max-num-seqs` | 1 | Single-request serving eliminates batch buffer overhead |

---

## Training Results

| Metric | Value |
|---|---|
| Starting training loss | 3.10 |
| Final training loss | 0.46 (85% reduction) |
| Training time | ~3 minutes |
| Adapter size | 161 MB |
| Trainable parameters | 41.9M / 8.07B (0.52%) |

---

## Architecture

The pipeline uses three separate Docker containers to avoid Unsloth/vLLM dependency conflicts:

```
+------------------+   .:/app bind mount   +------------------+
|  train           |   (shared filesystem) |  serve           |
|  unsloth:latest  |                       |  vllm-openai     |
|  8 GB VRAM       |   vllm-cache volume   |  port 8000       |
+------------------+   (5.7 GB HF weights) +--------+---------+
  saves adapter to:                                 |
  models/fine_tuned_lora/                           | REST /v1
                                           +--------+---------+
                                           |  dashboard       |
                                           |  python:3.11-slim|
                                           |  port 8501       |
                                           +------------------+
```

Key design decisions:

- **Two CUDA containers** (train + serve) because Unsloth and vLLM have irreconcilable dependency trees
- **Sequential inference** in the dashboard because vLLM --max-num-seqs 1 queues concurrent requests, making timing metrics inaccurate
- **vLLM Multi-LoRA** serves both models on one GPU by applying the adapter on-the-fly per request
- **train.sh stops serve before training** because both processes need ~5-6 GB VRAM simultaneously

See `docs/ARCHITECTURE.md` for the full design decision record (gitignored, local only).

---

## Running the Standalone Evaluator

For formal G-Eval evaluation using the DeepEval framework:

```bash
pip install deepeval openai
python eval/deepeval_tests.py
```

This uses the fine-tuned model as judge (PoC constraint). For production evaluation,
modify `JUDGE_MODEL` in `deepeval_tests.py` to point to a 70B+ model endpoint.
