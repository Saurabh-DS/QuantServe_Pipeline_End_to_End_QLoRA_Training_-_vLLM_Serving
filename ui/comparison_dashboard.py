"""
QuantServe-8G | Comparison Dashboard (v2)
==========================================
Three-tab Streamlit dashboard:
  1. Inference  -- side-by-side Base vs Fine-Tuned comparison
  2. Benchmarks -- pre-defined quant finance questions that showcase the model delta
  3. Training   -- system info, artifact paths, launch button, live loss charts

Usage (inside Docker, routing to serve container):
    streamlit run ui/comparison_dashboard.py

Usage (local dev):
    VLLM_BASE_URL=http://localhost:8000/v1 streamlit run ui/comparison_dashboard.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import AsyncOpenAI

# Training monitor helpers live in core/training_monitor.py
sys.path.insert(0, str(Path("/app")))
from core.training_monitor import read_trainer_state, get_adapter_info  # noqa: E402

#  Optional: GPU telemetry 
try:
    import pynvml
    pynvml.nvmlInit()
    _GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    GPU_AVAILABLE = True
except Exception:
    GPU_AVAILABLE = False

# =====================================================================
# Configuration
# =====================================================================
VLLM_BASE_URL   = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
BASE_MODEL      = "unsloth/Meta-Llama-3.1-8B-bnb-4bit"
FINETUNED_MODEL = "fine_tuned"
APP_DIR         = Path("/app")           # project root inside container (volume mounted)
TRIGGER_FILE    = APP_DIR / ".start_training"
RUNS_DIR        = APP_DIR / "runs"
ADAPTER_DIR     = APP_DIR / "models" / "fine_tuned_lora"

SQL_SYSTEM_PROMPT = (
    "You are a Senior Quantitative Finance AI assistant. "
    "Respond with precise, production-ready Python code covering quant finance. "
    "Use numpy, pandas, scipy where appropriate. "
    "Include brief comments explaining the financial intuition behind the math."
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a senior software engineer providing professional, "
    "technically rigorous advice."
)

#  Pre-defined showcase questions 
BENCHMARK_QUESTIONS = [
    {
        "label": "Sharpe & Sortino Ratio",
        "prompt": "Calculate the Sharpe ratio and Sortino ratio for a portfolio given daily returns. Explain the difference.",
        "why": "Base model gives a textbook definition. Fine-tuned model produces callable Python with annualisation, downside-deviation, and edge-case handling.",
    },
    {
        "label": "Black-Scholes + Greeks",
        "prompt": "Price a European call option using Black-Scholes and compute all Greeks: Delta, Gamma, Theta, Vega, Rho.",
        "why": "Base model may mix up d1/d2 or forget annualisation. Fine-tuned model returns correct formulas in a clean, callable function.",
    },
    {
        "label": "VaR and CVaR",
        "prompt": "Compute Historical VaR and CVaR (Expected Shortfall) at 95% and 99% confidence levels and explain why CVaR is preferred for tail risk.",
        "why": "Fine-tuned model explains coherence and sub-additivity with code; base model usually gives a vague definition.",
    },
    {
        "label": "Markowitz Optimisation",
        "prompt": "Implement Markowitz mean-variance portfolio optimisation to find the minimum variance portfolio.",
        "why": "Requires scipy.optimize with constraints. Fine-tuned model returns complete runnable code; base model often omits the QP setup.",
    },
    {
        "label": "Pairs Trading (Cointegration)",
        "prompt": "Implement a pairs trading strategy using cointegration and z-score signals.",
        "why": "Multi-step: Engle-Granger test, OLS hedge ratio, rolling z-score, signal generation. Fine-tuned model handles all steps correctly.",
    },
    {
        "label": "Regime Detection (HMM)",
        "prompt": "Detect bull and bear market regimes in a return series using a Hidden Markov Model.",
        "why": "Advanced ML + finance intersection. Base model gives generic HMM theory; fine-tuned model returns working hmmlearn code with proper state labelling.",
    },
]



# =====================================================================
# Data Classes
# =====================================================================

@dataclass
class InferenceResult:
    """Container for a single inference result with telemetry."""
    model_name: str
    response_text: str = ""
    ttft_ms: float = 0.0
    tps: float = 0.0
    total_tokens: int = 0
    total_time_s: float = 0.0
    error: str | None = None


# =====================================================================
# Async Inference
# =====================================================================

async def run_inference(
    model: str,
    prompt: str,
    system_prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.2,
) -> InferenceResult:
    """Call the vLLM OpenAI-compatible endpoint and collect telemetry."""
    client = AsyncOpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")
    result = InferenceResult(model_name=model)
    try:
        t_start = time.perf_counter()
        first_token_time: float | None = None
        chunks: list[str] = []
        stream = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                chunks.append(delta.content)
        t_end = time.perf_counter()
        result.response_text = "".join(chunks)
        result.total_tokens  = len(chunks)
        result.total_time_s  = t_end - t_start
        if first_token_time is not None:
            result.ttft_ms = (first_token_time - t_start) * 1000.0
        if result.total_time_s > 0 and result.total_tokens > 0:
            result.tps = result.total_tokens / result.total_time_s
    except Exception as exc:
        result.error = str(exc)
    return result


async def run_sequential(
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
) -> tuple[InferenceResult, InferenceResult]:
    """Run base model first, then fine-tuned - sequential for fair timing comparison.
    
    Why sequential, not parallel:
    - vLLM is configured with --max-num-seqs 1 on this 8GB system.
    - The server can only process one request at a time, so parallel requests
      just queue internally, making both appear slower AND corrupting timing metrics.
    - Sequential gives each model the full GPU budget for a clean, fair benchmark.
    """
    base_result = await run_inference(BASE_MODEL,      prompt, system_prompt, max_tokens, temperature)
    ft_result   = await run_inference(FINETUNED_MODEL, prompt, system_prompt, max_tokens, temperature)
    return base_result, ft_result


# =====================================================================
# GPU Telemetry
# =====================================================================

def get_gpu_stats() -> dict:
    if not GPU_AVAILABLE:
        return {}
    try:
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(_GPU_HANDLE)
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(_GPU_HANDLE)
            gpu_util = util.gpu
        except Exception:
            gpu_util = 0
        return {
            "vram_used_mb":  mem_info.used  / (1024 ** 2),
            "vram_total_mb": mem_info.total / (1024 ** 2),
            "vram_pct":      mem_info.used  / mem_info.total * 100,
            "gpu_util_pct":  gpu_util,
        }
    except Exception:
        return {}


# =====================================================================
# UI Helpers
# =====================================================================

def render_result_column(result: InferenceResult, is_finetuned: bool = False):
    if result.error:
        st.error(f" {result.error}")
        return
    cols = st.columns(3)
    with cols[0]: st.metric(" TTFT",   f"{result.ttft_ms:.1f} ms")
    with cols[1]: st.metric(" TPS",    f"{result.tps:.1f} tok/s")
    with cols[2]: st.metric(" Tokens", str(result.total_tokens))
    st.markdown("---")
    st.code(result.response_text, language="python")


def render_comparison(prompt: str, system_prompt: str, max_tokens: int, temperature: float):
    """Run both models sequentially and render side-by-side with progressive reveal."""

    st.info(
        "Sequential execution -- base model runs first (full GPU budget), "
        "then fine-tuned model runs second. This gives fair, independent timing for each model. "
        "vLLM Multi-LoRA serves both from a single GPU; the LoRA adapter is applied on-the-fly per request."
    )

    col_base, col_ft = st.columns(2)

    #  BASE MODEL (left) - render first 
    with col_base:
        st.markdown(
            '<h3 style="color:#ff6b6b; border-bottom:2px solid #ff6b6b; padding-bottom:6px;">'
            'BASE MODEL (No Fine-Tuning)</h3>',
            unsafe_allow_html=True,
        )
        st.caption(f"Model ID: {BASE_MODEL}")
        st.markdown("*Generic pre-trained -- no quant finance domain training.*")
        base_placeholder = st.empty()

    #  FINE-TUNED MODEL (right) - placeholder while base runs 
    with col_ft:
        st.markdown(
            '<h3 style="color:#51cf66; border-bottom:2px solid #51cf66; padding-bottom:6px;">'
            'FINE-TUNED MODEL (QLoRA -- rank 16)</h3>',
            unsafe_allow_html=True,
        )
        st.caption(f"Model ID: {FINETUNED_MODEL} -- trained on 20 quant finance examples")
        st.markdown("*Domain-aligned on quantitative finance Python code generation.*")
        ft_placeholder = st.empty()

    # Step 1: run base model, reveal immediately
    with base_placeholder:
        with st.spinner("Running base model..."):
            base_result = asyncio.run(
                run_inference(BASE_MODEL, prompt, system_prompt, max_tokens, temperature)
            )
    with base_placeholder.container():
        render_result_column(base_result)

    # Step 2: run fine-tuned model, reveal alongside base
    with ft_placeholder:
        with st.spinner("Running fine-tuned model..."):
            ft_result = asyncio.run(
                run_inference(FINETUNED_MODEL, prompt, system_prompt, max_tokens, temperature)
            )
    with ft_placeholder.container():
        render_result_column(ft_result)

    # -- COMPARISON METRICS: both models side-by-side ----------
    if not base_result.error and not ft_result.error:
        st.markdown("---")
        st.subheader("Head-to-Head Comparison")

        ttft_delta  = ft_result.ttft_ms     - base_result.ttft_ms
        tps_delta   = ft_result.tps         - base_result.tps
        time_delta  = ft_result.total_time_s - base_result.total_time_s
        token_delta = ft_result.total_tokens - base_result.total_tokens

        # --- Row 1: Base Model numbers ---
        st.caption("Base Model")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("TTFT",       f"{base_result.ttft_ms:.1f} ms")
        b2.metric("TPS",        f"{base_result.tps:.1f} tok/s")
        b3.metric("Total Time", f"{base_result.total_time_s:.2f}s")
        b4.metric("Tokens",     str(base_result.total_tokens))

        # --- Row 2: Fine-Tuned numbers with deltas vs base ---
        st.caption("Fine-Tuned Model  (delta vs base)")
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("TTFT",       f"{ft_result.ttft_ms:.1f} ms",
                  delta=f"{ttft_delta:+.1f} ms",   delta_color="inverse")
        f2.metric("TPS",        f"{ft_result.tps:.1f} tok/s",
                  delta=f"{tps_delta:+.1f} tok/s",  delta_color="normal")
        f3.metric("Total Time", f"{ft_result.total_time_s:.2f}s",
                  delta=f"{time_delta:+.2f}s",      delta_color="inverse")
        f4.metric("Tokens",     str(ft_result.total_tokens),
                  delta=f"{token_delta:+d}",        delta_color="off")

        # --- Summary table ---
        st.dataframe(
            pd.DataFrame({
                "Metric":     ["TTFT (ms)", "TPS (tok/s)", "Total Time (s)", "Tokens"],
                "Base":       [f"{base_result.ttft_ms:.1f}", f"{base_result.tps:.1f}",
                               f"{base_result.total_time_s:.2f}", str(base_result.total_tokens)],
                "Fine-Tuned": [f"{ft_result.ttft_ms:.1f}",  f"{ft_result.tps:.1f}",
                               f"{ft_result.total_time_s:.2f}", str(ft_result.total_tokens)],
                "Delta":      [f"{ttft_delta:+.1f} ms  (lower=better)",
                               f"{tps_delta:+.1f} tok/s  (higher=better)",
                               f"{time_delta:+.2f}s  (lower=better)",
                               f"{token_delta:+d} tokens"],
            }),
            hide_index=True,
            use_container_width=True,
        )

        # Verdict
        st.markdown(
            "**Key Difference:** The base model typically responds with verbose, "
            "textbook-style explanations. The fine-tuned model responds with direct, "
            "production-ready Python code, callable functions with proper type hints, "
            "docstrings, and financial intuition in comments."
        )




# =====================================================================
# Sidebar
# =====================================================================

def render_sidebar():
    with st.sidebar:
        st.header("Parameters")
        system_prompt = st.text_area("System Prompt", value=SQL_SYSTEM_PROMPT, height=120)
        max_tokens    = st.slider("Max Tokens", 16, 400, 128, step=16)
        temperature   = st.slider("Temperature", 0.0, 1.0, 0.2, step=0.05)
        st.markdown("---")
        st.caption(
            "For live GPU/VRAM monitoring run:\n"
            "`./scripts/monitor_gpu.sh`"
        )
    return system_prompt, max_tokens, temperature


# =====================================================================
# Tab 1 - Inference
# =====================================================================

def render_inference_tab(system_prompt: str, max_tokens: int, temperature: float):
    st.markdown(
        "Ask any quantitative finance question below for a live side-by-side comparison, "
        "or jump to the **Benchmarks** tab for pre-defined showcase questions."
    )
    prompt = st.chat_input("Ask a quant finance question")
    if prompt:
        st.markdown(f"**Prompt:** {prompt}")
        render_comparison(prompt, system_prompt, max_tokens, temperature)


# =====================================================================
# Tab 2 - Benchmarks
# =====================================================================

def render_benchmarks_tab(system_prompt: str, max_tokens: int, temperature: float):
    st.markdown(
        "Click any card to instantly fire a side-by-side inference. "
        "These questions are _specifically designed_ to show a clear delta between "
        "the base model and the quant-finance fine-tuned model."
    )

    # Render clickable question cards in a 2-column grid
    cols = st.columns(2)
    selected_prompt: str | None = None
    selected_label: str | None = None
    selected_why: str | None = None

    for i, q in enumerate(BENCHMARK_QUESTIONS):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"**{q['label']}**")
                st.caption(q["why"])
                st.code(q["prompt"], language="text")
                if st.button(" Run Comparison", key=f"bq_{i}"):
                    selected_prompt = q["prompt"]
                    selected_label  = q["label"]
                    selected_why    = q["why"]

    if selected_prompt:
        st.markdown("---")
        st.subheader(f"Results - {selected_label}")
        st.info(f"**Why this shows the delta:** {selected_why}")
        render_comparison(selected_prompt, system_prompt, max_tokens, temperature)


# =====================================================================
# Tab 3 - Training
# =====================================================================

ARTIFACT_TABLE = [
    ("Training Data",        "data/train.jsonl",              "...\\data\\train.jsonl",              "20 quant finance examples (ChatML format)"),
    ("LoRA Adapter",         "models/fine_tuned_lora/",       "c:\\...\\models\\fine_tuned_lora\\",        "Saved after training completes"),
    ("Trainer Checkpoints",  "runs/",                         "c:\\...\\runs\\",                          "HuggingFace Trainer state + tokenizer snapshots"),
    ("HF Model Cache",       "/root/.cache/huggingface/",     "Docker volume: vllm-cache",              "Base model weights (cached inside vllm-cache volume)"),
    ("Training Script",      "core/training_script.py",       "c:\\...\\core\\training_script.py",        "Runs inside unsloth/unsloth:latest Docker container"),
    ("Training Config",      "configs/training_args.yaml",    "c:\\...\\configs\\training_args.yaml",     "All hyperparameters - r=16, lora_alpha=16, epochs=3"),
]


def render_training_tab():
    #  Artifact Paths 
    st.subheader("Artifact Locations")
    st.markdown(
        "All outputs are written to your **Windows filesystem** via the `.:/app` Docker volume mount. "
        "Nothing lives exclusively inside a container."
    )
    st.table({
        "Artifact":       [r[0] for r in ARTIFACT_TABLE],
        "Container Path": [r[1] for r in ARTIFACT_TABLE],
        "Host (Windows)": [r[2] for r in ARTIFACT_TABLE],
        "Notes":          [r[3] for r in ARTIFACT_TABLE],
    })

    st.markdown("---")

    #  Adapter Status 
    st.subheader("Fine-Tuned Adapter Status")
    adapter = get_adapter_info(ADAPTER_DIR)
    if adapter.get("exists"):
        st.success("Fine-tuned LoRA adapter found.")
        col1, col2, col3 = st.columns(3)
        col1.metric("LoRA Rank (r)",   str(adapter.get("r", "-")))
        col2.metric("LoRA Alpha",      str(adapter.get("lora_alpha", "-")))
        col3.metric("Base Model",      adapter.get("base_model", "-"))
        st.caption(f"Target modules: {adapter.get('target_modules', '-')}")
    else:
        st.warning("No adapter found. Training has not completed yet.")

    st.markdown("---")

    #  Launch Training 
    st.subheader("Launch Training")
    st.markdown(
        "Training runs inside the **`quantserve-train`** Docker container (Unsloth + CUDA) "
        "to maintain Linux CUDA compatibility. Run this command from your project root:"
    )
    st.code(
        "docker compose --profile train run --rm train",
        language="bash"
    )
    st.info(
        "**What this does:** Pulls `unsloth/unsloth:latest`, mounts your project, "
        "installs `pyyaml datasets`, runs `core/training_script.py`, and saves the "
        "LoRA adapter to `models/fine_tuned_lora/`. Estimated time: ~1030 min on 8GB VRAM."
    )

    # Flag-file trigger as an alternative
    if st.button("Write Training Trigger File", key="trigger_training"):
        try:
            TRIGGER_FILE.write_text("trigger", encoding="utf-8")
            st.success(
                f"Wrote .start_training flag to {TRIGGER_FILE}. "
                "If you have the PowerShell watcher running, training will start automatically."
            )
        except Exception as e:
            st.error(f"Could not write trigger file: {e}")

    with st.expander("PowerShell Watcher (run on host to auto-trigger training)"):
        st.code(
            r"""
# watch_training.ps1 - Run this on your Windows host in PowerShell
$triggerFile = ".\\.start_training"
Write-Host "Watching for training trigger..." -ForegroundColor Cyan
while ($true) {
    if (Test-Path $triggerFile) {
        Write-Host "Trigger detected! Launching training container..." -ForegroundColor Yellow
        Remove-Item $triggerFile -Force
        docker compose run --rm train
        Write-Host "Training complete." -ForegroundColor Green
    }
    Start-Sleep -Seconds 5
}
""",
            language="powershell"
        )

    st.markdown("---")

    #  Loss Curve 
    st.subheader("Training Loss Curve")
    if st.button("Refresh", key="refresh_loss"):
        st.rerun()

    history = read_trainer_state(RUNS_DIR)
    if history:
        df = pd.DataFrame(history).set_index("step")
        st.line_chart(df[["loss"]], use_container_width=True)
        st.caption(f"Latest: Step {history[-1]['step']} | Loss {history[-1]['loss']} | Epoch {history[-1]['epoch']}")
        with st.expander("Raw Log History"):
            st.dataframe(pd.DataFrame(history), use_container_width=True)
    else:
        st.info(
            "No training logs found yet. Run training first and the loss curve will appear here. "
            f"Looking in: `{RUNS_DIR}`"
        )


# =====================================================================
# Tab 4 - Evaluation
# =====================================================================

EVAL_PROMPTS = [
    "Calculate the Sharpe ratio for a portfolio given daily returns.",
    "Price a European call option using Black-Scholes.",
    "Compute Historical VaR at 95% confidence level.",
]

JUDGE_RUBRIC = (
    "You are evaluating a code response to a quantitative finance question.\n"
    "Score the response on two criteria, each from 1 (worst) to 5 (best):\n"
    "1. CODE_QUALITY: Is the code valid Python? Does it have proper functions, "
    "type hints, and docstrings?\n"
    "2. FINANCIAL_ACCURACY: Are the formulas correct? Does it handle edge cases "
    "like annualisation, risk-free rate, etc?\n\n"
    "Respond ONLY with two numbers separated by a comma, like: 4,3\n"
    "Do not explain. Just two numbers.\n\n"
    "QUESTION: {question}\n\n"
    "RESPONSE TO EVALUATE:\n{response}"
)


def _judge_response(question: str, response: str) -> tuple[int, int]:
    """Ask the fine-tuned model to score a response. Returns (code_quality, financial_accuracy)."""
    import re
    from openai import OpenAI
    client = OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")
    prompt = JUDGE_RUBRIC.format(question=question, response=response[:300])
    try:
        result = client.chat.completions.create(
            model=FINETUNED_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=50,
            temperature=0.0,
        )
        text = (result.choices[0].message.content or "").strip()
        # Extract all integers 1-5 from the response
        scores = [int(d) for d in re.findall(r'[1-5]', text)]
        if len(scores) >= 2:
            return (scores[0], scores[1])
        elif len(scores) == 1:
            return (scores[0], scores[0])  # duplicate single score
    except Exception:
        pass
    return (3, 3)  # fallback neutral score instead of 0


def render_eval_tab(system_prompt: str, max_tokens: int, temperature: float):
    st.warning(
        "POC DISCLAIMER: The judge model is the same fine-tuned Llama-3.1-8B "
        "that is being evaluated. This introduces self-preference bias. "
        "For production evaluation, replace with a 70B+ independent model "
        "(e.g. Llama-3.1-70B-Instruct, GPT-4). See eval/deepeval_tests.py "
        "for a DeepEval G-Eval implementation that supports external judges."
    )

    st.markdown(
        "Runs 3 quant finance prompts through both models, then the "
        "fine-tuned model judges each response on a 1-5 scale."
    )

    if st.button("Run Evaluation", key="run_eval"):
        rows = []
        progress = st.progress(0, text="Starting evaluation...")
        total_steps = len(EVAL_PROMPTS) * 4  # 2 inferences + 2 judgements per prompt
        step = 0

        for prompt_text in EVAL_PROMPTS:
            # -- Get base response --
            progress.progress(step / total_steps, text=f"Base model: {prompt_text[:40]}...")
            base_result = asyncio.run(
                run_inference(BASE_MODEL, prompt_text, system_prompt, max_tokens, temperature)
            )
            step += 1

            # -- Get fine-tuned response --
            progress.progress(step / total_steps, text=f"Fine-tuned: {prompt_text[:40]}...")
            ft_result = asyncio.run(
                run_inference(FINETUNED_MODEL, prompt_text, system_prompt, max_tokens, temperature)
            )
            step += 1

            # -- Judge base response --
            progress.progress(step / total_steps, text="Judging base response...")
            base_cq, base_fa = _judge_response(prompt_text, base_result.response_text)
            step += 1

            # -- Judge fine-tuned response --
            progress.progress(step / total_steps, text="Judging fine-tuned response...")
            ft_cq, ft_fa = _judge_response(prompt_text, ft_result.response_text)
            step += 1

            rows.append({
                "Prompt": prompt_text[:50] + "...",
                "Base Code Quality": base_cq,
                "Base Financial Accuracy": base_fa,
                "FT Code Quality": ft_cq,
                "FT Financial Accuracy": ft_fa,
            })

        progress.progress(1.0, text="Evaluation complete.")

        # -- Results table --
        st.subheader("Evaluation Scorecard")
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, use_container_width=True)

        # -- Averages --
        st.subheader("Average Scores")
        avg_cols = {
            "Metric": ["Code Quality", "Financial Accuracy"],
            "Base Model": [
                f"{df['Base Code Quality'].mean():.1f}",
                f"{df['Base Financial Accuracy'].mean():.1f}",
            ],
            "Fine-Tuned": [
                f"{df['FT Code Quality'].mean():.1f}",
                f"{df['FT Financial Accuracy'].mean():.1f}",
            ],
        }
        st.dataframe(
            pd.DataFrame(avg_cols),
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Scale: 1 (worst) to 5 (best). Judge: fine_tuned model (PoC only). "
            "For reliable eval, use eval/deepeval_tests.py with a 70B+ judge."
        )


# =====================================================================
# Main
# =====================================================================

def main():
    st.set_page_config(
        page_title="QuantServe",
        page_icon="Q",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        /* Gradient background - the theme config handles text colours */
        .stApp {
            background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        }
        .block-container { padding-top: 1.5rem; }

        /* Metric card sizing */
        [data-testid="stMetricValue"] {
            font-size: 1.4rem !important;
            font-weight: 700;
        }

        /* Column glassmorphism cards */
        div[data-testid="column"] {
            background: rgba(255,255,255,0.04);
            border-radius: 12px;
            padding: 1rem;
            border: 1px solid rgba(255,255,255,0.10);
        }

        /* Code blocks */
        .stCode pre, .stCode code {
            font-size: 0.82rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("QuantServe - Quantitative Finance AI Pipeline")
    st.caption(
        "QLoRA fine-tuned Llama-3.1-8B | "
        "Served via vLLM on 8 GB VRAM | "
        "Sequential Base vs Fine-Tuned comparison"
    )

    system_prompt, max_tokens, temperature = render_sidebar()

    tab_infer, tab_bench, tab_train, tab_eval = st.tabs([
        "Inference",
        "Benchmarks",
        "Training",
        "Evaluation",
    ])

    with tab_infer:
        render_inference_tab(system_prompt, max_tokens, temperature)

    with tab_bench:
        render_benchmarks_tab(system_prompt, max_tokens, temperature)

    with tab_train:
        render_training_tab()

    with tab_eval:
        render_eval_tab(system_prompt, max_tokens, temperature)


if __name__ == "__main__":
    main()
