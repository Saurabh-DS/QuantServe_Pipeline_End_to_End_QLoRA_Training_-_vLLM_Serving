"""
QuantServe | DeepEval G-Eval Tests
====================================
Model-as-a-Judge evaluation using DeepEval's GEval metric.
Grades base vs. fine-tuned outputs on Professionalism and
Technical Accuracy rubrics.

JUDGE MODEL: fine_tuned (QLoRA fine-tuned Llama-3.1-8B)
----------------------------------------------------------
NOTE: This is a proof-of-concept configuration. The fine-tuned
model is used as the judge purely due to 8 GB VRAM resource
constraints. For production evaluation, the judge should be a
significantly larger model (e.g. Llama-3.1-70B, GPT-4) to
ensure unbiased and reliable scoring. An 8B model acting as
both subject and judge introduces self-preference bias.

Usage:
    pip install deepeval openai
    python eval/deepeval_tests.py
"""

from __future__ import annotations

import json
import sys
import time

from openai import OpenAI

# -- DeepEval imports -------------------------------------------------
from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import DeepEvalBaseLLM

# =====================================================================
# Configuration
# =====================================================================
VLLM_BASE_URL   = "http://localhost:8000/v1"
BASE_MODEL      = "unsloth/Meta-Llama-3.1-8B-bnb-4bit"
FINETUNED_MODEL = "fine_tuned"

# Judge model - using fine_tuned because:
# 1. It is already loaded in VRAM (no extra memory cost)
# 2. 8 GB VRAM cannot host a separate large judge model
# 3. For production, replace with a 70B+ model or GPT-4
JUDGE_MODEL = FINETUNED_MODEL

# Max tokens for inference and judging (constrained by --max-model-len 512)
INFERENCE_MAX_TOKENS = 200
JUDGE_MAX_TOKENS     = 200

# -- Evaluation rubrics -----------------------------------------------
PROFESSIONALISM_CRITERIA = (
    "Evaluate the response for professional tone, clarity, and "
    "appropriate use of technical vocabulary. The response should "
    "sound like advice from a senior engineer at a Fortune-500 "
    "company - confident, structured, and free of filler or hedging."
)

TECHNICAL_ACCURACY_CRITERIA = (
    "Evaluate the response for factual correctness of technical claims. "
    "All code snippets, architectural recommendations, and metric "
    "references must be accurate and reflect current best practices."
)

# -- Test prompts (quant finance domain) -------------------------------
TEST_PROMPTS = [
    {
        "input": "Calculate the Sharpe ratio for a portfolio given daily returns.",
        "expected_output": (
            "A Python function that computes annualised Sharpe ratio "
            "from daily returns with risk-free rate adjustment and "
            "proper annualisation factor (sqrt 252)."
        ),
    },
    {
        "input": "Price a European call option using Black-Scholes.",
        "expected_output": (
            "A Python function implementing Black-Scholes with "
            "correct d1/d2 formulas, norm.cdf from scipy, and proper "
            "handling of time-to-expiry in years."
        ),
    },
    {
        "input": "Compute Historical VaR at 95% confidence.",
        "expected_output": (
            "A Python function that sorts returns, finds the percentile "
            "cutoff, and returns the Value at Risk. Should mention that "
            "VaR is not sub-additive unlike CVaR."
        ),
    },
]


# =====================================================================
# Inference Helper
# =====================================================================

def get_model_response(model: str, prompt: str) -> str:
    """Synchronous call to the vLLM OpenAI-compatible API."""
    client = OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Senior Quantitative Finance AI assistant. "
                        "Respond with precise, production-ready Python code."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=INFERENCE_MAX_TOKENS,
            temperature=0.3,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        return f"[ERROR] {exc}"


# =====================================================================
# Custom DeepEval Local Judge
# =====================================================================

class LocalJudgeModel(DeepEvalBaseLLM):
    """
    Uses the fine-tuned model served by vLLM as the evaluation judge.

    WARNING: This is a PoC-only configuration. The same fine-tuned
    model is judging its own outputs, which introduces self-preference
    bias. For real evaluation, use a larger independent model as judge.
    """

    def __init__(self, model_name: str = JUDGE_MODEL):
        self.model_name = model_name
        self.client = OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=JUDGE_MAX_TOKENS,
                temperature=0.1,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            print(f"Error calling judge model: {exc}")
            return ""

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return self.model_name


# =====================================================================
# Build Test Cases
# =====================================================================

def build_test_cases(model: str) -> list[LLMTestCase]:
    """Generate LLMTestCase objects by querying the specified model."""
    cases: list[LLMTestCase] = []
    for item in TEST_PROMPTS:
        print(f"  -> Querying {model} with: {item['input'][:60]}...")
        actual_output = get_model_response(model, item["input"])
        cases.append(
            LLMTestCase(
                input=item["input"],
                actual_output=actual_output,
                expected_output=item["expected_output"],
            )
        )
    return cases


# =====================================================================
# Main Evaluation
# =====================================================================

def run_evaluation():
    """Run G-Eval metrics against both models and print results."""

    print("")
    print("=" * 60)
    print("  QuantServe | DeepEval G-Eval Evaluation")
    print("  Judge: %s (PoC - replace with 70B+ for production)" % JUDGE_MODEL)
    print("=" * 60)

    # -- Initialise Judge ----------------------------------------------
    print("\nInitialising judge model: %s" % JUDGE_MODEL)
    judge_model = LocalJudgeModel(JUDGE_MODEL)

    # -- Define metrics ------------------------------------------------
    professionalism_metric = GEval(
        name="Professionalism",
        model=judge_model,
        criteria=PROFESSIONALISM_CRITERIA,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        threshold=0.7,
    )

    technical_accuracy_metric = GEval(
        name="Technical Accuracy",
        model=judge_model,
        criteria=TECHNICAL_ACCURACY_CRITERIA,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=0.7,
    )

    metrics = [professionalism_metric, technical_accuracy_metric]

    # -- Evaluate Base Model -------------------------------------------
    print("\n" + "=" * 60)
    print("  Evaluating BASE model: %s" % BASE_MODEL)
    print("=" * 60)
    base_cases = build_test_cases(BASE_MODEL)

    print("\n" + "=" * 60)
    print("  Evaluating FINE-TUNED model: %s" % FINETUNED_MODEL)
    print("=" * 60)
    ft_cases = build_test_cases(FINETUNED_MODEL)

    # -- Run DeepEval --------------------------------------------------
    print("\n" + "=" * 60)
    print("  Running DeepEval G-Eval ...")
    print("=" * 60)

    all_cases = base_cases + ft_cases
    results = evaluate(test_cases=all_cases, metrics=metrics)

    # -- Summary -------------------------------------------------------
    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)

    for label, cases in [("Base", base_cases), ("Fine-Tuned", ft_cases)]:
        print(f"\n  -- {label} Model --")
        for case in cases:
            print(f"    Prompt : {case.input[:50]}...")
            print(f"    Output : {case.actual_output[:80]}...")
            print()

    print("Evaluation complete. See DeepEval report above for scores.")
    print("")
    print("NOTE: The judge model (%s) is the same fine-tuned model" % JUDGE_MODEL)
    print("being evaluated. This introduces self-preference bias.")
    print("For reliable evaluation, use a 70B+ independent judge.")


# =====================================================================
# Entry-point
# =====================================================================
if __name__ == "__main__":
    run_evaluation()
