"""
QuantServe-8G | Training Monitor
=================================
Reads HuggingFace Trainer log history from runs/trainer_state.json
and surfaces structured metrics for the Streamlit dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path


def read_trainer_state(runs_dir: str | Path = "./runs") -> list[dict]:
    """
    Search for the most recent trainer_state.json in the runs directory
    and return its log history as a list of dicts with step/loss/epoch.
    """
    runs_path = Path(runs_dir)
    candidates = sorted(runs_path.rglob("trainer_state.json"), key=lambda p: p.stat().st_mtime, reverse=True)

    if not candidates:
        return []

    state_file = candidates[0]
    try:
        with open(state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
    except (json.JSONDecodeError, OSError):
        return []

    history = state.get("log_history", [])
    # Extract only rows that have loss (training steps, not eval rows)
    rows = []
    for entry in history:
        if "loss" in entry:
            rows.append({
                "step": entry.get("step", 0),
                "loss": round(entry["loss"], 4),
                "epoch": round(entry.get("epoch", 0), 2),
                "learning_rate": entry.get("learning_rate"),
            })
    return rows


def get_adapter_info(models_dir: str | Path = "./models/fine_tuned_lora") -> dict:
    """
    Return metadata about the saved LoRA adapter if it exists.
    """
    adapter_path = Path(models_dir)
    config_file = adapter_path / "adapter_config.json"

    if not config_file.exists():
        return {"exists": False}

    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)
        return {
            "exists": True,
            "path": str(adapter_path.resolve()),
            "base_model": config.get("base_model_name_or_path", "unknown"),
            "r": config.get("r", "unknown"),
            "lora_alpha": config.get("lora_alpha", "unknown"),
            "target_modules": config.get("target_modules", []),
        }
    except (json.JSONDecodeError, OSError):
        return {"exists": True, "path": str(adapter_path.resolve())}
