"""
QuantServe-8G | Core Training Script
=====================================
Fine-tunes Llama-3.1-8B using 4-bit QLoRA via Unsloth.
Designed to fit entirely within 8 GB VRAM.

Usage:
    python core/training_script.py                          # uses default config
    python core/training_script.py --config path/to/cfg.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("quantserve.train")

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "training_args.yaml"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    """Load and return the YAML training configuration."""
    path = Path(path)
    if not path.exists():
        logger.error("Config file not found: %s", path)
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    logger.info("Configuration loaded from %s", path)
    return cfg


def load_jsonl_dataset(path: str | Path) -> Dataset:
    """Load a JSONL file where each line is a JSON object with a
    ``conversations`` key (list of {role, content} dicts)."""
    path = Path(path)
    if not path.exists():
        logger.error("Dataset file not found: %s", path)
        sys.exit(1)

    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed line %d: %s", line_no, exc)

    logger.info("Loaded %d examples from %s", len(records), path)
    return Dataset.from_list(records)


def build_formatting_fn(tokenizer):
    """Return a function that applies the ChatML template to each example."""

    def _format(examples: dict) -> dict:
        """Tokenize the 'conversations' field using the chat template."""
        convos = examples["conversations"]
        texts = [
            tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
            for convo in convos
        ]
        return {"text": texts}

    return _format


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(config_path: str | Path = DEFAULT_CONFIG) -> None:
    cfg = load_config(config_path)

    #  1. Model Loading 
    logger.info(
        "Loading model '%s' with 4-bit quantisation (max_seq_length=%d)",
        cfg["model"]["name"],
        cfg["model"]["max_seq_length"],
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["name"],
        max_seq_length=cfg["model"]["max_seq_length"],
        load_in_4bit=cfg["model"]["load_in_4bit"],
        dtype=cfg["model"]["dtype"],
    )

    #  2. PEFT / LoRA Configuration 
    peft_cfg = cfg["peft"]
    logger.info(
        "Applying LoRA: r=%d, alpha=%d, targets=%s",
        peft_cfg["r"],
        peft_cfg["lora_alpha"],
        peft_cfg["target_modules"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=peft_cfg["r"],
        lora_alpha=peft_cfg["lora_alpha"],
        lora_dropout=peft_cfg["lora_dropout"],
        target_modules=peft_cfg["target_modules"],
        bias=peft_cfg["bias"],
        use_gradient_checkpointing=peft_cfg["use_gradient_checkpointing"],
        random_state=peft_cfg["random_state"],
    )

    #  3. Chat Template 
    data_cfg = cfg["data"]
    tokenizer = get_chat_template(
        tokenizer,
        chat_template=data_cfg["chat_template"],
    )

    #  4. Data Engine 
    logger.info("Loading dataset from %s", data_cfg["dataset_path"])
    dataset = load_jsonl_dataset(data_cfg["dataset_path"])
    dataset = dataset.map(
        build_formatting_fn(tokenizer),
        batched=True,
        num_proc=data_cfg.get("dataset_num_proc", 2),
    )

    #  5. Training Arguments 
    train_cfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["num_train_epochs"],
        warmup_steps=train_cfg["warmup_steps"],
        learning_rate=train_cfg["learning_rate"],
        fp16=train_cfg["fp16"],
        bf16=train_cfg["bf16"],
        logging_steps=train_cfg["logging_steps"],
        optim=train_cfg["optim"],
        weight_decay=train_cfg["weight_decay"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        seed=train_cfg["seed"],
        save_strategy=train_cfg["save_strategy"],
        report_to=train_cfg["report_to"],
    )

    #  6. SFTTrainer 
    logger.info("Initialising SFTTrainer ")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=cfg["model"]["max_seq_length"],
        dataset_num_proc=data_cfg.get("dataset_num_proc", 2),
        args=training_args,
    )

    #  7. Train 
    logger.info(" Training starting ")
    trainer_stats = trainer.train()
    logger.info(
        " Training complete - loss: %.4f, runtime: %.1fs",
        trainer_stats.training_loss,
        trainer_stats.metrics["train_runtime"],
    )

    #  8. Export LoRA Adapters 
    export_cfg  = cfg["export"]
    adapter_path = Path(export_cfg["adapter_path"])

    # Create the directory if it doesn't exist
    adapter_path.mkdir(parents=True, exist_ok=True)
    logger.info("Saving LoRA adapters to %s ", adapter_path)

    try:
        # Unsloth requires safe_serialization=False for most setups
        model.save_pretrained(str(adapter_path), safe_serialization=False)
        tokenizer.save_pretrained(str(adapter_path))
        logger.info(" Adapters saved via model.save_pretrained()")
    except Exception as exc:
        logger.warning("save_pretrained failed (%s) - trying save_pretrained_merged ", exc)
        try:
            model.save_pretrained_merged(
                str(adapter_path),
                tokenizer,
                save_method="lora",
            )
            logger.info(" Adapters saved via save_pretrained_merged()")
        except Exception as exc2:
            logger.error("Both save methods failed: %s", exc2)
            raise

    logger.info(" Training pipeline finished. Adapter at: %s", adapter_path.resolve())



# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="QuantServe-8G - Unsloth QLoRA Training"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="Path to training_args.yaml config file",
    )
    args = parser.parse_args()
    main(config_path=args.config)
