"""
training/train.py

QLoRA fine-tuning pipeline for Mistral-7B on legal domain.

Architecture:
  Base model (frozen, 4-bit quantized)
  +  LoRA adapters (trainable, ~6M params out of 7B)
  = Only 0.09% of parameters are trained
  = Fits in 12GB VRAM (Colab T4)

Key concepts implemented:
  - QLoRA: 4-bit NF4 quantization + LoRA (Dettmers et al. 2023)
  - Gradient checkpointing: recompute activations to save VRAM
  - Paged AdamW: CPU offload for optimizer states
  - Flash Attention 2: faster attention (A100/H100 only)
  - SFTTrainer: supervised fine-tuning with packing
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

import torch
import wandb
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    set_seed,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

sys.path.append(str(Path(__file__).parent.parent))
from configs.training_config import LoRAConfig as LoraCfg, QLoRAConfig, TrainingArgs


def load_tokenizer(model_name: str):
    """Load and configure tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right",  # Right padding for training
    )

    # Mistral / Llama don't have pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def load_quantized_model(model_name: str, qlora_cfg: QLoRAConfig):
    """
    Load model with 4-bit NF4 quantization (QLoRA).
    This reduces VRAM from ~28GB (fp16) to ~5GB (4-bit).
    """
    compute_dtype = (
        torch.bfloat16 if qlora_cfg.bnb_4bit_compute_dtype == "bfloat16"
        else torch.float16
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=qlora_cfg.load_in_4bit,
        bnb_4bit_quant_type=qlora_cfg.bnb_4bit_quant_type,      # NF4
        bnb_4bit_compute_dtype=compute_dtype,                     # Compute in bf16
        bnb_4bit_use_double_quant=qlora_cfg.bnb_4bit_use_double_quant,  # QQ
    ) if qlora_cfg.load_in_4bit else None

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",           # Automatically distribute across GPUs
        trust_remote_code=True,
        torch_dtype=compute_dtype if not qlora_cfg.load_in_4bit else None,
        attn_implementation="flash_attention_2" if _has_flash_attn() else "eager",
    )

    # Required before adding LoRA when using quantization
    if qlora_cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
        )

    return model


def _has_flash_attn() -> bool:
    try:
        import flash_attn
        return True
    except ImportError:
        return False


def add_lora_adapters(model, lora_cfg: LoraCfg):
    """
    Add LoRA adapters to the model.

    LoRA factorizes weight updates: ΔW = BA
    where B ∈ R^(d×r) and A ∈ R^(r×k), r << min(d,k)

    This means instead of updating all d×k parameters,
    we only update d×r + r×k parameters (rank decomposition).

    With r=16, d=4096, k=4096:
    Full: 4096×4096 = 16.7M params
    LoRA: 4096×16 + 16×4096 = 131K params (0.8% of original)
    """
    lora_config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        target_modules=lora_cfg.target_modules,
        lora_dropout=lora_cfg.lora_dropout,
        bias=lora_cfg.bias,
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable, total = model.get_nb_trainable_parameters()
    print(f"\n{'='*50}")
    print(f"Trainable parameters: {trainable:,} ({100*trainable/total:.4f}%)")
    print(f"Total parameters:     {total:,}")
    print(f"VRAM savings: only {100*trainable/total:.2f}% of model is trained")
    print(f"{'='*50}\n")

    return model


def load_training_data(train_file: str, val_file: str):
    """Load JSONL datasets."""
    data_files = {"train": train_file, "validation": val_file}
    dataset = load_dataset("json", data_files=data_files)
    print(f"Train: {len(dataset['train'])} | Val: {len(dataset['validation'])}")
    return dataset


def run_training(
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.3",
    train_file: str = "./data/splits/train.jsonl",
    val_file: str = "./data/splits/val.jsonl",
    output_dir: str = "./outputs/legal-mistral-lora",
    use_4bit: bool = True,
    run_name: str = "legal-mistral-lora-v1",
    hardware: str = "colab_t4",  # colab_t4 | colab_a100 | vast_a100
):
    """Main training function."""
    set_seed(42)

    # Select hardware preset
    from configs.training_config import CoLabT4Config, CoLabA100Config, VastAIA100Config
    hw_map = {
        "colab_t4": CoLabT4Config(),
        "colab_a100": CoLabA100Config(),
        "vast_a100": VastAIA100Config(),
    }
    hw = hw_map.get(hardware, CoLabT4Config())

    lora_cfg = hw.lora
    qlora_cfg = hw.qlora
    train_cfg = hw.training
    train_cfg.output_dir = output_dir
    train_cfg.run_name = run_name

    # Override 4bit setting
    qlora_cfg.load_in_4bit = use_4bit

    print(f"Starting training: {run_name}")
    print(f"Base model: {model_name}")
    print(f"Hardware preset: {hardware}")
    print(f"4-bit QLoRA: {use_4bit}")

    # Init W&B
    if os.getenv("WANDB_API_KEY"):
        wandb.init(
            project=os.getenv("WANDB_PROJECT", "legal-llm-qlora-mistral7b"),
            name=run_name,
            config={
                "base_model": model_name,
                "lora_r": lora_cfg.r,
                "lora_alpha": lora_cfg.lora_alpha,
                "target_modules": lora_cfg.target_modules,
                "learning_rate": train_cfg.learning_rate,
                "batch_size": train_cfg.per_device_train_batch_size,
                "gradient_accumulation": train_cfg.gradient_accumulation_steps,
                "epochs": train_cfg.num_train_epochs,
                "4bit": use_4bit,
                "hardware": hardware,
            },
        )

    # 1. Load tokenizer
    print("\n[1/5] Loading tokenizer...")
    tokenizer = load_tokenizer(model_name)

    # 2. Load model
    print("[2/5] Loading model (4-bit quantized)...")
    model = load_quantized_model(model_name, qlora_cfg)

    # 3. Add LoRA adapters
    print("[3/5] Adding LoRA adapters...")
    model = add_lora_adapters(model, lora_cfg)

    # 4. Load data
    print("[4/5] Loading training data...")
    dataset = load_training_data(train_file, val_file)

    # 5. Configure training
    print("[5/5] Configuring trainer...")
    training_args = TrainingArguments(
        output_dir=train_cfg.output_dir,
        num_train_epochs=train_cfg.num_train_epochs,
        per_device_train_batch_size=train_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=train_cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        gradient_checkpointing=train_cfg.gradient_checkpointing,
        optim=train_cfg.optim,
        learning_rate=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        lr_scheduler_type=train_cfg.lr_scheduler_type,
        warmup_ratio=train_cfg.warmup_ratio,
        fp16=train_cfg.fp16,
        bf16=train_cfg.bf16,
        logging_steps=train_cfg.logging_steps,
        evaluation_strategy=train_cfg.eval_strategy,
        eval_steps=train_cfg.eval_steps,
        save_strategy=train_cfg.save_strategy,
        save_steps=train_cfg.save_steps,
        save_total_limit=train_cfg.save_total_limit,
        load_best_model_at_end=train_cfg.load_best_model_at_end,
        metric_for_best_model=train_cfg.metric_for_best_model,
        report_to=train_cfg.report_to if os.getenv("WANDB_API_KEY") else "none",
        run_name=train_cfg.run_name,
    )

    # SFTTrainer handles formatting and tokenization
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        dataset_text_field="text",    # Which field contains formatted text
        max_seq_length=train_cfg.max_seq_length,
        packing=train_cfg.packing,
        args=training_args,
    )

    # Train!
    print("\n" + "="*50)
    print("TRAINING STARTED")
    print("="*50)
    trainer.train()

    # Save final model
    print("\nSaving model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\nTraining complete! Model saved to: {output_dir}")
    if os.getenv("WANDB_API_KEY"):
        wandb.finish()

    return trainer


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--train_file", default="./data/splits/train.jsonl")
    parser.add_argument("--val_file", default="./data/splits/val.jsonl")
    parser.add_argument("--output_dir", default="./outputs/legal-mistral-lora")
    parser.add_argument("--hardware", default="colab_t4",
                        choices=["colab_t4", "colab_a100", "vast_a100"])
    parser.add_argument("--no_4bit", action="store_true")
    parser.add_argument("--run_name", default="legal-mistral-lora-v1")
    args = parser.parse_args()

    run_training(
        model_name=args.model,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        use_4bit=not args.no_4bit,
        run_name=args.run_name,
        hardware=args.hardware,
    )
