"""
configs/training_config.py

All hyperparameters in one place — no magic numbers scattered in code.
Separate configs for different hardware tiers.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LoRAConfig:
    """LoRA adapter configuration."""
    # Rank — higher = more parameters = better fit but more VRAM
    # r=8:  ~3M params  (conservative, fast)
    # r=16: ~6M params  (balanced — recommended)
    # r=64: ~24M params (aggressive, needs A100)
    r: int = 16

    # Alpha: scaling factor. Convention: alpha = 2*r
    lora_alpha: int = 32

    # Dropout for regularization
    lora_dropout: float = 0.05

    # Which layers to apply LoRA to
    # All attention + MLP = best results, more VRAM
    # Just attention = good results, less VRAM
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",   # Attention
        "gate_proj", "up_proj", "down_proj",        # MLP (FFN)
    ])

    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class QLoRAConfig:
    """4-bit quantization config (QLoRA = LoRA + quantization)."""
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"  # Compute in bf16, store in 4-bit
    bnb_4bit_quant_type: str = "nf4"           # NormalFloat4 — best for LLMs
    bnb_4bit_use_double_quant: bool = True      # Double quantization saves ~0.4 bits/param


@dataclass
class TrainingArgs:
    """SFTTrainer / TrainingArguments config."""
    output_dir: str = "./outputs/legal-mistral-lora"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8      # Effective batch = 2 * 8 = 16
    gradient_checkpointing: bool = True        # Saves VRAM at cost of ~20% speed
    optim: str = "paged_adamw_8bit"            # Memory-efficient optimizer (QLoRA paper)
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    lr_scheduler_type: str = "cosine"          # Cosine annealing
    warmup_ratio: float = 0.03                 # 3% of steps for warmup
    max_steps: int = -1                         # -1 = use num_epochs
    fp16: bool = False
    bf16: bool = True                          # Better than fp16 on A100/H100
    logging_steps: int = 10
    eval_strategy: str = "steps"
    eval_steps: int = 50
    save_strategy: str = "steps"
    save_steps: int = 100
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    report_to: str = "wandb"                   # "wandb" | "tensorboard" | "none"
    run_name: str = "legal-mistral-lora-v1"
    max_seq_length: int = 2048                 # Context window for training
    packing: bool = False                      # Pack multiple short examples


@dataclass
class DataConfig:
    """Dataset configuration."""
    dataset_name: str = "legal_qa"
    train_file: str = "./data/splits/train.jsonl"
    val_file: str = "./data/splits/val.jsonl"
    test_file: str = "./data/splits/test.jsonl"
    train_split: float = 0.85
    val_split: float = 0.10
    test_split: float = 0.05
    max_samples: Optional[int] = None         # None = use all data
    seed: int = 42


# ── Hardware-specific presets ────────────────────────────────────────────────

class CoLabT4Config:
    """Free Colab T4 (16GB VRAM) — use QLoRA 4-bit."""
    lora = LoRAConfig(r=8, lora_alpha=16)
    qlora = QLoRAConfig(load_in_4bit=True)
    training = TrainingArgs(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        bf16=False, fp16=True,  # T4 doesn't support bf16
        max_seq_length=1024,
    )


class CoLabA100Config:
    """Colab Pro+ A100 (40GB VRAM) — can do 8-bit or full bf16."""
    lora = LoRAConfig(r=16, lora_alpha=32)
    qlora = QLoRAConfig(load_in_4bit=False)
    training = TrainingArgs(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        bf16=True,
        max_seq_length=2048,
    )


class VastAIA100Config:
    """Vast.ai A100 80GB — full precision, large batch."""
    lora = LoRAConfig(r=32, lora_alpha=64,
                      target_modules=["q_proj","k_proj","v_proj","o_proj",
                                      "gate_proj","up_proj","down_proj"])
    qlora = QLoRAConfig(load_in_4bit=False)
    training = TrainingArgs(
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        bf16=True,
        max_seq_length=4096,
        num_train_epochs=5,
    )
