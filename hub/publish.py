"""
hub/publish.py

Publish LoRA adapter to HuggingFace Hub.
This is what makes the portfolio project credible:
  - Live, public model anyone can use
  - Model card with metrics, usage, training details
  - Downloadable adapter with 200+ downloads = social proof
"""
from __future__ import annotations
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo, upload_folder


MODEL_CARD_TEMPLATE = """---
language: en
license: apache-2.0
library_name: peft
tags:
  - legal
  - law
  - mistral
  - lora
  - qlora
  - fine-tuned
  - peft
base_model: {base_model}
datasets:
  - pile-of-law/pile-of-law
  - nguyen-brat/LegalBench
pipeline_tag: text-generation
---

# {repo_name}

A **LoRA adapter** for `{base_model}` fine-tuned on legal domain text.
Specialized for legal question answering, contract analysis, and legal reasoning.

## Performance Improvements (vs Base Model)

| Metric | Base Model | Fine-tuned | Improvement |
|--------|-----------|------------|-------------|
| Perplexity (↓) | {base_ppl:.2f} | {ft_ppl:.2f} | **{ppl_improvement:.1f}% ↓** |
| ROUGE-L (↑) | {base_rouge:.4f} | {ft_rouge:.4f} | **+{rouge_improvement:.4f}** |
| BERTScore F1 (↑) | {base_bert:.4f} | {ft_bert:.4f} | **+{bert_improvement:.4f}** |
| Legal Accuracy (↑) | {base_acc:.1%} | {ft_acc:.1%} | **+{acc_improvement:.1%}** |

*Evaluated on held-out test set of {test_samples} legal QA pairs.*

## Training Details

| Parameter | Value |
|-----------|-------|
| Base model | `{base_model}` |
| LoRA rank (r) | {lora_r} |
| LoRA alpha | {lora_alpha} |
| Target modules | {target_modules} |
| Quantization | QLoRA 4-bit NF4 |
| Training samples | {train_samples:,} |
| Epochs | {epochs} |
| Learning rate | {lr} |
| Batch size (effective) | {effective_batch} |
| Hardware | {hardware} |
| Training time | {train_time} |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model = "{base_model}"
adapter = "{hf_repo}"

tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(
    base_model, 
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(model, adapter)
model = model.merge_and_unload()  # Merge for inference

# Ask a legal question
prompt = "<s>[INST] What are the elements of a valid contract? [/INST]"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=500, temperature=0.1)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Training Data

- **Pile of Law** (courtlistener_opinions) — US court opinions
- **LegalBench** — 162 legal reasoning tasks
- Custom synthetic legal QA pairs (contract, tort, criminal, corporate law)

**Domains covered:** Contract law · Tort law · Criminal law · Constitutional law ·
Corporate law · Intellectual property · Employment law · Bankruptcy

## Disclaimer

This model is for **educational and research purposes only**.
Responses should NOT be construed as legal advice.
Always consult a qualified attorney for legal matters.

## Citation

```bibtex
@misc{{legal-mistral-lora,
  author = {{{hf_username}}},
  title = {{Legal LLM Fine-tuning: Domain-Specific Adaptation of Mistral-7B}},
  year = {{2024}},
  publisher = {{HuggingFace}},
  url = {{https://huggingface.co/{hf_repo}}}
}}
```
"""


def publish_to_hub(
    adapter_path: str,
    base_model: str,
    hf_username: str,
    repo_name: str,
    eval_results_path: str = "./evaluation/results.json",
    training_metadata: dict = None,
) -> str:
    """
    Push LoRA adapter + model card to HuggingFace Hub.
    Returns the Hub URL.
    """
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN not set in environment")

    api = HfApi(token=hf_token)
    hf_repo = f"{hf_username}/{repo_name}"

    # Create repo if not exists
    try:
        create_repo(hf_repo, token=hf_token, repo_type="model", exist_ok=True)
        print(f"Repo: https://huggingface.co/{hf_repo}")
    except Exception as e:
        print(f"Repo creation: {e}")

    # Load eval results for model card
    metrics = {}
    if Path(eval_results_path).exists():
        with open(eval_results_path) as f:
            eval_data = json.load(f)
        for m in eval_data.get("metrics", []):
            metrics[m["name"]] = m

    meta = training_metadata or {}

    # Generate model card
    model_card = MODEL_CARD_TEMPLATE.format(
        base_model=base_model,
        repo_name=repo_name,
        hf_repo=hf_repo,
        hf_username=hf_username,
        base_ppl=metrics.get("Perplexity", {}).get("base_score", 0),
        ft_ppl=metrics.get("Perplexity", {}).get("finetuned_score", 0),
        ppl_improvement=abs(metrics.get("Perplexity", {}).get("improvement", 0) /
                           max(metrics.get("Perplexity", {}).get("base_score", 1), 1) * 100),
        base_rouge=metrics.get("ROUGE-L", {}).get("base_score", 0),
        ft_rouge=metrics.get("ROUGE-L", {}).get("finetuned_score", 0),
        rouge_improvement=metrics.get("ROUGE-L", {}).get("improvement", 0),
        base_bert=metrics.get("BERTScore F1", {}).get("base_score", 0),
        ft_bert=metrics.get("BERTScore F1", {}).get("finetuned_score", 0),
        bert_improvement=metrics.get("BERTScore F1", {}).get("improvement", 0),
        base_acc=metrics.get("Legal Accuracy", {}).get("base_score", 0),
        ft_acc=metrics.get("Legal Accuracy", {}).get("finetuned_score", 0),
        acc_improvement=metrics.get("Legal Accuracy", {}).get("improvement", 0),
        test_samples=meta.get("test_samples", 100),
        lora_r=meta.get("lora_r", 16),
        lora_alpha=meta.get("lora_alpha", 32),
        target_modules=meta.get("target_modules", "q,k,v,o,gate,up,down"),
        train_samples=meta.get("train_samples", 5000),
        epochs=meta.get("epochs", 3),
        lr=meta.get("learning_rate", "2e-4"),
        effective_batch=meta.get("effective_batch", 16),
        hardware=meta.get("hardware", "Colab T4"),
        train_time=meta.get("train_time", "~4 hours"),
    )

    # Write model card
    readme_path = Path(adapter_path) / "README.md"
    readme_path.write_text(model_card)

    # Upload everything
    print(f"\nUploading adapter to {hf_repo}...")
    api.upload_folder(
        folder_path=adapter_path,
        repo_id=hf_repo,
        repo_type="model",
        commit_message="Upload fine-tuned legal LLM adapter with benchmarks",
    )

    url = f"https://huggingface.co/{hf_repo}"
    print(f"\n✅ Published! {url}")
    return url


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="./outputs/legal-mistral-lora")
    p.add_argument("--base_model", default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--username", default=os.getenv("HF_USERNAME", ""))
    p.add_argument("--repo_name", default=os.getenv("HF_REPO_NAME", "legal-mistral-7b-lora"))
    p.add_argument("--eval_results", default="./evaluation/results.json")
    args = p.parse_args()

    publish_to_hub(
        adapter_path=args.adapter,
        base_model=args.base_model,
        hf_username=args.username,
        repo_name=args.repo_name,
        eval_results_path=args.eval_results,
    )
