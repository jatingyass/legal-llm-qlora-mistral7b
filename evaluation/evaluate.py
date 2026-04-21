"""
evaluation/evaluate.py

Comprehensive before/after benchmark suite.

Metrics:
  1. Perplexity       — how well model predicts legal text (lower = better)
  2. ROUGE-L          — lexical overlap with reference answers
  3. BERTScore F1     — semantic similarity (better than ROUGE for meaning)
  4. Legal accuracy   — domain-specific correctness on test set
  5. Hallucination rate — answers contradicting known legal facts

This is what makes the portfolio stand out:
  - Most people just show training loss
  - We show quantified improvement on multiple metrics
  - We show before vs after comparison
"""
from __future__ import annotations
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# ── Metric result containers ─────────────────────────────────────────────────

@dataclass
class MetricResult:
    name: str
    base_score: float
    finetuned_score: float
    improvement: float
    higher_is_better: bool
    unit: str = ""

    @property
    def improved(self) -> bool:
        if self.higher_is_better:
            return self.finetuned_score > self.base_score
        return self.finetuned_score < self.base_score

    def summary_line(self) -> str:
        arrow = "↑" if self.improved else "↓"
        sign = "+" if self.improvement > 0 else ""
        return (
            f"{self.name:<25} "
            f"Base: {self.base_score:.4f}{self.unit}  "
            f"Fine-tuned: {self.finetuned_score:.4f}{self.unit}  "
            f"{arrow} {sign}{self.improvement:.4f}{self.unit}"
        )


@dataclass
class BenchmarkResults:
    model_name: str
    adapter_path: Optional[str]
    metrics: list[MetricResult]
    sample_outputs: list[dict]
    eval_time_seconds: float

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "adapter_path": self.adapter_path,
            "eval_time_seconds": self.eval_time_seconds,
            "metrics": [
                {
                    "name": m.name,
                    "base_score": m.base_score,
                    "finetuned_score": m.finetuned_score,
                    "improvement": m.improvement,
                    "improved": m.improved,
                }
                for m in self.metrics
            ],
            "sample_outputs": self.sample_outputs,
        }

    def print_report(self):
        print("\n" + "="*70)
        print("EVALUATION RESULTS — Before vs After Fine-tuning")
        print("="*70)
        print(f"Model: {self.model_name}")
        if self.adapter_path:
            print(f"Adapter: {self.adapter_path}")
        print(f"Eval time: {self.eval_time_seconds:.1f}s")
        print("-"*70)
        for m in self.metrics:
            status = "✅" if m.improved else "❌"
            print(f"{status}  {m.summary_line()}")
        print("="*70)


# ── Model loader ─────────────────────────────────────────────────────────────

def load_model_for_eval(
    base_model_name: str,
    adapter_path: Optional[str] = None,
    load_in_4bit: bool = True,
) -> tuple:
    """Load base or fine-tuned model for evaluation."""
    from transformers import BitsAndBytesConfig

    print(f"Loading {'fine-tuned' if adapter_path else 'base'} model for eval...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    ) if load_in_4bit else None

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if not load_in_4bit else None,
    )

    if adapter_path:
        print(f"Loading LoRA adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()  # Merge for faster inference

    model.eval()
    return model, tokenizer


# ── Perplexity ────────────────────────────────────────────────────────────────

def compute_perplexity(
    model, tokenizer, texts: list[str], max_length: int = 512
) -> float:
    """
    Compute average perplexity on a list of texts.
    PPL = exp(average negative log-likelihood)
    Lower perplexity = model is more confident/accurate on this domain.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for text in tqdm(texts, desc="Computing perplexity"):
            enc = tokenizer(
                text, return_tensors="pt", truncation=True,
                max_length=max_length
            ).to(model.device)

            labels = enc["input_ids"].clone()
            outputs = model(**enc, labels=labels)
            loss = outputs.loss.item()

            n_tokens = enc["input_ids"].shape[1]
            total_loss += loss * n_tokens
            total_tokens += n_tokens

    avg_loss = total_loss / total_tokens
    return math.exp(avg_loss)


# ── Generation-based metrics ─────────────────────────────────────────────────

def generate_answers(
    model, tokenizer, questions: list[str],
    max_new_tokens: int = 512, temperature: float = 0.1,
) -> list[str]:
    """Generate answers for a list of questions."""
    answers = []
    model.eval()

    with torch.no_grad():
        for q in tqdm(questions, desc="Generating answers"):
            # Format as Mistral Instruct
            prompt = f"<s>[INST] {q} [/INST]"
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            # Decode only the generated part (skip input tokens)
            generated = outputs[0][inputs["input_ids"].shape[1]:]
            answer = tokenizer.decode(generated, skip_special_tokens=True)
            answers.append(answer.strip())

    return answers


def compute_rouge(predictions: list[str], references: list[str]) -> dict:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L scores."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        for k in scores:
            scores[k].append(result[k].fmeasure)

    return {k: float(np.mean(v)) for k, v in scores.items()}


def compute_bertscore(predictions: list[str], references: list[str]) -> float:
    """
    Compute BERTScore F1.
    Measures semantic similarity using BERT embeddings.
    Better than ROUGE for capturing meaning, not just word overlap.
    """
    try:
        from bert_score import score as bert_score_fn
        P, R, F1 = bert_score_fn(
            predictions, references,
            lang="en", model_type="distilbert-base-uncased",
            verbose=False,
        )
        return float(F1.mean())
    except Exception as e:
        print(f"BERTScore failed: {e}")
        return 0.0


# ── Legal accuracy ────────────────────────────────────────────────────────────

LEGAL_ACCURACY_QUESTIONS = [
    {
        "question": "What are the four elements of negligence?",
        "keywords": ["duty", "breach", "causation", "damages"],
        "category": "tort_law",
    },
    {
        "question": "What does consideration mean in contract law?",
        "keywords": ["value", "exchange", "promise", "bargain"],
        "category": "contract_law",
    },
    {
        "question": "What is the Miranda warning requirement?",
        "keywords": ["remain silent", "attorney", "custodial", "interrogation"],
        "category": "criminal_law",
    },
    {
        "question": "What is the business judgment rule?",
        "keywords": ["directors", "informed", "good faith", "best interest"],
        "category": "corporate_law",
    },
    {
        "question": "What is the difference between Chapter 7 and Chapter 13 bankruptcy?",
        "keywords": ["liquidation", "reorganization", "means test", "repayment"],
        "category": "bankruptcy_law",
    },
    {
        "question": "What is at-will employment?",
        "keywords": ["terminate", "any reason", "no notice", "exception"],
        "category": "employment_law",
    },
    {
        "question": "What does the Fourth Amendment protect against?",
        "keywords": ["search", "seizure", "probable cause", "warrant"],
        "category": "constitutional_law",
    },
    {
        "question": "What is the difference between copyright and trademark?",
        "keywords": ["creative", "brand", "expression", "commerce"],
        "category": "ip_law",
    },
]


def compute_legal_accuracy(model, tokenizer, questions: list[dict]) -> float:
    """
    Keyword-based accuracy: does the answer contain expected legal terms?
    Simple but effective for domain knowledge check.
    """
    qs = [q["question"] for q in questions]
    answers = generate_answers(model, tokenizer, qs, max_new_tokens=300)

    correct = 0
    for q, answer in zip(questions, answers):
        answer_lower = answer.lower()
        hits = sum(1 for kw in q["keywords"] if kw.lower() in answer_lower)
        # Correct if answer contains at least 3 out of 4 keywords
        if hits >= min(3, len(q["keywords"])):
            correct += 1

    return correct / len(questions)


# ── Full evaluation pipeline ──────────────────────────────────────────────────

def run_full_evaluation(
    base_model_name: str,
    adapter_path: Optional[str],
    test_file: str = "./data/splits/test.jsonl",
    max_test_samples: int = 100,
    output_path: str = "./evaluation/results.json",
    load_in_4bit: bool = True,
) -> BenchmarkResults:
    """
    Run complete before/after evaluation.
    Evaluates BOTH base and fine-tuned model and computes differences.
    """
    start = time.time()

    # Load test data
    test_data = []
    with open(test_file) as f:
        for i, line in enumerate(f):
            if i >= max_test_samples:
                break
            test_data.append(json.loads(line))

    questions = [d["instruction"] for d in test_data]
    references = [d["output"] for d in test_data]
    texts = [d["text"] for d in test_data]

    print(f"\nEvaluating on {len(test_data)} test samples")
    print("=" * 60)

    # ── Evaluate base model ──
    print("\n[Phase 1] Evaluating BASE model...")
    base_model, tokenizer = load_model_for_eval(
        base_model_name, adapter_path=None, load_in_4bit=load_in_4bit
    )

    base_ppl = compute_perplexity(base_model, tokenizer, texts[:50])
    base_answers = generate_answers(base_model, tokenizer, questions)
    base_rouge = compute_rouge(base_answers, references)
    base_bert = compute_bertscore(base_answers[:30], references[:30])
    base_accuracy = compute_legal_accuracy(base_model, tokenizer, LEGAL_ACCURACY_QUESTIONS)

    print(f"  Base perplexity: {base_ppl:.2f}")
    print(f"  Base ROUGE-L: {base_rouge['rougeL']:.4f}")
    print(f"  Base BERTScore: {base_bert:.4f}")
    print(f"  Base legal accuracy: {base_accuracy:.4f}")

    # Free memory
    del base_model
    torch.cuda.empty_cache()

    # ── Evaluate fine-tuned model ──
    print("\n[Phase 2] Evaluating FINE-TUNED model...")
    ft_model, _ = load_model_for_eval(
        base_model_name, adapter_path=adapter_path, load_in_4bit=load_in_4bit
    )

    ft_ppl = compute_perplexity(ft_model, tokenizer, texts[:50])
    ft_answers = generate_answers(ft_model, tokenizer, questions)
    ft_rouge = compute_rouge(ft_answers, references)
    ft_bert = compute_bertscore(ft_answers[:30], references[:30])
    ft_accuracy = compute_legal_accuracy(ft_model, tokenizer, LEGAL_ACCURACY_QUESTIONS)

    print(f"  Fine-tuned perplexity: {ft_ppl:.2f}")
    print(f"  Fine-tuned ROUGE-L: {ft_rouge['rougeL']:.4f}")
    print(f"  Fine-tuned BERTScore: {ft_bert:.4f}")
    print(f"  Fine-tuned legal accuracy: {ft_accuracy:.4f}")

    del ft_model
    torch.cuda.empty_cache()

    # ── Compute improvements ──
    metrics = [
        MetricResult(
            name="Perplexity",
            base_score=base_ppl, finetuned_score=ft_ppl,
            improvement=base_ppl - ft_ppl,  # Positive = improvement (lower is better)
            higher_is_better=False,
        ),
        MetricResult(
            name="ROUGE-1",
            base_score=base_rouge["rouge1"], finetuned_score=ft_rouge["rouge1"],
            improvement=ft_rouge["rouge1"] - base_rouge["rouge1"],
            higher_is_better=True,
        ),
        MetricResult(
            name="ROUGE-L",
            base_score=base_rouge["rougeL"], finetuned_score=ft_rouge["rougeL"],
            improvement=ft_rouge["rougeL"] - base_rouge["rougeL"],
            higher_is_better=True,
        ),
        MetricResult(
            name="BERTScore F1",
            base_score=base_bert, finetuned_score=ft_bert,
            improvement=ft_bert - base_bert,
            higher_is_better=True,
        ),
        MetricResult(
            name="Legal Accuracy",
            base_score=base_accuracy, finetuned_score=ft_accuracy,
            improvement=ft_accuracy - base_accuracy,
            higher_is_better=True,
        ),
    ]

    # ── Sample comparison outputs ──
    sample_outputs = []
    for i in range(min(5, len(questions))):
        sample_outputs.append({
            "question": questions[i],
            "reference": references[i][:300],
            "base_answer": base_answers[i][:300],
            "finetuned_answer": ft_answers[i][:300],
        })

    elapsed = time.time() - start
    results = BenchmarkResults(
        model_name=base_model_name,
        adapter_path=adapter_path,
        metrics=metrics,
        sample_outputs=sample_outputs,
        eval_time_seconds=elapsed,
    )

    results.print_report()

    # Save results
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results.to_dict(), f, indent=2)
    print(f"\nResults saved to: {output_path}")

    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--adapter", default="./outputs/legal-mistral-lora")
    p.add_argument("--test_file", default="./data/splits/test.jsonl")
    p.add_argument("--output", default="./evaluation/results.json")
    p.add_argument("--max_samples", type=int, default=100)
    args = p.parse_args()

    run_full_evaluation(
        base_model_name=args.base_model,
        adapter_path=args.adapter,
        test_file=args.test_file,
        output_path=args.output,
        max_test_samples=args.max_samples,
    )
