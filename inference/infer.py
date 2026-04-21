"""
inference/infer.py

Load fine-tuned LoRA adapter and run inference.
Supports: local adapter, HuggingFace Hub adapter, base-only mode.
"""
from __future__ import annotations
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
from peft import PeftModel


SYSTEM_PROMPT = (
    "You are an expert legal assistant with deep knowledge of US law. "
    "Provide accurate, well-structured answers to legal questions. "
    "Always include relevant legal principles, key cases where appropriate, "
    "and clarify that responses are for educational purposes only."
)


def load_model(
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.3",
    adapter_path: str = None,  # Local path or HF Hub ID
    load_in_4bit: bool = True,
):
    """Load model with optional LoRA adapter."""
    print(f"Loading: {base_model}")

    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb = None

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16 if not load_in_4bit else None,
    )

    if adapter_path:
        print(f"Loading adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        print("Adapter merged.")

    model.eval()
    return model, tokenizer


def ask(
    model,
    tokenizer,
    question: str,
    stream: bool = True,
    max_new_tokens: int = 600,
    temperature: float = 0.1,
) -> str:
    """Ask the model a legal question."""
    # Mistral Instruct format
    prompt = f"<s>[INST] {SYSTEM_PROMPT}\n\n{question} [/INST]"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    if stream:
        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            streamer=streamer,
            pad_token_id=tokenizer.eos_token_id,
        )
        return ""
    else:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        return answer.strip()


def interactive_demo(model, tokenizer):
    """Interactive Q&A loop."""
    print("\n" + "="*60)
    print("Legal AI Assistant — Fine-tuned on Mistral-7B")
    print("Type 'quit' to exit")
    print("="*60)

    while True:
        question = input("\n⚖️  Your legal question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        print("\n🤖 Answer:\n")
        ask(model, tokenizer, question, stream=True)
        print()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--adapter", default=None,
                   help="Local path or HF Hub ID, e.g. jatingyass/legal-mistral-7b-lora")
    p.add_argument("--question", default=None, help="Single question (no interactive mode)")
    p.add_argument("--no_4bit", action="store_true")
    args = p.parse_args()

    model, tokenizer = load_model(
        base_model=args.base_model,
        adapter_path=args.adapter,
        load_in_4bit=not args.no_4bit,
    )

    if args.question:
        print("\n" + ask(model, tokenizer, args.question, stream=False))
    else:
        interactive_demo(model, tokenizer)
