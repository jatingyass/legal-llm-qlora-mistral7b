"""
data/prepare_dataset.py

Legal domain dataset preparation pipeline.

Sources:
  1. Free Pile of Law dataset (HuggingFace) — actual legal text
  2. LegalBench subset — legal reasoning tasks
  3. Synthetic QA generation from legal documents (optional, needs OpenAI key)

Output format — Alpaca / Mistral Instruct format:
  {
    "instruction": "What are the elements of a valid contract?",
    "input": "",           # Optional context
    "output": "A valid contract requires...",
    "source": "pile_of_law",
    "category": "contract_law"
  }
"""
from __future__ import annotations
import json
import os
import random
from pathlib import Path
from typing import Iterator

from datasets import load_dataset, Dataset
from tqdm import tqdm


# ── Legal domain categories ──────────────────────────────────────────────────

LEGAL_CATEGORIES = [
    "contract_law", "tort_law", "criminal_law", "constitutional_law",
    "corporate_law", "intellectual_property", "employment_law",
    "real_estate_law", "family_law", "administrative_law",
]

# ── Prompt templates ─────────────────────────────────────────────────────────

MISTRAL_INSTRUCT_TEMPLATE = """<s>[INST] {instruction}

{input_context}[/INST]
{output}</s>"""

ALPACA_TEMPLATE = """### Instruction:
{instruction}

### Input:
{input_context}

### Response:
{output}"""


def format_for_mistral(sample: dict) -> str:
    """Format a sample into Mistral Instruct chat template."""
    instruction = sample["instruction"]
    context = sample.get("input", "").strip()
    output = sample["output"]

    input_block = f"Context:\n{context}\n\n" if context else ""
    return MISTRAL_INSTRUCT_TEMPLATE.format(
        instruction=instruction,
        input_context=input_block,
        output=output,
    )


def format_for_llama3(sample: dict) -> str:
    """Format a sample into Llama 3 chat template."""
    instruction = sample["instruction"]
    context = sample.get("input", "").strip()
    output = sample["output"]

    system = "You are an expert legal assistant. Provide accurate, detailed answers to legal questions. Always clarify that responses are for informational purposes and not legal advice."
    user_content = f"{instruction}"
    if context:
        user_content = f"Context:\n{context}\n\nQuestion: {instruction}"

    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_content}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{output}<|eot_id|>"
    )


# ── Dataset loaders ──────────────────────────────────────────────────────────

def load_pile_of_law(max_samples: int = 5000) -> list[dict]:
    """
    Load from 'pile-of-law/pile-of-law' dataset on HuggingFace.
    Contains court opinions, contracts, legal memos, statutes.
    """
    print("Loading Pile of Law dataset...")
    try:
        dataset = load_dataset(
            "pile-of-law/pile-of-law",
            "courtlistener_opinions",  # US court opinions
            split="train",
            streaming=True,
        )
        samples = []
        for item in tqdm(dataset, total=max_samples, desc="Pile of Law"):
            if len(samples) >= max_samples:
                break
            text = item.get("text", "").strip()
            if len(text) < 200 or len(text) > 4000:
                continue
            samples.append({
                "instruction": "Summarize the key legal holdings and reasoning in this court opinion.",
                "input": text[:2000],
                "output": _extract_holding(text),
                "source": "pile_of_law_courtlistener",
                "category": "case_law",
            })
        return samples
    except Exception as e:
        print(f"Warning: Could not load Pile of Law: {e}")
        return []


def _extract_holding(text: str) -> str:
    """Heuristic: last paragraph often contains holding."""
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 100]
    if len(paras) >= 2:
        return paras[-1][:800]
    return text[-400:]


def load_legalbench(max_samples: int = 2000) -> list[dict]:
    """
    Load LegalBench — 162 legal reasoning tasks.
    https://huggingface.co/datasets/nguyen-brat/LegalBench
    """
    print("Loading LegalBench dataset...")
    try:
        dataset = load_dataset("nguyen-brat/LegalBench", split="train", streaming=True)
        samples = []
        for item in tqdm(dataset, total=max_samples, desc="LegalBench"):
            if len(samples) >= max_samples:
                break
            q = item.get("question", "") or item.get("text", "")
            a = item.get("answer", "") or item.get("label", "")
            if not q or not a:
                continue
            samples.append({
                "instruction": q.strip(),
                "input": "",
                "output": str(a).strip(),
                "source": "legalbench",
                "category": item.get("task", "legal_reasoning"),
            })
        return samples
    except Exception as e:
        print(f"Warning: Could not load LegalBench: {e}")
        return []


def generate_synthetic_legal_qa() -> list[dict]:
    """
    Hardcoded high-quality legal QA pairs for bootstrapping.
    In production, generate 500+ more with GPT-4o from legal textbooks.
    """
    return [
        {
            "instruction": "What are the essential elements required to form a legally binding contract?",
            "input": "",
            "output": (
                "A legally binding contract requires four essential elements:\n\n"
                "1. **Offer**: A clear, definite proposal to enter into an agreement, "
                "communicated to the offeree. The offer must specify essential terms.\n\n"
                "2. **Acceptance**: An unequivocal agreement to all terms of the offer. "
                "The mirror image rule requires acceptance to exactly match the offer. "
                "Counter-offers terminate the original offer.\n\n"
                "3. **Consideration**: Something of legal value exchanged between parties. "
                "Can be a promise, act, or forbearance. Past consideration is generally not valid.\n\n"
                "4. **Mutual Assent (Meeting of the Minds)**: Both parties must genuinely agree "
                "to the same terms. Contracts formed under duress, fraud, or mistake may be voidable.\n\n"
                "Additional requirements include: parties must have legal capacity (age, mental competency), "
                "the subject matter must be legal, and certain contracts must be in writing under the "
                "Statute of Frauds (real estate, contracts over $500 for goods, contracts lasting over 1 year).\n\n"
                "*Note: This is general information, not legal advice.*"
            ),
            "source": "synthetic",
            "category": "contract_law",
        },
        {
            "instruction": "Explain the difference between negligence and gross negligence in tort law.",
            "input": "",
            "output": (
                "**Negligence** and **gross negligence** differ primarily in the degree of fault:\n\n"
                "**Negligence** is the failure to exercise the care that a reasonably prudent person "
                "would exercise in similar circumstances. Elements: (1) duty of care, (2) breach of duty, "
                "(3) causation (actual and proximate), (4) damages.\n\n"
                "**Gross Negligence** involves a conscious, voluntary disregard for the safety of others — "
                "a higher degree of culpability than ordinary negligence. It implies reckless indifference "
                "rather than mere carelessness.\n\n"
                "**Key distinctions:**\n"
                "- Standard: Negligence = failing the reasonable person standard; Gross negligence = "
                "extreme departure from that standard\n"
                "- Intent: Negligence is unintentional; gross negligence shows reckless disregard\n"
                "- Punitive damages: Generally only available for gross negligence, not simple negligence\n"
                "- Liability waivers: May bar negligence claims but courts often void waivers for gross negligence\n"
                "- Criminal exposure: Gross negligence can support criminal charges (e.g., manslaughter)\n\n"
                "*Note: This is general information, not legal advice.*"
            ),
            "source": "synthetic",
            "category": "tort_law",
        },
        {
            "instruction": "What is the difference between a copyright and a trademark?",
            "input": "",
            "output": (
                "**Copyright** and **Trademark** protect different types of intellectual property:\n\n"
                "**Copyright** protects original creative works — books, music, art, software, films. "
                "Key facts:\n"
                "- Arises automatically upon creation (no registration required for protection)\n"
                "- Duration: Life of author + 70 years (for individual creators)\n"
                "- Protects expression, not ideas (idea-expression dichotomy)\n"
                "- Exclusive rights: reproduction, distribution, derivative works, public display/performance\n"
                "- Fair use doctrine allows limited use without permission\n\n"
                "**Trademark** protects brand identifiers — logos, names, slogans that distinguish "
                "goods/services in commerce. Key facts:\n"
                "- Must be actively used in commerce; can last indefinitely with continued use\n"
                "- Requires registration (® symbol) for full federal protection; ™ indicates unregistered claim\n"
                "- Protects against consumer confusion, not copying\n"
                "- Can be lost through abandonment, genericide (e.g., 'escalator', 'aspirin'), or non-use\n"
                "- Geographic limitations apply\n\n"
                "*Note: This is general information, not legal advice.*"
            ),
            "source": "synthetic",
            "category": "intellectual_property",
        },
        {
            "instruction": "What Miranda rights must police read to a suspect, and when are they required?",
            "input": "",
            "output": (
                "**Miranda rights** stem from *Miranda v. Arizona* (1966) and require police to inform "
                "suspects of specific rights before **custodial interrogation**.\n\n"
                "**The four core Miranda warnings:**\n"
                "1. You have the right to remain silent\n"
                "2. Anything you say can and will be used against you in a court of law\n"
                "3. You have the right to an attorney\n"
                "4. If you cannot afford an attorney, one will be appointed for you\n\n"
                "**When Miranda is required:**\n"
                "Two conditions must BOTH be present:\n"
                "- **Custody**: Person is arrested or freedom of movement is significantly curtailed "
                "(objective reasonable person standard)\n"
                "- **Interrogation**: Police questioning or its functional equivalent (any words/actions "
                "police should know are reasonably likely to elicit an incriminating response)\n\n"
                "**When Miranda is NOT required:**\n"
                "- Voluntary statements not in response to questioning\n"
                "- Traffic stops (not custodial)\n"
                "- Booking questions (name, address)\n"
                "- Public safety exception (*New York v. Quarles*)\n\n"
                "**Consequence of violation:** Statements obtained in violation are inadmissible "
                "(exclusionary rule), but does not require dismissal of charges.\n\n"
                "*Note: This is general information, not legal advice.*"
            ),
            "source": "synthetic",
            "category": "criminal_law",
        },
        {
            "instruction": "What is the business judgment rule in corporate law?",
            "input": "",
            "output": (
                "The **Business Judgment Rule (BJR)** is a presumption that protects corporate directors "
                "from personal liability for business decisions made in good faith.\n\n"
                "**Core presumption:** Courts presume that directors acted on an informed basis, in good "
                "faith, and in the honest belief the decision was in the best interest of the corporation.\n\n"
                "**Elements for protection (directors must show):**\n"
                "1. The decision was made on an informed basis (duty of care — adequate investigation)\n"
                "2. Directors were disinterested (no personal financial interest — duty of loyalty)\n"
                "3. Good faith belief the action served the corporation's best interests\n\n"
                "**The BJR does NOT apply when:**\n"
                "- Director has a conflict of interest (self-dealing)\n"
                "- Gross negligence in the decision-making process\n"
                "- Bad faith or intentional misconduct\n"
                "- Waste of corporate assets\n\n"
                "**Plaintiff's burden:** In Delaware (leading corporate law jurisdiction), plaintiff must "
                "rebut the BJR presumption. If rebutted, burden shifts to directors to show entire fairness.\n\n"
                "**Why it matters:** Without the BJR, directors would be paralyzed by litigation fear. "
                "The rule encourages risk-taking necessary for business growth.\n\n"
                "*Note: This is general information, not legal advice.*"
            ),
            "source": "synthetic",
            "category": "corporate_law",
        },
        {
            "instruction": "Explain the concept of at-will employment and its major exceptions.",
            "input": "",
            "output": (
                "**At-will employment** means either the employer or employee can terminate the employment "
                "relationship at any time, for any reason (or no reason), with or without notice.\n\n"
                "**The default rule:** In the United States, employment is presumed at-will unless a "
                "contract specifies otherwise. All states except Montana recognize at-will employment.\n\n"
                "**Major exceptions — when termination IS wrongful:**\n\n"
                "1. **Public Policy Exception** (most states): Cannot fire for reasons that violate clear "
                "public policy — e.g., refusing to commit perjury, filing a workers' comp claim, "
                "jury duty, whistleblowing on illegal activity\n\n"
                "2. **Implied Contract Exception**: Employee handbook, oral promises, or course of dealing "
                "may create an implied contract requiring 'just cause' for termination\n\n"
                "3. **Covenant of Good Faith and Fair Dealing** (minority of states): Bad faith terminations "
                "to avoid paying commissions, benefits, or pension rights may be actionable\n\n"
                "4. **Statutory Protections**: Federal and state anti-discrimination laws (Title VII, ADEA, "
                "ADA) prohibit termination based on protected characteristics\n\n"
                "5. **Union Contracts/CBAs**: Collectively bargained agreements require just cause\n\n"
                "*Note: This is general information, not legal advice.*"
            ),
            "source": "synthetic",
            "category": "employment_law",
        },
        {
            "instruction": "What is the difference between Chapter 7 and Chapter 13 bankruptcy?",
            "input": "",
            "output": (
                "**Chapter 7** and **Chapter 13** are the two most common personal bankruptcy filings:\n\n"
                "**Chapter 7 — Liquidation Bankruptcy:**\n"
                "- Non-exempt assets are sold (liquidated) by a trustee to pay creditors\n"
                "- Most remaining debt discharged within 3-6 months\n"
                "- Eligibility: Must pass means test (income below state median OR pass disposable income test)\n"
                "- Exempt property varies by state (home equity, car, retirement accounts, household goods)\n"
                "- Cannot discharge: student loans (generally), child support, alimony, recent taxes, fraud debts\n"
                "- Stays on credit report 10 years\n\n"
                "**Chapter 13 — Reorganization/Wage Earner's Plan:**\n"
                "- Debtor keeps assets but repays portion of debts over 3-5 year plan\n"
                "- Can save home from foreclosure (cure mortgage arrears in repayment plan)\n"
                "- Eligibility: Regular income required; debt limits apply (~$2.75M secured, ~$465K unsecured as of 2024)\n"
                "- Better for those with significant equity in home or non-exempt property\n"
                "- Stays on credit report 7 years\n\n"
                "**Choose Chapter 7 if:** Low income, few assets, need quick fresh start\n"
                "**Choose Chapter 13 if:** Want to keep home/car, have non-exempt assets, income too high for Ch. 7\n\n"
                "*Note: This is general information, not legal advice.*"
            ),
            "source": "synthetic",
            "category": "bankruptcy_law",
        },
        {
            "instruction": "What is the Fourth Amendment and what protections does it provide?",
            "input": "",
            "output": (
                "The **Fourth Amendment** to the U.S. Constitution protects individuals against "
                "unreasonable searches and seizures by government actors.\n\n"
                "**Text:** 'The right of the people to be secure in their persons, houses, papers, and effects, "
                "against unreasonable searches and seizures, shall not be violated, and no Warrants shall "
                "issue, but upon probable cause...'\n\n"
                "**Key requirements:**\n"
                "1. **Warrant requirement**: Generally, searches require a warrant based on probable cause, "
                "particularly describing place to be searched and items to be seized\n\n"
                "2. **Probable Cause**: Reasonable belief, based on articulable facts, that a crime has been "
                "committed or evidence will be found\n\n"
                "3. **Reasonable Expectation of Privacy** (*Katz v. United States*, 1967): Fourth Amendment "
                "protects people, not just places — applies when person has subjective expectation of privacy "
                "that society recognizes as reasonable\n\n"
                "**Major exceptions to warrant requirement:**\n"
                "- Consent searches\n"
                "- Search incident to lawful arrest\n"
                "- Plain view doctrine\n"
                "- Exigent circumstances (hot pursuit, imminent destruction of evidence)\n"
                "- Terry stops (reasonable suspicion for brief investigatory stop)\n"
                "- Automobile exception (probable cause to search vehicle)\n"
                "- Border searches\n\n"
                "**Exclusionary rule**: Evidence obtained in violation of the Fourth Amendment is generally "
                "inadmissible (*Mapp v. Ohio*, 1961).\n\n"
                "*Note: This is general information, not legal advice.*"
            ),
            "source": "synthetic",
            "category": "constitutional_law",
        },
    ]


# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_dataset(
    output_dir: str = "./data",
    model_template: str = "mistral",
    max_pile_samples: int = 3000,
    max_bench_samples: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Build complete legal QA dataset:
    1. Load from multiple sources
    2. Deduplicate
    3. Format for target model
    4. Split into train/val/test
    5. Save to JSONL files
    """
    random.seed(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Building Legal LLM Dataset")
    print("=" * 60)

    # Collect all samples
    all_samples = []
    all_samples.extend(generate_synthetic_legal_qa())
    print(f"Synthetic QA: {len(all_samples)} samples")

    bench_samples = load_legalbench(max_samples=max_bench_samples)
    all_samples.extend(bench_samples)
    print(f"LegalBench: {len(bench_samples)} samples")

    pile_samples = load_pile_of_law(max_samples=max_pile_samples)
    all_samples.extend(pile_samples)
    print(f"Pile of Law: {len(pile_samples)} samples")

    print(f"\nTotal before dedup: {len(all_samples)}")

    # Deduplicate by instruction
    seen = set()
    deduped = []
    for s in all_samples:
        key = s["instruction"][:100].lower().strip()
        if key not in seen:
            seen.add(key)
            deduped.append(s)

    random.shuffle(deduped)
    print(f"After dedup: {len(deduped)} samples")

    # Format for model
    format_fn = format_for_mistral if model_template == "mistral" else format_for_llama3
    for s in deduped:
        s["text"] = format_fn(s)

    # Split
    n = len(deduped)
    n_train = int(n * 0.85)
    n_val = int(n * 0.10)

    train = deduped[:n_train]
    val = deduped[n_train:n_train + n_val]
    test = deduped[n_train + n_val:]

    splits_dir = Path(output_dir) / "splits"
    splits_dir.mkdir(exist_ok=True)

    def save_jsonl(data, path):
        with open(path, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
        print(f"Saved {len(data)} samples → {path}")

    save_jsonl(train, splits_dir / "train.jsonl")
    save_jsonl(val, splits_dir / "val.jsonl")
    save_jsonl(test, splits_dir / "test.jsonl")

    # Stats
    stats = {
        "total": len(deduped),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "categories": {},
        "sources": {},
    }
    for s in deduped:
        cat = s.get("category", "unknown")
        src = s.get("source", "unknown")
        stats["categories"][cat] = stats["categories"].get(cat, 0) + 1
        stats["sources"][src] = stats["sources"].get(src, 0) + 1

    with open(Path(output_dir) / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("\nDataset statistics:")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    build_dataset(output_dir="./data", model_template="mistral")
