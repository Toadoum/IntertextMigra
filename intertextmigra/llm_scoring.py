"""
Module 5: Open-Source LLM Intertextuality Scoring

Three prompting strategies:
  1. Zero-shot: direct scoring prompt
  2. Few-shot: k expert-annotated examples as demonstrations
  3. Chain-of-thought: structured reasoning about shared experiences

Models: Qwen2.5-7B-Instruct, Mistral-7B-Instruct (4-bit quantized)
"""
import gc, json, re, time
import numpy as np
from typing import Dict, List, Optional, Tuple
from .data_loader import SentencePair, get_expert_pairs
from .utils import correlate, save_json


# ─── Prompt templates ─────────────────────────────────────────────────

ZERO_SHOT_SYSTEM = """Tu es un expert en études migratoires et analyse de discours.
Évalue le degré d'intertextualité expérientielle entre deux phrases issues de récits 
de migration français provenant de routes migratoires différentes.

L'intertextualité expérientielle = expériences vécues partagées, échos thématiques,
situations parallèles (violence policière, exploitation par passeurs, traversées dangereuses,
séparation familiale, etc.).

Échelle: 0.0 (aucun lien expérientiel) à 1.0 (expériences quasi-identiques).
Réponds UNIQUEMENT avec un JSON: {"score": <float>}"""

COT_SYSTEM = """Tu es un expert en études migratoires et analyse de discours.
Évalue le degré d'intertextualité expérientielle entre deux phrases de récits migratoires.

Raisonne étape par étape:
1. Identifie le thème/expérience de chaque phrase
2. Compare: s'agit-il d'expériences parallèles?
3. Évalue la force du lien expérientiel

Réponds avec un JSON:
{"theme1": "...", "theme2": "...", "shared_experience": "...", "score": <float 0-1>}"""

USER_TEMPLATE = 'Phrase 1: "{s1}"\nPhrase 2: "{s2}"'

FEW_SHOT_TEMPLATE = """Voici {k} exemples annotés par des experts:

{examples}

Maintenant, évalue cette paire:
Phrase 1: "{s1}"
Phrase 2: "{s2}"

Réponds UNIQUEMENT avec un JSON: {{"score": <float>}}"""


def _select_few_shot_examples(pairs: List[SentencePair], k: int = 3,
                               seed: int = 42) -> List[SentencePair]:
    """Select diverse few-shot examples: low, medium, high intertextuality."""
    expert = [p for p in pairs if p.has_expert]
    expert.sort(key=lambda p: p.expert_consensus)
    n = len(expert)
    # Pick from low, mid, high ranges
    indices = [n // 6, n // 2, 5 * n // 6]
    return [expert[i] for i in indices[:k]]


def _format_few_shot(examples: List[SentencePair]) -> str:
    lines = []
    for i, p in enumerate(examples, 1):
        lines.append(
            f"Exemple {i}:\n"
            f'  Phrase 1: "{p.sentence1[:200]}"\n'
            f'  Phrase 2: "{p.sentence2[:200]}"\n'
            f"  Score expert: {p.expert_consensus}"
        )
    return "\n\n".join(lines)


def _parse_score(text: str) -> Optional[float]:
    """Robustly extract score from LLM response."""
    # Try JSON
    match = re.search(r'"score"\s*:\s*([\d.]+)', text)
    if match:
        return min(1.0, max(0.0, float(match.group(1))))
    # Try bare float
    match = re.search(r'\b(0\.\d+|1\.0|0|1)\b', text)
    if match:
        return float(match.group(1))
    return None


def _load_model(model_id: str, quantize: str = "4bit"):
    """Load model with quantization."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"  Loading {model_id} ({quantize})...")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    if quantize == "4bit":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb, device_map="auto",
            trust_remote_code=True,
        )
    elif quantize == "8bit":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, load_in_8bit=True, device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto",
            trust_remote_code=True,
        )

    return model, tokenizer


def _generate(model, tokenizer, messages: List[Dict], max_tokens: int = 256,
              temperature: float = 0.1) -> str:
    """Generate response from chat messages."""
    import torch

    # Use chat template if available
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        # Fallback: simple concatenation
        text = ""
        for m in messages:
            if m["role"] == "system":
                text += f"<|system|>\n{m['content']}\n"
            elif m["role"] == "user":
                text += f"<|user|>\n{m['content']}\n"
        text += "<|assistant|>\n"

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()


def _score_pairs(model, tokenizer, pairs: List[SentencePair],
                 strategy: str, few_shot_examples: List[SentencePair] = None,
                 max_tokens: int = 256, temperature: float = 0.1) -> List[dict]:
    """Score pairs with a given prompting strategy."""
    scored = []
    errors = 0

    for i, p in enumerate(pairs):
        try:
            if strategy == "zero_shot":
                messages = [
                    {"role": "system", "content": ZERO_SHOT_SYSTEM},
                    {"role": "user", "content": USER_TEMPLATE.format(
                        s1=p.sentence1[:400], s2=p.sentence2[:400])},
                ]
            elif strategy == "few_shot":
                user_content = FEW_SHOT_TEMPLATE.format(
                    k=len(few_shot_examples),
                    examples=_format_few_shot(few_shot_examples),
                    s1=p.sentence1[:400], s2=p.sentence2[:400],
                )
                messages = [
                    {"role": "system", "content": ZERO_SHOT_SYSTEM},
                    {"role": "user", "content": user_content},
                ]
            elif strategy == "cot":
                messages = [
                    {"role": "system", "content": COT_SYSTEM},
                    {"role": "user", "content": USER_TEMPLATE.format(
                        s1=p.sentence1[:400], s2=p.sentence2[:400])},
                ]
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            response = _generate(model, tokenizer, messages, max_tokens, temperature)
            score = _parse_score(response)

            if score is not None:
                scored.append({
                    "pair_id": p.pair_id,
                    "llm_score": score,
                    "expert_consensus": p.expert_consensus,
                    "pair_type": p.pair_type,
                    "theme": p.theme_label,
                    "response": response[:200],
                })
            else:
                errors += 1

        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"    Error pair {i}: {e}")

        if (i + 1) % 50 == 0:
            print(f"    {strategy}: {i+1}/{len(pairs)} done, "
                  f"{len(scored)} scored, {errors} errors")

    return scored


def run(pairs: List[SentencePair], output_dir: str,
        models: Dict[str, str] = None,
        quantize: str = "4bit",
        n_sample: Optional[int] = None,
        few_shot_k: int = 3,
        max_tokens: int = 256,
        temperature: float = 0.1) -> dict:

    print("\n" + "=" * 60)
    print("Open-Source LLM Baselines")
    print("=" * 60)

    if models is None:
        models = {
            "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
        }

    # Select evaluation pairs
    expert_pairs = get_expert_pairs(pairs)
    if n_sample and n_sample < len(expert_pairs):
        rng = np.random.RandomState(42)
        idx = rng.choice(len(expert_pairs), size=n_sample, replace=False)
        eval_pairs = [expert_pairs[i] for i in idx]
    else:
        eval_pairs = expert_pairs

    print(f"  Evaluating {len(eval_pairs)} pairs")

    # Few-shot examples (from non-eval pairs)
    eval_ids = set(p.pair_id for p in eval_pairs)
    pool = [p for p in expert_pairs if p.pair_id not in eval_ids]
    if not pool:
        pool = expert_pairs  # fallback
    few_shot_ex = _select_few_shot_examples(pool, k=few_shot_k)

    all_results = {}

    for model_name, model_id in models.items():
        print(f"\n  ━━━ {model_name} ({model_id}) ━━━")
        try:
            model, tokenizer = _load_model(model_id, quantize)

            model_results = {}
            for strategy in ["zero_shot", "few_shot", "cot"]:
                print(f"\n  Strategy: {strategy}")
                scored = _score_pairs(
                    model, tokenizer, eval_pairs, strategy,
                    few_shot_examples=few_shot_ex,
                    max_tokens=max_tokens, temperature=temperature,
                )

                if len(scored) >= 10:
                    llm_vals = np.array([s["llm_score"] for s in scored])
                    exp_vals = np.array([s["expert_consensus"] for s in scored])
                    corr = correlate(llm_vals, exp_vals)

                    # Store on pairs
                    score_key = f"llm_{model_name}_{strategy}"
                    score_map = {s["pair_id"]: s["llm_score"] for s in scored}
                    for p in pairs:
                        if p.pair_id in score_map:
                            p.computed_scores[score_key] = score_map[p.pair_id]

                    model_results[strategy] = {
                        **corr,
                        "n_scored": len(scored),
                    }
                    print(f"    Pearson r={corr['pearson_r']}, "
                          f"Spearman ρ={corr['spearman_r']}")
                else:
                    model_results[strategy] = {"n_scored": len(scored), "error": "too few"}

                # Save detailed scores
                save_json(scored, f"{output_dir}/llm_scores_{model_name}_{strategy}.json")

            all_results[model_name] = model_results

            del model, tokenizer
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except:
                pass

        except Exception as e:
            print(f"  ERROR loading {model_name}: {e}")
            all_results[model_name] = {"error": str(e)}

    save_json(all_results, f"{output_dir}/llm_scoring.json")
    return all_results
