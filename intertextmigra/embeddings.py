"""Module 4: Sentence embedding similarity baselines."""
import gc
import numpy as np
from typing import Dict, List
from .data_loader import SentencePair, get_expert_pairs
from .utils import correlate, save_json


def run(pairs: List[SentencePair], output_dir: str,
        models: Dict[str, str] = None,
        batch_size: int = 64, device: str = "auto") -> dict:

    print("\n" + "=" * 60)
    print("Sentence Embedding Baselines")
    print("=" * 60)

    from sentence_transformers import SentenceTransformer

    if models is None:
        models = {
            "CamemBERT-STS": "dangvantuan/sentence-camembert-large",
            "multi-MiniLM":  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "LaBSE":         "sentence-transformers/LaBSE",
        }

    s1 = [p.sentence1 for p in pairs]
    s2 = [p.sentence2 for p in pairs]
    expert_pairs = get_expert_pairs(pairs)
    expert_vals = np.array([p.expert_consensus for p in expert_pairs])
    expert_indices = set(id(p) for p in expert_pairs)

    results = {}

    for name, model_id in models.items():
        print(f"\n  Loading {name} ({model_id})...")
        try:
            kwargs = {}
            if device != "auto":
                kwargs["device"] = device

            model = SentenceTransformer(model_id, **kwargs)

            print(f"  Encoding {len(s1)} sentence pairs...")
            emb1 = model.encode(s1, batch_size=batch_size, show_progress_bar=True,
                                normalize_embeddings=True)
            emb2 = model.encode(s2, batch_size=batch_size, show_progress_bar=True,
                                normalize_embeddings=True)

            # Cosine similarity (already L2-normalized → dot product)
            cos_scores = np.sum(emb1 * emb2, axis=1)

            # Store on pairs
            col = f"emb_{name}"
            for i, p in enumerate(pairs):
                p.computed_scores[col] = float(cos_scores[i])

            # Evaluate on expert subset
            expert_scores = np.array([p.computed_scores[col] for p in expert_pairs])
            results[name] = correlate(expert_scores, expert_vals)

            print(f"  {name}: Pearson r={results[name]['pearson_r']}, "
                  f"Spearman ρ={results[name]['spearman_r']}")

            # Save full scores for later use
            np.save(f"{output_dir}/emb_scores_{name}.npy", cos_scores)

            del model, emb1, emb2
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

        except Exception as e:
            print(f"  ERROR: {e}")
            results[name] = {"error": str(e)}

    save_json(results, f"{output_dir}/embeddings.json")
    return results
