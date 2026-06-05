"""Module 1: Inter-Annotator Agreement (Marie × Véronique)."""
import numpy as np
from sklearn.metrics import cohen_kappa_score
from .data_loader import SentencePair, get_dual_annotated
from .utils import correlate, save_json
from typing import List


def run(pairs: List[SentencePair], output_dir: str) -> dict:
    print("\n" + "=" * 60)
    print("Inter-Annotator Agreement")
    print("=" * 60)

    dual = get_dual_annotated(pairs)
    n = len(dual)
    print(f"  Pairs with both Marie & Véronique: {n}")

    m = np.array([p.marie for p in dual])
    v = np.array([p.veronique for p in dual])

    corr = correlate(m, v)

    # Krippendorff α
    try:
        import krippendorff
        alpha = krippendorff.alpha(np.array([m, v]), level_of_measurement="interval")
    except Exception:
        alpha = None

    # Cohen κ (weighted) on 3-bin discretization
    def bin3(s):
        if s < 0.33: return 0
        elif s < 0.66: return 1
        return 2
    kappa = cohen_kappa_score([bin3(x) for x in m], [bin3(x) for x in v], weights="quadratic")

    results = {
        "n_pairs": n,
        **corr,
        "krippendorff_alpha": round(alpha, 4) if alpha else None,
        "cohen_kappa_weighted_3bin": round(kappa, 4),
        "mean_abs_diff": round(float(np.mean(np.abs(m - v))), 4),
        "marie_mean": round(float(np.mean(m)), 4),
        "veronique_mean": round(float(np.mean(v)), 4),
    }

    for k, val in results.items():
        print(f"  {k}: {val}")

    save_json(results, f"{output_dir}/agreement.json")
    return results
