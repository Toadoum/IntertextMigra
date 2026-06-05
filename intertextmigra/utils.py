"""Shared utilities: correlation, significance, I/O."""
import json
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr, spearmanr, mannwhitneyu, kruskal
from typing import Dict, List, Tuple


def correlate(predicted: np.ndarray, gold: np.ndarray) -> Dict:
    """Compute Pearson, Spearman, and significance."""
    mask = np.isfinite(predicted) & np.isfinite(gold)
    p, g = predicted[mask], gold[mask]
    if len(p) < 5:
        return {"n": len(p), "error": "too few samples"}
    pr, pp = pearsonr(p, g)
    sr, sp = spearmanr(p, g)
    return {
        "n": int(len(p)),
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(pp),
        "spearman_r": round(float(sr), 4),
        "spearman_p": float(sp),
        "pred_mean": round(float(np.mean(p)), 4),
        "pred_std": round(float(np.std(p)), 4),
    }


def significance_stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def compare_groups(groups: Dict[str, np.ndarray]) -> Dict:
    """Mann-Whitney between each pair + Kruskal-Wallis overall."""
    results = {}
    keys = list(groups.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            u, p = mannwhitneyu(groups[keys[i]], groups[keys[j]], alternative="two-sided")
            results[f"{keys[i]}_vs_{keys[j]}"] = {
                "U": float(u), "p": float(p), "sig": significance_stars(p)
            }
    if len(groups) >= 3:
        h, p = kruskal(*groups.values())
        results["kruskal_wallis"] = {"H": float(h), "p": float(p), "sig": significance_stars(p)}
    return results


def print_table(title: str, rows: List[Tuple], headers: Tuple):
    """Print a formatted table."""
    widths = [max(len(str(h)), max(len(str(r[i])) for r in rows)) + 2
              for i, h in enumerate(headers)]
    sep = "  ".join("-" * w for w in widths)
    head = "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    print(f"\n  {title}")
    print(f"  {head}")
    print(f"  {sep}")
    for row in rows:
        line = "  ".join(str(v).ljust(w) for v, w in zip(row, widths))
        print(f"  {line}")


def save_json(data: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  → Saved: {path}")
