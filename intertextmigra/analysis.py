"""Module 7: Cross/intra-trajectory analysis, theme-level breakdown, final summary."""
import numpy as np
from collections import defaultdict
from typing import Dict, List
from .data_loader import SentencePair, get_expert_pairs
from .utils import correlate, compare_groups, save_json, significance_stars


def run(pairs: List[SentencePair], output_dir: str) -> dict:
    print("\n" + "=" * 60)
    print("Trajectory & Theme Analysis + Final Summary")
    print("=" * 60)

    results = {}

    # ─── 7a: Cross vs. intra trajectory ──────────────────────────────
    print("\n  ── Cross vs. Intra Trajectory ──")
    by_type = defaultdict(list)
    for p in pairs:
        by_type[p.pair_type].append(p)

    # Find all computed score keys
    all_keys = set()
    for p in pairs:
        all_keys.update(p.computed_scores.keys())

    trajectory_results = {}
    key_features = [k for k in sorted(all_keys)
                    if not k.startswith("llm_")]  # LLM only on expert subset

    for key in key_features:
        groups = {}
        for ptype in ["cross", "intra_balk", "intra_sah"]:
            vals = [p.computed_scores[key] for p in by_type[ptype]
                    if key in p.computed_scores]
            if vals:
                groups[ptype] = np.array(vals)

        if len(groups) >= 2:
            stats = {k: {"n": len(v), "mean": round(float(np.mean(v)), 4),
                         "std": round(float(np.std(v)), 4)} for k, v in groups.items()}
            tests = compare_groups(groups)
            trajectory_results[key] = {"stats": stats, "tests": tests}

    results["trajectory"] = trajectory_results

    # Print key findings
    for key in ["pos_combined", "tfidf_cos", "theme_lexicon"]:
        if key in trajectory_results:
            tr = trajectory_results[key]
            print(f"\n  {key}:")
            for ptype, s in tr["stats"].items():
                print(f"    {ptype:<15} mean={s['mean']:.4f} (n={s['n']})")
            kw = tr["tests"].get("kruskal_wallis", {})
            if kw:
                print(f"    Kruskal-Wallis: H={kw.get('H','?'):.1f}, "
                      f"p={kw.get('p','?'):.2e} {kw.get('sig','')}")

    # ─── 7b: Theme-level analysis ────────────────────────────────────
    print("\n  ── Theme-Level Expert Intertextuality ──")
    expert_pairs = get_expert_pairs(pairs)

    theme_data = defaultdict(list)
    for p in expert_pairs:
        for theme in p.themes:
            theme_data[theme].append(p)

    theme_results = {}
    print(f"\n  {'Theme':<30} {'n':>5} {'Expert μ':>10} {'POS μ':>8} {'Lex μ':>8}")
    print(f"  {'-'*65}")

    for theme, tpairs in sorted(theme_data.items(), key=lambda x: -len(x[1])):
        if len(tpairs) < 10:
            continue

        expert_vals = [p.expert_consensus for p in tpairs]
        pos_vals = [p.computed_scores.get("pos_combined", 0) for p in tpairs]
        lex_vals = [p.computed_scores.get("theme_lexicon", 0) for p in tpairs]
        cross_pct = sum(1 for p in tpairs if p.pair_type == "cross") / len(tpairs)

        theme_results[theme] = {
            "n": len(tpairs),
            "expert_mean": round(np.mean(expert_vals), 4),
            "expert_std": round(np.std(expert_vals), 4),
            "pos_mean": round(np.mean(pos_vals), 4),
            "lexicon_mean": round(np.mean(lex_vals), 4),
            "cross_pct": round(cross_pct, 4),
        }

        print(f"  {theme:<30} {len(tpairs):>5} {np.mean(expert_vals):>10.4f} "
              f"{np.mean(pos_vals):>8.4f} {np.mean(lex_vals):>8.4f}")

    results["themes"] = theme_results

    # ─── 7c: Final summary table ─────────────────────────────────────
    print("\n  ── Final Summary: All Methods vs. Expert Consensus ──")
    expert_vals = np.array([p.expert_consensus for p in expert_pairs])

    summary = {}
    for key in sorted(all_keys):
        scores = []
        for p in expert_pairs:
            if key in p.computed_scores:
                scores.append(p.computed_scores[key])
            else:
                scores.append(np.nan)
        scores = np.array(scores)
        valid = ~np.isnan(scores)
        if valid.sum() >= 20:
            corr = correlate(scores[valid], expert_vals[valid])
            summary[key] = corr

    # Sort by Pearson r
    ranked = sorted(summary.items(), key=lambda x: -x[1].get("pearson_r", 0))

    print(f"\n  {'Method':<30} {'Pearson r':>10} {'sig':>4} {'Spearman ρ':>12} {'n':>6}")
    print(f"  {'-'*66}")
    for name, corr in ranked:
        pr = corr.get("pearson_r", "?")
        sr = corr.get("spearman_r", "?")
        sig = significance_stars(corr.get("pearson_p", 1))
        n = corr.get("n", "?")
        print(f"  {name:<30} {pr:>10} {sig:>4} {sr:>10} {n:>6}")

    results["summary"] = {k: v for k, v in ranked}

    save_json(results, f"{output_dir}/analysis.json")
    return results
