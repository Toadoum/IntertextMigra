"""
Module 6: Hybrid Model — Combine all feature types to predict expert scores.

Features fed into a lightweight regressor (Ridge/SVR with cross-validation):
  - Lexical: TF-IDF cos, Jaccard, ROUGE-1, BM25, theme-lexicon, char-3gram
  - POS:     pos_ngram, pos_edit, dep_triple, verb_frame
  - Embedding: CamemBERT-STS, LaBSE, etc. (if available)
  - LLM:     zero-shot / few-shot / CoT scores (if available)

This module also runs an ablation study to show each component's contribution.
"""
import numpy as np
from collections import defaultdict
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy.stats import pearsonr, spearmanr
from typing import Dict, List, Tuple
from .data_loader import SentencePair, get_expert_pairs
from .utils import correlate, save_json


# Feature groups for ablation
FEATURE_GROUPS = {
    "lexical":   ["tfidf_cos", "jaccard", "char3gram", "rouge1", "overlap", "bm25", "theme_lexicon"],
    "pos":       ["pos_ngram", "pos_edit", "dep_triple", "verb_frame"],
    "embedding": [],  # populated dynamically
    "llm":       [],  # populated dynamically
}


def _collect_features(pairs: List[SentencePair]) -> Tuple[List[str], np.ndarray]:
    """Collect all available computed scores into a feature matrix."""
    # Find which features are available across all expert pairs
    expert = get_expert_pairs(pairs)
    all_keys = set()
    for p in expert:
        all_keys.update(p.computed_scores.keys())

    # Keep only features present in >90% of expert pairs
    feature_names = []
    for key in sorted(all_keys):
        coverage = sum(1 for p in expert if key in p.computed_scores) / len(expert)
        if coverage > 0.9:
            feature_names.append(key)

    # Build matrix
    X = np.zeros((len(expert), len(feature_names)))
    y = np.array([p.expert_consensus for p in expert])

    for j, fname in enumerate(feature_names):
        for i, p in enumerate(expert):
            X[i, j] = p.computed_scores.get(fname, 0.0)

    return feature_names, X, y, expert


def _cross_val_evaluate(X: np.ndarray, y: np.ndarray, n_folds: int = 5,
                         seed: int = 42) -> Dict:
    """K-fold cross-validation with Ridge regression."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    all_pred, all_true = [], []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        all_pred.extend(pred.tolist())
        all_true.extend(y_test.tolist())

    pred_arr = np.array(all_pred)
    true_arr = np.array(all_true)

    pr, pp = pearsonr(pred_arr, true_arr)
    sr, sp = spearmanr(pred_arr, true_arr)
    mae = np.mean(np.abs(pred_arr - true_arr))

    return {
        "pearson_r": round(pr, 4), "pearson_p": float(pp),
        "spearman_r": round(sr, 4), "spearman_p": float(sp),
        "mae": round(mae, 4),
        "n": len(true_arr),
    }


def run(pairs: List[SentencePair], output_dir: str,
        n_folds: int = 5, seed: int = 42) -> dict:

    print("\n" + "=" * 60)
    print("Hybrid Model + Ablation Study")
    print("=" * 60)

    feature_names, X, y, expert_pairs = _collect_features(pairs)
    print(f"  Features available: {len(feature_names)}")
    print(f"  Expert pairs: {len(expert_pairs)}")
    print(f"  Features: {feature_names}")

    results = {}

    # ─── Full model ──────────────────────────────────────────────────
    print(f"\n  Full model ({len(feature_names)} features, {n_folds}-fold CV):")
    full_result = _cross_val_evaluate(X, y, n_folds, seed)
    results["full"] = {**full_result, "features": feature_names}
    print(f"    Pearson r={full_result['pearson_r']}, "
          f"Spearman ρ={full_result['spearman_r']}, MAE={full_result['mae']}")

    # ─── Classify features into groups ───────────────────────────────
    emb_feats = [f for f in feature_names if f.startswith("emb_")]
    llm_feats = [f for f in feature_names if f.startswith("llm_")]
    groups = {
        "lexical":   [f for f in FEATURE_GROUPS["lexical"] if f in feature_names],
        "pos":       [f for f in FEATURE_GROUPS["pos"] if f in feature_names],
        "embedding": emb_feats,
        "llm":       llm_feats,
    }
    # Remove empty groups
    groups = {k: v for k, v in groups.items() if v}

    # ─── Ablation: each group alone ──────────────────────────────────
    print(f"\n  Ablation — each feature group alone:")
    ablation_alone = {}
    for gname, gfeats in groups.items():
        idx = [feature_names.index(f) for f in gfeats if f in feature_names]
        if idx:
            X_sub = X[:, idx]
            res = _cross_val_evaluate(X_sub, y, n_folds, seed)
            ablation_alone[gname] = {**res, "features": gfeats}
            print(f"    {gname:>12} ({len(gfeats)} feats): "
                  f"r={res['pearson_r']}, ρ={res['spearman_r']}")
    results["ablation_alone"] = ablation_alone

    # ─── Ablation: leave-one-group-out ───────────────────────────────
    print(f"\n  Ablation — leave-one-group-out (Δ from full model):")
    ablation_logo = {}
    for gname, gfeats in groups.items():
        remaining = [f for f in feature_names if f not in gfeats]
        idx = [feature_names.index(f) for f in remaining]
        if idx:
            X_sub = X[:, idx]
            res = _cross_val_evaluate(X_sub, y, n_folds, seed)
            delta = full_result["pearson_r"] - res["pearson_r"]
            ablation_logo[gname] = {**res, "delta_r": round(delta, 4)}
            print(f"    w/o {gname:>12}: r={res['pearson_r']} "
                  f"(Δ={delta:+.4f})")
    results["ablation_leave_out"] = ablation_logo

    # ─── Feature importance (Ridge coefficients) ─────────────────────
    print(f"\n  Feature importance (Ridge coefficients, full data):")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    ridge = Ridge(alpha=1.0).fit(X_scaled, y)
    importance = sorted(zip(feature_names, ridge.coef_), key=lambda x: -abs(x[1]))
    for fname, coef in importance:
        print(f"    {fname:<25} β={coef:+.4f}")
    results["feature_importance"] = {f: round(float(c), 4) for f, c in importance}

    save_json(results, f"{output_dir}/hybrid.json")
    return results
