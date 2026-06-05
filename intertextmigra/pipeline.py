#!/usr/bin/env python3
"""
IntertextMigra — Full Pipeline Orchestrator

Usage:
  python src/run_all.py                                    # all modules, default config
  python src/run_all.py --config configs/quick_test.yaml   # quick test
  python src/run_all.py --modules iaa lexical pos          # specific modules
  python src/run_all.py --modules llm --llm-sample 100     # LLM on 100 pairs
"""
import argparse
import os
import sys
import time
import json

# Add parent dir to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .config import Config
from .data_loader import load_pairs
from . import agreement, lexical, pos_structural, embeddings, llm_scoring, hybrid, analysis


ALL_MODULES = ["iaa", "lexical", "pos", "embeddings", "llm", "hybrid", "analysis"]


def main():
    parser = argparse.ArgumentParser(description="IntertextMigra Pipeline")
    parser.add_argument("--config", default=None, help="YAML config file")
    parser.add_argument("--modules", nargs="+", default=ALL_MODULES,
                        choices=ALL_MODULES, help="Which modules to run")
    parser.add_argument("--llm-sample", type=int, default=None,
                        help="Override: number of pairs for LLM scoring")
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU")
    args = parser.parse_args()

    # Load config
    if args.config:
        cfg = Config.from_yaml(args.config)
    else:
        cfg = Config()

    if args.llm_sample:
        cfg.llm_n_sample = args.llm_sample
    if args.no_gpu:
        cfg.device = "cpu"

    os.makedirs(cfg.output_dir, exist_ok=True)

    print("=" * 64)
    print("  IntertextMigra — SIGDIAL 2026 Experiment Pipeline")
    print(f"  Modules: {args.modules}")
    print(f"  Output:  {cfg.output_dir}")
    print("=" * 64)

    # Load data
    print(f"\nLoading data from {cfg.annotations_path}...")
    pairs = load_pairs(str(cfg.annotations_path))
    print(f"  Total pairs: {len(pairs)}")
    print(f"  Expert-annotated: {sum(1 for p in pairs if p.has_expert)}")
    print(f"  Dual-annotated: {sum(1 for p in pairs if p.has_dual_annotation)}")

    all_results = {}
    t0 = time.time()

    # ─── Module 1: IAA ───────────────────────────────────────────────
    if "iaa" in args.modules:
        all_results["iaa"] = agreement.run(pairs, cfg.output_dir)

    # ─── Module 2: Lexical ───────────────────────────────────────────
    if "lexical" in args.modules:
        all_results["lexical"] = lexical.run(pairs, cfg.output_dir)

    # ─── Module 3: POS ───────────────────────────────────────────────
    if "pos" in args.modules:
        all_results["pos"] = pos_structural.run(
            pairs, cfg.output_dir,
            spacy_model=cfg.spacy_model,
            spacy_fallback=cfg.spacy_fallback,
            pos_ngram_range=cfg.pos_ngram_range,
        )

    # ─── Module 4: Embeddings ────────────────────────────────────────
    if "embeddings" in args.modules:
        all_results["embeddings"] = embeddings.run(
            pairs, cfg.output_dir,
            models=cfg.embed_models,
            batch_size=cfg.embed_batch_size,
            device=cfg.device,
        )

    # ─── Module 5: LLM ──────────────────────────────────────────────
    if "llm" in args.modules:
        all_results["llm"] = llm_scoring.run(
            pairs, cfg.output_dir,
            models=cfg.llm_models,
            quantize=cfg.llm_quantize,
            n_sample=cfg.llm_n_sample,
            few_shot_k=cfg.llm_few_shot_k,
            max_tokens=cfg.llm_max_tokens,
            temperature=cfg.llm_temperature,
        )

    # ─── Module 6: Hybrid ────────────────────────────────────────────
    if "hybrid" in args.modules:
        all_results["hybrid"] = hybrid.run(
            pairs, cfg.output_dir,
            n_folds=cfg.hybrid_cv_folds,
            seed=cfg.hybrid_seed,
        )

    # ─── Module 7: Analysis ──────────────────────────────────────────
    if "analysis" in args.modules:
        all_results["analysis"] = analysis.run(pairs, cfg.output_dir)

    # ─── Done ────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'=' * 64}")
    print(f"  PIPELINE COMPLETE in {elapsed:.0f}s")
    print(f"  Results: {cfg.output_dir}/")
    print(f"{'=' * 64}")

    # Save combined results
    with open(f"{cfg.output_dir}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)


if __name__ == "__main__":
    main()
