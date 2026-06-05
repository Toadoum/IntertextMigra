"""Centralized configuration for IntertextMigra pipeline."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class Config:
    # ─── Paths ────────────────────────────────────────────────────────
    data_dir: str = "data"
    annotations_file: str = "annotations_20260409_192411.csv"
    balkan_file: str = "french_recits_balkan.txt"
    trans_saharan_file: str = "french_recits_trans_saharan.txt"
    output_dir: str = "results"

    # ─── POS module ───────────────────────────────────────────────────
    spacy_model: str = "fr_dep_news_trf"       # transformer-based (best)
    spacy_fallback: str = "fr_core_news_sm"    # CPU fallback
    pos_ngram_range: tuple = (2, 5)            # POS n-gram sizes
    dep_max_depth: int = 3                     # dependency subtree depth

    # ─── Embedding models ─────────────────────────────────────────────
    embed_models: dict = field(default_factory=lambda: {
        "CamemBERT-STS": "dangvantuan/sentence-camembert-large",
        "multi-MiniLM":  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "LaBSE":         "sentence-transformers/LaBSE",
        "e5-large":      "intfloat/multilingual-e5-large",
    })
    embed_batch_size: int = 64

    # ─── LLM models ──────────────────────────────────────────────────
    llm_models: dict = field(default_factory=lambda: {
        "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
        "Mistral-7B":  "mistralai/Mistral-7B-Instruct-v0.3",
    })
    llm_quantize: str = "4bit"   # "4bit", "8bit", or "none"
    llm_max_tokens: int = 256
    llm_temperature: float = 0.1
    llm_n_sample: Optional[int] = None  # None = all expert pairs (816)
    llm_few_shot_k: int = 3             # few-shot examples

    # ─── Hybrid model ─────────────────────────────────────────────────
    hybrid_cv_folds: int = 5
    hybrid_seed: int = 42

    # ─── General ──────────────────────────────────────────────────────
    seed: int = 42
    device: str = "auto"  # "auto", "cuda", "cpu"
    verbose: bool = True

    @property
    def annotations_path(self) -> Path:
        return Path(self.data_dir) / self.annotations_file

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
