"""Load and preprocess annotations and narrative texts."""
import csv
from dataclasses import dataclass
from typing import List, Optional
import numpy as np


@dataclass
class SentencePair:
    index: int
    sentence1: str
    sentence2: str
    tfidf_score: Optional[float]
    source_balkan: str
    source_trans_saharan: str
    pair_id: str
    theme_label: str
    pair_type: str  # "cross", "intra_balk", "intra_sah"
    marie: Optional[float]
    nelly: Optional[float]
    sakayo: Optional[float]
    veronique: Optional[float]
    expert_consensus: Optional[float]
    # Computed scores (populated by modules)
    computed_scores: dict = None

    def __post_init__(self):
        if self.computed_scores is None:
            self.computed_scores = {}

    @property
    def themes(self) -> List[str]:
        return [t.strip() for t in self.theme_label.split("|") if t.strip()]

    @property
    def has_expert(self) -> bool:
        return self.expert_consensus is not None

    @property
    def has_dual_annotation(self) -> bool:
        return self.marie is not None and self.veronique is not None


def _safe_float(v: str) -> Optional[float]:
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load_pairs(path: str) -> List[SentencePair]:
    """Load sentence pairs from CSV."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pairs.append(SentencePair(
                index=int(row["index"]),
                sentence1=row["sentence1"],
                sentence2=row["sentence2"],
                tfidf_score=_safe_float(row["score"]),
                source_balkan=row["source_balkan"],
                source_trans_saharan=row["source_trans_saharan"],
                pair_id=row["pair_id"],
                theme_label=row["theme_label"],
                pair_type=row["pair_type"],
                marie=_safe_float(row.get("Marie")),
                nelly=_safe_float(row.get("Nelly")),
                sakayo=_safe_float(row.get("Sakayo")),
                veronique=_safe_float(row.get("Véronique")),
                expert_consensus=_safe_float(row.get("expert_consensus")),
            ))
    return pairs


def get_expert_pairs(pairs: List[SentencePair]) -> List[SentencePair]:
    return [p for p in pairs if p.has_expert]


def get_dual_annotated(pairs: List[SentencePair]) -> List[SentencePair]:
    return [p for p in pairs if p.has_dual_annotation]


def pairs_to_arrays(pairs: List[SentencePair], score_key: str):
    """Extract parallel arrays of computed scores and expert consensus."""
    scores, experts = [], []
    for p in pairs:
        if p.has_expert and score_key in p.computed_scores:
            scores.append(p.computed_scores[score_key])
            experts.append(p.expert_consensus)
    return np.array(scores), np.array(experts)
