"""
Module 3: POS-Skeleton & Dependency-Pattern Similarity (★ NOVEL)

Core insight: Migrants from different routes describe parallel experiences using
identical grammatical structures even when vocabulary differs completely.

  Balkan:        "On a pris le bus    pour aller à Belgrade"
  Trans-Saharan: "On a pris le pickup pour aller à Gao"
  POS skeleton:   PRON AUX VERB DET NOUN PREP VERB PREP NOUN

Three features:
  1. POS n-gram Jaccard: overlap of POS n-gram bags between sentence pairs
  2. POS skeleton edit distance: normalized Levenshtein on POS sequences
  3. Dependency-pattern overlap: shared (dep_label, head_pos, child_pos) triples

These capture *narrative structure* — the grammar of lived experience — which
is invisible to lexical methods and orthogonal to semantic embeddings.
"""
import numpy as np
from collections import Counter
from typing import List, Tuple
from .data_loader import SentencePair, get_expert_pairs
from .utils import correlate, save_json


def _load_spacy(model_name: str, fallback: str):
    """Load spaCy model with fallback."""
    import spacy
    try:
        return spacy.load(model_name)
    except OSError:
        print(f"  spaCy model '{model_name}' not found, trying '{fallback}'...")
        try:
            return spacy.load(fallback)
        except OSError:
            print(f"  Downloading '{fallback}'...")
            import subprocess, sys
            subprocess.check_call([sys.executable, "-m", "spacy", "download", fallback])
            return spacy.load(fallback)


# ─── Feature 1: POS n-gram Jaccard ──────────────────────────────────
def pos_ngrams(pos_seq: List[str], n_range: Tuple[int, int] = (2, 5)) -> Counter:
    """Extract bag of POS n-grams from a POS tag sequence."""
    ngrams = Counter()
    for n in range(n_range[0], n_range[1] + 1):
        for i in range(len(pos_seq) - n + 1):
            ngrams[tuple(pos_seq[i:i+n])] += 1
    return ngrams


def pos_ngram_jaccard(ng1: Counter, ng2: Counter) -> float:
    """Weighted Jaccard on POS n-gram bags."""
    if not ng1 or not ng2:
        return 0.0
    inter = sum((ng1 & ng2).values())
    union = sum((ng1 | ng2).values())
    return inter / union if union else 0.0


# ─── Feature 2: POS skeleton edit distance ───────────────────────────
def _levenshtein(s1: List[str], s2: List[str]) -> int:
    """Standard Levenshtein distance on sequences."""
    m, n = len(s1), len(s2)
    if m == 0: return n
    if n == 0: return m
    # Space-optimized DP
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            curr[j] = min(curr[j-1] + 1, prev[j] + 1, prev[j-1] + cost)
        prev = curr
    return prev[n]


def pos_edit_similarity(pos1: List[str], pos2: List[str]) -> float:
    """1 - normalized Levenshtein distance on POS sequences."""
    if not pos1 or not pos2:
        return 0.0
    dist = _levenshtein(pos1, pos2)
    max_len = max(len(pos1), len(pos2))
    return 1.0 - (dist / max_len)


# ─── Feature 3: Dependency-pattern overlap ───────────────────────────
def extract_dep_triples(doc) -> Counter:
    """
    Extract (dep_relation, head_POS, child_POS) triples from spaCy doc.
    These capture structural patterns like:
      (nsubj, VERB, PRON) = "someone does something"
      (obl, VERB, NOUN)   = "going to a place"
      (obj, VERB, NOUN)    = "taking transport"
    """
    triples = Counter()
    for token in doc:
        if token.dep_ not in ("punct", "space", ""):
            triple = (token.dep_, token.head.pos_, token.pos_)
            triples[triple] += 1
    return triples


def dep_triple_jaccard(t1: Counter, t2: Counter) -> float:
    """Weighted Jaccard on dependency triples."""
    if not t1 or not t2:
        return 0.0
    inter = sum((t1 & t2).values())
    union = sum((t1 | t2).values())
    return inter / union if union else 0.0


# ─── Feature 4: Verb-frame overlap (bonus) ───────────────────────────
def extract_verb_frames(doc) -> Counter:
    """
    Extract verb frames: (lemma_verb, set_of_dep_labels_of_children).
    Captures action patterns: "prendre(obj, obl)" = "take something to somewhere"
    """
    frames = Counter()
    for token in doc:
        if token.pos_ == "VERB":
            children_deps = frozenset(c.dep_ for c in token.children if c.dep_ != "punct")
            if children_deps:
                frames[(token.lemma_.lower(), children_deps)] += 1
    return frames


def verb_frame_jaccard(f1: Counter, f2: Counter) -> float:
    if not f1 or not f2:
        return 0.0
    # Match on structure only (ignore lemma for cross-vocabulary matching)
    struct1 = Counter(deps for (_, deps) in f1.elements())
    struct2 = Counter(deps for (_, deps) in f2.elements())
    inter = sum((struct1 & struct2).values())
    union = sum((struct1 | struct2).values())
    return inter / union if union else 0.0


# ─── Combined POS score ──────────────────────────────────────────────
def pos_combined(ngram_j: float, edit_sim: float, dep_j: float, verb_j: float,
                 weights: Tuple[float, ...] = (0.3, 0.3, 0.25, 0.15)) -> float:
    """Weighted combination of all POS-based features."""
    return (weights[0] * ngram_j + weights[1] * edit_sim +
            weights[2] * dep_j + weights[3] * verb_j)


# ─── Main runner ─────────────────────────────────────────────────────
def run(pairs: List[SentencePair], output_dir: str,
        spacy_model: str = "fr_dep_news_trf",
        spacy_fallback: str = "fr_core_news_sm",
        pos_ngram_range: Tuple[int, int] = (2, 5)) -> dict:

    print("\n" + "=" * 60)
    print("POS-Skeleton & Dependency-Pattern Similarity ★")
    print("=" * 60)

    nlp = _load_spacy(spacy_model, spacy_fallback)
    print(f"  Loaded spaCy: {nlp.meta['name']} ({nlp.meta.get('lang', '?')})")

    # Process all sentences
    print("  Parsing sentences (this may take a few minutes)...")
    all_s1 = [p.sentence1 for p in pairs]
    all_s2 = [p.sentence2 for p in pairs]

    # Batch process with spaCy pipe
    docs1 = list(nlp.pipe(all_s1, batch_size=128, n_process=1))
    docs2 = list(nlp.pipe(all_s2, batch_size=128, n_process=1))
    print(f"  Parsed {len(docs1) + len(docs2)} sentences")

    # Compute features for each pair
    print("  Computing POS features...")
    for i, p in enumerate(pairs):
        d1, d2 = docs1[i], docs2[i]

        # POS sequences
        pos1 = [t.pos_ for t in d1 if t.pos_ not in ("PUNCT", "SPACE")]
        pos2 = [t.pos_ for t in d2 if t.pos_ not in ("PUNCT", "SPACE")]

        # Feature 1: POS n-gram Jaccard
        ng1 = pos_ngrams(pos1, pos_ngram_range)
        ng2 = pos_ngrams(pos2, pos_ngram_range)
        p.computed_scores["pos_ngram"] = pos_ngram_jaccard(ng1, ng2)

        # Feature 2: POS skeleton edit similarity
        p.computed_scores["pos_edit"] = pos_edit_similarity(pos1, pos2)

        # Feature 3: Dependency triple Jaccard
        t1 = extract_dep_triples(d1)
        t2 = extract_dep_triples(d2)
        p.computed_scores["dep_triple"] = dep_triple_jaccard(t1, t2)

        # Feature 4: Verb frame Jaccard
        f1 = extract_verb_frames(d1)
        f2 = extract_verb_frames(d2)
        p.computed_scores["verb_frame"] = verb_frame_jaccard(f1, f2)

        # Combined
        p.computed_scores["pos_combined"] = pos_combined(
            p.computed_scores["pos_ngram"],
            p.computed_scores["pos_edit"],
            p.computed_scores["dep_triple"],
            p.computed_scores["verb_frame"],
        )

        if (i + 1) % 5000 == 0:
            print(f"    {i+1}/{len(pairs)} pairs processed")

    # Evaluate against expert consensus
    expert_pairs = get_expert_pairs(pairs)
    expert_vals = np.array([p.expert_consensus for p in expert_pairs])

    results = {}
    feature_names = ["pos_ngram", "pos_edit", "dep_triple", "verb_frame", "pos_combined"]

    print(f"\n  {'Feature':<18} {'Pearson r':>10} {'Spearman ρ':>12}")
    print(f"  {'-'*42}")

    for fname in feature_names:
        scores = np.array([p.computed_scores[fname] for p in expert_pairs])
        results[fname] = correlate(scores, expert_vals)
        pr = results[fname]["pearson_r"]
        sr = results[fname]["spearman_r"]
        marker = " ★" if fname == "pos_combined" else ""
        print(f"  {fname:<18} {pr:>10.4f} {sr:>10.4f}{marker}")

    save_json(results, f"{output_dir}/pos_structural.json")
    return results
