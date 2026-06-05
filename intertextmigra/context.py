"""
Module 3b: Context-Aware Narrative Features (★ NOVEL)

Since each sentence pair originates from specific narratives, we exploit
the source context to build features invisible to sentence-level methods:

1. **Position similarity**: Do both sentences occur at similar points in
   their respective journeys? (early=departure, middle=transit, late=arrival)

2. **Context-window overlap**: Do the surrounding sentences in each narrative
   share vocabulary? (captures local thematic coherence)

3. **Narrative POS profile similarity**: Do the two source narrators use
   similar grammatical structures overall? (captures narrative style)

4. **Context theme density**: How theme-rich is the local context around
   each sentence? Pairs from dense thematic regions may show higher
   intertextuality.
"""
import re
import numpy as np
from collections import Counter
from typing import Dict, List, Optional, Tuple
from .data_loader import SentencePair, Narrative, get_expert_pairs
from .utils import correlate, save_json


def _tokenize(text: str) -> List[str]:
    return re.findall(r'\b\w+\b', text.lower())


# Theme lexicon (reused from lexical module)
THEME_WORDS = {
    "police", "frappé", "frapper", "battu", "arrêté", "contrôle", "commissariat",
    "prison", "passeur", "passeurs", "démarcheur", "payé", "argent", "euros",
    "bus", "camion", "pickup", "bateau", "avion", "voiture", "train", "pied",
    "père", "mère", "frère", "sœur", "famille", "parent", "oncle", "cousin",
    "mort", "mourir", "danger", "dangereux", "noyé", "désert", "mer", "forêt",
    "travail", "travailler", "construction", "passeport", "papier", "visa",
    "maison", "chambre", "hôtel", "foyer", "camp", "tente", "hébergé", "dormir",
    "faim", "soif", "peur", "nuit", "marché", "frontière", "refoulement",
}


def _locate_sentence(sentence: str, narrative_text: str) -> Optional[int]:
    """Find character offset of sentence in narrative. Returns None if not found."""
    # Try first 40 chars as anchor (handles minor punctuation diffs)
    anchor = sentence[:40].strip()
    pos = narrative_text.find(anchor)
    if pos >= 0:
        return pos
    # Fallback: try first 25 chars
    anchor = sentence[:25].strip()
    pos = narrative_text.find(anchor)
    return pos if pos >= 0 else None


def _get_context_window(narrative_text: str, char_pos: int,
                         window_chars: int = 500) -> str:
    """Extract text window around sentence position."""
    start = max(0, char_pos - window_chars)
    end = min(len(narrative_text), char_pos + window_chars)
    return narrative_text[start:end]


def _split_narrative_sentences(text: str) -> List[str]:
    """Split narrative into rough sentences."""
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 5]


# ═══════════════════════════════════════════════════════════════════
# Feature 1: Position similarity
# ═══════════════════════════════════════════════════════════════════
def position_similarity(pos1: float, pos2: float) -> float:
    """1 - |pos1 - pos2|. Both positions normalized to [0, 1]."""
    return 1.0 - abs(pos1 - pos2)


# ═══════════════════════════════════════════════════════════════════
# Feature 2: Context-window lexical overlap
# ═══════════════════════════════════════════════════════════════════
def context_overlap(ctx1: str, ctx2: str) -> float:
    """Jaccard overlap of word sets in the context windows."""
    t1 = set(_tokenize(ctx1))
    t2 = set(_tokenize(ctx2))
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


# ═══════════════════════════════════════════════════════════════════
# Feature 3: Context theme density similarity
# ═══════════════════════════════════════════════════════════════════
def theme_density(text: str) -> float:
    """Fraction of words in text that are theme words."""
    words = _tokenize(text)
    if not words:
        return 0.0
    return sum(1 for w in words if w in THEME_WORDS) / len(words)


def theme_density_similarity(d1: float, d2: float) -> float:
    """1 - |d1 - d2|. Similar theme density → similar experiential richness."""
    return 1.0 - abs(d1 - d2)


# ═══════════════════════════════════════════════════════════════════
# Feature 4: Narrative-level POS profile similarity
# ═══════════════════════════════════════════════════════════════════
def _pos_distribution(text: str, nlp=None) -> Optional[Counter]:
    """Compute POS tag distribution of a text."""
    if nlp is None:
        return None
    doc = nlp(text[:5000])  # cap length for speed
    return Counter(t.pos_ for t in doc if t.pos_ not in ("PUNCT", "SPACE"))


def pos_profile_cosine(dist1: Counter, dist2: Counter) -> float:
    """Cosine similarity between two POS distributions."""
    if not dist1 or not dist2:
        return 0.0
    all_tags = set(dist1) | set(dist2)
    v1 = np.array([dist1.get(t, 0) for t in all_tags], dtype=float)
    v2 = np.array([dist2.get(t, 0) for t in all_tags], dtype=float)
    # Normalize
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


# ═══════════════════════════════════════════════════════════════════
# Feature 5: Journey phase match (binned position)
# ═══════════════════════════════════════════════════════════════════
def _phase(pos: float) -> str:
    """Categorize narrative position into journey phase."""
    if pos < 0.25:
        return "departure"
    elif pos < 0.50:
        return "early_transit"
    elif pos < 0.75:
        return "late_transit"
    return "arrival"


def phase_match(pos1: float, pos2: float) -> float:
    """1.0 if same phase, 0.5 if adjacent, 0.0 otherwise."""
    phases = ["departure", "early_transit", "late_transit", "arrival"]
    p1 = phases.index(_phase(pos1))
    p2 = phases.index(_phase(pos2))
    diff = abs(p1 - p2)
    if diff == 0: return 1.0
    if diff == 1: return 0.5
    return 0.0


# ═══════════════════════════════════════════════════════════════════
# Main runner
# ═══════════════════════════════════════════════════════════════════
def run(pairs: List[SentencePair], output_dir: str,
        narrative_lookup: Dict[str, 'Narrative'],
        use_spacy_pos_profile: bool = False,
        spacy_model: str = "fr_core_news_sm") -> dict:

    print("\n" + "=" * 60)
    print("Context-Aware Narrative Features ★")
    print("=" * 60)

    # Precompute narrative POS profiles if requested
    nlp = None
    narrative_pos_cache = {}
    if use_spacy_pos_profile:
        try:
            import spacy
            nlp = spacy.load(spacy_model)
            print(f"  Computing POS profiles for {len(set(narrative_lookup.values()))} narratives...")
            for n in set(narrative_lookup.values()):
                narrative_pos_cache[n.recit_id] = _pos_distribution(n.text, nlp)
        except Exception as e:
            print(f"  WARNING: spaCy POS profiles disabled: {e}")
            nlp = None

    # Process each pair
    n_located = 0
    n_failed = 0

    for i, p in enumerate(pairs):
        # Locate sentence1 in its source narrative
        m1 = re.search(r'recit_(\S+)', p.source_balkan)
        m2 = re.search(r'recit_(\S+)', p.source_trans_saharan)

        n1 = narrative_lookup.get(m1.group(1)) if m1 else None
        n2 = narrative_lookup.get(m2.group(1)) if m2 else None

        pos1 = pos2 = None
        ctx1 = ctx2 = ""

        if n1:
            offset = _locate_sentence(p.sentence1, n1.text)
            if offset is not None:
                pos1 = offset / max(len(n1.text), 1)
                ctx1 = _get_context_window(n1.text, offset)

        if n2:
            offset = _locate_sentence(p.sentence2, n2.text)
            if offset is not None:
                pos2 = offset / max(len(n2.text), 1)
                ctx2 = _get_context_window(n2.text, offset)

        if pos1 is not None and pos2 is not None:
            n_located += 1

            # Feature 1: Position similarity
            p.computed_scores["ctx_position_sim"] = position_similarity(pos1, pos2)

            # Feature 2: Context-window overlap
            p.computed_scores["ctx_window_overlap"] = context_overlap(ctx1, ctx2)

            # Feature 3: Theme density similarity
            td1 = theme_density(ctx1)
            td2 = theme_density(ctx2)
            p.computed_scores["ctx_theme_density_sim"] = theme_density_similarity(td1, td2)
            p.computed_scores["ctx_theme_density_avg"] = (td1 + td2) / 2

            # Feature 4: Journey phase match
            p.computed_scores["ctx_phase_match"] = phase_match(pos1, pos2)

            # Feature 5: Narrative POS profile similarity (if available)
            if nlp and n1 and n2:
                d1 = narrative_pos_cache.get(n1.recit_id)
                d2 = narrative_pos_cache.get(n2.recit_id)
                if d1 and d2:
                    p.computed_scores["ctx_pos_profile_sim"] = pos_profile_cosine(d1, d2)

            # Store raw positions for analysis
            p.computed_scores["_pos1"] = pos1
            p.computed_scores["_pos2"] = pos2
        else:
            n_failed += 1

        if (i + 1) % 5000 == 0:
            print(f"    {i+1}/{len(pairs)} pairs processed")

    print(f"  Located: {n_located}/{n_located + n_failed} pairs "
          f"({n_located/(n_located+n_failed)*100:.1f}%)")

    # Evaluate against expert consensus
    expert_pairs = get_expert_pairs(pairs)
    expert_vals = np.array([p.expert_consensus for p in expert_pairs])

    results = {}
    feature_names = ["ctx_position_sim", "ctx_window_overlap",
                     "ctx_theme_density_sim", "ctx_theme_density_avg",
                     "ctx_phase_match"]
    if use_spacy_pos_profile:
        feature_names.append("ctx_pos_profile_sim")

    print(f"\n  {'Feature':<28} {'Pearson r':>10} {'Spearman ρ':>12}")
    print(f"  {'-'*52}")

    for fname in feature_names:
        scores = np.array([p.computed_scores.get(fname, np.nan) for p in expert_pairs])
        valid = ~np.isnan(scores)
        if valid.sum() >= 20:
            corr = correlate(scores[valid], expert_vals[valid])
            results[fname] = corr
            pr = corr["pearson_r"]
            sr = corr["spearman_r"]
            print(f"  {fname:<28} {pr:>10.4f} {sr:>10.4f}")

    # Bonus: position-stratified analysis
    print(f"\n  ── Expert scores by journey phase pair ──")
    phase_expert = {}
    for p in expert_pairs:
        p1 = p.computed_scores.get("_pos1")
        p2 = p.computed_scores.get("_pos2")
        if p1 is not None and p2 is not None:
            key = f"{_phase(p1)}×{_phase(p2)}"
            if key not in phase_expert:
                phase_expert[key] = []
            phase_expert[key].append(p.expert_consensus)

    for key, vals in sorted(phase_expert.items(), key=lambda x: -np.mean(x[1])):
        if len(vals) >= 5:
            print(f"    {key:<35} n={len(vals):>4}  μ={np.mean(vals):.4f}")

    results["phase_analysis"] = {
        k: {"n": len(v), "mean": round(np.mean(v), 4)}
        for k, v in phase_expert.items() if len(v) >= 5
    }

    save_json(results, f"{output_dir}/context.json")
    return results
