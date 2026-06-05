"""Module 2: Lexical similarity baselines (no GPU needed)."""
import re
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List
from .data_loader import SentencePair, get_expert_pairs, pairs_to_arrays
from .utils import correlate, save_json


def _tokenize(text: str) -> List[str]:
    return re.findall(r'\b\w+\b', text.lower())


def _char_ngrams(text: str, n: int = 3) -> List[str]:
    t = text.lower()
    return [t[i:i+n] for i in range(len(t) - n + 1)]


# ─── Theme lexicon (migration-specific) ──────────────────────────────
THEME_LEXICON = {
    "violence":     {"police", "frappé", "frapper", "battu", "arrêté", "contrôle",
                     "commissariat", "prison", "menottes", "coup", "refoulement", "rafle",
                     "tapé", "giflé", "matraque", "gardien", "fouillé"},
    "passeur":      {"passeur", "passeurs", "démarcheur", "coxer", "coxeur",
                     "payé", "argent", "euros", "fcfa", "payer", "connexion"},
    "transport":    {"bus", "camion", "pickup", "bateau", "avion", "voiture", "train",
                     "pied", "4x4", "autobus", "autocar", "minibus", "pirogue", "marche"},
    "famille":      {"père", "mère", "frère", "sœur", "famille", "parent", "parents",
                     "oncle", "cousin", "ami", "amis", "frangin", "tonton", "maman", "papa"},
    "danger":       {"mort", "mourir", "danger", "dangereux", "noyé", "désert", "mer",
                     "forêt", "faim", "soif", "peur", "tué", "cadavre", "naufrage"},
    "travail":      {"travail", "travailler", "travaillé", "construction", "chantier",
                     "payé", "ouvrier", "business", "récolte", "cultiver"},
    "document":     {"passeport", "papier", "papiers", "visa", "carte", "document",
                     "empreintes", "identité", "laissez-passer", "titre"},
    "hébergement":  {"maison", "chambre", "hôtel", "foyer", "camp", "tente",
                     "hébergé", "dormir", "resté", "ghetto", "squat"},
}


def jaccard(s1: str, s2: str) -> float:
    t1, t2 = set(_tokenize(s1)), set(_tokenize(s2))
    if not t1 or not t2: return 0.0
    return len(t1 & t2) / len(t1 | t2)


def char_ngram_sim(s1: str, s2: str, n: int = 3) -> float:
    g1, g2 = Counter(_char_ngrams(s1, n)), Counter(_char_ngrams(s2, n))
    if not g1 or not g2: return 0.0
    inter = sum((g1 & g2).values())
    union = sum((g1 | g2).values())
    return inter / union if union else 0.0


def rouge1_f(s1: str, s2: str) -> float:
    t1, t2 = Counter(_tokenize(s1)), Counter(_tokenize(s2))
    if not t1 or not t2: return 0.0
    overlap = sum((t1 & t2).values())
    p = overlap / sum(t1.values())
    r = overlap / sum(t2.values())
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def overlap_coeff(s1: str, s2: str) -> float:
    t1, t2 = set(_tokenize(s1)), set(_tokenize(s2))
    if not t1 or not t2: return 0.0
    return len(t1 & t2) / min(len(t1), len(t2))


def bm25_sim(s1: str, s2: str, k1: float = 1.5, b: float = 0.75, avg_dl: float = 25) -> float:
    t1 = _tokenize(s1)
    t2_set = set(_tokenize(s2))
    dl = len(t1)
    tf = Counter(t1)
    score = sum((tf.get(w, 0) * (k1 + 1)) / (tf.get(w, 0) + k1 * (1 - b + b * dl / avg_dl))
                for w in t2_set)
    return score / (len(t2_set) + 1)


def theme_overlap(s1: str, s2: str) -> float:
    t1, t2 = set(_tokenize(s1)), set(_tokenize(s2))
    shared = sum(1 for words in THEME_LEXICON.values() if (t1 & words) and (t2 & words))
    return shared / len(THEME_LEXICON)


# ─── TF-IDF cosine (corpus-level) ───────────────────────────────────
def _tfidf_cosine_all(pairs: List[SentencePair]) -> np.ndarray:
    s1 = [p.sentence1 for p in pairs]
    s2 = [p.sentence2 for p in pairs]
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
    vec.fit(s1 + s2)
    v1, v2 = vec.transform(s1), vec.transform(s2)
    return np.array([cosine_similarity(v1[i], v2[i])[0, 0] for i in range(len(pairs))])


METHODS = {
    "tfidf_cos":    None,  # handled separately (corpus-level)
    "jaccard":      jaccard,
    "char3gram":    char_ngram_sim,
    "rouge1":       rouge1_f,
    "overlap":      overlap_coeff,
    "bm25":         bm25_sim,
    "theme_lexicon": theme_overlap,
}


def run(pairs: List[SentencePair], output_dir: str) -> dict:
    print("\n" + "=" * 60)
    print("Lexical Baselines")
    print("=" * 60)

    expert_pairs = get_expert_pairs(pairs)
    expert_vals = np.array([p.expert_consensus for p in expert_pairs])

    results = {}

    # TF-IDF cosine (corpus-level)
    print("  Computing TF-IDF cosine...")
    tfidf_scores = _tfidf_cosine_all(pairs)
    for i, p in enumerate(pairs):
        p.computed_scores["tfidf_cos"] = float(tfidf_scores[i])
    _, expert_tfidf = pairs_to_arrays(expert_pairs, "tfidf_cos")
    # Re-extract since pairs updated
    tfidf_expert = np.array([p.computed_scores["tfidf_cos"] for p in expert_pairs])
    results["tfidf_cos"] = correlate(tfidf_expert, expert_vals)
    print(f"  tfidf_cos: r={results['tfidf_cos']['pearson_r']}")

    # Original TF-IDF score from dataset
    orig = np.array([p.tfidf_score if p.tfidf_score is not None else 0.0 for p in expert_pairs])
    results["tfidf_orig"] = correlate(orig, expert_vals)
    print(f"  tfidf_orig: r={results['tfidf_orig']['pearson_r']}")

    # Pairwise methods
    for name, func in METHODS.items():
        if func is None:
            continue
        print(f"  Computing {name}...")
        for p in pairs:
            p.computed_scores[name] = func(p.sentence1, p.sentence2)
        scores = np.array([p.computed_scores[name] for p in expert_pairs])
        results[name] = correlate(scores, expert_vals)
        print(f"  {name}: r={results[name]['pearson_r']}")

    save_json(results, f"{output_dir}/lexical.json")
    return results
