# IntertextMigra

**Detecting Experiential Intertextuality Across Migration Routes: Beyond Surface Similarity in French Narratives**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![SIGDIAL 2026](https://img.shields.io/badge/SIGDIAL-2026-orange.svg)](https://www.sigdial.org/)

> Toadoum Sari, Robin, Sais, Petit, Veniard, Jabbour & Delorme — **SIGDIAL 2026**

## Overview

IntertextMigra detects *experiential intertextuality* — when two sentences from different migration routes describe parallel lived experiences, even with no shared vocabulary.

**Key Results** (816 expert-annotated pairs, noise ceiling *r*=0.662):

| Method | Pearson *r* | % Ceiling |
|---|---|---|
| Qwen2.5-7B zero-shot | 0.375 | 56.6% |
| Hybrid Ridge (31 features) | 0.454 | 68.6% |

**Key Findings**: LLMs outperform embeddings; few-shot hurts Qwen but helps Mistral (+144%); departure experiences are most universal; domain lexicon (130 terms) rivals neural models.

## Installation

```bash
git clone https://github.com/Toadoum/IntertextMigra.git
cd IntertextMigra
pip install -e ".[dev]"
python3 -m spacy download fr_core_news_sm
```

## Quick Start

```bash
# Full pipeline
python3 -m intertextmigra --config configs/default.yaml

# CPU-only (no LLMs)
python3 -m intertextmigra --modules iaa lexical pos context hybrid analysis --no-gpu

# Specific modules
python3 -m intertextmigra --modules llm --config configs/cluster_offline.yaml
```

## Project Structure

```
IntertextMigra/
├── intertextmigra/
│   ├── config.py          # Configuration (dataclass + YAML)
│   ├── data_loader.py     # Load narratives + pairs
│   ├── agreement.py       # Inter-annotator agreement
│   ├── lexical.py         # 7 lexical baselines
│   ├── pos_structural.py  # 4 POS-structural features
│   ├── context.py         # 5 context-aware features ★
│   ├── embeddings.py      # 4 sentence embedding models
│   ├── llm_scoring.py     # 2 LLMs × 3 prompting strategies
│   ├── hybrid.py          # Ridge + GroupKFold + ablation
│   ├── analysis.py        # Theme + trajectory analysis
│   ├── pipeline.py        # Orchestrator
│   └── utils.py           # Correlation, I/O, statistics
├── configs/               # YAML (default, cluster_offline)
├── scripts/               # download_models.sh, run_cluster.sh
├── tests/                 # Smoke tests
├── data/
│   ├── samples/           # Anonymized synthetic examples
│   └── README.md          # Format specification
├── pyproject.toml
└── README.md
```

## Method Families

| Family | Methods | Scores |
|---|---|---|
| **Lexical** | TF-IDF, Jaccard, ROUGE-1, BM25, char-3gram, overlap, theme-lexicon | 7 |
| **POS-Structural** | POS n-gram Jaccard, edit distance, dep triples, verb frames | 4 |
| **Context-Aware** ★ | Position similarity, phase match, theme density (avg/sim), window overlap | 5 |
| **Embeddings** | CamemBERT-STS, MiniLM, LaBSE, e5-large | 4 |
| **LLM Scoring** | Qwen2.5-7B + Mistral-7B × {zero-shot, few-shot, CoT} | 6 |
| **Hybrid** | Ridge regression (31 features, narrative-grouped CV) | upper-bound |

## Data

**Not distributed** (sensitive: minors at transit points). See `data/samples/` for format. Access via ANR HYCI ethical review.

## Offline / Cluster

```bash
bash scripts/download_models.sh          # on internet machine
rsync -avz models/ cluster:/path/models/ # transfer
sbatch scripts/run_cluster.sh            # on cluster
```

## Citation

```bibtex
@inproceedings{toadoum2026intertextmigra,
  title={Detecting Experiential Intertextuality Across Migration Routes:
         Beyond Surface Similarity in French Narratives},
  author={Toadoum Sari, Sakayo and Robin, Nelly and Sais, Lakhdar
          and Petit, V{\'e}ronique and Veniard, Marie
          and Jabbour, Said and Delorme, Fabien},
  booktitle={Proceedings of SIGDIAL},
  year={2026}
}
```

## License

Apache 2.0. Data is **not** covered — subject to ethical review.

## Acknowledgements

ANR HYCI Project (ANR-22-CE55-0010), Hauts-de-France region.
