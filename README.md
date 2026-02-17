# Learning-Augmented MAX-CUT Streaming

Three learning-augmented streaming algorithms for approximating MAX-CUT:

1. **SAHO** (Sparsity-Adaptive Hierarchical Oracle) — Two-tier ML architecture with separate hub/peripheral models
2. **ARSP** (Adversarial-Robust Stream Processing) — Confidence ensemble with dynamic thresholding
3. **TCAO** (Temporal Community-Aware Oracle) — Community-prior-augmented predictions

## Quick Start

```bash
pip install -r requirements.txt
cd src
python experiments.py
```

Runs all 4 experiments, saves CSVs to `results/` and figures to `results/figures/`.

## Datasets

| Dataset | Vertices | Edges | Type |
|---------|----------|-------|------|
| **Enron-maildir** | 7,254 | 13,361 | Communication stream |
| **Ottawa Road** | 8,334 | 5,578 | Spatial grid graph |

**Enron-maildir Stream**: A highly sparse real-world communication stream with an extreme heavy-tailed power-law degree distribution, an exceptionally high duplicate-edge ratio (97.0%), and strong temporal edge burstiness. Provides a strenuous stress test for sparsity-adaptive inference, adversarial stream robustness, and temporal adaptation under realistic communication dynamics.

**Ottawa Road Network**: A completely static spatial grid graph. Spatial road networks naturally map to planar or near-planar topologies characterized by strictly bounded maximum degrees. Serves as a rigorous mathematical control variable against the heavy-tailed Enron-maildir stream — the empirical degree sequence confirms the absence of scale-free behavior and dense hub structures, ensuring hierarchical routing mechanisms do not induce false-positive regressions on uniform bounded-degree graphs.

All reported metrics are **Cut Fractions** (cut_edges / total_edges), avoiding reliance on computationally intractable optimal (OPT) denominators.

Dataset paths are configured in `src/data_loader.py`. By default they use relative paths:

```
Dataset/Enron/maildir/       # Enron email corpus (maildir format)
Dataset/web-Google.txt       # SNAP web-Google edge list
Ottawa-Dataset/              # Folders 1-20 with road tile images
```

## Experimental Results

### Experiment 4: All Methods Comparison — Cut Fraction

| Dataset | Greedy | Random | Uniform | SAHO | ARSP | TCAO |
|---------|--------|--------|---------|------|------|------|
| **Enron** | 0.769 | 0.492 | 0.752 | 0.769 | 0.762 | 0.764 |
| **Ottawa** | 1.000 | 0.493 | 1.000 | 1.000 | 0.999 | 1.000 |

Metric: **Cut Fraction** = cut_edges / total_edges (not approximation ratio ALG/OPT).

### Key Findings

- **SAHO** outperforms Uniform Oracle by 2–3% on Enron (Exp 1)
- **ARSP** maintains stable performance under adversarial reordering up to β=0.5 (Exp 2)
- **TCAO** performs comparably to SAHO on temporal slices (Exp 3)
- Ottawa road graph is near-bipartite → all methods achieve ~1.0

## Experimental Setup

| Spec | Detail |
|------|--------|
| **CPU** | Apple M2 (8-core) |
| **RAM** | 8 GB |
| **GPU** | None (CPU-only) |
| **OS** | macOS (Apple Silicon, ARM64) |
| **Python** | 3.11 (Anaconda) |
| **NumPy** | 1.24.3 |
| **Pandas** | 2.2.2 |
| **SciPy** | 1.11.1 |
| **scikit-learn** | 1.5.1 |
| **Matplotlib** | 3.7.2 |
| **Seaborn** | 0.12.2 |

All ML oracles use scikit-learn classifiers (no deep learning):
- **SAHO**: `GradientBoostingClassifier` (hub) + `LogisticRegression` (peripheral)
- **ARSP**: Ensemble of `LogisticRegression` + `GradientBoostingClassifier` + `MLPClassifier` with architecture (32, 16), totaling 793 trainable parameters
- **TCAO**: `LogisticRegression` + `KMeans` clustering

**Time Complexity**: Per-edge inference is O(1) — `LogisticRegression` requires O(d) time where d is fixed feature dimension; `GradientBoostingClassifier` requires O(T·D) where T is number of trees and D is max depth, both fixed hyperparameters.

**Reproducibility**: All experiments use fixed random seeds. Repeated runs produce identical results.

## Project Structure

```
├── src/
│   ├── sketch.py              # Streaming sketches (degree, L2, triangle)
│   ├── data_loader.py         # Dataset loaders (Enron, Google, Ottawa)
│   ├── baselines.py           # Greedy, Random, Uniform Oracle
│   ├── saho_oracle.py         # SAHO: sparsity-adaptive dual-model oracle
│   ├── saho_streamer.py       # SAHO streaming wrapper
│   ├── arsp_streaming.py      # ARSP: adversarial-robust streamer
│   ├── tcao_oracle.py         # TCAO: temporal community-aware oracle
│   ├── experiments.py         # Experiment runner (all 4 experiments)
│   └── run_ottawa.py          # Ottawa-only experiment runner
├── results/
│   ├── figures/               # Publication plots (PNG + PDF)
│   ├── exp[1-4]_*.csv         # Enron+Ottawa results
│   ├── ottawa_exp[1-4]_*.csv  # Ottawa-only results
│   └── experimental_results.md
├── Dataset/                   # Web-Google edge list
├── Ottawa-Dataset/            # Road network image tiles (folders 1-20)
├── requirements.txt
└── README.md
```

## Reproducibility

All experiments use fixed random seeds. Running `python experiments.py` with the same input data produces identical results.

```bash
# Verify reproducibility
cd src
python -W ignore experiments.py  # Run 1
python -W ignore experiments.py  # Run 2 — results should be identical
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

```bibtex
@article{learning_augmented_maxcut_2026,
  title={Sparsity-Adaptive and Adversarially-Robust Learning-Augmented MAX-CUT Streaming},
  author={},
  journal={arXiv preprint},
  year={2026}
}
```

