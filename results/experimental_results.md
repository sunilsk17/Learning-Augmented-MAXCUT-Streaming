# Experimental Results 

## Experiment 4: All Methods Comparison

| Dataset | Greedy | Random | Uniform | SAHO | ARSP | TCAO |
|---------|--------|--------|---------|------|------|------|
| **Enron** | 0.769 | 0.492 | 0.752 | 0.769 | 0.762 | 0.764 |
| **Ottawa** | 1.000 | 0.493 | 1.000 | 1.000 | 0.999 | 1.000 |

- Metric: **Cut Fraction** = cut_edges / total_edges (NOT APX ratio)
- Ottawa is a near-bipartite grid graph → all methods achieve ~1.0

## Experiment 1: SAHO vs Uniform (Sparsity-Adaptive Gain)

**Enron** (3 runs):  
| Run | Uniform | SAHO | Gain |
|-----|---------|------|------|
| 1 | 0.916 | 0.936 | +2.2% |
| 2 | 0.904 | 0.925 | +2.3% |
| 3 | 0.934 | 0.957 | +2.5% |

SAHO consistently outperforms Uniform by **2-3%** on Enron.

**Ottawa**: SAHO ≈ Uniform (0.96 each). Hub threshold is never reached (all peripheral queries). No difference expected on low-degree grid graphs.

## Experiment 2: Adversarial Robustness (ARSP)

| β (attack budget) | ARSP | Greedy | Uniform | ARSP Trust Rate |
|----|------|--------|---------|----------------|
| 0.0 | 0.762 | 0.769 | 0.752 | 0.951 |
| 0.1 | 0.764 | 0.767 | 0.754 | 0.950 |
| 0.2 | 0.768 | 0.769 | 0.752 | 0.950 |
| 0.3 | 0.761 | 0.766 | 0.749 | 0.949 |
| 0.4 | 0.763 | 0.760 | 0.743 | 0.950 |
| 0.5 | 0.778 | 0.770 | 0.748 | 0.951 |

ARSP maintains stable performance under adversarial attack (+/- 2% from baseline).

## Experiment 3: TCAO vs SAHO (Temporal)

| Time Split | SAHO | TCAO |
|-----------|------|------|
| 0 | 0.868 | 0.868 |
| 1 | 0.979 | 0.977 |
| 2 | 0.979 | 0.979 |
| 3 | 0.984 | 0.983 |

TCAO and SAHO perform comparably on Enron temporal splits.

## Files

- `results/exp1_sparsity.csv` — Sparsity experiment data
- `results/exp2_adversarial.csv` — Adversarial robustness data  
- `results/exp3_temporal.csv` — Temporal evolution data
- `results/exp4_baselines.csv` — All methods comparison
- `results/figures/` — 4 publication-quality figures (PNG + PDF)
