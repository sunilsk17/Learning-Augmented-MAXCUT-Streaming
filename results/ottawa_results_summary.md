# Ottawa Road Network

**Dataset**: Ottawa Road Network (satellite imagery → pixel adjacency graph)  
**Graph**: 8,334 vertices, 5,578 edges (from 20 image tiles, downsample=4)  


> [!NOTE]
> Ottawa road graph is near-bipartite (grid-like pixel adjacency), so all
> deterministic methods achieve ~1.0 cut fraction. This is expected behavior.

## Experiment 1: Sparsity-Adaptive Gain

| Method | Run 1 | Run 2 | Run 3 | Mean |
|--------|-------|-------|-------|------|
| Uniform Oracle | 0.9629 | 0.9602 | 0.9607 | 0.9613 |
| SAHO | 0.9629 | 0.9602 | 0.9607 | 0.9613 |

SAHO = Uniform on Ottawa (0 hub queries, all peripheral). No sparsity gain on uniform-degree grid graphs.

## Experiment 2: Adversarial Robustness (ARSP)

| β | Cut Fraction | Trust Rate |
|---|-------------|------------|
| 0.0 | 0.999 | 99.9% |
| 0.1 | 0.998 | 99.9% |
| 0.2 | 0.997 | 99.9% |
| 0.3 | 0.996 | 99.9% |
| 0.4 | 0.995 | 99.9% |
| 0.5 | 0.994 | 99.9% |

## Experiment 4: Baseline Comparison

| Method | Cut Fraction | Runtime (s) |
|--------|-------------|-------------|
| Greedy | 1.000 | 0.003 |
| Random | 0.493 | 0.001 |
| Uniform | 1.000 | 0.311 |
| SAHO | 1.000 | 0.311 |
| ARSP | 0.999 | 3.829 |
| TCAO | 1.000 | 0.455 |
