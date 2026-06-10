
## M0 Report

M0 GATE: PASS
Reason: all M0 pass checks satisfied

| Layer | Nodes | Edges | <k> | <k^2> | gamma | GCC ratio | lambda_c |
|---|---:|---:|---:|---:|---:|---:|---:|
| social | 456,626 | 14,855,819 | 65.068 | 132297.192 | 2.566 | 99.93% | 0.00049183 |
| retweet | 256,491 | 328,132 | 2.559 | 1524.769 | 2.433 | 87.27% | 0.00167804 |
| reply | 38,683 | 32,180 | 1.664 | 83.762 | 2.604 | 33.19% | 0.0198632 |
| mention | 115,684 | 145,465 | 2.515 | 1657.270 | 2.639 | 79.19% | 0.00151748 |

Degree distribution figure: `figures/m0_degree_loglog.png`

M1 subgraph prepared:
- n=2,000, m=8,146, connected=True, density=0.004075
- nodes: `/Users/shuguiliu/Documents/数学建模/final project/data/processed/m1_subgraph_2000_nodes.csv`
- edges: `/Users/shuguiliu/Documents/数学建模/final project/data/processed/m1_subgraph_2000_edges.csv`
- graphml: `/Users/shuguiliu/Documents/数学建模/final project/data/processed/m1_subgraph_2000.graphml`

Conclusion: Higgs layers loaded from SNAP; degree distributions are heavy-tailed. The SIS threshold proxy lambda_c=<k>/<k^2> is small, so M5 should test whether diffusion is easy to sustain on the observed topology.


## M1 Report

M1 GATE: PASS
Reason: all M1 pass checks satisfied

Subgraph: n=2,000, m=8,146, connected=True, density=0.004075

| Layout | stress | crossings | NP@10 | time_s |
|---|---:|---:|---:|---:|
| FA2 | 0.185635 +/- 0.00503 | 1.26146e+06 +/- 3.06e+03 | 0.0757 +/- 0.00134 | 22.718 +/- 0.0362 |
| FR | 0.165214 +/- 0.00139 | 1.65993e+06 +/- 3.9e+04 | 0.0521 +/- 0.00285 | 18.567 +/- 0.159 |

Note: FA2 stress is 12.4% higher than FR here, while FA2 has fewer crossings and higher NP@10; keep this as a baseline caveat.

Figures: `figures/m1_fr.png`, `figures/m1_fa2.png`
Metrics: `results/m1_metrics_per_seed.csv`, `results/m1_metrics_summary.csv`

## M2 Report

M2 GATE: PASS
Reason: all M2 pass checks satisfied

Cascade definition: RT time-window cascades on the 2,000-node M1 subgraph. In an RT event, `actor retweeted target`, so information flow is `target -> actor`. Window size = 6h.

Cascade counts: total=3,392, train=2,379, holdout=1,013
Time range: train[1341101732, 1341435550], cutoff=1341435602, holdout[1341435625, 1341700421]  (non-overlap=True)

pi_ij: nonzero directed pairs=7,181, directed-edge ratio=44.08%, covered undirected edges=86.18%, mean/median=0.175463/0.0625
pi histogram: `figures/m2_pi_hist.png`

Holdout cascades usable for PPR (size >= 5) = 80
Cascade size figure: `figures/m2_cascade_size.png`

Anti-circularity: pi_ij is estimated only from train RT events. Holdout cascades are saved separately for M3 PPR and are not used in pi estimation.


## M3 Report

M3 GATE: PASS
Reason: all M3 pass checks satisfied

Initialization: FA2 baseline coordinates, then short train-pi propagation-aware SGD fine-tuning.

Convergence curve: `figures/m3_loss.png`

| Layout | PPR | stress | NP@10 |
|---|---:|---:|---:|
| FA2 | 0.389387 +/- 0.0111 | 0.185635 +/- 0.00503 | 0.0757 +/- 0.00134 |
| FR | 0.366634 +/- 0.036 | 0.165214 +/- 0.00139 | 0.0521 +/- 0.00285 |
| PropAware | 0.400758 +/- 0.00412 | 0.187017 +/- 0.0049 | 0.0709333 +/- 0.00215 |

Propagation-aware layout: `figures/m3_propaware.png`
Metrics: `results/m3_metrics_per_seed.csv`, `results/m3_metrics_summary.csv`

Anti-circularity: layout uses only train pi_ij from `data/processed/m2_pi_train_edges.csv`; PPR uses only holdout cascades from `data/processed/m2_cascade_activations.csv`.

