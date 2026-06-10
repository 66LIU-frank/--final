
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
