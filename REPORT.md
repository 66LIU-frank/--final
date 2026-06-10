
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


## M3.5 Report

M3.5 GATE: FAIL
Reason: PropAware mean PPR is not higher than TopoSGD; paired one-sided t-test p-value is not < 0.05

Protocol: same pair-SGD implementation, same random initialization per seed, same 1000 epochs. Pair set is matched nonzero train pi_ij directed pairs; TopoSGD uses ell=d_ij and w=1/d_ij^2 on those pairs, PropAware uses train pi_ij. PPR uses only holdout cascades.

Paired PPR differences PropAware - TopoSGD:
- seed 42: 0.0319451
- seed 43: -0.0770645
- seed 44: -0.103493
- seed 45: -0.0706934
- seed 46: -0.0647014
Mean diff=-0.0568015, paired one-sided t-test p=0.964899

| Layout | PPR | stress | NP@10 |
|---|---:|---:|---:|
| FA2 | 0.395065 +/- 0.0131 | 0.182941 +/- 0.00517 | 0.07537 +/- 0.00113 |
| FR | 0.367416 +/- 0.0258 | 0.16467 +/- 0.00133 | 0.0526 +/- 0.00214 |
| PropAware | 0.307418 +/- 0.0389 | 0.541515 +/- 0.0171 | 0.01857 +/- 0.00156 |
| TopoSGD | 0.36422 +/- 0.0304 | 0.272201 +/- 0.00612 | 0.00758 +/- 0.000506 |

Loss curve: `figures/m35_loss.png`
Layouts: `figures/m35_propaware.png`, `figures/m35_toposgd.png`

NP@10 diagnostic:
| Layout | strict NP | tie-tolerant NP | geom kNN graph-dist<=2 | mean tie count |
|---|---:|---:|---:|---:|
| FA2 | 0.07537 | 0.18874 | 0.31199 | 81.4 |
| FR | 0.0526 | 0.14716 | 0.28946 | 81.4 |
| PropAware | 0.01857 | 0.06605 | 0.12 | 81.4 |
| TopoSGD | 0.00758 | 0.07409 | 0.18232 | 81.4 |

Conclusion: PropAware does not yet clear the fair same-solver significance gate.


## M3.6 Report

M3.6 GATE: FAIL
Reason: no variant has both healthy stress and significant PPR gain over TopoFull

Diagnostics:
- constrained pi pairs = 7,181 / total unordered node pairs = 1,999,000 (0.3592%)
- inverse length ell=1/(pi+eps): min=0.990099, median=13.7931, max=89.648, max/median=6.5
- ell distribution: `figures/m36_inverse_ell_hist.png`

Paired vs TopoFull:
| Variant | mean PPR diff | paired p(one-sided) | stress ratio | healthy stress |
|---|---:|---:|---:|---:|
| A_dense_lam0.1 | -0.0306473 | 0.896755 | 1.05 | True |
| A_dense_lam0.3 | -0.0407842 | 0.987882 | 1.2 | True |
| A_dense_lam1.0 | -0.0746138 | 0.999692 | 1.59 | False |
| A_dense_lam3.0 | -0.0868605 | 0.99993 | 2.23 | False |
| B_exp_sparse | -0.069964 | 0.997651 | 2.37 | False |
| C_weight_alpha0.3 | -0.0489092 | 0.986705 | 1.04 | True |
| C_weight_alpha1.0 | -0.0529507 | 0.991879 | 1.11 | True |
| C_weight_alpha3.0 | -0.078013 | 0.998284 | 1.19 | True |

Main metrics:
| Config | PPR | stress | NP@10 |
|---|---:|---:|---:|
| A_dense_lam0.1 | 0.371573 +/- 0.0438 | 0.128638 +/- 0.0012 | 0.02468 +/- 0.00122 |
| A_dense_lam0.3 | 0.361436 +/- 0.0282 | 0.147162 +/- 0.00193 | 0.02602 +/- 0.00068 |
| A_dense_lam1.0 | 0.327606 +/- 0.0217 | 0.194713 +/- 0.00251 | 0.02606 +/- 0.00104 |
| A_dense_lam3.0 | 0.31536 +/- 0.0171 | 0.273855 +/- 0.00164 | 0.02609 +/- 0.00122 |
| B_exp_sparse | 0.332256 +/- 0.0303 | 0.290441 +/- 0.00113 | 0.00478 +/- 0.00119 |
| C_weight_alpha0.3 | 0.353311 +/- 0.0289 | 0.127648 +/- 0.00129 | 0.02394 +/- 0.000624 |
| C_weight_alpha1.0 | 0.34927 +/- 0.0252 | 0.135653 +/- 0.00284 | 0.02184 +/- 0.00192 |
| C_weight_alpha3.0 | 0.324207 +/- 0.0291 | 0.14616 +/- 0.00426 | 0.01991 +/- 0.00219 |
| TopoFull | 0.40222 +/- 0.00635 | 0.122687 +/- 0.0017 | 0.0283 +/- 0.00153 |

Loss: `figures/m36_loss.png`
Best/closest candidate figure: `figures/m36_best.png`

Conclusion: No variant clears both requirements; likely need to return to M2 and re-estimate pi_ij.


## M2 Pi Upgrade Report

M2-UPGRADE GATE: FAIL
Reason: no pi upgrade produced both healthy stress and significant PPR gain over TopoFull

Coverage:
- multilayer_6h: unordered_pairs=148,988, coverage=7.453%, directed_terms=176,854, cascades=3,051, events=18,481
- smoothed_prior_allpairs: unordered_pairs=1,999,000, coverage=100.000%, directed_terms=1,999,000, cascades=2,379, events=10,586
- time_decay_6h: unordered_pairs=74,563, coverage=3.730%, directed_terms=84,801, cascades=2,379, events=10,586
- window_12h: unordered_pairs=95,575, coverage=4.781%, directed_terms=107,803, cascades=1,976, events=10,586
- window_24h: unordered_pairs=108,899, coverage=5.448%, directed_terms=123,082, cascades=1,637, events=10,586
Coverage figure: `figures/m2upgrade_coverage.png`

Fixed solver: M3.6 A objective = TopoFull + lambda * propagation term, lambda in {0.1, 0.3}. TopoFull baseline and PPR holdout are unchanged; pi uses train side only.

| Variant | lambda | unordered coverage | mean PPR diff vs TopoFull | paired p | stress | stress healthy |
|---|---:|---:|---:|---:|---:|---|
| multilayer_6h | 0.1 | 7.453% | -0.00610068 | 0.743565 | 0.127817 | True |
| multilayer_6h | 0.3 | 7.453% | -0.00531625 | 0.74867 | 0.138304 | True |
| smoothed_prior_allpairs | 0.1 | 100.000% | -0.00819422 | 0.885137 | 0.123575 | True |
| smoothed_prior_allpairs | 0.3 | 100.000% | -0.0126693 | 0.862159 | 0.127352 | True |
| time_decay_6h | 0.1 | 3.730% | -0.0016541 | 0.613588 | 0.127558 | True |
| time_decay_6h | 0.3 | 3.730% | -0.03407 | 0.994978 | 0.13835 | True |
| window_12h | 0.1 | 4.781% | -0.0115253 | 0.937758 | 0.127651 | True |
| window_12h | 0.3 | 4.781% | -0.0385887 | 0.96335 | 0.138613 | True |
| window_24h | 0.1 | 5.448% | -0.0304412 | 0.982708 | 0.127546 | True |
| window_24h | 0.3 | 5.448% | -0.0497473 | 0.988043 | 0.138623 | True |

Conclusion: Coverage can be raised, but PPR still does not beat TopoFull significantly; accept this as a negative result unless M2 pi is redefined more substantially.

## M4 Report

Display layout: PropAware M3 FA2-initialized fine-tuning (`results/m3_positions_propaware_seed42.csv`).

Leiden communities: 17
Modularity Q: 0.4786
Largest community: 396 / 2,000 nodes
Top central nodes: 88(C2, k=356), 1988(C2, k=219), 677(C1, k=172), 38535(C3, k=132), 349(C1, k=147)

Main figure: `figures/m4_community_main.png`
Node table: `results/m4_nodes.csv`


## M5 Report

Seeds: 88, 1988, 677, 38535, 349
IC: p_uv = 1 / k_v, 60 runs, final rho=0.218
SIS: beta=0.080, recovery lambda=0.200, beta/lambda=0.400, peak rho=0.474, final rho=0.471

Threshold proxy on 2,000-node subgraph: <k>=8.146, <k^2>=280.727, lambda_c=<k>/<k^2>=0.02902
Full Higgs social layer lambda_c from M0: 0.000492

Uncertainty map: `figures/m5_diffusion_uncertainty.png`
Diffusion curves: `figures/m5_diffusion_curves.png`
Node probabilities: `results/m5_ic_node_uncertainty.csv`


## M6 Report

IC influence model: p_uv = 1 / k_v on bidirected live-edge Monte Carlo (50 scenarios).
Budget range: K=1..30

Final sigma(S) at K=30:
- CELF: 713.74 nodes
- Degree: 691.82 nodes
- PageRank: 692.18 nodes

CELF gain: 3.2% vs Degree, 3.1% vs PageRank
CELF top-5 seeds: 88, 1988, 38535, 677, 349
CELF runtime: 0.12s

Influence curve: `figures/m6_influence_maximization.png`
Curves: `results/m6_influence_curves.csv`
Seed sets: `results/m6_seed_sets.csv`
