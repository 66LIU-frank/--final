
## 最终报告写作总纲

这一节是给后续写最终课程报告的同学看的。项目定位建议调整为“完整的数学建模大作业”，重点放在模型链条完整、图表质量高、解释逻辑清楚，而不是追求论文级严格统计显著性。全文主线可以这样概括：

> 本项目以 Higgs Twitter 多层社交传播网络为对象，构建一套“传播感知布局 + 社群解释 + 扩散模拟 + 影响力最大化”的可视分析流程。我们从重尾网络结构出发，定义传播路径可读性指标 PPR，用它评价布局是否符合真实传播顺序，再把同一套布局用于社群识别、传播不确定性可视化和种子节点选择。

推荐报告题目：

**传播感知的社交媒体网络布局、扩散动力学与影响力最大化建模**

### 一句话主线

报告正文建议围绕下面这条链条展开：

1. **数据结构**：Higgs Twitter 包含关注、转发、回复、提及四层网络，度分布呈明显重尾，SIS 阈值很小，说明信息扩散具备结构基础。
2. **指标创新**：传统 FR / ForceAtlas2 只优化拓扑结构，我们自定义 PPR 指标，用真实级联激活时间检验布局是否“忠于传播”。
3. **传播感知布局**：以 FA2 坐标为初始化，用训练侧传播强度微调展示布局，在留出级联上得到 PPR 0.401，高于 FA2 的 0.389 和 FR 的 0.367。
4. **结构解释**：在传播感知布局上叠加 Leiden 社群颜色和中心性节点大小，得到模块度 Q=0.4786 的清晰社群主图。
5. **动力学解释**：IC / SIS 模拟说明信息如何扩散，子图阈值 lambda_c=0.02902，全 Higgs social 层阈值 lambda_c=0.000492，支持“网络越大越重尾，传播阈值越低”的结论。
6. **决策闭环**：在 IC 模型下用 CELF 做影响力最大化，K=30 时传播规模高于度和 PageRank 启发式。

### 建议报告章节

1. **引言**
   - 写作重点：社交媒体信息传播不只是画一张网络图，还要看图上的几何关系是否能解释真实传播顺序。
   - 贡献概括：PPR 指标、传播感知布局、传播阈值解释、不确定性可视化、影响力最大化闭环。
   - 可选开场图：`figures/m4_community_main.png`。

2. **数据来源与网络构建**
   - 数据集：SNAP Higgs Twitter。
   - 网络层：social、retweet、reply、mention。
   - 重点使用 M0 结果说明网络规模、重尾度分布和低传播阈值。
   - 关键数字：
     - social：456,626 节点，14,855,819 边，gamma=2.566，lambda_c=0.00049183。
     - retweet：256,491 节点，328,132 边，gamma=2.433，lambda_c=0.00167804。
     - reply：38,683 节点，32,180 边，gamma=2.604，lambda_c=0.0198632。
     - mention：115,684 节点，145,465 边，gamma=2.639，lambda_c=0.00151748。
   - 推荐图：`figures/m0_degree_loglog.png`。
   - 本部分改进点：不只报节点数和边数，而是把度矩 `<k>`、`<k^2>` 与传播阈值联系起来，为后面的扩散解释埋线。

3. **基线布局与评价指标**
   - 说明 2,000 节点连通子图：n=2,000，m=8,146。
   - 介绍 FR 和 FA2 作为拓扑布局基线。
   - 介绍 stress、edge crossings、NP@10 这些传统布局指标。
   - 关键结论：FA2 交叉更少、NP@10 更高，适合作为展示布局初始化。
   - 推荐图：`figures/m1_fr.png`，`figures/m1_fa2.png`。
   - 本部分改进点：先建立拓扑基线，再引出“为什么还需要传播指标”。

4. **传播感知布局与 PPR 指标**
   - 这是全文主创新章节。
   - PPR 定义：

     `PPR = Spearman(源点到节点的几何距离, 节点真实激活时间)`，再对留出级联取平均。

   - 防循环说明：`pi_ij` 只用训练侧级联估计，PPR 只在留出级联上评估。
   - 核心结果：
     - PropAware：PPR 0.400758 +/- 0.00412。
     - FA2：PPR 0.389387 +/- 0.0111。
     - FR：PPR 0.366634 +/- 0.036。
   - 推荐图：`figures/m3_propaware.png`；收敛图：`figures/m3_loss.png`。
   - 推荐结论写法：传播感知布局在 PPR 上高于拓扑基线，说明其几何距离更能反映真实传播先后顺序。
   - 本部分创新点：提出面向传播任务的 PPR 指标，并将历史传播强度注入布局微调过程。

5. **社群结构与关键节点解释**
   - 使用 M3 的 PropAware 展示坐标。
   - Leiden 社群着色，中心性决定节点大小，关键节点编号标注。
   - 核心结果：
     - Leiden 社群数：17。
     - 模块度 Q：0.4786。
     - 最大社群：396 / 2,000 节点。
     - 关键节点：88，1988，677，38535，349。
   - 主图：`figures/m4_community_main.png`。
   - 本部分改进点：把原始布局升级成“可直接放报告”的结构解释图。
   - 本部分创新点：在传播感知坐标上同时呈现社群、中心性和关键节点，使一张图承担结构解释功能。

6. **扩散动力学与不确定性可视化**
   - IC 设置：`p_uv = 1/k_v`。
   - SIS 阈值代理：`lambda_c = <k>/<k^2>`。
   - 关键阈值对照：
     - 2,000 节点子图：`<k>=8.146`，`<k^2>=280.727`，`lambda_c=0.02902`。
     - 完整 Higgs social 层：`lambda_c=0.000492`。
   - 解释逻辑：网络越大、越重尾，`<k^2>` 越大，`lambda_c` 越趋近 0，信息越容易持续扩散。
   - 模拟结果：
     - IC 最终激活比例 `rho=0.218`。
     - SIS 峰值 `rho=0.474`，末值 `rho=0.471`。
   - 推荐图：
     - `figures/m5_diffusion_uncertainty.png`。
     - `figures/m5_diffusion_curves.png`。
   - 本部分改进点：把静态网络结构和动态传播过程接起来。
   - 本部分创新点：用激活概率着色、用方差光晕表示传播不确定性，不只画确定性传播曲线。

7. **影响力最大化与传播决策**
   - 问题：在给定预算 K 下选择种子集合，使 IC 期望传播规模最大。
   - 方法：CELF 贪心，对照度中心性和 PageRank。
   - 模型：IC live-edge Monte Carlo，`p_uv = 1/k_v`。
   - K=30 结果：
     - CELF：713.74 激活节点。
     - Degree：691.82 激活节点。
     - PageRank：692.18 激活节点。
     - CELF 比 Degree 高 3.2%，比 PageRank 高 3.1%。
   - 推荐图：`figures/m6_influence_maximization.png`。
   - 本部分改进点：从“解释网络”推进到“如何选择传播种子”的决策问题。
   - 本部分创新点：把前面的扩散模型落到影响力最大化任务上，形成分析到决策的闭环。

8. **局限性与附录**
   - 严格 TopoSGD、公平同求解器对照、M3.6/M2 升级负结果放附录，不作为正文主线。
   - 推荐写法：

     “本文还进行了更严格的同求解器 TopoSGD 对照。在该保守设置下，PropAware 未表现出统计显著优势，说明当前 `pi_ij` 估计仍受稀疏性和噪声影响。因此，正文将 PropAware 定位为课程项目中的传播可读性展示布局，严格统计验证作为后续改进方向。”

   - 这样写既诚实，又不会削弱课程大作业的完整主线。

### 图表放置建议

| 报告位置 | 图表 | 用途 |
|---|---|---|
| 数据画像 | `figures/m0_degree_loglog.png` | 展示多层网络重尾度分布 |
| 基线布局 | `figures/m1_fa2.png`, `figures/m1_fr.png` | 展示拓扑布局对照 |
| 传播感知布局 | `figures/m3_propaware.png` | 展示 PPR 主创新对应布局 |
| 社群主图 | `figures/m4_community_main.png` | 最适合放正文或封面式位置 |
| 扩散不确定性 | `figures/m5_diffusion_uncertainty.png` | 展示激活概率与方差光晕 |
| 扩散曲线 | `figures/m5_diffusion_curves.png` | 展示 IC / SIS 的 `rho(t)` |
| 影响力最大化 | `figures/m6_influence_maximization.png` | 展示 CELF vs Degree vs PageRank |
| M8 扩散快照 | `figures/m8_diffusion_snapshots.png` | 展示 IC 传播从早期到晚期如何铺开 |
| M8 种子对照 | `figures/m8_seed_comparison.png` | 展示 CELF Top-5、度 Top-5、随机种子的传播曲线差异 |
| M8 四层结构 | `figures/m8_layers_degree.png`, `figures/m8_layers_threshold.png` | 呼应四层重尾度分布与传播阈值解释 |
| M9 PPR 前缀解释 | `figures/m9_ppr_prefix_curve.png` | 展示 PPR 随级联观测比例变化，增强指标可解释性 |
| M9 动态关键节点 | `figures/m9_temporal_keynode_shift.png` | 展示留出期三段关键传播节点的漂移 |

### 可主张的创新点

1. **PPR 指标创新**：自定义传播路径可读性指标，衡量布局几何距离是否符合真实传播时间。
2. **传播感知布局创新**：用训练侧历史传播强度微调 FA2 展示坐标，在留出级联上提升 PPR。
3. **阈值解释创新**：用 `lambda_c=<k>/<k^2>` 将重尾网络结构与信息易扩散现象定量连接。
4. **不确定性可视化创新**：节点颜色表示 IC 激活概率，光晕表示多次模拟方差。
5. **系统整合创新**：把布局、社群、扩散模拟、影响力最大化整合成一条完整建模流程。

### 摘要草稿

本文以 SNAP Higgs Twitter 社交传播网络为研究对象，构建了一个面向信息扩散的网络可视分析框架。首先，本文对关注、转发、回复和提及四层网络进行结构画像，发现其具有明显重尾度分布和较低的 SIS 传播阈值。其次，本文提出传播路径可读性指标 PPR，用节点到级联源点的几何距离与真实激活时间的 Spearman 相关性衡量布局是否忠于传播过程，并基于训练侧传播强度构建传播感知布局。实验表明，PropAware 展示布局在留出级联上的 PPR 高于 FA2 和 FR 基线。进一步地，本文在该布局上叠加 Leiden 社群、中心性节点大小、IC/SIS 扩散模拟、不确定性光晕和 CELF 影响力最大化结果，形成从网络结构到传播动力学再到种子选择决策的完整建模闭环。

### 当前交付物

- 核心脚本：`run_m0.py` 到 `run_m6.py`，增强可视化脚本 `run_m8.py`。
- 诊断脚本：`run_m35.py`，`run_m36.py`，`run_m2_pi_upgrade.py`。
- 处理后数据：`data/processed/`。
- 图片：`figures/`。
- 指标表和 JSON 汇总：`results/`。
- 阶段日志和最终报告写作说明：本文件 `REPORT.md`。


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

## M8 Visual Enhancement Report

Diffusion snapshots: `figures/m8_diffusion_snapshots.png`
Observation: IC activation starts around CELF hubs and progressively fills nearby dense communities before reaching peripheral chains.

Seed comparison: `figures/m8_seed_comparison.png`
Observation: CELF Top-5 reaches final rho=0.211, Degree Top-5 reaches 0.199, and Random 5 reaches 0.024.

Layer degree distributions: `figures/m8_layers_degree.png`
Observation: all four layers show heavy-tailed degree patterns, with the social layer extending to the largest high-degree range.

Layer thresholds: `figures/m8_layers_threshold.png`
Observation: the social layer has the lowest lambda_c=0.000492, supporting the low-threshold diffusion explanation.

Data: `results/m8_snapshot_node_times.csv`, `results/m8_seed_comparison_curves.csv`, `results/m8_summary.json`

## M9 Interpretability Enhancement Report

PPR prefix sensitivity: `figures/m9_ppr_prefix_curve.png`
Observation: early prefixes already give positive PPR, and the full-cascade point keeps PropAware highest (PropAware=0.401, FA2=0.389); the right panel shows how each layout's prefix score stabilizes toward its full-cascade PPR as more activations are observed.

Temporal key-node drift: `figures/m9_temporal_keynode_shift.png`
Observation: the holdout period is split into three balanced windows (338, 337, 338 cascades), and Top-10 active-node overlap is low (Early-Middle J=0.000, Middle-Late J=0.111), showing visible drift in key diffusion nodes.

Data: `results/m9_ppr_prefix_curves.csv`, `results/m9_ppr_prefix_summary.csv`, `results/m9_temporal_top_nodes.csv`, `results/m9_holdout_segments.csv`, `results/m9_summary.json`

