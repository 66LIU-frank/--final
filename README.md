# Propagation-Aware Higgs Twitter Modeling

本项目是一个面向数学建模课程大作业的社交媒体传播网络分析框架。它以 SNAP Higgs Twitter 数据为对象，完成从多层网络画像、传播感知布局、社群与关键节点解释、IC/SIS 扩散模拟，到 CELF 影响力最大化的完整流程。

最终报告写作建议、各阶段关键数字、图表位置和创新点说明都整理在 [REPORT.md](REPORT.md) 开头的“最终报告写作总纲”中。

## 项目结构

```text
configs/          默认实验配置
data/raw/         SNAP Higgs 原始压缩数据（git 忽略，可由 M0 下载）
data/processed/   2000 节点子图、级联、传播强度等中间数据
figures/          可直接放进报告的图片
results/          指标表、坐标表、JSON 汇总
src/              数据读取、布局、传播、指标和可视化工具函数
run_m0.py         数据画像与 2000 节点子图构造
run_m1.py         FR / FA2 基线布局
run_m2.py         训练/留出级联与 pi_ij 估计
run_m3.py         PropAware 展示版布局与 PPR
run_m4.py         Leiden 社群主图
run_m5.py         IC / SIS 扩散模拟与不确定性图
run_m6.py         CELF 影响力最大化
run_m8.py         报告增强图：扩散快照、种子对照、四层结构
run_m9.py         报告增强图：PPR 前缀解释、动态关键节点漂移
```

诊断脚本 `run_m35.py`、`run_m36.py` 和 `run_m2_pi_upgrade.py` 记录了严格对照实验和负结果，建议在最终报告中放入附录，不作为正文主线。增强脚本 `run_m8.py`、`run_m9.py` 只使用既有干净结果补充报告图，不进入 M7，也不重测传播感知布局显著性。

## 环境安装

建议使用 Python 3.11+。当前代码已在本机 Python 3.13 环境跑通。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

主要依赖包括 `networkx`、`numpy`、`pandas`、`matplotlib`、`scipy`、`powerlaw`、`PyYAML`、`torch`、`python-igraph`、`leidenalg` 和 `ndlib`。

## 运行顺序

从空环境复现时按下面顺序运行：

```bash
python run_m0.py
python run_m1.py
python run_m2.py
python run_m3.py
python run_m4.py
python run_m5.py
python run_m6.py
python run_m8.py   # 可选：报告级增强图
python run_m9.py   # 可选：PPR 解释和动态漂移增强图
```

说明：

- `run_m0.py` 会准备 SNAP Higgs 数据和 2000 节点连通子图。
- `run_m2.py` 会做严格时间切分：训练侧估计 `pi_ij`，留出侧用于 PPR。
- `run_m3.py` 生成正文主线使用的 PropAware 展示版布局。
- `run_m4.py` 到 `run_m6.py` 生成最终报告中的社群主图、扩散图和影响力最大化曲线。

## 关键产物

报告建议使用以下图片：

| 模块 | 图片 | 用途 |
|---|---|---|
| M0 | `figures/m0_degree_loglog.png` | 多层网络重尾度分布 |
| M1 | `figures/m1_fr.png`, `figures/m1_fa2.png` | 拓扑布局基线 |
| M3 | `figures/m3_propaware.png` | PropAware 传播感知布局 |
| M4 | `figures/m4_community_main.png` | Leiden 社群 + 中心性主图 |
| M5 | `figures/m5_diffusion_uncertainty.png` | IC 激活概率 + 方差光晕 |
| M5 | `figures/m5_diffusion_curves.png` | IC / SIS 传播曲线 |
| M6 | `figures/m6_influence_maximization.png` | CELF vs Degree vs PageRank |
| M8 | `figures/m8_diffusion_snapshots.png` | IC 传播早/中/晚快照 |
| M8 | `figures/m8_seed_comparison.png` | CELF Top-5 vs Degree Top-5 vs Random 5 |
| M8 | `figures/m8_layers_degree.png`, `figures/m8_layers_threshold.png` | 四层度分布与阈值对照 |
| M9 | `figures/m9_ppr_prefix_curve.png` | PPR 随级联前缀比例变化 |
| M9 | `figures/m9_temporal_keynode_shift.png` | 留出期关键传播节点漂移 |

关键汇总文件：

- `REPORT.md`：最终报告总纲 + 各阶段实验记录。
- `results/m0_summary.json`：四层网络画像与阈值。
- `results/m3_metrics_summary.csv`：PPR / stress / NP@10 对比。
- `results/m4_summary.json`：Leiden 社群与模块度。
- `results/m5_summary.json`：IC / SIS 模拟与阈值对照。
- `results/m6_summary.json`：影响力最大化结果。
- `results/m8_summary.json`：增强可视化的种子对照与四层阈值。
- `results/m9_summary.json`：PPR 前缀敏感性与动态关键节点漂移。

## 当前主结论

- PropAware 展示版布局的 PPR 为 `0.4008`，高于 FA2 的 `0.3894` 和 FR 的 `0.3666`。
- Leiden 社群模块度 `Q=0.4786`，说明 2000 节点子图具有清晰社群结构。
- 子图 SIS 阈值 `lambda_c=0.02902`，完整 Higgs social 层阈值 `0.000492`，支持重尾大网络更易扩散的解释。
- CELF 在 `K=30` 时达到 `713.74` 个期望激活节点，高于 Degree 和 PageRank 启发式。

## 报告定位

本项目应定位为课程大作业的完整建模与可视化成果。正文主打 PPR 指标、传播感知布局、传播阈值解释和不确定性可视化；严格同求解器对照和 M2 升级负结果可放附录，体现诚实性和方法边界。
