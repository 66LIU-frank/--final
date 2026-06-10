# 构建指令：恐惧效应捕食者—猎物动力学 数学建模代码

> **致代码 Agent（Codex / Claude）**：这是一份**自包含**的构建说明书。你**不需要**任何外部文档即可完成；所有方程、参数、数值格式、验收标准都写在本文件内。请严格按 §3 的方程、§4 的基准参数、§9 的验收标准实现，并产出 §7 的全部图。**所有「必须复现的数值」都给了闭式解，请用单元测试核对。**

---

## 1. 项目目标

实现一个 Python 工具包 `fearpp`，用于研究**恐惧效应（fear effect）**下的捕食者—猎物（predator–prey）动力学，并自动生成论文用图与结果。需覆盖：

1. **主模型**（Wang–Zanette–Zou 2016，Holling II + 种内竞争 + 恐惧因子）与**无恐惧对照模型**（令 `k=0`）的数值积分与对比。
2. **解析量**的计算：平衡点、雅可比、迹/行列式、**Hopf 临界恐惧阈值 `k*`**（闭式）。
3. **分岔分析**：以 `k`、`b` 为分岔参数的 1 维分岔图；`(k,b)` 二维「稳定性地图」。
4. **记忆效应**两种实现：**离散时滞 DDE**（Hopf 与稳定性切换）与 **Caputo 分数阶**（ABM 预估–校正，稳定化）。
5. **量化对比指标**随参数的曲线（振幅、猎物波谷 `x_min`、周期、恢复时间等）。
6.（可选 stretch）恐惧函数形式稳健性、随机扰动 SDE 的灭绝概率。

**优先级**：先把 §3.1 主模型 + §6 实验 E1–E5（核心分岔/对比）做到**通过 §9 全部验收**，再做记忆效应（E6–E7），最后做 stretch（E8+）。

---

## 2. 技术栈与环境

- **语言**：Python ≥ 3.10。
- **依赖**：`numpy`, `scipy`, `matplotlib`。可选：`numba`（加速参数扫描）、`pyyaml`（读配置）、`pytest`（测试）。**不要**用机器学习框架，不需要 GPU。
- **不得**使用浏览器存储、外部网络。所有产物落地到本地文件系统。
- **不得**用 `ode45`/`RK45` 解分数阶方程——分数阶**必须**用 §3.4 的 ABM 格式（这是硬性要求，违反即结果错误）。
- **可复现**：所有随机过程固定 `seed`；所有图由脚本一键重生成；参数集中在配置/常量里，不要散落魔法数字。

---

## 3. 数学模型（严格按此实现）

> 统一记号：猎物 `x≥0`，捕食者 `y≥0`，时间 `t`。功能反应取 **Holling II**：`g(x)=p·x/(1+q·x)`。恐惧函数 `f(k,y)=1/(1+k·y)`。

### 3.1 主模型（有恐惧，连续 ODE）—— 实现为核心

```
dx/dt = (r0/(1+k*y)) * x  -  d*x  -  b*x**2  -  (p*x/(1+q*x)) * y
dy/dt = c * (p*x/(1+q*x)) * y  -  m*y
```

- 令 `k=0` 即**无恐惧对照模型**（等价于带种内竞争的 Rosenzweig–MacArthur）。**对照模型必须由同一份代码在 `k=0` 下产生**，并另写一份独立的对照实现用于交叉验证（见 §9 AT3）。

### 3.2 平衡点（闭式，必须实现为函数并被单元测试核对）

- 全灭绝：`E0=(0,0)`。
- 无捕食者：`E1=((r0-d)/b, 0)`（要求 `r0>d`）。
- **共存平衡 `E*=(x*, y*)`**：
  - `x* = m / (c*p - m*q)`，要求 `c*p > m*q`。**注意 `x*` 与 `k` 无关。**
  - `y*` 是二次方程 `A*y**2 + B*y + C = 0` 的唯一正根，其中
    ```
    A = k*m/c
    B = m/c + k * x* * (d + b*x*)
    C = x* * (d + b*x* - r0)
    ```
    存在唯一正根 ⟺ `C<0` ⟺ `r0 > d + b*x*`。
    当 `k=0` 时退化为 `y* = (m/c)... ` 的线性解：`y*(k=0) = -C/(m/c) = (c/m)*x*(r0-d-b*x*)`。
  - 实现 `y_star(params)`：`k>0` 用二次公式取正根 `(-B+sqrt(B*B-4*A*C))/(2*A)`；`k=0` 用线性式（避免除零）。

### 3.3 雅可比、稳定性、Hopf 阈值（闭式，必须实现并被测试）

在 `E*` 处（已用平衡关系化简）：

```
J11 = x* * ( p*q*y* / (1+q*x*)**2  -  b )
J12 = -( r0*k*x* / (1+k*y*)**2 )  -  ( p*x* / (1+q*x*) )      # < 0
J21 =  c*p*y* / (1+q*x*)**2                                   # > 0
J22 = 0
```

- `trace = J11`，`det = -J12*J21 > 0`（恒正；内部平衡非鞍点）。
- **局部渐近稳定 ⟺ trace<0 ⟺ `p*q*y* < b*(1+q*x*)**2`。**
- **Hopf 阈值 `k*`**（trace=0 处）：先算临界波谷判据 `y_H = b*(1+q*x*)**2 / (p*q)`，再
  ```
  k_star = ( x*(r0 - d - b*x*) - (m/c)*y_H )
           / ( (m/c)*y_H**2 + x*(d + b*x*)*y_H )
  ```
  `k_star>0` 的存在条件：分子 `>0`，即 `x*(r0-d-b*x*) > (m/c)*y_H`。
  实现 `hopf_threshold_k(params)`：返回 `k_star`（若不存在正阈值返回 `None` 并说明系统对所有 k 已稳定）。
  **注意**：上式里的 `x*` 用 `m/(cp-mq)`（与 k 无关），`y_H` 如上；不要把 `y*` 代进去（`y_H` 是「临界 y」，不是某个 k 下的 `y*`）。

### 3.4 记忆效应模型

**(a) 离散时滞 DDE**（恐惧依赖 τ 时间前的捕食者密度）：

```
dx/dt = (r0/(1+k*y(t-tau))) * x(t) - d*x - b*x**2 - (p*x/(1+q*x))*y
dy/dt = c*(p*x/(1+q*x))*y - m*y
```
- 平衡点与无时滞相同（§3.2）。需指定 `t<=0` 的历史函数（默认常值历史 = 初值）。
- 线性化特征方程（用于解析 Hopf-in-τ，必须实现求根）：
  ```
  lambda**2 + p1*lambda + p0 + q0*exp(-lambda*tau) = 0
  p1 = -J11
  p0 = -J21 * J12_inst,   J12_inst = -(p*x*/(1+q*x*))           # 瞬时(捕食)部分
  q0 = -J21 * J12_delay,  J12_delay = -(r0*k*x*/(1+k*y*)**2)    # 延迟(恐惧)部分
  ```
  Hopf 临界 τ：令 `lambda=i*w`，分实虚部得
  ```
  cos(w*tau) = (w**2 - p0)/q0        # 实部方程
  sin(w*tau) =  p1*w / q0            # 虚部方程
  # 先解 w（取正实根）:
  w**4 + (p1**2 - 2*p0)*w**2 + (p0**2 - q0**2) = 0
  # ★用 atan2 同时利用实虚部确定正确象限(arccos 只覆盖[0,pi],会给错 tau):
  theta = atan2( p1*w/q0 , (w**2 - p0)/q0 )   # theta=w*tau, 落在 (-pi, pi]
  if theta < 0: theta += 2*pi                  # 取 [0, 2*pi)
  tau_n = (theta + 2*pi*n)/w ,  n = 0,1,2,...
  ```
  实现 `delay_hopf_tau(params)`：对每个正实根 `w` 计算 `tau_n` 序列，返回**最小正临界 `tau_0`**（及前几个 `tau_n`）。**不要直接用 `arccos`**（象限错误会让 `tau_0` 偏差一个相位）。

**(b) Caputo 分数阶（阶 α∈(0,1]）**：

```
D^alpha x = (r0/(1+k*y))*x - d*x - b*x**2 - (p*x/(1+q*x))*y
D^alpha y = c*(p*x/(1+q*x))*y - m*y
```
- 平衡点与整数阶相同。**判稳用 Matignon 条件**：稳定 ⟺ 雅可比所有特征值 `|arg(lambda_i)| > alpha*pi/2`。
- 当整数阶下为不稳定焦点（trace>0、复特征值）时，临界阶
  ```
  alpha_star = (2/pi) * arctan( 2*w_prime / trace ),   w_prime = sqrt(det - (trace/2)**2)
  ```
  `alpha < alpha_star` 时分数阶系统稳定（即分数阶记忆可稳定化）。实现 `fractional_alpha_star(params)`。
- **数值积分必须用 Adams–Bashforth–Moulton（ABM）预估–校正格式**（见 §5），步长 `h` 默认 0.01，区间足够长（如 [0, 400]）以判稳态。

---

## 4. 基准参数（默认值，已验证；单元测试以此为准）

把这些设为默认配置 `DEFAULT_PARAMS`：

```python
DEFAULT_PARAMS = dict(
    r0 = 0.72,   # 猎物出生率
    d  = 0.10,   # 猎物自然死亡率
    b  = 0.10,   # 种内竞争系数（控制有效承载，越小越"富集"）
    p  = 1.0,    # 攻击率
    q  = 1.0,    # Holling II 处理时间相关（q=0 → 线性功能反应，对照实验用）
    c  = 1.0,    # 转化效率
    m  = 0.50,   # 捕食者死亡率
    k  = 0.0,    # 恐惧强度（主角参数；默认 0 = 对照组）
)
```

**这组参数下必须复现的数值（写进单元测试，容差 1e-6 除非另注）**：

| 量 | 期望值 | 说明 |
|---|---|---|
| `x*` | **1.0** | `m/(cp-mq)=0.5/0.5`，与 k 无关 |
| `y*`（k=0） | **1.04** | `(c/m)*x*(r0-d-b*x*)=2*0.52` |
| `y_H`（临界波谷判据） | **0.4** | `b*(1+q*x*)**2/(p*q)=0.1*4` |
| **`k*`（Hopf 阈值）** | **2.0** | §3.3 闭式；数值分岔扫描应在 `k≈2.0` 处由极限环转稳定（容差 ±2%） |
| 行为（k=0） | **极限环** | `trace>0`，系统振荡 |
| 行为（k=5） | **稳定共存** | `trace<0` |

> 无量纲等价参数（可选内部使用）：`ρ=r0/m=1.44, δ=d/m=0.2, γ=b/(mq)=0.2, β=cp/(mq)=2.0`，`κ=km/p=0.5k ⟹ κ*=1.0`，`u*=qx*=1`。

---

## 5. 关键数值格式（务必正确实现）

### 5.1 ODE / DDE
- ODE：`scipy.integrate.solve_ivp`，默认 `method="RK45"`，`rtol=1e-8, atol=1e-10`，`dense_output=True`。刚性时可切 `LSODA/Radau`。
- DDE：实现 **method of steps** 或简单的固定步显式格式 + 历史插值（线性插值历史缓冲）。需支持常值历史函数 `hist(t)=x0`（`t<=0`）。

### 5.2 Caputo 分数阶 ABM 预估–校正（Diethelm 2002）—— 必须照此实现
解 `D^alpha Y = F(t,Y)`，`Y(0)=Y0`，步长 `h`，节点 `t_n=n*h`，`n=0..N`。

**预估（fractional Adams–Bashforth）**：
```
Y_pred[n+1] = Y0 + (1/Gamma(alpha)) * sum_{j=0}^{n} b[j,n+1] * F(t_j, Y[j])
b[j,n+1] = (h**alpha/alpha) * ( (n+1-j)**alpha - (n-j)**alpha )
```

**校正（fractional Adams–Moulton）**：
```
Y[n+1] = Y0 + (h**alpha/Gamma(alpha+2)) * ( F(t_{n+1}, Y_pred[n+1]) + sum_{j=0}^{n} a[j,n+1]*F(t_j, Y[j]) )
a[0,n+1]   = n**(alpha+1) - (n-alpha)*(n+1)**alpha
a[j,n+1]   = (n-j+2)**(alpha+1) + (n-j)**(alpha+1) - 2*(n-j+1)**(alpha+1)   # 1<=j<=n
a[n+1,n+1] = 1
```
- 用 `math.gamma`/`scipy.special.gamma`。向量化 `Y`（2 维）。
- **自检**：`alpha=1` 时，ABM 结果应与 `solve_ivp` 在同区间逐点接近（这是 §9 AT5）。

### 5.3 极限环指标提取
- 先积分到去暂态（丢弃前 ~70% 时间），在剩余段上：
  - `x_max,x_min,y_max,y_min`：取极值；振幅 `=x_max-x_min`。
  - 周期 `T`：对 `x(t)-mean` 做过零检测（同向过零间隔）或自相关首峰。
  - 判「是否极限环」：`x_max-x_min > tol`（如 1e-3）视为振荡，否则视为收敛到平衡。

### 5.4 分岔扫描
- 1 维：参数（如 k）取 ~200–400 个点，每点积分到稳态，记录吸引子（平衡值或环的峰谷）。为避免每点重置暂态，可**沿参数延拓初值**（用上一参数点的末态作下一点初值，正反各扫一遍以捕捉双稳态/迟滞）。
- 2 维 (k,b)：网格（如 120×120），每格判定区域类别 → 着色。

---

## 6. 实验清单（每个实验 = 一个可调用函数 + 输出图）

> 全部以 `DEFAULT_PARAMS` 为基准，按需覆盖单参数。每个实验函数应能独立运行并保存图到 `outputs/figures/`。

- **E1 时间序列与相图（对照 vs 恐惧）**：在 k=0（极限环）与 k=5（稳定）各画时间序列 + (x,y) 相平面 + nullclines。**说明恐惧把振荡变稳定。**
- **E2 平衡与稳定性核对**：打印/绘制 `x*,y*,trace,det` 随 k 的变化，标出闭式 `k*=2.0`。验证 `x*` 水平不变、`y*` 单调降。
- **E3 单参数分岔图（主图）**：以 **k∈[0,5]** 为分岔参数，画分岔图（峰谷分支 + 平衡分支），标注 Hopf 点 `k*`。正反扫描以显示是否有双稳态/迟滞。
- **E4 二维稳定性地图（创新图）**：在 **(k,b)** 平面着色区域（稳定共存 / 极限环 / 双稳态 / 灭绝），叠加解析 Hopf 曲线 `p*q*y*(k,b)=b*(1+q*x*)**2`。**回答"恐惧能否治好富集悖论"。**
- **E5 退化检查（线性功能反应）**：令 **q=0**，重做 E3 的 k 扫描，**展示无 Hopf**（恐惧不改变定性动力学）。这是一个"发现"，必须出图。
- **E6 记忆①：离散时滞**：固定 k 于稳定区（如 k=3，无时滞时稳定），以 **τ** 为分岔参数，数值找 Hopf（并打印解析 `tau_0`），展示**时滞失稳**（出现极限环 + 稳定性切换）。
- **E7 记忆②：分数阶**：取一组整数阶下**不稳定**的参数（如 k=0），用 ABM 扫 **α∈(0,1]**，展示**减小 α 重新稳定**，并标注解析 `alpha_star`。同时画 α=1（应复现 ODE）与小 α 的时间序列对比。
- **E8（stretch）恐惧函数稳健性**：把 `f` 换成 `1/(1+k*y)`、`1/(1+k*y**2)`、`exp(-k*y)`、`1/(1+k*y)**n`，比较各自 `k*` 与分岔图，论证"高恐惧稳定化"对核形式稳健。
- **E9（stretch）随机扰动**：在主模型加环境噪声 `dx = F dt + sigma*x dW`（Euler–Maruyama，固定 seed），蒙特卡洛估计灭绝概率 `P_ext(k)`，画其随 k 下降的曲线，论证"恐惧降低随机灭绝风险"。
- **E10（stretch）量化指标汇总**：把 §「指标」中的振幅、`x_min`、周期、恢复时间随 k 的曲线画在一张多子图里。

---

## 7. 期望产物（验收时检查这些文件存在且正确）

```
outputs/
  figures/
    E1_timeseries_phase_compare.png      # 对照 vs 恐惧
    E2_equilibria_stability_vs_k.png
    E3_bifurcation_k.png                 # 主分岔图，标注 k*≈2.0
    E4_stability_map_k_b.png             # 二维地图 + 解析 Hopf 曲线
    E5_linear_response_no_hopf.png       # q=0 无 Hopf
    E6_delay_bifurcation_tau.png         # 时滞失稳
    E7_fractional_alpha.png              # 分数阶稳定化
    E8_fear_function_robustness.png      # (stretch)
    E9_extinction_prob_vs_k.png          # (stretch)
    E10_metrics_vs_k.png                 # (stretch)
  results/
    closed_form_checks.json              # 闭式量与数值量对照（含 x*,y*,k*,tau_0,alpha_star）
    metrics_table.csv                    # 各 k 的指标表
  report.md                              # 自动汇总：每张图一段说明 + 关键数值 + 是否通过验收
```

- 每张图：标题、轴标签、图例齐全；分岔图标注 Hopf 点；二维地图带 colorbar/legend。
- `report.md` 用中文，逐图给"图说明 + 该图体现的结论 + 关键数值（如 k*）"，并在末尾列出 §9 验收逐条 pass/fail。

---

## 8. 代码结构（建议，可微调但保持模块清晰）

```
fearpp/
  __init__.py
  params.py            # DEFAULT_PARAMS、参数校验(cp>mq, r0>d+b*x* 等)、配置加载
  models.py            # 右端函数: rhs_fear(t,X,P), rhs_nofear(t,X,P)(独立实现,用于交叉验证),
                       #            rhs_delay(...), rhs_fractional(...);  fear_functions 字典
  equilibria.py        # x_star(P), y_star(P), all_equilibria(P)
  stability.py         # jacobian(P), trace_det(P), is_stable(P),
                       #   hopf_threshold_k(P), delay_hopf_tau(P), fractional_alpha_star(P),
                       #   matignon_stable(P, alpha)
  integrators.py       # solve_ode(...), solve_dde(...), solve_fractional_abm(...), solve_sde(...)
  analysis.py          # extract_cycle_metrics(traj), classify_regime(P),
                       #   bifurcation_1d(param_name, values, P), stability_map_2d(...)
  experiments.py       # run_E1 ... run_E10, run_all()
  plotting.py          # 统一风格的画图函数
  report.py            # 生成 report.md / closed_form_checks.json / metrics_table.csv
tests/
  test_equilibria.py   # 核对 x*=1.0, y*(k=0)=1.04 等
  test_stability.py    # 核对 k*=2.0, trace 符号, q=0 无 hopf
  test_integrators.py  # ABM(alpha=1) ≈ RK45; 正性; k=0 模型 == 独立对照实现
run_all.py             # 一键：跑全部实验 + 生成 outputs/
README.md              # 如何安装、如何 `python run_all.py`、依赖、复现说明
```

**函数签名约定**：参数统一用 dict `P`（含 §4 的键）。轨迹返回 `dict(t=..., x=..., y=...)` 或 `(t, X)`。所有公开函数写 docstring（输入/输出/单位/对应方程编号）。

---

## 9. 验收标准（Acceptance Tests，必须全部通过；写成 pytest）

- **AT1 平衡点闭式**：`DEFAULT_PARAMS` 下 `x_star=1.0`、`y_star(k=0)=1.04`、`y_H=0.4`（容差 1e-6）。
- **AT2 Hopf 阈值**：`hopf_threshold_k(DEFAULT_PARAMS)==2.0`（解析，容差 1e-6）；**数值分岔扫描**在 `k∈[0,5]` 上的失稳→稳定相变点落在 `2.0±0.04`（容差 2%）。`k=0` 振荡、`k=5` 收敛。
- **AT3 对照一致性**：`rhs_fear` 在 `k=0` 与**独立实现**的 `rhs_nofear` 对同一初值、同一时间网格逐点一致（max abs diff < 1e-8）。
- **AT4 线性功能反应无 Hopf**：令 `q=0`，扫 `k∈[0,10]`，**任何 k 都不出现极限环**（振幅恒 < 1e-3），系统恒稳定。
- **AT5 分数阶退化**：ABM 在 `alpha=1` 与 `solve_ivp` 在 `[0,200]`、同初值下逐点接近（相对误差 < 1e-2）。
- **AT6 正性与有界性**：从若干正初值出发，所有轨道保持 `x,y≥0` 且不发散（除非判定为真实灭绝即趋 0）。
- **AT7 时滞失稳存在性**：在 `k=3`（无时滞稳定）下，存在 `tau>tau_0` 使系统出现持续振荡；数值 Hopf 的 `tau` 与解析 `delay_hopf_tau` 的 `tau_0` 接近（容差 5%）。
- **AT8 分数阶稳定化存在性**：在整数阶不稳定的参数下，存在 `alpha<alpha_star` 使 ABM 轨道收敛到平衡；阈值与解析 `fractional_alpha_star` 接近（容差 5%）。
- **AT9 全流程**：`python run_all.py` 无错跑完，生成 §7 的全部核心文件（E1–E7 + results + report）。

> **若某个解析量与数值结果不一致**：以**单元测试 + 重新检查实现**为准，不要为"凑"结果改容差。基准参数的闭式值（`x*=1.0`、`y*(0)=1.04`、`k*=2.0`）是经过推导验证的硬基准。

---

## 10. 实现顺序（建议的提交节奏）

1. `params.py` + `equilibria.py` + `stability.py` → 通过 **AT1, AT2(解析部分)**。
2. `models.py` + `integrators.py`(ODE) + `analysis.extract_cycle_metrics` → 通过 **AT3, AT6**；产出 **E1, E2**。
3. `analysis.bifurcation_1d` → 通过 **AT2(数值), AT4**；产出 **E3, E5**。
4. `analysis.stability_map_2d` → 产出 **E4**。
5. `integrators.solve_dde` + `stability.delay_hopf_tau` → 通过 **AT7**；产出 **E6**。
6. `integrators.solve_fractional_abm` + Matignon → 通过 **AT5, AT8**；产出 **E7**。
7. `report.py` + `run_all.py` → 通过 **AT9**。
8. （时间允许）E8–E10 stretch。

每步跑通对应 AT 再进入下一步；遇到不一致先回看 §3 方程与 §4 基准值。

---

## 11. 重要陷阱清单（实现时反复对照）

1. **`x*` 与 k 无关**：若你的代码里 `x*` 随 k 变，必有 bug（恐惧只在猎物方程、只乘出生项）。
2. **Hopf 阈值用 `y_H` 不用 `y*`**：`k*` 公式里的 `y_H=b(1+qx*)²/(pq)` 是"临界 y"，别把某个 `y*` 代进去。
3. **`k=0` 的 `y*` 走线性式**：二次公式在 `k=0` 时 `A=0` 会除零，需分支处理。
4. **分数阶禁用 RK45**：必须 ABM；α=1 自检通过才算对。
5. **DDE 要历史函数**：`t≤0` 的历史不可省，默认常值历史 = 初值。
6. **去暂态再提指标**：极限环振幅/周期必须在丢弃暂态后提取，否则被初始振荡污染。
7. **双稳态需正反扫 + 扫初值**：亚临界 Hopf 区只单向扫会漏掉迟滞/双稳态；E3/E4 要正反扫描，必要时网格化初值。
8. **判"灭绝"要区分数值发散 vs 轨道趋 0**：设定阈值（如 `x<1e-6` 持续）判真实灭绝，发散则视为参数不可行并报告。
9. **参数可行性先校验**：运行任何实验前用 `cp>mq` 与 `r0>d+b*x*` 过滤，跳过不可行参数并记录。
10. **图要标 Hopf 点**：E3 必须把 `k*≈2.0` 标在图上（竖虚线 + 文本），这是论文最关键的视觉证据。

---

## 12. 交付与文档

- 顶层 `README.md`：环境/依赖、`python run_all.py` 用法、产物位置、如何改参数复现、（随机实验）seed 说明。
- 代码全部含 docstring；关键公式处注释对应本说明的方程编号（如 `# §3.3 Hopf threshold`）。
- `report.md`：中文，逐图说明 + 关键数值 + 验收逐条结论。
- 所有结果**一键可复现**：删掉 `outputs/` 后重跑 `run_all.py` 应得到一致的图与数值。

> 完成标准：**§9 的 AT1–AT9 全绿**，且 §7 的 E1–E7 图与 `report.md` 生成完整、数值与闭式基准（`x*=1.0`、`y*(0)=1.04`、`k*=2.0`）一致。
