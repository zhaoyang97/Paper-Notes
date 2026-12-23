---
title: >-
  [论文解读] The Road Taken: The Role of Optimizers at the Edge of Stability
description: >-
  [ICLR 2027][优化/理论][稳定性边缘] 本文指出经典稳定性边缘（EoS）理论因默认优化器总是占据最大曲率特征方向而存在高达 $\times 21.1$ 的优化器相关系统偏移，并基于优化器实际执行的更新方向提出「学习阻抗」$\zeta$ 与「实现稳定性边缘」$\hat{\zeta}$，在消除系统偏移的同时将计算开销降低 95.3%。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "稳定性边缘"
  - "学习阻抗"
  - "一阶优化器"
  - "方向平滑度"
  - "根轨迹分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/the_road_taken_the_role_of_optimizers_at_the_edge_of_stability/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/the_road_taken_the_role_of_optimizers_at_the_edge_of_stability/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Road Taken: The Role of Optimizers at the Edge of Stability

**会议**: ICLR 2027  
**arXiv**: [2608.18415](https://arxiv.org/abs/2608.18415)  
**OpenReview**: [https://openreview.net/forum?id=jEb5mFuMoP](https://openreview.net/forum?id=jEb5mFuMoP)  
**领域**: 优化/理论  
**关键词**: 稳定性边缘, 学习阻抗, 一阶优化器, 方向平滑度, 根轨迹分析  
**网页版**: [https://papernotes.org/ICLR2027/optimization/the_road_taken_the_role_of_optimizers_at_the_edge_of_stability/](https://papernotes.org/ICLR2027/optimization/the_road_taken_the_role_of_optimizers_at_the_edge_of_stability/)  

## 一句话总结
本文指出经典稳定性边缘（EoS）理论因默认优化器总是占据最大曲率特征方向而存在高达 $\times 21.1$ 的优化器相关系统偏移，并基于优化器实际执行的更新方向提出「学习阻抗」$\zeta$ 与「实现稳定性边缘」$\hat{\zeta}$，在消除系统偏移的同时将计算开销降低 95.3%。

## 研究背景与动机
深度学习训练动力学中最引人注目的现象之一是稳定性边缘（Edge of Stability, EoS）：在非凸损失面上，梯度下降（GD）并不会严格遵守经典下降引理的约束 $\eta \lambda_{\max}(\mathbf{H}) \le 2$，而是让最大曲率（sharpness）逐步攀升或回落至 $2/\eta$ 附近并持续悬停。后续工作（Cohen et al., 2023 等）将该框架推广至带预处理矩阵 $\mathbf{P}$ 和动量项 $\beta$ 的有状态优化器，将其统一写为相对稳定性边缘 $\chi := \eta S \Gamma / 2 \le 1$，其中 $S = \lambda_{\max}(\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2})$ 为预处理后的最大特征值，$\Gamma$ 为动量引入的增益因子。

然而，作者在 CIFAR-10 全批量训练上系统评测了 14 种一阶优化器后发现，真实轨迹的悬停位置远非 $\chi = 1$，而是呈现出强烈依赖优化器家族的系统性偏离，取值跨度从 $0.79$ 到 $21.07$。即便没有任何动量或预处理的朴素 GD（$\mathbf{P}=I, Q\equiv 1, \Gamma=1$），其 $\chi$ 中位数也会随学习率增大攀升至 $1.624$；复杂滤波器如 QHM 和双极点级联滤波器（Grokfast 风格）分别达到 $1.576$ 和 $2.646$；而 AdaGrad 在大步长下更是飙升至 $21.070$。这种系统性违背暴露了既有理论隐含的一个脆弱假设——「占据假设（occupation hypothesis）」，即优化器在训练中始终沿着最坏情况的最大特征方向 $\mathbf{v}_{\max}$ 执行更新，从而把“可用谱边界”误当成了“实际动态边界”。

要解开这一矛盾，就不能只盯着损失面的静态最大曲率，而必须回到优化器实际迈出的那一步更新方向 $\mathbf{u}_t$ 上去审视局域动力学。**核心 idea：用沿实际更新射线的割线曲率损耗与梯度-更新对齐度的比值定义「学习阻抗」$\zeta = B/A$，证明它可精确分解为经典边缘 $\chi$、空间参与度 $\varsigma$ 与时间校准度 $\tau$ 三项（$\zeta = \chi \varsigma / \tau$），并以其滑动中位数 $\hat{\zeta}$ 作为消除优化器偏移的「实现稳定性边缘」。**

## 方法详解

### 整体框架
本文将一阶有状态优化器统一建模为「预处理矩阵 $\mathbf{P}_t$ + 因果梯度滤波器 $Q_t$」驱动的离散时间动力学系统 $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{u}_t$，其中 $\mathbf{u}_t = \mathbf{P}_t^{-1}(Q_t * \mathbf{g}_{\le t})_t$。在此统一视角下，框架包含四个递进环节：首先在频域通过根轨迹导出任意滤波器的广义最坏情况边界 $\chi$；其次在参数空间沿实际执行步长 $\mathbf{u}_t$ 定义无需 Hessian 矩阵向量积（HVP）的学习阻抗 $\zeta$；随后通过对数三因子分解将 $\zeta$ 与 $\chi$ 精确桥接，在线诊断空间与时间失配；最后利用振荡模态下的 Cauchy 分布统计特性，用滑动中位数 $\hat{\zeta}$ 稳健刻画实现稳定性边缘。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["输入：梯度历史 g≤t、实际更新 u_t<br/>步长 η 与单步损失变化 ΔL"]
    D1["有状态优化器的广义稳定性边缘<br/>根轨迹逃逸增益 Γ → 最坏谱边界 χ"]
    D2["沿实际更新方向的学习阻抗<br/>割线曲率损耗 B / 对齐度 A → ζ = B/A"]
    D3["精确三因子分解与对数阻抗诊断<br/>log|ζ| = log χ + log|ς| - log|τ|"]
    D4["振荡动力学下的实现稳定性边缘<br/>51 步滑动中位数 ζ̂ 与 Cauchy IQR 恢复"]
    OUT["输出：无优化器偏移的动态边界 ζ̂ ≈ 1<br/>与在线时空预算诊断"]

    IN --> D1
    IN --> D2
    D1 --> D3
    D2 --> D3
    D3 --> D4
    D4 --> OUT
```

### 关键设计

**1. 有状态优化器的广义稳定性边缘：把动量系数推广为任意因果滤波器的根轨迹逃逸增益**

既有 EoS 理论只针对 Heavy Ball 和 Nesterov 等单极点动量给出了特例公式 $\Gamma(\beta)$，并且默认失稳一定发生在 Nyquist 频率 $z = -1$（周期-2 振荡）。面对 QHM、并行双动量以及 Grokfast 风格的级联双极点滤波器时，既有公式要么无法定义，要么因相位滞后超过临界线而严重高估稳定步长。

作者在冻结二次型下对预处理特征基做精确模态解耦，将沿特征值 $\lambda$ 方向的递归写为 $z$ 域特征方程 $z - 1 + \eta \lambda Q(z) = 0$（约定直流增益归一化 $Q(1)=1$）。由离散控制理论，系统稳定的充要条件是所有闭环极点位于单位圆内。因此，根轨迹首次穿越单位圆的正实增益 $k_\star(Q)$ 定义了普适的滤波器增益标尺 $\Gamma := 2 / k_\star(Q)$：

$$k_\star(Q) = \min_{\omega \in \Omega_+(Q)} \left| \frac{1 - e^{i\omega}}{Q(e^{i\omega})} \right|, \quad \Omega_+(Q) := \left\{ \omega \in (0, \pi] : \frac{1 - e^{i\omega}}{Q(e^{i\omega})} \in \mathbb{R}_{>0} \right\}$$

从而得到任意有状态优化器的精确二次型稳定条件 $\chi := \eta S \Gamma / 2 \le 1$。作者证明所有正权重单极点混合（涵盖 GD、Heavy Ball、Nesterov、Adam 系列、QHM 和并行双动量）都只在 Nyquist 频率 $\omega_\star = \pi$ 逃逸，精确还原 $\Gamma = Q(-1)$；而级联双极点滤波器因两级相位滞后叠加，在 $\beta > 1/3$ 时就会在内部频率 $\omega_\star < \pi$ 提前逃逸，此时 $\Gamma \neq Q(-1)$，必须由根轨迹求得。

**2. 沿实际更新方向的学习阻抗：直接沿执行射线度量曲率损耗与学习功率之比**

即便把 $\Gamma$ 推广到任意滤波器，$\chi \le 1$ 仍然只刻画“最坏特征方向”的谱边界。如果优化器实际走的方向 $\mathbf{u}_t$ 并不落在最大特征空间，用 $\lambda_{\max}$ 预测稳定边界就会产生巨大偏移。

本文沿当前参数到下一步参数的射线 $\boldsymbol{\theta}(s) = \boldsymbol{\theta} - s \mathbf{u}$ 对损失函数做精确泰勒展开，引入沿射线的加权割线 Hessian $\bar{\mathbf{H}}_{\eta, \mathbf{u}} := 2 \int_0^1 (1-r)\nabla_{\boldsymbol{\theta}}^2 \mathcal{L}(\boldsymbol{\theta} - r\eta \mathbf{u})\mathrm{d}r$，将单步损失变化精确拆为两项：$\Delta \mathcal{L} = -\eta A + \eta B$。其中梯度-更新对齐度 $A := \mathbf{g}^\top \mathbf{u} = -\mathrm{d}\mathcal{L}/\mathrm{d}s$ 代表优化器瞬时输出的「学习功率」，曲率负载 $B := \frac{\eta}{2}\mathbf{u}^\top \bar{\mathbf{H}}_{\eta, \mathbf{u}} \mathbf{u}$ 代表损失面曲率吃掉的「功率耗散」。两者的无量纲比值即为学习阻抗（learning impedance）：

$$\zeta := \frac{B}{A} = \frac{A + \Delta \mathcal{L}/\eta}{A} = 1 + \frac{\Delta \mathcal{L}}{\eta \mathbf{g}^\top \mathbf{u}}$$

这一定义有两重优势：一方面，它在物理上直接度量了单步潜在下降量有多少被二阶及高阶曲率抵消（$\zeta < 1$ 表示损失严格下降，$\zeta = 1$ 为盈亏平衡点）；另一方面，最终表达式只依赖当前梯度 $\mathbf{g}$、更新向量 $\mathbf{u}$ 和标量损失差 $\Delta \mathcal{L}$，完全无需估算最大特征值或计算任何 HVP，在全批量设定下既精确又极其廉价。

**3. 精确三因子分解与对数阻抗诊断：用恒等式把系统偏移拆解为空间与时间两笔账**

为了解释为什么不同优化器在 $\chi$ 上偏移方向和幅度截然不同，作者将学习阻抗 $\zeta$ 严格恒等分解为三个无量纲因子的乘积：

$$\zeta = \frac{\eta S \Gamma}{2} \cdot \frac{\mathbf{u}^\top \bar{\mathbf{H}}_{\eta, \mathbf{u}} \mathbf{u}}{S \|\mathbf{u}\|_{\mathbf{P}}^2} \cdot \frac{\|\mathbf{u}\|_{\mathbf{P}}^2}{\Gamma \mathbf{g}^\top \mathbf{u}} = \chi \frac{\varsigma}{\tau}$$

其中，空间参与度 $\varsigma := D^{\|\cdot\|_{\mathbf{P}}}/S$ 度量实际更新方向所激发的方向平滑度占最大曲率 $S$ 的比例（落在最大特征方向时 $\varsigma = 1$，否则 $\varsigma < 1$）；时间校准度 $\tau := \Gamma A / \|\mathbf{u}\|_{\mathbf{P}}^2$ 度量滤波后的梯度流与逃逸模态预测功率的相位一致程度（无动量 GD 恒有 $\tau \equiv 1$）。

由此直接得到重合定理（Corollary 5.1）：$\zeta = \chi$ 当且仅当 $\varsigma = \tau$。这立刻澄清了所有实验反常：GD 因 $\tau \equiv 1$ 必然满足 $\zeta = \chi \varsigma$，所以 $\chi > 1$ 的偏移完全来自梯度方向未占满最大特征空间（$\varsigma < 1$）；AdaGrad 高达 $21.1$ 的极端偏移同样主要被极小的空间参与度 $\varsigma$ 抵消；而 Adam/AdamW/Heavy Ball 之所以看似贴合 $\chi \approx 1$，并非它们满足了最坏模态占据（$\varsigma = 1$），而是空间参与度与时间校准度恰好相互抵消（$\varsigma \approx \tau$）。取对数后得到可加恒等式 $\log|\zeta| = \log \chi + \log|\varsigma| - \log|\tau|$，即可绘制「阻抗堆叠图（impedance stack plot）」，在线直观揭示优化器如何在空间预算与时间校准之间动态博弈。

**4. 振荡动力学下的实现稳定性边缘：用 Cauchy 分布中位数稳健恢复动态稳定边界**

在稳定性边缘附近，训练轨迹常出现高频振荡甚至瞬时负对齐（$A_t < 0 \Rightarrow \zeta_t < 0$），因此瞬时值 $\zeta_t$ 波动剧烈，无法直接作为平滑边界。

作者在冻结二次型下分析共轭特征根 $r e^{\pm i\omega}$ 驱动的振荡模态 $x_t = C r^t \cos(\phi_0 + t\omega)$，证明当相位 $\phi_t \bmod \pi$ 均匀分布时，瞬时阻抗 $\zeta_t = \frac{1 - r\cos\omega}{2} + \frac{r\sin\omega}{2}\tan\phi_t$ 弱收敛到 Cauchy 分布（位置参数 $m = (1 - r\cos\omega)/2$，尺度参数 $\gamma = (r\sin\omega)/2$）。这一结论说明，训练中偶尔出现的负对齐 $\zeta_t < 0$ 并非异常病态，而是非 Nyquist 振荡下 Cauchy 长尾分布的自然结果，其概率为 $(\pi - \omega)/(2\pi)$。更关键的是，中位数与四分位距（IQR）精确锁定了模态谱半径 $r$：

$$\bigl(1 - 2\operatorname{Med}(\zeta)\bigr)^2 + \operatorname{IQR}(\zeta)^2 = r^2$$

对于所有在 Nyquist 频率 $\omega = \pi$ 逃逸的常规优化器，分布退化为常数 $\zeta_t = (1+r)/2$，谱临界点 $r = 1$ 精确对应 $\hat{\zeta} := \operatorname{Med}(\zeta) = 1$；而有限窗口稳健性命题（Proposition 6.2）进一步保证，即使存在相位偏差或至多近半数观测受污染，滑动中位数仍能稳健收敛。实践中作者采用 51 步滑动中位数 $\hat{\zeta}_t^{51}$ 作为「实现稳定性边缘」，在噪声抑制与响应延迟之间取得最佳平衡（对非 Nyquist 的双极点滤波器，还可联合 IQR 通过 $\mathcal{R}(\zeta)$ 恢复 $r$）。

### 损失函数 / 训练策略
实验完全沿用 Cohen et al. (2023) 的标准全批量 EoS 评测基准：在 CIFAR-10 全部 50,000 张训练样本（不打乱、单全批量）上训练 5 层全连接 MLP（每层宽 200、$\tanh$ 激活、共 777k 参数），损失函数为平均交叉熵损失。评测涵盖 14 种优化器（归约为 8 种不同因果滤波器 $Q$），每种优化器在对应区间内按等比网格扫描 5 个学习率（如 GD 为 $0.02\text{--}0.2$，Adam/AdamW 为 $3\times 10^{-5}\text{--}10^{-3}$，AdaGrad 为 $10^{-2}\text{--}10^{-1}$）。对每个轨迹，统计首次进入 $\chi > 0.75$ 到最后退出 $\chi < 0.75$ 区间内的中位数作为观测边界；在线计算 $\zeta$ 仅需保存当前梯度与更新内积，零 HVP 开销。

## 实验关键数据

### 主实验
在 CIFAR-10 全批量训练（5×200 $\tanh$ MLP）上，14 种优化器的经典相对边缘 $\chi = \eta S \Gamma / 2$ 表现出跨度高达 $\times 21.1$ 的系统偏移，而本文提出的实现稳定性边缘 $\zeta$ 区间及 51 步滑动中位数 $\hat{\zeta}_{51}$ 在所有家族上均紧密收敛于 $1.0$ 附近（数据摘自正文第 3、6 节及附录 Table 6）：

| 优化器家族 | $\eta_1$–$\eta_5$ 上的 $\chi$ 中位数范围 | $\chi$ 家族中心 | $\zeta$ 观测范围 | $\hat{\zeta}_{51}$（典型） | 偏移机制归因（Corollary 5.2） |
|------------|------------------------------------------|-----------------|------------------|-----------------------------|-------------------------------|
| GD | 0.904–1.624 | 1.124 | 0.0001–0.9911 | 0.983 | (Q3) $\tau\equiv 1$，$\varsigma<1$ 补偿 |
| Heavy Ball | 0.820–0.964 | 0.949 | 0.0003–0.8870 | 0.983 | $\Gamma$ 缩放后 $\varsigma\approx\tau$ 近似重合 |
| Nesterov | 0.836–1.123 | 1.060 | -0.00002–0.9780 | — | 轻度 $\varsigma/\tau$ 失配 |
| Adam | 0.927–0.980 | 0.960 | 0.1777–0.9487 | 0.964 | $\Gamma$ 缩放后 $\varsigma\approx\tau$ 近似重合 |
| AdamW | 0.956–1.023 | 0.971 | 0.1158–0.9368 | 0.919 | 与 Adam 一致，与 weight decay 无关 |
| RMSProp | 1.349–1.646 | 1.222* | 0.9782–1.0119 | — | (Q2)–(Q3) 自适应预处理漂移 + 非最大方向 |
| AdaGrad | **1.424–21.070** | 1.248* | 0.9822–1.0112 | 1.002 | (Q2)–(Q3) 极端偏移被极小 $\varsigma$ 抵消 |
| QHM (0.9, 0.7) | 0.961–1.576 | 1.100 | 0.0003–1.0016 | 1.000 | 中度 $\chi$ 偏移，Nyquist 逃逸 |
| Grokfast (0.4/0.7) | 0.982–2.646 | 1.021 | 0.0002–0.9646 | — | (Q4) 非 Nyquist 逃逸（$\omega_\star=0.263\pi$） |
| Grokfast (0.7/0.85) | 0.988–2.049 | 1.040 | 0.0004–0.4766 | — | (Q4) 非 Nyquist 逃逸（$\omega_\star=0.088\pi$） |

为验证广义根轨迹公式（Proposition 2.1）在冻结二次型 $f(x)=\frac{1}{2}x^2$ 上的精确性（605 次扫描，附录 Table 3），作者对比了根轨迹预测阈值 $2/\Gamma_{\mathrm{exp}}$、朴素 Nyquist 预测 $2/Q(-1)$ 与实测失稳步长区间：

| 滤波器 | 根轨迹预测 $2/\Gamma_{\mathrm{exp}}$ | 朴素 Nyquist 预测 $2/Q(-1)$ | 逃逸频率 $\omega_\star/\pi$ | 实测稳定/失稳 $\eta$ 边界 |
|--------|--------------------------------------|-----------------------------|-----------------------------|----------------------------|
| GD | 2.000 | 2.000 | 1.000 | [2.000, 2.010] |
| EMA-HB ($\beta=0.9$) | 38.000 | 38.000 | 1.000 | [37.81, 38.00] |
| QHM ($\beta=0.9, \nu=0.7$) | 5.9375 | 5.9375 | 1.000 | [5.908, 5.938] |
| two-pole (0.4/0.7) | **2.571** | 26.44 | 0.263 | **[2.571, 2.584]** |
| two-pole (0.7/0.85) | **0.681** | 139.8 | 0.088 | **[0.681, 0.684]** |

### 消融实验
下表对比了分解式各项在单步全批量 Adam（777k 参数、batch=50k、8 步 Lanczos、单张 RTX 5090）下的计算与显存开销（正文 Table 1）：

| 诊断分量 | 计算方式 | HVP 次数 | 单步耗时 (ms) | 峰值显存 (MiB) | 说明 |
|----------|----------|----------|---------------|----------------|------|
| $\chi = \eta S \Gamma / 2$ | $k$ 步 Lanczos 求最大特征值 | 8 | 110.15 ± 2.56 | 767.3 | 经典 EoS，近似且昂贵 |
| $\varsigma = 2B/(\eta S \|\mathbf{u}\|_{\mathbf{P}}^2)$ | $k$ 步 Lanczos 求最大特征值 | 8 | 114.84 ± 1.15 | 767.3 | 仅用于离线空间参与度归因 |
| $\tau = \Gamma A / \|\mathbf{u}\|_{\mathbf{P}}^2$ | 梯度向量内积 | 0 | 5.22 ± 0.00 | 305.4 | 零 HVP，极低开销 |
| $\zeta = B/A$ | 梯度向量内积 + 损失差 | **0** | **5.20 ± 0.01** | **305.4** | **耗时降低 95.3%，显存降低 60.2%，且精确** |

此外，针对高阶项与窗口统计的专项分析表明：将空间参与度 $\varsigma$ 与仅含二阶 Hessian 的 $\varsigma_2 := \mathbf{u}^\top \mathbf{H} \mathbf{u}/(S\|\mathbf{u}\|_{\mathbf{P}}^2)$ 对比（Figure 5），两者幅值非常接近，说明高阶项虽负责越界后的自稳定，但对 $\hat{\zeta}$ 幅值本身贡献很小；而在滑动窗口统计量选择上（Appendix E.2），中位数 $\hat{\zeta}_t^N$ 随窗口增大收敛远快于 IQR 和联合统计量 $\mathcal{R}(\zeta)$，因此 $N=51$ 是兼顾抗噪与响应速度的理想默认设置。

### 关键发现
- **最坏模态占据假设普遍失效**：即便对最简单的全批量 GD（$\tau \equiv 1$），当学习率增大时，梯度方向也并未锁死在 $\mathbf{v}_{\max}$ 上（$\varsigma < 1$），导致 $\chi$ 系统性超过 1（最高 1.624），而 $\hat{\zeta}_{51} = 0.983$ 始终紧贴 1。
- **Adam 贴合 $\chi \approx 1$ 是“双重抵消”而非理论成立**：对数阻抗堆叠图显示，Adam 的 $\log|\varsigma|$ 与 $\log|\tau|$ 均为负值且大小相近，二者在比值 $\varsigma/\tau$ 中相互抵消，才制造出 $\chi \approx \zeta \approx 1$ 的表象；且 Adam 与 AdamW 中心几乎相同（0.960 vs. 0.971），排除了权重衰减的干扰。
- **级联双极点滤波器彻底打破 Nyquist 判据**：在冻结二次型上，two-pole (0.7/0.85) 的朴素 Nyquist 边界 $2/Q(-1) = 139.8$ 比真实失稳步长 $0.681$ 高出逾 200 倍，而本文的根轨迹边界 $2/\Gamma = 0.681$ 精确命中，证明高阶滤波器的相位滞后必须纳入频域根轨迹分析。

## 亮点与洞察
- **用“实际走的路（The Road Taken）”替代“最坏方向”**：论文以一个极其简洁的物理类比——学习功率 $A$、曲率耗散 $B$ 与学习阻抗 $\zeta = B/A$——重构了 EoS 理论。它无需任何近似或 HVP 就能精确计算，既把理论从静态几何拉回动态执行轨迹，又带来了 95.3% 的提速。
- **$\log|\zeta| = \log\chi + \log|\varsigma| - \log|\tau|$ 是一把极佳的在线手术刀**：将抽象的优化器偏移拆解为可加的三项后，研究者可以直接在训练过程中监控到底是曲率变尖（$\chi$）、更新方向转向低曲率子空间（$\varsigma$），还是动量滤波器相位失配（$\tau$）主导了当前步的稳定性，这一诊断工具可直接迁移到自定义优化器调试与自适应步长/动量调度设计中。
- **为“负梯度对齐”正名**：通过证明振荡模态下的 $\zeta_t$ 服从 Cauchy 分布，论文揭示了训练中偶发的 $\mathbf{g}_t^\top \mathbf{u}_t < 0$（如 Cautious Optimizers 等工作关注的负对齐现象）并不必然是优化器故障，而是非 Nyquist 振荡相位的必然统计副产品。

## 局限与展望
- **仅限于全批量确定性设定**：作者明确指出，本文的全部精确恒等式与实验均建立在全批量训练之上；在 mini-batch SGD 中，相邻两步的损失面 $\mathcal{L}_t$ 本身在随机跳动，导致 $\Delta \mathcal{L}$ 混入采样噪声，使 $\zeta = B/A$ 的估计与解释变得复杂。将其推广至随机稳定性边缘（EoSS）是关键的后续方向。
- **实验模型与任务规模较窄**：实证评测主要集中在 CIFAR-10 上的 5×200 $\tanh$ MLP（遵循 Cohen et al. 基准）以及一维/二维二次型，尚未在现代 Transformer（带 LayerNorm/RMSNorm、残差连接与 ReLU/GELU）或大规模视觉/语言模型上检验 $\hat{\zeta}$ 的诊断效果。
- **向在线自适应优化器转化**：既然 $\zeta_t$ 几乎零开销且直接反映单步学习效率与稳定性边界，未来可直接基于 $\hat{\zeta}_t^N$ 设计闭环学习率或动量滤波器参数控制器，主动将训练维持在高效且稳定的阻抗区间内。

## 相关工作与启发
- **vs Cohen et al. (2021, 2023)**：Cohen 系列工作奠定了 GD 与自适应动量优化器的经典 EoS 框架 $\eta S \Gamma \le 2$，但依赖最大特征值 $S$ 且仅覆盖单极点动量；本文用根轨迹将 $\Gamma$ 推广到任意因果滤波器，并证明经典边界仅在满足二次型、冻结预处理、最大模态占据和 Nyquist 周期-2 振荡四条件（Q1–Q4）时才与实际动态边界重合。
- **vs 方向平滑度工作（Lee & Jang, 2023; Mishkin et al., 2024; Islamov et al., 2026）**：这些工作已经意识到沿更新方向的方向平滑度比全局 $L$-smoothness 更能刻画收敛，但仍未将其与有状态滤波器的时间增益 $\Gamma$ 和振荡统计结合；本文通过 $\zeta = \chi \varsigma / \tau$ 精确吸收了方向平滑度（作为 $\varsigma$ 的分子），并补齐了时间校准因子 $\tau$ 与 Cauchy 中位数统计。
- **vs 滤波与控制视角的优化器分析（Lessard et al., 2016; Lee et al., 2024; Lee & Lee, 2026）**：本文延续了将动量视为 LTI 滤波器的控制论脉络，但将其首次系统接入 EoS 稳定性分析，解释了为何 Grokfast 等双极点级联滤波器会因内部频率逃逸而彻底偏离 $Q(-1)$。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从“最坏特征方向”转向“实际执行射线”并导出精确三因子恒等式与 Cauchy 统计，视角极具启发性。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 14 种优化器×5 学习率网格及 605 次二次型扫描，理论验证扎实，但局限于全批量 MLP 基准。
- 写作质量: ⭐⭐⭐⭐⭐ 物理直觉、控制论推导与几何诊断层层递进，反例与可视化（堆叠图、根轨迹）极其清晰。
- 价值: ⭐⭐⭐⭐⭐ 既修正了 EoS 领域长期忽视的系统性偏移，又提供了零 HVP、省时 95.3% 的实用在线训练诊断工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Generalization Below the Edge of Stability: The Role of Data Geometry](../../ICLR2026/optimization/generalization_below_the_edge_of_stability_the_role_of_data_geometry.md)
- [\[NeurIPS 2026\] Edge of Stochastic Stability: Revisiting the Edge of Stability for SGD](../../NeurIPS2026/optimization/edge_of_stochastic_stability_revisiting_the_edge_of_stability_for_sgd.md)
- [\[ICLR 2027\] On the Stability and Convergence of Flow Map Training](on_the_stability_and_convergence_of_flow_map_training.md)
- [\[ICLR 2027\] To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters](to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters.md)
- [\[ICML 2026\] Conflicting Biases at the Edge of Stability: Norm versus Sharpness Regularization](../../ICML2026/optimization/conflicting_biases_at_the_edge_of_stability_norm_versus_sharpness_regularization.md)

</div>

<!-- RELATED:END -->
