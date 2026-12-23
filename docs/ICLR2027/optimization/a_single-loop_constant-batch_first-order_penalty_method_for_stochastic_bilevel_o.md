---
title: >-
  [论文解读] A Single-Loop, Constant-Batch First-Order Penalty Method for Stochastic Bilevel Optimization
description: >-
  [ICLR 2027][优化/理论][随机双层优化] 本文针对非凸-强凸随机双层优化提出单循环、常数批量全一阶罚函数算法 SICO，通过每步投影耦合下层迭代与指数移动平均稳定上层超梯度估计，在标准有界方差下达到 $O(\kappa^{11}\epsilon^{-6})$、在均方光滑下达到 $O(\kappa^9\epsilon^{-4})$ 的最优已知样本复杂度。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "随机双层优化"
  - "一阶罚函数法"
  - "单循环算法"
  - "常数批量"
  - "收敛率分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Single-Loop, Constant-Batch First-Order Penalty Method for Stochastic Bilevel Optimization

**会议**: ICLR 2027  
**arXiv**: [2610.07290](https://arxiv.org/abs/2610.07290)  
**OpenReview**: [https://openreview.net/forum?id=Z8CJon2kYe](https://openreview.net/forum?id=Z8CJon2kYe)  
**领域**: 优化/理论  
**关键词**: 随机双层优化, 一阶罚函数法, 单循环算法, 常数批量, 收敛率分析  
**网页版**: [https://papernotes.org/ICLR2027/optimization/a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o/](https://papernotes.org/ICLR2027/optimization/a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o/)  

## 一句话总结
本文针对非凸-强凸随机双层优化提出单循环、常数批量全一阶罚函数算法 SICO，通过每步投影耦合下层迭代与指数移动平均稳定上层超梯度估计，在标准有界方差下达到 $O(\kappa^{11}\epsilon^{-6})$、在均方光滑下达到 $O(\kappa^9\epsilon^{-4})$ 的最优已知样本复杂度。

## 研究背景与动机
非凸-强凸（NC-SC）随机双层优化（SBO）广泛用于超参数优化、数据超清洗和元学习。传统方法通过隐函数定理估计超梯度，必须计算 Hessian 逆或 Hessian/Jacobian 向量积，在大规模模型上计算与显存开销高昂。为彻底摆脱二阶预言机，近年涌现出一批基于值函数罚函数重述的全一阶方法（如 F2SA、F3SA、F2BSA、F3BSA 和 Stoc-SGHA），将下层最优性差距作为惩罚项并只用普通随机梯度求解。

然而，现有全一阶方法在算法简洁性与理论最优复杂度之间一直存在尖锐矛盾。为了把罚函数代理目标的逼近误差压到 $O(\epsilon)$，惩罚系数 $\lambda$ 必须取到 $\Theta(\epsilon^{-1})$，这会把下层追踪误差与上层随机梯度噪声放大 $O(\lambda^2)$ 倍。因此，能达到最优已知复杂度 $O(\epsilon^{-6})$（仅有界方差）或 $O(\epsilon^{-4})$（附加下层均方光滑）的方法，要么依赖双层嵌套循环（Kwon et al., 2024; F2BSA/F3BSA），要么要求随精度增长的超大批量 $O(\epsilon^{-4})$ 或 $O(\epsilon^{-2})$（Kwon et al., 2024; Stoc-SGHA），甚至两者兼有；而真正做到单循环且常数批量的方法（F2SA、Yang 2026）在有界方差下只停留在 $O(\epsilon^{-7})$，在均方光滑下（F3SA）也只到 $O(\epsilon^{-5})$。能否用「单循环 + 常数批量」的全一阶方法追平最优复杂度，成为文献中明确提出的开放问题。

本文发现，无需嵌套内循环也无需大批量，只要同时管住下层相对误差和上层梯度方差就能打破这一瓶颈；与此同时，前人（Kwon et al., 2024）关于差值向量收缩的关键不等式在一般情况下其实不成立（作者构造了反例），需要更精细的耦合分析。**核心 idea：提出 SICO 算法，在每轮单步 SGD 更新罚函数下层变量与原始下层变量后，将两者投影耦合在半径 $O(\lambda^{-1})$ 的欧氏球内以压制相对追踪误差，并结合指数移动平均（EMA）动量稳定上层梯度估计，再借助强单调映射修正差值收缩分析，实现单循环常数批量下的最优全一阶样本复杂度。**

## 方法详解

### 整体框架
针对上层非凸目标 $f(\mathbf{w}, \mathbf{y})$ 与下层强凸目标 $g(\mathbf{w}, \mathbf{y})$，SICO 先采用值函数罚函数代理目标 $\mathcal{L}_\lambda^*(\mathbf{w}) = \min_{\mathbf{y}} \{f(\mathbf{w},\mathbf{y}) + \lambda[g(\mathbf{w},\mathbf{y}) - \min_{\mathbf{z}} g(\mathbf{w},\mathbf{z})]\}$，其精确梯度仅需一阶导数：$\nabla \mathcal{L}_\lambda^*(\mathbf{w}) = \nabla_1 f(\mathbf{w},\mathbf{y}_\lambda^*(\mathbf{w})) + \lambda[\nabla_1 g(\mathbf{w},\mathbf{y}_\lambda^*(\mathbf{w})) - \nabla_1 g(\mathbf{w},\mathbf{y}^*(\mathbf{w}))]$。算法全程只维护三个变量：上层变量 $\mathbf{w}_t$、追踪罚函数下层解的 $\mathbf{y}_t$ 与追踪原始下层解的 $\mathbf{z}_t$，外加一个上层动量向量 $\mathbf{v}_t$。每一轮迭代只采样四组 $O(1)$ 常数大小的小批量，先对 $\mathbf{y}_t$ 和 $\mathbf{z}_t$ 各走一步随机梯度并做球投影耦合，再用更新后的 $(\mathbf{y}_{t+1}, \mathbf{z}_{t+1})$ 构造一阶超梯度估计并经指数移动平均更新 $\mathbf{w}_t$，全过程严格单循环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前迭代状态<br/>w_t, y_t, z_t, v_t"] --> B["采样常数批量<br/>B_fy, B_gy, B_fw, B_gw"]
    B --> C["投影耦合下层追踪<br/>y, z 各走一步 SGD + 球投影约束间距"]
    C --> D["EMA 稳定上层超梯度估计<br/>构造一阶差分估计并做指数移动平均"]
    D --> E["更新上层变量 w_{t+1}<br/>返回下一轮循环"]
    E -->|t < T| A
    E -->|t = T| F["均匀随机输出 w_tau"]
```

### 关键设计

**1. 投影耦合下层追踪：消除大惩罚系数对下层偏差的平方放大**

当惩罚系数取 $\lambda = \Theta(\epsilon^{-1})$ 时，若像普通单循环方法那样独立更新 $\mathbf{y}_t$ 和 $\mathbf{z}_t$，上层梯度估计的平方偏差会按 $O(\lambda^2)(\|\mathbf{y}_{t+1}-\mathbf{y}_\lambda^*(\mathbf{w}_t)\|^2 + \|\mathbf{z}_{t+1}-\mathbf{y}^*(\mathbf{w}_t)\|^2)$ 爆炸，最终把复杂度拖累到 $O(\epsilon^{-7})$。但实际上，由下层 $\mu_g$-强凸性与上层 $C_f$-Lipschitz 性可知，两个真实下层最优解之间的距离始终被控制在 $\|\mathbf{y}_\lambda^*(\mathbf{w}) - \mathbf{y}^*(\mathbf{w})\| \le r_\lambda := C_f / (\mu_g \lambda)$ 以内。

SICO 在每轮迭代中，用同一组下层样本对罚函数下层变量 $\mathbf{y}_t$ 和原始下层变量 $\mathbf{z}_t$ 各做一次步长为 $\gamma$ 的随机梯度更新，然后立即把临时更新量 $\bar{\mathbf{z}}_t$ 投影到以 $\mathbf{y}_{t+1}$ 为球心、半径为 $r_\lambda$ 的闭欧氏球内：

$$\mathbf{y}_{t+1} = \mathbf{y}_t - \gamma \hat{G}_t^y, \qquad \bar{\mathbf{z}}_t = \mathbf{z}_t - \gamma \hat{G}_t^z, \qquad \mathbf{z}_{t+1} = \Pi_{\mathbb{B}(\mathbf{y}_{t+1}, r_\lambda)}(\bar{\mathbf{z}}_t)$$

这种投影不限制 $\mathbf{y}$ 或 $\mathbf{z}$ 各自的绝对位置，只把两者的相对间距 $\mathbf{s}_t := \mathbf{y}_t - \mathbf{z}_t$ 锁在半径 $O(\lambda^{-1})$ 的可行域中。由此，上层梯度偏差可以改写为「$\mathbf{y}$ 的绝对误差（系数 $O(1)$）+ 差值 $\mathbf{s}$ 的相对误差（系数 $O(\lambda^2)$）」，不仅大幅减轻了 $\mathbf{y}$ 的精度压力，而且在下层满足均方光滑（MSS）时，共享样本 $\mathcal{B}_{gw}^t$ 配合 $\|\mathbf{y}_{t+1}-\mathbf{z}_{t+1}\| \le r_\lambda$ 还能把 $\lambda (\nabla_1 g(\mathbf{w}_t, \mathbf{y}_{t+1}) - \nabla_1 g(\mathbf{w}_t, \mathbf{z}_{t+1}))$ 的方差彻底消去对 $\lambda$ 的依赖。

**2. EMA 稳定上层超梯度估计：用常数批量替代 $\epsilon$-相关大批量**

在拿到耦合后的下层迭代 $(\mathbf{y}_{t+1}, \mathbf{z}_{t+1})$ 后，SICO 直接代入罚函数梯度公式构造单步随机估计 $\hat{G}_t^w = \nabla_1 f(\mathbf{w}_t, \mathbf{y}_{t+1}, \mathcal{B}_{fw}^t) + \lambda[\nabla_1 g(\mathbf{w}_t, \mathbf{y}_{t+1}, \mathcal{B}_{gw}^t) - \nabla_1 g(\mathbf{w}_t, \mathbf{z}_{t+1}, \mathcal{B}_{gw}^t)]$。如果直接用它更新 $\mathbf{w}_t$，在 $B = O(1)$ 的常数批量下，有界方差场景的梯度方差仍高达 $O(\lambda^2 / B)$，以往方法（Kwon et al., 2024; Stoc-SGHA）只能通过把批量放大到 $O(\epsilon^{-4})$ 或 $O(\epsilon^{-2})$ 来硬压方差。

SICO 改用标准指数移动平均（EMA）维护上层梯度估计 $\mathbf{v}_{t+1} = (1-\beta)\mathbf{v}_t + \beta \hat{G}_t^w$，再按 $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \mathbf{v}_{t+1}$ 更新上层变量。在误差递推中，EMA 让随机方差项乘以 $\beta^2$ 而偏差平方项只乘以 $\beta$，因此只需将 $\beta$ 调小即可在 $B = O(1)$ 下把高噪声压低，同时由 Chen et al. (2025) 已知 $\mathcal{L}_\lambda^*(\mathbf{w})$ 的光滑常数 $L_* = O(\bar{\ell}\kappa^3)$ 与 $\lambda$ 无关，外层步长 $\eta$ 不会被大 $\lambda$ 额外卡死。

**3. 基于强单调映射的修正差值收缩分析：补全单循环耦合理论漏洞**

将投影耦合从双循环推广到单循环的真正理论障碍在于刻画相对追踪误差 $S_t := \|\mathbf{s}_{t+1} - \mathbf{s}^*(\mathbf{w}_t)\|^2$ 的一步递推。前人（Kwon et al., 2024）直接依赖形如 $\langle G_t^s, \mathbf{s}_t - \mathbf{s}_t^* \rangle \ge c \|\mathbf{s}_t - \mathbf{s}_t^*\|^2$ 的不等式（其中 $G_t^s = \mathbf{E}_t[\hat{G}_t^y - \hat{G}_t^z]$）。本文在附录 D 中给出一个极简一维标量反例（$f(w,y)=\cos y - 1, g(w,y)=\frac{1}{2}y^2$），证明该不等式即便在完全精确梯度下也不成立。

为建立严格成立的收缩界，作者引入辅助映射 $H(\mathbf{w}, \mathbf{y}, \mathbf{s}) := \lambda^{-1}\nabla_2 f(\mathbf{w}, \mathbf{y}) + \nabla_2 g(\mathbf{w}, \mathbf{y}) - \nabla_2 g(\mathbf{w}, \mathbf{y}-\mathbf{s})$，证明固定 $(\mathbf{w}, \mathbf{y})$ 时 $H$ 关于 $\mathbf{s}$ 是 $\mu_g$-强单调的，且在真实解处满足 $H(\mathbf{w}_t, \mathbf{y}_\lambda^*(\mathbf{w}_t), \mathbf{s}_t^*) = \mathbf{0}$。将内积按 $H(\mathbf{w}_t, \mathbf{y}_t, \mathbf{s}_t^*)$ 拆项后，得到显式包含 $\mathbf{y}$ 追踪误差的修正下界：

$$\langle G_t^s, \mathbf{s}_t - \mathbf{s}_t^* \rangle \ge \frac{\mu_g}{2}\|\mathbf{s}_t - \mathbf{s}_t^*\|^2 - \frac{1}{\mu_g}\left(\frac{L_f^2}{\lambda^2} + Q_g^2 r_\lambda^2\right)\|\mathbf{y}_t - \mathbf{y}_\lambda^*(\mathbf{w}_t)\|^2$$

关键在于新增误差项的系数天然带有 $O(\lambda^{-2})$ 因子（因 $r_\lambda = O(\lambda^{-1})$），正好与上层偏差中 $S_t$ 前面的 $O(\lambda^2)$ 系数相互抵消，从而在不依赖大批量或内循环的条件下闭合整个 Lyapunov 递推。

### 损失函数 / 训练策略
算法开始前对 $\mathbf{y}_0$ 做一次廉价的热启动（在固定 $\mathbf{w}_0$ 下对强凸目标跑 $T_0 = O(\kappa^3)$ 步 SGD），使初始误差满足 $\mathbf{E}[\|\mathbf{y}_0 - \mathbf{y}_\lambda^*(\mathbf{w}_0)\|^2] \le O(1/\kappa)$，并令 $\mathbf{z}_0 = \Pi_{\mathbb{B}(\mathbf{y}_0, r_\lambda)}(\mathbf{z}_{-1})$、$\mathbf{v}_0 = \mathbf{0}$。主循环中始终保持 $B = O(1)$：

- **仅标准有界方差（Theorem 1）**：$\lambda = \Theta(\kappa^3/\epsilon)$，$\beta = \Theta(\epsilon^4/\kappa^6)$，$\gamma = \Theta(\epsilon^4/\kappa^7)$，$\eta = \Theta(\epsilon^4/\kappa^{11})$，在 $T = O(\kappa^{11}\epsilon^{-6})$ 次随机一阶梯度调用内达到 $\mathbf{E}\|\nabla F(\mathbf{w}_\tau)\|^2 \le \epsilon^2$。
- **附加下层均方光滑（Theorem 2）**：$\lambda = \Theta(\kappa^3/\epsilon)$，$\beta = \Theta(\epsilon^2/\kappa^2)$，$\gamma = \Theta(\epsilon^2/\kappa^5)$，$\eta = \Theta(\epsilon^2/\kappa^9)$，方差不再随 $\lambda$ 增长，复杂度提升至 $T = O(\kappa^9\epsilon^{-4})$。

## 实验关键数据

### 主实验
论文首先给出与所有代表性全一阶双层优化方法的理论复杂度对比（Table 1），SICO 是唯一同时实现「单循环 + $O(1)$ 常数批量 + 最优 $\epsilon$ 阶与已知最优 $\kappa$ 阶」的算法：

| 算法 | 均方光滑 (MSS) | 循环结构 | 批量大小 | 样本复杂度 |
|------|----------------|----------|----------|------------|
| F2SA (Kwon et al., 2023) | 否 | 单循环 | $O(1)$ | $O(\operatorname{poly}(\kappa)\epsilon^{-7})$ |
| Yang (2026) | 否 | 单循环 | $O(1)$ | $O(\kappa^{15}\epsilon^{-7})$ |
| PMLLC (Kwon et al., 2024) | 否 | 双循环 | $O(\epsilon^{-4})$ | $O(\operatorname{poly}(\kappa)\epsilon^{-6})$ |
| F2BSA (Chen et al., 2025) | 否 | 双循环 | $O(\epsilon^{-4})$ | $\widetilde{O}(\kappa^{12}\epsilon^{-6})$ |
| F3BSA (Chen et al., 2025) | 否 | 双循环 | $O(\kappa)$ | $\widetilde{O}(\kappa^{11}\epsilon^{-6})$ |
| Stoc-SGHA (Gu et al., 2026) | 否 | 单循环 | $O(\epsilon^{-4})$ | $O(\kappa^{17}\epsilon^{-6})$ |
| **SICO (Theorem 1)** | **否** | **单循环** | **$O(1)$** | **$O(\kappa^{11}\epsilon^{-6})$** |
| F3SA (Kwon et al., 2023) | 是 | 单循环 | $O(1)$ | $O(\operatorname{poly}(\kappa)\epsilon^{-5})$ |
| PMLLC (Kwon et al., 2024) | 是 | 双循环 | $O(\epsilon^{-2})$ | $O(\operatorname{poly}(\kappa)\epsilon^{-4})$ |
| Stoc-SGHA (Gu et al., 2026) | 是 | 单循环 | $O(\epsilon^{-2})$ | $O(\kappa^{11}\epsilon^{-4})$ |
| **SICO (Theorem 2)** | **是** | **单循环** | **$O(1)$** | **$O(\kappa^9\epsilon^{-4})$** |

数值实验在固定小批量 $B=64$、总计 $10{,}000$ 次内层迭代预算、3 个固定随机种子下进行（双循环基线 F2BSA 与 PMLLC 每外步执行 5 次内步），原文以收敛曲线（Figure 1–6）而非最终数值表呈现结果：

| 实验任务 | 数据集与设定 | 对比基线 | 指标与核心现象（原文以曲线展示） |
|----------|--------------|----------|----------------------------------|
| 数据超清洗 (Data Hyper-Cleaning) | MNIST / Fashion-MNIST（50k 训练 + 10k 验证 + 10k 测试），标签污染率 $p \in \{0.5, 0.9, 0.99\}$，$\mu=0.1$ | F2SA, F3SA, PMLLC, F2BSA, Stoc-SGHA, Uniform-small-weight | 采用干净/噪声样本权重分离度 $\Delta$ 替代易被全小权重钻空子的平均噪声权重；SICO 在不同污染率下获得最大的权重分离度且收敛最快（Figure 1、3–6） |
| 特征级正则化选择 (Regularization Selection) | LIBSVM Mushroom（5802/1161/1161 划分，112 维二值特征，$\mu_0=0.1$） | F2SA, F3SA, PMLLC, F2BSA, Stoc-SGHA | 评估验证集交叉熵与测试准确率；SICO 取得最低的验证集交叉熵损失且收敛稳定（Figure 2 左二） |

### 消融实验
论文在 Mushroom 正则化选择任务上开展了投影步与动量项的消融实验（Figure 2 最右子图，曲线展示无具体终值数字）：

| 配置 | 评估指标 | 实验结论 |
|------|----------|----------|
| SICO（完整模型：投影耦合 + EMA 动量） | Mushroom 验证集交叉熵 / 收敛速度 | 收敛最快、验证误差最低，理论与实验一致 |
| SICO w/o $\mathbf{z}$ 球投影 | Mushroom 验证集交叉熵 / 收敛速度 | 去掉投影后收敛明显变慢，验证了限制 $\|\mathbf{y}_{t+1}-\mathbf{z}_{t+1}\| \le r_\lambda$ 对抑制大 $\lambda$ 偏差的实际增益 |
| Uniform-small-weight 基线（数据超清洗） | 清洁/噪声权重分离度 $\Delta$ 与测试性能 | 将所有样本权重统一压小虽能拉低噪声权重均值，但对干净与污染样本一视同仁，无选择性清洗能力，整体性能退化 |

### 关键发现
- **投影耦合与 EMA 缺一不可**：去掉下层 $\mathbf{z}$ 的球投影后，在大 $\lambda$ 下的收敛速度显著下降（Figure 2 右）；而 EMA 使得无需增大批量即可在 $B=64$ 下稳定超过双循环和有限差分基线。
- **数据超清洗评测指标的纠偏**：作者指出以往文献只看平均噪声权重容易被「给全部样本赋极小权重」的退化策略误导，改用干净集与污染集的平均权重差 $\Delta = |G_+|^{-1}\sum_{i\in G_+}\sigma(\mathbf{w}_i) - |G_-|^{-1}\sum_{i\in G_-}\sigma(\mathbf{w}_i)$ 更能反映真实的选择性清洗能力。
- **无需依赖几乎必然有界迭代假设**：相比同期单循环方法 Stoc-SGHA 依赖有限差分近似 HVP 以及「迭代几乎必然有界」的强假设，SICO 直接使用普通随机梯度且理论条件更标准。

## 亮点与洞察
- **极简的算法改动，解决领域公认开放问题**：仅把 Kwon et al. (2024) 的球投影拉入单步循环并与标准 EMA 结合，就同时消除了内层嵌套循环和 $\epsilon$-相关大批量，回答了 Wright (2025) 与 Yang (2026) 提出的开放问题。
- **发现并严格修补前人证明中的隐蔽漏洞**：作者没有照搬 Kwon et al. (2024) 的差值内积不等式，而是给出一个两行就能验算的一维反例（$\cos y - 1$ 与 $\frac{1}{2}y^2$），再通过强单调映射 $H(\mathbf{w}, \mathbf{y}, \mathbf{s})$ 把漏洞补成带 $O(\lambda^{-2})$ 补偿项的严格下界，分析技巧非常扎实。
- **可迁移的「相对误差投影」思路**：只要一个嵌套或复合优化问题涉及两个解距离已知为 $O(\lambda^{-1})$ 的耦合子问题，都可以用「相对球投影 + 共享随机样本」来压低差分梯度估计的偏差与方差，避免把大系数 $\lambda$ 泄露到方差界里。

## 局限与展望
- **理论超参依赖未知问题常数与目标精度 $\epsilon$**：投影半径 $r_\lambda = C_f / (\mu_g \lambda)$ 以及理论步长 $\eta, \gamma, \beta$ 需要知道 $C_f, \mu_g, \kappa$ 等问题常数并随 $\epsilon$ 设定；实际应用时仍需网格搜索调节 $r_\lambda, \lambda, \beta, \eta, \gamma$。
- **条件数 $\kappa$ 的多项式阶数仍然偏高**：尽管 $O(\kappa^{11}\epsilon^{-6})$ 和 $O(\kappa^9\epsilon^{-4})$ 已是目前全一阶方法中的已知最优 $\kappa$ 依赖，但高次 $\kappa$ 在病态问题上仍可能有较大常数因子；此外实验仅覆盖逻辑回归（MNIST、Fashion-MNIST、Mushroom），尚未在深度神经网络大规模双层任务上验证。
- **可改进方向**：未来可研究自适应估计 $r_\lambda$ 或动态递增 $\lambda_t$ 的无参/自适应变体，以及将分析推广到下层仅满足 PL 条件（非强凸）或带约束的非凸-凸双层优化问题。

## 相关工作与启发
- **vs F2SA / F3SA (Kwon et al., 2023)**：同为单循环、$O(1)$ 批量的全一阶罚函数法，但 F2SA/F3SA 未利用 $\mathbf{y}$ 与 $\mathbf{z}$ 的近邻投影耦合，复杂度仅 $O(\epsilon^{-7})$ / $O(\epsilon^{-5})$（且 F3SA 要求上下层都满足 MSS）；SICO 仅要求下层 MSS 就分别改进到 $O(\epsilon^{-6})$ / $O(\epsilon^{-4})$。
- **vs PMLLC (Kwon et al., 2024)**：PMLLC 首次提出下层投影耦合思想，但采用双循环加 $O(\epsilon^{-4})$ / $O(\epsilon^{-2})$ 大批量，且其差值收缩证明依赖不成立的不等式；SICO 将其改为单循环 + EMA + 常数批量并修正了核心证明。
- **vs F2BSA / F3BSA (Chen et al., 2025)**：该工作证明了 $\mathcal{L}_\lambda^*$ 的光滑度与 $\lambda$ 无关（被本文直接复用），但其算法仍需嵌套内循环求解器与 $O(\epsilon^{-4})$ 或 $O(\kappa)$ 批量；SICO 摆脱了嵌套求解器并改善了均方光滑下的复杂度与 $\kappa$ 依赖。
- **vs Stoc-SGHA (Gu et al., 2026)**：同期单循环方法，通过一阶有限差分近似 HVP 达到 $O(\kappa^{17}\epsilon^{-6})$ 与 $O(\kappa^{11}\epsilon^{-4})$，但仍需 $O(\epsilon^{-4})$ / $O(\epsilon^{-2})$ 大批量与几乎必然有界迭代假设；SICO 实现了真正的 $O(1)$ 批量且 $\kappa$ 阶数更优。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 算法极简却一举解决了全一阶 SBO「单循环 + 常数批量 + 最优复杂度」的开放问题，并发现且修正了前人证明中的反例漏洞。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖两个经典双层任务并做了投影消融与指标纠偏，但均停留在逻辑回归规模且结果仅以曲线呈现、缺少汇总数值表。
- 写作质量: ⭐⭐⭐⭐☆ 问题背景、核心技术难点、误差分解与反例构造交代得清晰透彻，证明结构干净易读。
- 价值: ⭐⭐⭐⭐⭐ 为全一阶随机双层优化确立了新的单循环常数批量理论基准，分析框架对后续复合/罚函数优化工作具有很高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] A Single-Loop First-Order Algorithm for Linearly Constrained Bilevel Optimization](../../NeurIPS2025/optimization/a_single-loop_first-order_algorithm_for_linearly_constrained_bilevel_optimizatio.md)
- [\[ICLR 2026\] Single-Loop Byzantine-Resilient Federated Bilevel Optimization](../../ICLR2026/optimization/single-loop_byzantine-resilient_federated_bilevel_optimization.md)
- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)

</div>

<!-- RELATED:END -->
