---
title: >-
  [论文解读] In-Expectation Convergence of Stochastic Gradient Methods under Heavy-Tailed Noise
description: >-
  [NeurIPS 2026][学习理论][重尾噪声] 针对重尾噪声（仅存在 $p \in (1,2]$ 阶矩）下经典随机梯度方法传统上被认为发散的理论困境，本文提出了全新的分析框架，首次在无界可行域与无梯度截断/归一化的原始算法下，严格证明了 SMD、ASMD、SGD 与 SGDM 在凸与非凸优化中的期望收敛保证。
tags:
  - "NeurIPS 2026"
  - "学习理论"
  - "重尾噪声"
  - "随机梯度下降"
  - "随机镜像下降"
  - "期望收敛率"
  - "非凸优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/learning_theory/in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/learning_theory/in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# In-Expectation Convergence of Stochastic Gradient Methods under Heavy-Tailed Noise

**会议**: NeurIPS 2026  
**arXiv**: [2606.00520](https://arxiv.org/abs/2606.00520)  
**领域**: 学习理论  
**关键词**: 重尾噪声, 随机梯度下降, 随机镜像下降, 期望收敛率, 非凸优化  
**网页版**: [https://papernotes.org/NeurIPS2026/learning_theory/in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi/](https://papernotes.org/NeurIPS2026/learning_theory/in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi/)  

## 一句话总结
针对重尾噪声（仅存在 $p \in (1,2]$ 阶矩）下经典随机梯度方法传统上被认为发散的理论困境，本文提出了全新的分析框架，首次在无界可行域与无梯度截断/归一化的原始算法下，严格证明了 SMD、ASMD、SGD 与 SGDM 在凸与非凸优化中的期望收敛保证。

## 研究背景与动机
在大规模机器学习、深度神经网络预训练以及强化学习策略优化中，随机梯度的噪声分布往往呈现显著的重尾特征（Heavy-Tailed Noise），即随机梯度噪声仅具备有限的 $p$ 阶矩（其中 $p \in (1, 2]$），而传统的有限二阶方差假说彻底失效。长期以来，学界普遍认为标准随机梯度下降（SGD）及其变体在 $p \in (1,2)$ 的重尾噪声下无法保证期望收敛，甚至存在构造性反例表明沿优化轨迹的梯度范数二阶矩可能在任意迭代步爆炸至无穷。为了克服非收敛现象，大量工作转向设计梯度截断（Gradient Clipping）或梯度归一化（Gradient Normalization）等辅助机制。然而，这些防护机制不仅破坏了算法的简洁性，还会引入难以调节的超参数并带来额外的范数计算开销。

近期一些探索性工作虽尝试挑战这一固有观念，证明未经修改的 SGD 在特定受限条件下仍可收敛，但现有理论分析严重依赖于严苛的假定。例如，现有重尾凸优化分析通常强制要求可行域必须紧致有界、镜像映射需满足严格的特定一致凸性、或者隐式假设目标函数全局 Lipschitz；而在非凸优化中，既有分析要么要求强加非常规的 Hölder 平滑与梯度下平滑条件，要么退化为仅适用于大批量梯度平均（Mini-batching）的弱度量，始终无法解释最标准的单样本 SGD 与动量加速 SGD（SGDM）为何在无约束重尾环境下依然有效。

本文切入的角度是：传统分析之所以在重尾噪声处失效，根源在于以往习惯对单步下降不等式先取期望再求时间累加，直接撞上了二阶矩无穷的壁垒。如果改换运算顺序，先累加下降轨迹再施加恰当的分数次幂变换，就能自然规避发散。**本文的核心 idea 是：构建「先累加轨迹下降不等式、后取 $p/2$ 次幂、再求数学期望」的三步极简分析范式，结合鞅差序列的 von Bahr-Esseen 矩不等式，在不改变任何原始算法更新规则且无需有界域假设的前提下，全景式确立了 SMD、ASMD、SGD 与 SGDM 在凸与非凸条件下的最优质期望收敛率。**

## 方法详解

### 整体框架
本文针对随机优化问题 $\min_{\boldsymbol{x} \in \mathbb{R}^d} F(\boldsymbol{x})$，在随机梯度满足无偏性 $\mathbb{E}_{t-1}[\boldsymbol{g}_t] = \nabla h(\boldsymbol{x}_t)$ 及重尾条件 $\mathbb{E}_{t-1}[\|\boldsymbol{\xi}_t\|_\star^p] \le \sigma^p$（$p \in (1,2]$）的标准假设下展开研究。整个分析技术不修改任何算法主体，覆盖凸优化下的随机镜像下降（SMD，含复合目标与 Bregman 增长条件）与加速随机镜像下降（ASMD），以及非凸优化下的原始随机梯度下降（SGD）与带 Polyak 动量的随机梯度下降（SGDM）。

其核心统一架构是通过一种创新的分析流将传统单步期望发散的难题化解为全局鞅集中估计，整体分析与算法推导逻辑如下：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["优化问题与重尾随机梯度<br/>仅假设 p 阶矩有界 p∈(1,2]"] --> B["阶段累积下降不等式<br/>展开单步势函数差并对 t=1..T 求和"]
    B --> C["凹幂变换抑制重尾阶数<br/>两端整体取 p/2 次幂消除高阶平方项"]
    C --> D["鞅差序列矩控制<br/>应用 von Bahr-Esseen 引理消解噪声"]
    D --> E["凸与非凸统一收敛保证<br/>导出 SMD / ASMD / SGD / SGDM 最优率"]
```

### 关键设计

**1. 阶段累积下降不等式：先全局求和规避单步二阶矩爆炸**

传统一阶随机算法分析的标准范式是建立单步下降不等式，并在单步形式两端直接取条件期望 $\mathbb{E}_{t-1}[\cdot]$。然而在重尾噪声假设下，单步展开中不可避免地出现形如 $\eta_t^2 \|\boldsymbol{\xi}_t\|^2$ 的随机噪声二次项；当 $p < 2$ 时，该项的期望 $\mathbb{E}[\|\boldsymbol{\xi}_t\|^2] = +\infty$，导致单步分析在起点即告破裂。本文彻底颠覆了推导序列：在单步下降关系建立后，绝不在单步上施加期望，而是先将 $t=1$ 到 $T$ 的所有单步不等式作代数累加，使得关于迭代点距离的势函数项形成天然的伸缩抵消（telescoping sum）。以凸优化中选取 Bregman 散度 $\mathrm{D}_\psi$ 的复合 SMD 为例，累积后将目标函数差与噪声项聚合为全局和式：
$$
\frac{\gamma_{T+1}}{\eta_{T+1}} \mathrm{D}_\psi(\boldsymbol{X}_\star, \boldsymbol{x}_{T+1}) + \sum_{t=1}^T \frac{\gamma_t \Delta_{t+1}}{2} \le \mathrm{D}_\psi(\boldsymbol{X}_\star, \boldsymbol{x}_1) + 2\sum_{t=1}^T \eta_t \gamma_t (M^2 + \|\boldsymbol{\xi}_t\|_\star^2) + \left| \sum_{t=1}^T \gamma_t \langle \boldsymbol{\xi}_t, [\boldsymbol{x}_t]_\star - \boldsymbol{x}_t \rangle \right|
$$
这一步锁定了有限时间窗口 $T$ 内的所有累积扰动，为后续非线性凸凹代数放缩提供了完整载体。

**2. 凹幂变换抑制重尾阶数：借助次可加性完成阶数匹配**

为了使累积项中的噪声阶数降至受控的 $p$ 阶，本文在累加不等式两端同时取 $p/2$ 次幂。注意到由于 $p \in (1,2]$，幂指数满足 $p/2 \in (1/2, 1]$，因而映射 $u \mapsto u^{p/2}$ 在非负实轴上呈现严格的凹性与次可加性（即 $(a+b)^{p/2} \le a^{p/2} + b^{p/2}$ 对任意 $a, b \ge 0$ 恒成立）。这一优异代数性质使得在对两端施加 $p/2$ 次幂后，右侧求和式内的二次噪声项被直接降幂：
$$
\left( \sum_{t=1}^T \eta_t^2 \|\boldsymbol{\xi}_t\|^2 \right)^{p/2} \le \sum_{t=1}^T \eta_t^p \|\boldsymbol{\xi}_t\|^p
$$
至此，原先不可控的二次随机变量完全转化为具有有限数学期望的 $\|\boldsymbol{\xi}_t\|^p \le \sigma^p$。此外，这种凹幂结构对左侧的收敛指标（如凸函数残差累加和或非凸梯度范数平方和）施加了相同的收敛测度，自然引申出期望收敛度量 $\mathbb{E}[(\mathrm{METRIC})^{p/2}] \le (\mathrm{RATE})^{p/2}$。

**3. 鞅差序列矩控制：基于 von Bahr-Esseen 引理的交叉项消除**

在降幂之后，右端唯一剩余的随机交织项是步长加权梯度噪声与位移向量（或梯度向量）的内积和式 $\sum_{s=1}^t \langle \boldsymbol{\xi}_s, \boldsymbol{y}_s \rangle$。因为该交叉项包含正负波动，无法使用单调不等式简单放大。为此，作者提炼出基础支撑引理（Lemma 5.1）：对于任意适应过滤序列的可测随机向量 $\boldsymbol{y}_s \in \mathcal{F}_{s-1}$，序列 $X_s = \langle \boldsymbol{\xi}_s, \boldsymbol{y}_s \rangle$ 构成鞅差序列。通过结合 Hölder 不等式与鞅的 von Bahr-Esseen $p$ 阶矩不等式，证明了对任意 $t \in \mathbb{N}$：
$$
\mathbb{E}\left[ \left| \sum_{s=1}^t \langle \boldsymbol{\xi}_s, \boldsymbol{y}_s \rangle \right|^{\frac{p}{2}} \right] \le \sqrt{ \mathbb{E}\left[ \left| \sum_{s=1}^t X_s \right|^p \right] } \le \sqrt{ 2^{2-p} \sigma^p \sum_{s=1}^t \mathbb{E}[\|\boldsymbol{y}_s\|^p] }
$$
在凸优化中，令 $\boldsymbol{y}_s = \gamma_s ([\boldsymbol{x}_s]_\star - \boldsymbol{x}_s)$ 并配合镜射映射强凸性建立的 $\|\boldsymbol{x}_s - [\boldsymbol{x}_s]_\star\|^p \le (2 \mathrm{D}_s)^{p/2}$，再经由 AM-GM 不等式进行自反吸收（self-bounding），即可将最大迭代散度项转移至左端并予以抵消，无需任何紧致域先验。在非凸优化中，令 $\boldsymbol{y}_s = \eta_s \nabla F(\boldsymbol{x}_s)$，配合柯西-施瓦茨与自界定技术，彻底消解了内积交叉项。

**4. 动量误差的虚拟序列解耦：SGDM 轨迹扰动的时序卷积收敛**

对于带 Polyak 动量的 SGDM 算法 $\boldsymbol{x}_{t+1} = \boldsymbol{x}_t - \eta_t \boldsymbol{g}_t + \beta(\boldsymbol{x}_t - \boldsymbol{x}_{t-1})$，由于动量累积引入了迭代点之间的深度时序耦合，直接应用上述三步法存在障碍。本文引入了辅助虚拟序列 $\boldsymbol{z}_t \triangleq \frac{\boldsymbol{x}_t - \beta \boldsymbol{x}_{t-1}}{1-\beta}$，成功将动量迭代转化为虚拟点上类似 SGD 的更新式 $\boldsymbol{z}_{t+1} = \boldsymbol{z}_t - \frac{\eta_t}{1-\beta} \boldsymbol{g}_t$。差分项展开后呈现为历史随机梯度的衰减几何卷积 $\boldsymbol{z}_t - \boldsymbol{x}_t = -\beta \sum_{s=1}^{t-1} \beta^{t-1-s} \frac{\eta_s}{1-\beta} \boldsymbol{g}_s$。利用目标函数的经典 $L$-平滑性，将梯度的差分模长平方拆解为历史确定性梯度和与历史噪声和，利用 $(1-\beta^p)^{-1} \le (1-\beta)^{-1}$ 严格控制几何衰减和，最终首次确立了 SGDM 在重尾噪声下的全量平滑非凸期望收敛速率。

### 损失函数 / 训练策略
针对不同问题结构，本文给出了详尽的最优步长选型策略：
- **一般凸优化（SMD，$\mu=0$）**：若时间 $T$ 已知，选取固定步长 $\eta_t = \frac{1}{2L} \land \frac{\sqrt{\mathrm{D}}}{M\sqrt{T}} \land \frac{\sqrt{\mathrm{D}}}{\sigma T^{1/p}}$；若步长需自适应时序，采用 $\eta_t = \frac{1}{2L} \land \frac{\sqrt{\mathrm{D}}}{M\sqrt{t}} \land \frac{\sqrt{\mathrm{D}}}{\sigma t^{1/p}}$。末步（Last-iterate）收敛则采用线性衰减权重 $l_t = T-t+1$ 构造步长。
- **Bregman 增长条件（SMD，$\mu>0$）**：采用标准递减步长 $\eta_t = \frac{4}{\mu(t+8\kappa)}$，其中 $\kappa = L/\mu$。在后半段切换为两阶段线性递减步长可同时获得免对数因子的末步最优收敛。
- **平滑非凸优化（SGD / SGDM）**：SGD 采用 $\eta_t = \frac{1}{L} \land \frac{\sqrt{\Delta/L}}{\sigma T^{1/p}}$；SGDM 相应缩放因子 $(1-\beta)^2$。
- **未知尾数 $p$ 的通用步长**：当 $p \in (4/3, 2]$ 未知时，经典步长 $\eta_t = \frac{\eta}{\sqrt{T}}$ 或 $\eta_t = \frac{\eta}{\sqrt{t}}$（$\eta \le 1/L$）无需感知 $p$，即可自动保证以 $O(T^{\frac{2}{p} - \frac{3}{2}})$ 的多项式速率收敛。

## 实验关键数据

本文为纯数学理论突破工作，通过严格的定理推导建立理论收敛上界，并系统对比了基线工作的理论样本复杂度与收敛率。以下提炼主理论对比与消融条件分析。

### 主实验：不同优化体制下的收敛率与前人成果全面对照

| 优化体制 / 算法 | 本文收敛率（RATE 项） | 前人最优收敛率（基准方法） | 核心限制解除 / 理论提升 |
|---|---|---|---|
| 相对平滑凸优化 (SMD) | $O\left(\frac{L\mathrm{D}}{T} + \frac{M\sqrt{\mathrm{D}}}{\sqrt{T}} + \frac{\sigma\sqrt{\mathrm{D}}}{T^{1-1/p}}\right)$ | $O\left(\frac{1}{T^{1-1/p}}\right)$ (Fatkhullin et al., 2025; Liu, 2025) | 解除紧致有界域假设；支持无界域与末步迭代；无需镜像映射强一致凸 |
| 相对平滑加速凸优化 (ASMD) | $O\left(\frac{L\mathrm{D}}{T^2} + \frac{M\sqrt{\mathrm{D}}}{\sqrt{T}} + \frac{\sigma\sqrt{\mathrm{D}}}{T^{1-1/p}}\right)$ | 无已知重尾加速结果 (经典 $p=2$ 时为 Lan, 2012) | 首次实现重尾噪声下首项加速到 $O(1/T^2)$，保留最优随机扰动阶 |
| Bregman 增长凸优化 (SMD, $\mu>0$) | $O\left(\frac{\mu(1+\kappa)^2\mathrm{D}}{T^2} + \frac{M^2}{\mu T} + \frac{\sigma^2}{\mu T^{2-2/p}}\right)$ | $O\left(\frac{1}{T^{2-2/p}}\right)$ (Fatkhullin et al., 2025) | 摆脱有界域及仅限欧氏投影限制；推广至相对平滑与复合正则项 |
| 上平滑非凸优化 (SGD, 单样本) | $O\left(\frac{L\Delta}{T} + \frac{\sigma^2}{T^{2-2/p}} + \frac{\sigma\sqrt{L\Delta}}{T^{1-1/p}}\right)$ | 需 Mini-batch 样本量 $O\left(\frac{\Delta}{\varepsilon^2} + \left(\frac{\sigma\sqrt{\Delta}}{\varepsilon^2}\right)^{\frac{p}{p-1}}\right)$ (Fatkhullin et al., 2025) | 解决标准单样本 SGD 悬而未决的开问题；样本复杂度更优且免下平滑假设 |
| 平滑非凸优化 (SGDM, 动量) | $O\left(\frac{L\Delta}{(1-\beta)T} + \frac{\sigma^2}{T^{2-2/p}} + \frac{\sigma\sqrt{L\Delta}}{(1-\beta)^{1/p-1/2}T^{1-1/p}}\right)$ | 仅限 $p=2$ 有限方差 (Liu et al., 2020) | 国际上首个重尾噪声下带 Polyak 动量 SGDM 的完备期望收敛理论 |

### 消融实验：不同假设条件与算法组件对理论界的影响

| 理论配置 / 假设变体 | 导出收敛度量 $\mathbb{E}[\textsf{METRIC}]$ | 适用尾数范围 $p$ | 额外先验依赖与理论特性 |
|---|---|---|---|
| 基础 SGD（仅上平滑 Assumption 4.1） | $\mathbb{E}\left[\left(\frac{1}{T}\sum_{t=1}^T \|\nabla F(\boldsymbol{x}_t)\|^2\right)^{p/2}\right] \le (\textsf{RATE})^{p/2}$ | $p \in (1, 2]$ | 仅需目标函数有下界与上平滑；弱期望度量，无需梯度全局有界 |
| 强化 SGD（附加 $G$-Lipschitz 条件） | $\mathbb{E}\left[\frac{1}{T}\sum_{t=1}^T \|\nabla F(\boldsymbol{x}_t)\|^2\right] \le \textsf{RATE}$ | $p \in (1, 2]$ | 成功去掉外层 $p/2$ 幂次，恢复标准平方梯度范数直接期望收敛界 |
| 未知 $p$ 的通用步长（$\eta_t \propto 1/\sqrt{T}$） | $\textsf{RATE} = O\left(\frac{\Delta}{\eta\sqrt{T}} + \frac{\sigma^2}{T^{2-2/p}} + \frac{\sigma^2 L\eta}{T^{3/2 - 2/p}}\right)$ | 仅限 $p \in (4/3, 2]$ | 完全不依赖尾指数 $p$ 的先验知识；当 $p > 4/3$ 时保证多项式收敛 |
| ASMD 相比标准 SMD（加速消融） | 首项光滑项由 $O(1/T)$ 跃升至 $O(1/T^2)$ | $p \in (1, 2]$ | 验证了重尾噪声并未破坏 Nesterov 加速机制对确定性几何曲率项的加速能力 |

### 关键发现
- **去截断/归一化的算法本真性**：此前学界普遍认为重尾噪声必然导致未修改的 SGD 离散发散，因而设计了繁复的梯度截断机制。本文从理论上强有力证明，只要通过调控步长使得下降增益与随机抖动在阶数上相平衡，标准 SGD/SMD 本身就具备天然的内在期望收敛能力。
- **度量松弛的必要性与消除路径**：在一般非凸优化中，由于重尾效应，收敛度量采用 $\mathbb{E}[(\textsf{METRIC})^{p/2}]$ 是一种数学上的本质妥协；但在目标函数额外满足全局梯度有界（$G$-Lipschitz）时，借助引理 D.1 的插值不等式，可完全消除 $p/2$ 幂次，恢复严格的 $\mathbb{E}[\frac{1}{T}\sum \|\nabla F\|^2] \le \textsf{RATE}$。
- **动量机制在重尾下的稳健性**：Polyak 动量在重尾噪声下的主要影响体现在分母上的 $(1-\beta)$ 缩放项，只要步长按 $(1-\beta)^2 / L$ 进行适度保守化，动量并不会诱发梯度噪声在方差层面的雪崩，从而保持了与标准 SGD 相同的重尾阶数依赖。

## 亮点与洞察
- **极简而深刻的「累积-降幂-期望」三步法**：跳出了数十年先求期望再求和的思维定式，通过纯代数方式先完成全时段能量累加，再利用次可加性将扰动项阶数压制至 $p$ 阶，为整个非亚高斯/重尾优化分析开辟了全新路径。
- **von Bahr-Esseen 鞅不等式的巧妙转化**：将优化算法中极其棘手的梯度与状态内积交叉项，建模为适应过滤的鞅差序列，并结合 von Bahr-Esseen 引理与 AM-GM 自反吸收技巧，完美消除了对可行域有界性的依赖。
- **方法论迁移性极高**：该分析范式具有通用性，可以顺畅迁移至分布式局部 SGD（Local SGD）、联邦学习通信压缩场景、强化学习 PPO 策略梯度分析以及带自适应矩估计的优化算法中。

## 局限与展望
- **收敛测度的严格性局限**：在一般非凸光滑问题中，直接由 Jensen 不等式推导的一阶平稳性收敛率为 $\mathbb{E}[\frac{1}{T}\sum \|\nabla F\|] \le O(T^{-\frac{p-1}{2p}})$，这与现存的信息论极小化极大下界 $O(T^{-\frac{p-1}{3p-2}})$ 之间仍存在理论鸿沟。
- **未知 $p$ 时对 $p \in (1, 4/3]$ 的失效**：当尾指数未知且处于极端重尾区 $p \in (1, 4/3]$ 时，现有固定时间尺度步长 $\eta/\sqrt{T}$ 无法保证收敛，未来需要探索无需先验 $p$ 的自适应算法（如 AdaGrad 类）在无界域上的最优扩展。
- **数值实验缺失**：论文完全聚焦于基础理论分析与测度推演，未包含合成重尾分布或真实 LLM / RL 训练的经验曲线验证。

## 相关工作与启发
- **vs Fatkhullin et al. (2025) [13]**: Fatkhullin 等人要求凸优化必须在紧致有界域上做投影 SGD，且非凸优化仅证明了带大 Batch 的 Mini-batch SGD。本文不仅将凸优化拓展至无界域与一般范数下的复合 SMD，更首次解决了其留下的单样本 SGD 非凸收敛公开问题。
- **vs Liu (2025) [27]**: Liu 在重尾在线凸优化中获得了类似收敛率，但严格依赖域的有界紧致性。本文通过鞅差序列的自界定吸收消除了紧致性要求。
- **vs Zhang et al. (2020) [60]**: Zhang 等人指出 SGD 在重尾下可能因二阶矩发散而失效，并据此推崇梯度截断与自适应方法。本文揭示发散本质上是传统二阶期望度量选择不当所致，在 $p/2$ 阶弱期望度量下，标准 SGD 无需截断即可稳定收敛。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 颠覆了重尾优化必须依赖有界域或截断/归一化的固有认识，提出的三步分析框架优雅而强大。
- 实验充分度: ⭐⭐⭐☆☆ 纯理论性突破论文，数学推导极其详尽自洽，但缺乏实证数值模拟支撑。
- 写作质量: ⭐⭐⭐⭐⭐ 概念陈述严密，数学符号体系规范统一，对前人工作限制的剖析针针见血。
- 价值: ⭐⭐⭐⭐⭐ 解决了第一阶随机优化理论中重尾收敛的多个基础悬案，奠定了新的分析范式基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] On the Convergence of Multicalibration Gradient Boosting](https://papernotes.org/NeurIPS2026/learning_theory/on_the_convergence_of_multicalibration_gradient_boosting/)
- [\[NeurIPS 2026\] Why Heavy-Tailed Weight Spectra Predict Model Quality](https://papernotes.org/NeurIPS2026/learning_theory/why_heavy_tailed_weight_spectra_predict_model_quality/)
- [\[NeurIPS 2026\] EM-NeSy: Expectation Maximization for Neurosymbolic Learning](https://papernotes.org/NeurIPS2026/learning_theory/em_nesy_expectation_maximization_for_neurosymbolic_learning/)
- [\[NeurIPS 2026\] Do Heavy Tails Help Diffusion? On the Subtle Trade-off Between Initialization and Training](https://papernotes.org/NeurIPS2026/learning_theory/do_heavy_tails_help_diffusion_on_the_subtle_trade_off_between_initialization_and/)
- [\[ICLR 2026\] Convergence Analysis of Tsetlin Machines under Noise-Free and Noisy Training Conditions: From 2 Bits to k Bits](../../ICLR2026/learning_theory/convergence_analysis_of_tsetlin_machines_under_noise-free_and_noisy_training_con.md)

</div>

<!-- RELATED:END -->
