---
title: >-
  [论文解读] Identifiability Challenges in Sparse Linear Ordinary Differential Equations
description: >-
  [ICLR 2026][学习理论][稀疏线性ODE] 这篇论文重新审视“线性 ODE 几乎总能从单条轨迹识别”的经典结论，指出该结论只覆盖稠密矩阵情形；在更贴近生物网络、社会网络和物理交互系统的稀疏线性 ODE 中，系统会以正概率不可识别，并且这种理论不可识别性会在 SINDy 和 Neural ODE 等实际估计器中表现为结构恢复失败。
tags:
  - "ICLR 2026"
  - "学习理论"
  - "动力系统可识别性"
  - "稀疏线性ODE"
  - "可识别性"
  - "动力系统"
  - "矩阵秩"
  - "近不可识别性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/learning_theory/identifiability_challenges_in_sparse_linear_ordinary_differential_equations/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/learning_theory/identifiability_challenges_in_sparse_linear_ordinary_differential_equations/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Identifiability Challenges in Sparse Linear Ordinary Differential Equations

**会议**: ICLR 2026  
**OpenReview**: [https://openreview.net/forum?id=BYBKqpZteT](https://openreview.net/forum?id=BYBKqpZteT)  
**代码**: https://github.com/ceciliacasolo/ode-identifiability  
**领域**: 学习理论 / 动力系统可识别性  
**关键词**: 稀疏线性ODE、可识别性、动力系统、矩阵秩、近不可识别性  
**网页版**: [https://papernotes.org/ICLR2026/learning_theory/identifiability_challenges_in_sparse_linear_ordinary_differential_equations/](https://papernotes.org/ICLR2026/learning_theory/identifiability_challenges_in_sparse_linear_ordinary_differential_equations/)  

## 一句话总结

这篇论文重新审视“线性 ODE 几乎总能从单条轨迹识别”的经典结论，指出该结论只覆盖稠密矩阵情形；在更贴近生物网络、社会网络和物理交互系统的稀疏线性 ODE 中，系统会以正概率不可识别，并且这种理论不可识别性会在 SINDy 和 Neural ODE 等实际估计器中表现为结构恢复失败。

## 研究背景与动机

**领域现状**：动力系统建模长期是科学建模的核心工具。传统上，研究者会根据领域知识手工写出微分方程；近几年随着机器学习和高通量数据的普及，越来越多工作转向从观测轨迹中反推 governing equation，也就是从数据中学习系统矩阵或动力学函数。在线性、齐次、自治 ODE $\dot{x}(t)=Ax(t)$ 中，已有理论结果常被概括为：几乎所有线性 ODE 都可以从一条完整、无噪声、连续观测的轨迹中识别出来。

**现有痛点**：这个“几乎总可识别”的说法在实践中很容易被过度引用。许多真实系统并不是稠密交互网络，而是高度稀疏的：基因调控网络中只有少量基因互相作用，社会网络中每个人只连接极小比例的其他个体，物理或生物系统里也常常只有局部耦合。若学习到的稀疏 ODE 能很好拟合观测轨迹，研究者往往会进一步解释其中的非零边，把它当作变量间真实关系。但如果稀疏系统本身不可识别，那么轨迹拟合得再好也不意味着恢复了真实动力学。

**核心矛盾**：经典结果依赖于系统矩阵服从相对于 Lebesgue 测度绝对连续的稠密分布，而稀疏矩阵的零模式会把概率质量放在低维结构上。换句话说，稠密世界里“重复特征值 / 低秩导致不可识别”的坏集合是测度零；稀疏世界里，零列、零行或更一般的稀疏连接模式会让这类坏结构以正概率出现。稀疏性既是可解释建模需要的归纳偏置，也是破坏唯一恢复的结构来源。

**本文目标**：作者要回答的问题很具体：给定一条由稀疏线性 ODE 生成的轨迹 $x:[0,T]\to\mathbb{R}^n$，在什么维度 $n$ 和稀疏度 $p$ 下，系统矩阵 $A$ 能被唯一推断？如果理论上仍然可识别，初始条件靠近不变子空间时会不会造成实践上的近不可识别？最后，这些理论现象会不会被实际算法的正则化、优化过程或归纳偏置“自动修掉”？

**切入角度**：论文选择了最理想也最有辨识力的设定：连续时间、无噪声、全状态观测、单条轨迹。这样做不是为了声称真实数据都如此干净，而是为了排除采样、噪声、缺失观测等额外困难；如果在这个 best-case 下稀疏系统仍然不可识别，那么问题就来自系统结构本身，而不是测量设备或优化误差。

**核心 idea**：用稀疏随机矩阵的秩亏与不变子空间结构，重新刻画线性 ODE 的可识别性边界，并用实际估计器验证“拟合轨迹”和“识别真实系统矩阵”之间可能存在根本断裂。

## 方法详解

### 整体框架

这篇论文不是提出一个新的 ODE 学习算法，而是构建一套理论与实证分析框架。输入是一类稀疏线性 ODE $\dot{x}(t)=Ax(t)$ 和一条由初始条件 $x_0$ 生成的观测轨迹；输出不是预测轨迹，而是关于 $A$ 是否能从这条轨迹中唯一识别的判定与概率边界。

作者先把不可识别性拆成两个层次：系统级不可识别性关注矩阵 $A$ 本身是否无论从哪条轨迹都无法唯一恢复；轨迹级不可识别性关注 $A$ 理论上有可识别轨迹，但某个具体初始条件 $x_0$ 是否落在或靠近不变子空间。随后，论文在 sparse-continuous ensemble 下推导系统级不可识别的正概率下界和渐近阈值，再把近不可识别性转化为两个候选系统生成轨迹在有限时间窗口内难以区分的误差界。最后，作者用 SINDy 和稀疏 Neural ODE 做实证检验：即便模型只保留轨迹拟合很好的样本，估计矩阵的稀疏结构仍会随着稀疏度和维度恶化而偏离真实矩阵。

### 关键设计

**1. 系统级与轨迹级拆分：把“不可识别”从一句话变成可计算概率**

论文首先形式化了从轨迹识别线性 ODE 的问题。若 $A\in\Omega\subseteq\mathbb{R}^{n\times n}$，轨迹满足 $\dot{x}(t)=Ax(t)$，则 $A$ 从 $x$ 可识别，意味着不存在另一个 $B\neq A$ 也满足 $\dot{x}(t)=Bx(t)$。已有结果告诉我们，$A$ 全局不可识别当且仅当它的 Jordan 标准形中某个特征值对应多于一个 Jordan block；而 $A$ 从具体轨迹可识别，当且仅当初始条件 $x(0)$ 不在任何 $A$-不变真子空间中。

这个分解很关键，因为它把“随机系统 + 随机初始条件”的失败概率写成两项：

$$
P_{A,x_0}(A\text{ not identifiable from }x_0)
= P_A(U) + \int \chi_{A\notin U}(A)P_{A,x_0}(U_A\mid A)\,dP_A(A).
$$

这里 $U$ 是全局不可识别系统集合，$U_A$ 是让给定 $A$ 无法从轨迹识别的初始条件集合。若 $x_0$ 的分布相对于 Lebesgue 测度绝对连续，那么对任何非全局不可识别的 $A$，随机初始条件正好落在某个不变真子空间里的概率为零。因此，随机意义下的不可识别概率主要由 $P_A(U)$ 决定。这个拆分避免了把“倒霉初始条件”和“系统本身无解”混在一起，也为后面的稀疏矩阵分析提供了入口。

**2. Sparse-continuous ensemble：用零模式解释稀疏系统为何不再“测度零”**

作者定义的稀疏连续随机矩阵为 $A=(B_{ij}X_{ij})$，其中 $B_{ij}\sim\mathrm{Ber}(1-p)$ 控制该位置是否非零，$X_{ij}$ 来自连续分布，$p$ 表示零元素概率，越大越稀疏。这个模型保留了非零权重的连续性，同时显式建模了稀疏零模式，因此恰好能暴露经典稠密结论的盲区。

在这个 ensemble 下，论文先证明重复非零特征值仍然以概率零出现；真正会带来全局不可识别的主要事件转向 $0$ 特征值的重数，也就是矩阵秩低于 $n-1$。作者给出一个直观但有力的下界：只要 Bernoulli 零模式中至少出现两列全零，矩阵秩就至多为 $n-2$，从而触发全局不可识别。于是对 $n\ge 2$ 有

$$
P(A\in U) \ge 1-(1-p^n)^n-np^n(1-p^n)^{n-1}.
$$

这个下界并不声称零列是唯一来源，而是说明稀疏性会以正概率制造 rank deficiency。附录进一步把论证推广到更一般的结构化稀疏模式：只要存在一组列只连接到很少的行，矩阵就可能出现至少二阶秩亏。这样一来，论文的结论不局限于 iid Bernoulli 稀疏图，也能覆盖带 hub 或局部稀疏团块的网络。

**3. 稀疏阈值：指出不可识别性在 $p=1-\log(n)/n$ 附近发生相变**

单有正下界还不够，作者进一步分析维度 $n$ 增大时，什么稀疏度会让全局不可识别从罕见变成高概率事件。论文把稀疏矩阵对应到随机二部图，借助匹配数和 Hall deficiency 的关系刻画矩阵秩。结论是存在一个尖锐阈值：

$$
p_c(n)=1-\frac{\log n}{n}.
$$

若 $p(n)=p_c(n)+\omega(n)/n$ 且 $\omega(n)\to\infty$，则 $P(\mathrm{rank}(A)\le n-2)\to 1$；若 $p(n)=p_c(n)-\omega(n)/n$，则该概率趋近 $0$。这里 $p$ 是零元素概率，所以 $p$ 越接近 1，系统越稀疏。这个阈值的实际意义是：高维系统并不自动安全，关键要看真实交互数是否低于 $n\log n$ 量级附近。

论文用真实基因调控网络的统计进一步说明该阈值不是纯数学玩具。例如 P. trichocarpa 网络约有 1690 个节点、9268 条边，稀疏度约 $0.9968$，而阈值约 $0.9957$；A. thaliana 网络约有 2864 个节点、18663 条边，稀疏度约 $0.9977$，阈值约 $0.9972$。这些数字意味着，许多可解释科学建模真正关心的高稀疏网络，可能正落在不可识别风险很高的区域。

**4. 近不可识别性：即使概率为零的倒霉轨迹，也会在有限观测窗口里变成实践问题**

从纯概率角度看，随机初始条件正好落入不变真子空间的概率为零；但实践中不需要“正好落入”，只要足够接近，就可能让两个不同系统在有限时间内表现得几乎一样。为此，论文定义了初始条件到所有 $A$-不变真子空间的归一化距离：

$$
d_A(x_0)=\frac{1}{\|x_0\|_2}\min_{V\in I(A)}\mathrm{dist}(x_0,V).
$$

当 $d_A(x_0)=0$ 时，轨迹级不可识别真正发生；当它很小时，轨迹虽理论上可识别，但需要更长时间、更精确观测或更强实验干预才能区分候选系统。论文证明：若存在 $A$-不变子空间 $V^*$，且另一个矩阵 $A'$ 在该子空间上与 $A$ 一致，即 $(A-A')V^*=\{0\}$，则两者从 $x_0$ 出发生成的轨迹差异满足

$$
\|e^{At}x_0-e^{A't}x_0\|_2
\le C(t,A,A')\|A-A'\|_2d_A(x_0).
$$

进一步，在矩阵指数范数满足 $\|e^{At}\|,\|e^{A't}\|\le Me^{\alpha t}$ 时，两条轨迹在 $[0,T]$ 内保持 $\epsilon$-接近的时间窗口可由 Lambert $W$ 函数控制。这个结果把“近不变子空间”翻译成实际估计困难：$d_A(x_0)$ 越小、候选矩阵差异越小，有限时间观测越难排除错误系统。

### 一个完整示例

可以把论文的核心现象想成一个三维稀疏系统。真实矩阵 $A$ 中只有少数变量互相作用，其中某两列因为零模式几乎不向外提供独立信息，于是 $A$ 接近甚至达到 $\mathrm{rank}(A)\le n-2$ 的区域。研究者从一个初始条件 $x_0$ 出发观测完整轨迹，SINDy 或 Neural ODE 都能找到一个矩阵 $\hat{A}$，使得从同一个 $x_0$ 积分出来的轨迹和观测曲线几乎重合。

问题在于，轨迹重合只说明 $A$ 和 $\hat{A}$ 在这条轨迹实际经过的方向上作用相近。如果 $x_0$ 靠近某个 $A$-不变真子空间，那么轨迹主要停留在该子空间附近；另一个矩阵 $A'$ 只要在这个子空间上和 $A$ 一致、在补空间上不同，就能在有限时间内生成几乎一样的观测。此时下游算法报告高 $R^2$ 和低 MSE，但归一化 Hamming distance 仍然很大，说明恢复出的非零边结构并不是原始系统结构。

### 损失函数 / 训练策略

论文没有训练自己的新模型，而是设计了三类实证验证。第一类直接拿真实系统矩阵 $A$ 计算秩、特征值和第二小奇异值 $\sigma_2$，检验系统级不可识别条件是否随稀疏度出现阈值行为。第二类只看轨迹，用近似的 $d_{A,0}(x_0)=\|x_0\|^{-1}\mathrm{dist}(x_0,\ker(A))$ 和 Qiu et al. 的 smoothed condition number (SCN) 评估轨迹级可识别性。第三类使用 SINDy 和 Neural ODE 估计系统矩阵，再用归一化 Hamming distance 比较估计稀疏模式与真实稀疏模式。

数据生成覆盖 $n\in\{3,5,10,20,30,40,50\}$ 和 $p\in\{0.1,0.2,\ldots,0.9,0.95,1.0\}$。每个 $(n,p)$ 生成 100 个 sparse-continuous 矩阵，非零权重来自 $\mathcal{N}(0,1)$；每个矩阵采样 100 个单位球面上的初始条件，用 RK45 在 $[0,1]$ 上生成 512 个时间步。为了把结论聚焦在可识别性而不是优化失败上，作者只保留轨迹重构足够好的估计：典型阈值是 $R^2>0.99$ 且 MSE $<10^{-4}$。SINDy 使用线性基函数、L2 正则和 sequential thresholded least squares；Neural ODE 使用无激活线性网络，并加 L1 权重正则来鼓励稀疏。

## 实验关键数据

### 主实验

| 实验视角 | 设置 | 指标 | 主要现象 | 结论 |
|--------|------|------|----------|------|
| 系统级不可识别 | $n\in\{3,5,10,20,30,40,50\}$，$p\in[0.1,1.0]$，每组 100 个矩阵 | $\mathrm{rank}(A)<n-1$、存在 $\lambda$ 使 $\mathrm{rank}(A-\lambda I)<n-1$、零特征值 | 三个条件随稀疏度升高急剧增多，且前两个 contour 几乎重合 | 支持“稀疏导致 rank deficiency，进而导致全局不可识别”的理论链条 |
| 真实网络稀疏度 | A. thaliana、P. trichocarpa 基因调控网络统计 | 稀疏度 $p$ 与阈值 $1-\log n/n$ | 两个网络稀疏度均略高于对应阈值 | 高稀疏不可识别风险可能出现在真实科学网络中 |
| 经验估计器 | SINDy 与稀疏 Neural ODE，只保留轨迹拟合好的估计 | 归一化 Hamming distance | 随着 $p$ 增大，估计稀疏模式与真实矩阵差距明显增大；NODE 最高接近约 0.9，SINDy 多数高稀疏区也显著变差 | 轨迹拟合好不等于系统结构识别对，正则和优化偏置不能自动消除不可识别性 |

### 消融实验

| 配置 / 分析 | 关键指标 | 说明 |
|------|---------|------|
| $\sigma_2$ 最小的 10% 系统 vs $\sigma_2$ 最大的 10% 系统 | $d_{A,0}$ 更低、SCN 更高，Welch 单侧检验 $p\ll0.01$ | 第二小奇异值小的系统更靠近 rank deficiency，也更容易在轨迹层面表现为不可识别 |
| 初始条件距离不变子空间 $d_A\in\{0.1,0.5,1.0\}$ | $d_A$ 越小，SINDy / NODE 的 Hamming distance 和 MSE 越大 | 支持 Lemma 4：越靠近不变子空间，错误候选系统越能在有限时间内模仿真实轨迹 |
| 缩短观测时间窗口 | Hamming distance 与 MSE 通常随窗口缩短而变差 | 观测时间越短，越难区分近不可识别的候选系统；当 $d_A=0.1$ 时错误已很大，延长窗口也改善有限 |
| NODE 正则强度 $\lambda\in\{0,10^{-2},10^{-1}\}$ | 低正则更适合稠密矩阵，高正则更适合稀疏矩阵，但都不能恢复理论不可识别部分 | 模型选择可以调节稀疏偏置，却不能突破由系统结构决定的唯一性限制 |

### 关键发现

- 系统级实验最重要的发现是阈值行为非常清楚：随着 $p$ 增大，rank deficiency、重复特征值条件和零特征值条件几乎同步上升，和 $p_c(n)=1-\log(n)/n$ 的理论边界吻合。
- 轨迹级实验说明，系统级“接近秩亏”会传导到轨迹可识别性：$\sigma_2$ 小的系统不仅矩阵层面危险，生成的轨迹也有更大的 SCN 和更小的距离指标。
- SINDy 的高稀疏低维区域有一个特殊现象：默认 sequential thresholding 会把小系数硬置零，因此在极高稀疏、低维情况下可能意外降低 Hamming distance；但随着维度上升或稀疏度回到中等区间，这种阈值偏置优势消失。
- 附录对没有零行 / 零列的稀疏模型也做了补充，说明论文关注的问题不只是“全零列太显然”这一种病态来源，而是更广义的稀疏结构导致的可识别性缺口。

## 亮点与洞察

- 这篇论文最有价值的地方，是把一个社区里常被口头简化的结论重新加上了适用条件。“线性 ODE 几乎可识别”不是错，但它默认的是稠密连续测度；一旦进入稀疏世界，零模式本身就改变了概率空间。
- 作者没有停留在“构造一个反例”，而是给出了正概率下界和渐近阈值。这样读者可以根据系统维度和稀疏度粗略判断风险，而不是只得到一个抽象的不可识别性警告。
- 近不可识别性的处理很实用。真实系统识别很少需要讨论数学上完全相同的轨迹，更多时候是有限时间、有限精度下两个系统难以区分；$d_A(x_0)$ 和 Lemma 4 正好把这个实践难题和不变子空间几何连起来。
- 对 SINDy 和 Neural ODE 的实验提醒很直接：模型能重构观测轨迹，只说明它找到了一个解释观测的动力学，不说明它找到了真实机制。这个洞察对科学机器学习尤其重要，因为很多应用真正关心的是非零边、干预机制和变量关系，而不是只在原始初始条件附近插值。

## 局限与展望

- 理论分析仍局限在线性、齐次、自治、全观测、连续、无噪声 ODE。作者强调这是为了研究 best-case 下的内在不可识别性，但真实系统中的离散采样、噪声、外部输入和部分观测会引入更多复杂性。
- 目前主要讨论单条轨迹。若能主动选择多个初始条件，或者通过干预 / control probing 覆盖更多状态空间，可识别性结论会发生变化。后续值得系统研究“需要多少条、什么样的轨迹才能逃离稀疏不可识别区”。
- sparse-continuous ensemble 是清晰的理论模型，但真实网络的稀疏模式往往有模块、hub、层级和符号约束。附录已经给出一般 sparsity-pattern 下界，但还没有形成面向真实网络族的完整可计算风险评估工具。
- 实证部分主要看线性 SINDy 和线性化 Neural ODE。对于更复杂的 neural dynamics、symbolic regression 或带物理先验的模型，理论不可识别性仍应存在，但实践表现和诊断指标需要进一步验证。
- 论文承认从数据本身很难判断“学到的结构是否为真”。一个重要后续方向是设计可报告的不确定性或等价类描述，让系统识别方法不要只输出一个看似确定的矩阵，而是输出哪些边、哪些子空间、哪些干预结论可信。

## 相关工作与启发

- **vs Stanhope et al. / Qiu et al. 的线性 ODE 可识别性结果**: 这些工作建立了单轨迹识别线性 ODE 的核心条件，证明稠密情形下不可识别集合很小；本文沿用其 Jordan block 和不变子空间刻画，但指出稀疏分布不满足稠密测度假设，因此不可识别事件可以有正概率。
- **vs SINDy**: SINDy 通过稀疏回归从轨迹和导数中学习 governing equation，是实际系统识别的代表方法；本文不是改进 SINDy，而是展示即便 SINDy 拟合轨迹很好，在稀疏不可识别区域也可能恢复错误稀疏结构。
- **vs Neural ODE**: Neural ODE 关注用神经网络参数化连续时间动力学，通常以预测轨迹为目标；本文提醒 Neural ODE 的拟合成功不应直接解释为识别出真实机制，尤其当网络结构稀疏且初始条件只探索状态空间的一小部分时。
- **vs 非线性动力系统可识别性工作**: 非线性系统通常需要更强覆盖或函数类约束才能识别；本文补上了线性系统中被忽略的一块，说明“线性比非线性安全”的直觉在稀疏真实系统里也需要谨慎。
- **启发**: 对科学机器学习来说，未来方法评测不应只报告 trajectory reconstruction，还应报告结构恢复、等价模型数量、近不可识别指标、对新初始条件或干预条件的外推表现。

## 评分

- 新颖性: ⭐⭐⭐⭐☆ 从稀疏随机矩阵角度修正经典线性 ODE 可识别性结论，问题切得很准，理论贡献清晰。
- 实验充分度: ⭐⭐⭐⭐☆ 理论验证、轨迹指标和实际估计器三层实验互相支撑；不过真实网络部分更多是统计佐证，不是完整真实数据系统识别实验。
- 写作质量: ⭐⭐⭐⭐☆ 主线清楚，假设讨论诚实，理论与实践连接自然；部分证明和图表需要读者有线性代数与随机图背景。
- 价值: ⭐⭐⭐⭐⭐ 对用 ODE / Neural ODE / SINDy 做科学发现的工作很有警示意义，尤其能纠正“拟合好就是机制对”的常见误读。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Statistical and Structural Identifiability in Representation Learning](statistical_and_structural_identifiability_in_representation_learning.md)
- [\[ICLR 2026\] Prediction with Expert Advice under Local Differential Privacy](prediction_with_expert_advice_under_local_differential_privacy.md)
- [\[ICLR 2026\] Price of Quality: Sufficient Conditions for Sparse Recovery using Mixed-Quality Data](price_of_quality_sufficient_conditions_for_sparse_recovery_using_mixed-quality_d.md)
- [\[ICLR 2026\] Understanding and Relaxing the Limitations of Transformers for Linear Algebra](understanding_and_relaxing_the_limitations_of_transformers_for_linear_algebra.md)
- [\[ICLR 2026\] High-Dimensional Analysis of Single-Layer Attention for Sparse-Token Classification](high-dimensional_analysis_of_single-layer_attention_for_sparse-token_classificat.md)

</div>

<!-- RELATED:END -->
