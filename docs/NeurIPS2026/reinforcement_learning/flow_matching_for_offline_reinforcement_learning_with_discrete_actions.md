---
title: >-
  [论文解读] Flow Matching for Offline Reinforcement Learning with Discrete Actions
description: >-
  [NeurIPS 2026][强化学习][离散流匹配] 本文提出了基于连续时间马尔可夫链与 Q 加权流匹配的离散离线强化学习框架 QDFM，理论证明其梯度等价于引导边际目标并能精确恢复 KL 正则化最优策略，在离散化控制、多目标与多智能体任务中展现出卓越的表征与多模态恢复能力。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "离散流匹配"
  - "连续时间马尔可夫链"
  - "离线强化学习"
  - "多目标强化学习"
  - "多智能体强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/flow_matching_for_offline_reinforcement_learning_with_discrete_actions/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/flow_matching_for_offline_reinforcement_learning_with_discrete_actions/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Flow Matching for Offline Reinforcement Learning with Discrete Actions

**会议**: NeurIPS 2026  
**arXiv**: [2602.06138](https://arxiv.org/abs/2602.06138)  
**OpenReview**: [https://openreview.net/forum?id=ImlV9V1zY1](https://openreview.net/forum?id=ImlV9V1zY1)  
**领域**: 强化学习  
**关键词**: 离线强化学习, 离散流匹配, 连续时间马尔可夫链, 多目标强化学习, 多智能体强化学习  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/flow_matching_for_offline_reinforcement_learning_with_discrete_actions/](https://papernotes.org/NeurIPS2026/reinforcement_learning/flow_matching_for_offline_reinforcement_learning_with_discrete_actions/)  

## 一句话总结
本文提出了面向离散动作空间的生成式离线强化学习框架 QDFM，利用连续时间马尔可夫链构建跳至终点率场并结合 Q 加权流匹配目标，无需辅助分类器即可在理论上严格恢复 KL 正则化最优策略。

## 研究背景与动机
离线强化学习（Offline RL）旨在完全依托预先收集的静态交互日志学习高性能决策策略，在自动驾驶、医疗辅助和机器人控制等高试错成本领域展现出巨大应用前景。近期，基于扩散模型与连续流匹配（Flow Matching）的生成式策略在连续控制任务中取得了突破性进展，这类方法通过能量引导或 Q 函数加权，展现出远超传统高斯策略的多模态分布表达能力与抑制外推误差的鲁棒性。

然而，现有的生成式离线强化学习框架具有高度的连续空间依赖性：其动力学系统完全建立在欧氏空间上的随机或常微分方程（SDE/ODE）之上，依赖动作空间的连续导数及沿速度场的连续性概率传输方程。一旦面对组合动作、棋类对弈、网络路由以及离散化执行等本质上离散的决策场景，连续流匹配体系便全面崩溃——离散状态空间中向量场与动作空间梯度不复存在。若强行对离散状态采用连续松弛或回归插值，极易在互不相容的决策模式之间生成毫无实际物理含义的数据外“陷阱动作”，造成灾难性的策略崩溃。

为了打破流匹配对连续欧氏空间的结构性束缚，本文将离散流匹配与连续时间马尔可夫链（CTMC）引入离线强化学习，提出首个端到端能量引导的离散流匹配策略优化框架。**核心 idea：用连续时间马尔可夫链的跳跃转移率替代连续速度场，通过构造跳至终点的条件流路径并引入 Q 函数加权回归目标，在理论上证明其梯度等价于引导边际目标，从而无需分类器即可精确恢复 KL 正则化最优离散策略。**

## 方法详解

### 整体框架
QDFM 旨在通过离线交互数据集 $\mathcal{D} = \{(s_i, a_i, \mathbf{r}_i, s'_i)\}_{i=1}^N$ 学习一个通用的离散动作生成策略 $\pi_\theta(a \mid s, \omega)$，其中 $s \in \mathcal{S}$ 为状态，$\omega \in \Delta^{K-1}$ 为用户在 $K$ 个目标之间的偏好向量。算法的核心是用离散状态空间上的连续时间马尔可夫链（CTMC）取代连续 ODE 动力学：时间参数 $t \in [0, 1]$ 索引离散动作随机变量 $A_t \in \mathcal{A}$ 的演化过程，其边缘分布演化严格服从柯尔莫哥洛夫前向方程（Kolmogorov Forward Equation）。

整个离线训练分为三个解耦或并行的阶段：阶段一使用离散流匹配在数据集支持集上进行无加权生成热身，拟合行为策略分布 $\hat{\mu}(\cdot \mid s)$；阶段二在离线数据上通过贝尔曼回归训练向量化 Critic 网络 $\mathbf{Q}_\psi(s, a)$；阶段三进行迭代式策略提升，利用生成的候选动作结合 Q 加权目标微调转移率网络 $u_{\theta,t}$。推理阶段则从初始行为分布采样出发，通过欧拉离散化模拟 CTMC 跳跃过程生成最终决策动作。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：状态 s 与偏好向量 ω"] --> B["生成式热身与分布对齐<br/>拟合行为策略支撑集"]
    A --> C["向量 Critic 学习与标量化<br/>拟合多目标价值函数"]
    B --> D["Q加权条件离散流匹配<br/>跳至终点率场+能量加权"]
    C --> D
    D --> E["CTMC跳跃动力学模拟<br/>欧拉离散化演化至 t=1"]
    E --> F["输出：离散动作 A₁"]
```

### 关键设计

**1. 跳至终点条件率场：构建保持概率守恒的有效生成核**
在离散状态空间中，传统连续流匹配依赖的向量场被转移率矩阵 $u_t(a', a \mid Z)$ 替代，该矩阵决定了状态转移的瞬时速率，必须严格满足非对角元非负与列和为零的柯尔莫哥洛夫约束。为避免学习所有动作对之间全连接转移的 $O(|\mathcal{A}|^2)$ 复杂度，本文设计了基于条件变量 $Z = (s, \omega, A_0, A_1)$ 的线性混合条件路径 $p_{t \mid Z}(a) = (1-t)\delta(a, A_0) + t\delta(a, A_1)$。为了严格生成该路径并保证终点吸收，本文构造了分段“跳至终点”（Jump-to-Endpoint）条件转移率场：

$$u_t(a', a \mid Z) = \begin{cases} \frac{1}{1-t}, & a \neq A_1, a' = A_1 \\ -\frac{1}{1-t}, & a \neq A_1, a' = a \\ 0, & \text{otherwise} \end{cases}$$

当系统处于非终点动作时，唯一合法的正转移率是直接以速率 $1/(1-t)$ 跳跃到目标终点动作 $A_1$；一旦到达 $A_1$ 则所有流出速率归零。该设计的首要优势是使得未跳跃的生存概率恰好为 $\exp(-\int_0^t \frac{1}{1-\tau} d\tau) = 1-t$，确保在 $t \to 1$ 时以概率 1 到达目标动作，将条件目标复杂度从二次方压减到 $O(|\mathcal{A}|)$。

**2. Q 加权流匹配目标与梯度等价性保证：无分类器的策略提升**
离线强化学习中最大化收益并抑制外推误差的标准范式是带行为正则化的 KL 最优策略，其解析解对应玻尔兹曼分布 $\pi^\star_\omega(a \mid s) \propto \mu(a \mid s) \exp(\beta Q_\omega(s, a))$。QDFM 在策略提升阶段避免了复杂的无分类器引导或时变能量模型训练，直接利用归一化的 Q 引导权重对条件流匹配损失进行加权：

$$\mathcal{L}_t^w(\theta) = \mathbb{E}_{t, Z, A_t} \left[ w(s, \omega, A_1) \cdot \left\| u_t(\cdot, A_t \mid Z) - u_{\theta,t}(\cdot, A_t \mid s, \omega) \right\|_2^2 \right]$$

其中重要性权重 $w(s, \omega, a) = \frac{\exp(\hat{\beta} Q_\omega(s, a))}{\sum_{j=1}^M \exp(\hat{\beta} Q_\omega(s, a'_j))}$ 由当前策略生成的 $M$ 个支撑集动作进行蒙特卡洛自归一化估算。在理论层面，本文给出了严谨的梯度等价性证明（Theorem 4.1）：当加权项独立于 $\theta$ 时，加权条件 DFM 损失关于参数 $\theta$ 的梯度与针对引导边缘目标速率 $\tilde{u}_t$ 的引导边际损失梯度完全恒等（$\nabla_\theta \mathcal{L}_t^w(\theta) = \nabla_\theta \mathcal{L}_{t,\text{Marg}}^w(\theta)$），进而在覆盖假设下严密保证了 CTMC 终端分布收敛于精确的 KL 正则化最优策略。

**3. CTMC 离散时间欧拉推断：自适应跳跃与无重采样决策**
完成训练后，速率模型 $u_{\theta,t}$ 隐式定义了连续时间跳跃马尔可夫决策过程。在推理时，算法采用时间步长 $h = 1/N$ 的前向欧拉近似方案，通过 $N$ 步状态转移完成采样。在任意离散时刻 $t_n = nh$，模型首先计算离开当前动作 $A_{t_n}$ 的总流出率 $\lambda_n = \sum_{a' \neq A_{t_n}} u_{\theta,t_n}(a', A_{t_n} \mid s, \omega)$：

$$\mathbb{P}(A_{t_{n+1}} = a' \mid A_{t_n}) = \begin{cases} 1 - h \lambda_n, & a' = A_{t_n} \\ h \, u_{\theta,t_n}(a', A_{t_n} \mid s, \omega), & a' \neq A_{t_n} \end{cases}$$

当发生状态跳跃时，下一动作以归一化转移率 $u_{\theta,t_n}(a', A_{t_n} \mid s, \omega) / \lambda_n$ 为概率进行分类采样。由于网络通过 Softplus 约束输出层并强制列和归零，该离散推断完全维持概率有效性，且在多模态目标下能够顺畅地根据概率流流向最适宜的决策模式，克服了确定性策略崩溃到单模态均值的问题。

**4. 因子分解多智能体扩展：打破组合动作爆炸**
在多智能体离线强化学习（MARL）中，$G$ 个智能体的联合动作空间 $\prod_{i=1}^G |\mathcal{A}_i|$ 随智能体数量呈指数爆炸。QDFM 引入异步单智能体跃迁假设，将联合转移率矩阵分解为独立因子的线性叠加：

$$u_{\theta,t}(a', a \mid s, \omega) = \sum_{i=1}^G \delta(a'^{(-i)}, a^{(-i)}) u_{\theta,t}^{(i)}(a'^{(i)}, a \mid s, \omega)$$

同时匹配因子分解的条件概率路径 $p_{t \mid Z}(a) = \prod_{i=1}^G [(1-t)\delta(a^{(i)}, a_0^{(i)}) + t\delta(a^{(i)}, a_1^{(i)})]$。该机制在数学上表明任意时刻仅允许单个智能体发生决策跳跃，使得模型所需预测的转移率参数量由指数级的 $\prod_i |\mathcal{A}_i|$ 急剧缩减至线性级的 $\sum_i |\mathcal{A}_i|$。结合中心化 QMIX 架构进行多目标价值引导，QDFM 成功在分布式执行的同时享受到了生成式全局协作增益。

### 损失函数 / 训练策略
网络的训练参数化极其轻量：利用一个输出无约束分值 $g_{\theta,t}(a', a \mid s, \omega)$ 的 MLP，对非对角线项施加 Softplus 激活以保证非负转移率，对角线项设为非对角线和的负值以满足流出守恒。算法在第 1 阶段采用均方误差拟合无加权条件速率场以覆盖行为先验；第 2 阶段基于贝尔曼误差训练标量化目标价值评判网络；第 3 阶段采用 Q 加权均方误差对策略进行迭代蒸馏。超参数方面，Critic 向量输出匹配目标偏好，生成支撑集大小 $M \in [32, 128]$，推断积分步数 $N \in [10, 20]$ 即可在精度与计算时延之间取得最佳平衡。

## 实验关键数据

### 主实验
为了验证离散生成式策略在连续控制任务中的表征能力，作者将连续控制基准 MuJoCo 动作进行离散量化（划分数 $K_{\text{act}} = 256$），与 AWAC、AWBC、BCQ、CQL、GreedyQ、BRAC、BoltzQ 等强基线进行了 5 随机种子平均评估（分数按 D4RL 标准归一化）：

| 数据集 | 环境 (Env) | AWAC | BCQ | CQL | BoltzQ | QDFM (本文) |
|---|---|---|---|---|---|---|
| Expert | HalfCheetah | 2.49 ± 2.47 | 10.33 ± 5.49 | -1.19 ± 0.01 | 4.84 ± 2.15 | 1.32 ± 1.09 |
| Medium | HalfCheetah | 19.69 ± 16.28 | 20.23 ± 8.21 | -0.58 ± 0.81 | 4.62 ± 0.58 | 6.02 ± 2.00 |
| Expert | Hopper | 0.95 ± 0.00 | 4.95 ± 4.75 | 0.90 ± 0.00 | 0.69 ± 0.01 | **17.74 ± 7.61** |
| Medium | Hopper | 1.54 ± 0.03 | 36.18 ± 26.22 | 1.13 ± 0.02 | 1.84 ± 0.03 | **37.79 ± 16.11** |
| Expert | Walker2d | 1.53 ± 0.70 | 3.26 ± 2.92 | -0.31 ± 0.02 | 0.06 ± 0.20 | **4.85 ± 2.34** |
| Medium | Walker2d | -0.18 ± 0.02 | 9.30 ± 5.93 | 6.65 ± 0.25 | -0.09 ± 0.01 | **14.01 ± 9.88** |

在 6 个离散化 MuJoCo 评测任务中，QDFM 在 4 个环境中取得了显著领先的优异表现，尤其在具有复杂接触动力学的 Hopper 和 Walker2d 任务上，大幅超越了传统离线 RL 基线（如在 Hopper-Medium 上达到 37.79，远高于 CQL 的 1.13）。

在多目标离线基准测试（Deep Sea Treasure 2 目标，Resource Gathering 3 目标）中，单模型多偏好适应性表现卓越：

| 环境 (Environment) | 算法 (Algorithm) | 超体积比率 (HV Ratio ↑) | 间距指标 (SP ↓) | 非支配解数量 (ND ↑) |
|---|---|---|---|---|
| Deep Sea Treasure | 标量化 CQL | 0.92 ± 0.11 | – | 1 |
| Deep Sea Treasure | **QDFM (本文)** | 0.90 ± 0.03 | **0.18 ± 0.03** | **15** |
| Resource Gathering | 标量化 CQL | 0.67 ± 0.10 | – | 1 |
| Resource Gathering | **QDFM (本文)** | **0.82 ± 0.05** | **0.07 ± 0.02** | **4** |

标量化 CQL 策略发生单模态坍缩，每次只能生成 1 个非支配解；而 QDFM 单次训练即可覆盖完整的帕累托前沿，分别找到 15 个和 4 个均匀分布的最优折中解。

### 消融实验
针对推断初始采样分布 $\hat{\mu}$ 的消融实验充分证实了数据支撑先验对消除外推误差的重要性（以 MuJoCo 动作分为 256 为例）：

| 配置 (Config) | Hopper-Medium 回报 | Walker2d-Medium 回报 | 说明 (Note) |
|---|---|---|---|
| 完整模型 (QDFM, 采自行为策略 $\hat{\mu}$) | **35.81 ± 18.80** | **7.90 ± 5.65** | 保持数据分布内充分的多样性支撑 |
| 替代配置 A (退化为单一数据集动作 single-a) | 0.75 ± 0.01 | 0.94 ± 0.81 | 支撑集过窄引发模式坍缩，严重掉点 |
| 替代配置 B (全动作空间均匀采样 uniform) | 1.82 ± 0.03 | 3.90 ± 2.98 | 引入大量数据外无效动作，推断偏离分布 |

此外，在转移率构造机制的横向对比中，本文提出的跳至终点率场单步动作生成耗时仅为 **7.27 ms**，训练时间 52.41s；而基于玻尔兹曼形式的能量转移场（Energy-based）生成耗时翻倍至 **14.87 ms**；全空间全扩散转移场（Diffuse-based）由于需要遍历全转移对，训练耗时高达 **6913.83s**，证明了本文极简率场结构在工程落地上的卓越效率。

### 关键发现
- **生成效率跨代超越连续扩散模型**：QDFM 动作生成耗时仅为 5.87ms，较连续流匹配基准（27.26ms）提速近 5 倍，较连续扩散策略（75.05ms）提速超过 12 倍。
- **天然具备全模式覆盖能力**：在四目标 Gridworld 多模态实验中，所有确定性与传统分类基线均发生模式坍缩（模式覆盖率仅为 0.25，只命中 1 个目标），而 QDFM 达到 100% 模式全覆盖（准确到达全部 4 个最优目标）。
- **多智能体组合扩展性**：在星际争霸 SMAC 2s3z 与 5m_vs_6m 等复杂多智能体协同对战场景中，基于因子分解路径的 QDFM 达到甚至超过了专为离线 MARL 设计的 SOTA 基线（如 CFCQL 与 OMIGA）。

## 亮点与洞察
- **跳至终点分段率场的数学自洽性**：巧用 $1/(1-t)$ 奇点构造吸收马尔可夫链，不仅保证概率守恒且使得在 $t \to 1$ 时概率严格汇聚于目标动作，极大降低了学习复杂度。
- **无须分类器的离散最优策略恢复理论**：建立了离散状态下 Q 加权流匹配与引导边际目标梯度等价性的严密证明，填补了离散动作空间中能量加权生成策略缺乏理论收敛保证的空白。
- **单模型通用偏好即插即用**：在多目标与多智能体任务中，将偏好向量内嵌于流网络，推断时无需重新微调即可实现任意帕累托权衡动作的零样本实时生成。

## 局限与展望
- **推断依赖迭代离散时间跳跃模拟**：尽管比连续扩散模型快一个数量级，但相较于单步前向传播的确定性策略网络，多步欧拉积分仍存在推理开销。
- **离散量化维度极限**：当应用于连续控制任务时，高精度动作离散化会导致动作集合尺寸激增，在大规模高维动作组合（如人形机器人全身控制）上的扩展性仍需进一步探索。
- **未来方向**：探索结合单步均值流（Discrete Meanflow）或转移核解析解技术，实现无需数值迭代的一步（one-step）最优离散动作生成。

## 相关工作与启发
- **vs Energy-Weighted Flow Matching (Zhang et al., 2025)**：后者将 Q 引导融入连续流匹配 ODE 目标中，但完全依赖欧氏连续梯度，无法处理离散空间；本文用柯尔莫哥洛夫前向方程与 CTMC 率函数重塑了离散流动力学。
- **vs Discrete Flow Matching (Campbell et al., 2024; Gat et al., 2024)**：以往离散流匹配主要面向蛋白质设计、序列生成与图生成等无监督生成场景；本文首次将其拓展至强化学习，并完成了结合价值函数策略提升的理论构建。
- **vs MODULI (Yuan et al., 2025)**：MODULI 针对多目标离线 RL 采用连续扩散模型插值，容易在互斥目标之间生成无效过渡陷阱动作；QDFM 保持离散空间纯度，帕累托前沿超体积达到数据集理论上限的 98.88%。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立严格保证概率守恒与策略最优恢复的离散动作离线流匹配理论框架。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖离散化 MuJoCo、多目标基准、网格多模态导航及多智能体 SMAC 对战，消融极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机阐述深刻，数学推导与直觉图解兼备，理论证明逻辑完整。
- 价值: ⭐⭐⭐⭐⭐ 为离散控制、多智能体协作与大语言模型 Token 级决策的生成式 RL 提供了全新的基石范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Quantile-Coupled Flow Matching for Distributional Reinforcement Learning](https://papernotes.org/NeurIPS2026/reinforcement_learning/quantile-coupled_flow_matching_for_distributional_reinforcement_learning/)
- [\[NeurIPS 2026\] Value-Rectified Distillation for Flow-based Offline Reinforcement Learning](https://papernotes.org/NeurIPS2026/reinforcement_learning/value-rectified_distillation_for_flow-based_offline_reinforcement_learning/)
- [\[ICLR 2026\] Guided Flow Policy: Learning from High-Value Actions in Offline Reinforcement Learning](../../ICLR2026/reinforcement_learning/guided_flow_policy_learning_from_high-value_actions_in_offline_reinforcement_lea.md)
- [\[NeurIPS 2026\] Flow Matching Policy Optimization with Mirror Descent and Entropy Constraints](flow_matching_policy_optimization_with_mirror_descent_and_entropy_constraints.md)
- [\[NeurIPS 2026\] Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning](test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
