---
title: >-
  [论文解读] Hierarchical Cooperative GFlowNets
description: >-
  [ICLR 2027][强化学习][生成流网络] 本文提出分层协同生成流网络（HCG），通过优先级排序、共享质量加权所有权分类器和禁区排斥型轨迹平衡损失，在无需手工划分搜索空间或串行训练的前提下并行协调多个 GFlowNet 开展互补探索，在多峰分布采样、组合优化与抗菌肽设计任务上显著提升了模态覆盖率与目标分布逼近精度。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "生成流网络"
  - "分层协同探索"
  - "所有权分类器"
  - "轨迹平衡"
  - "组合优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/hierarchical_cooperative_gflownets/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/hierarchical_cooperative_gflownets/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hierarchical Cooperative GFlowNets

**会议**: ICLR 2027  
**arXiv**: [2610.33968](https://arxiv.org/abs/2610.33968)  
**OpenReview**: [https://openreview.net/forum?id=fLySmX5HRI](https://openreview.net/forum?id=fLySmX5HRI)  
**领域**: 强化学习  
**关键词**: 生成流网络, 分层协同探索, 所有权分类器, 轨迹平衡, 组合优化  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/hierarchical_cooperative_gflownets/](https://papernotes.org/ICLR2027/reinforcement_learning/hierarchical_cooperative_gflownets/)  

## 一句话总结
本文提出分层协同生成流网络（HCG），通过优先级排序、共享质量加权所有权分类器和禁区排斥型轨迹平衡损失，在无需手工划分搜索空间或串行训练的前提下并行协调多个 GFlowNet 开展互补探索，在多峰分布采样、组合优化与抗菌肽设计任务上显著提升了模态覆盖率与目标分布逼近精度。

## 研究背景与动机
生成流网络（GFlowNets）旨在学习随机策略，使生成结构化对象的终止分布正比于给定的非负奖励函数，因此在分子发现、生物序列设计、因果发现和语言模型后训练等组合搜索任务中极具潜力。然而，随着搜索空间扩大，单个 GFlowNet 的探索效率急剧下降，采样器极易坍缩到少数易于到达的高奖励模态上，导致大量高奖励区域长期未被发现。直观的算力扩展思路是并行训练多个 GFlowNet 并汇总其样本，但作者指出，若没有协调机制，独立训练的多个模型往往会同时收敛到相同的简单模态（在双环基准上甚至全部聚集于内环），单纯增加模型数量或事后重加权混合都无法修复覆盖缺失。

现有改进探索的多模型方案各自面临明显瓶颈。依赖问题结构分解的方法（如利用贝叶斯后验的对数可加性或人工划分状态图）要求预先知道奖励或状态空间的显式分解，通用性受限；双模型探索方法如 Sibling-augmented GFlowNets（SA）和 Adaptive Complementary Exploration（ACE）将主模型与单个辅助探索器配对，但无法自然扩展到任意数量的多采样器并行协同；Boosted GFlowNets 则采用串行集成策略，让新模型学习前置冻结模型尚未覆盖的残余奖励质量，虽然能够利用多个成员，但必须逐个训练并冻结前序模型，总训练时长随成员数线性增长。

这一矛盾的核心在于：如何在不依赖人工空间划分、不引入两两模型间 $O(NK^2)$ 交叉查询通信开销的前提下，让多个独立参数化的 GFlowNet 真正并行训练并实现互补分工？本文认为，多采样器协同必须引入不对称的优先级秩序，防止模型在已发现模态上彼此竞争。**核心 idea：为并行训练的多个 GFlowNet 施加严格优先级层次，利用一个按归一化常数与单调优先级加权训练的共享所有权分类器动态划分终止空间，并设计禁区排斥轨迹平衡损失将低优先级模型持续推向未覆盖区域，最终通过归一化常数加权混合精确还原全局奖励比例分布。**

## 方法详解

### 整体框架
HCG 并行维护 $K+1$ 个独立参数化的 GFlowNet（$G_0 \succ G_1 \succ \cdots \succ G_K$）和一个共享的所有权分类器 $C_\phi$。在每轮迭代中，各 GFlowNet 独立按自身前向策略采样轨迹并向共享分类器查询每个终止状态的归属者；若某终止状态归属优先级更高的模型，则被划入当前模型的禁区并触发排斥损失，否则按标准轨迹平衡（TB）学习真实奖励。各模型同时将生成的终止样本、编号和当前学习的归一化常数 $Z_i$ 上报给协调器，由协调器按周期更新分类器；推理时再按各模型学得的 $Z_i$ 比例混合采样，恢复全局目标分布。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["并行 GFlowNet 集合<br/>G_0 ≻ G_1 ≻ ... ≻ G_K"] --> B["各自独立采样轨迹批次<br/>得到终止状态与归一化常数 Z_i"]
    B --> C["质量驱动的分层所有权推断<br/>共享分类器 C_φ 判定归属 o_φ(x)"]
    C -->|o_φ(x) ≥ i 属于允许区| D["禁区排斥型轨迹平衡损失<br/>按标准 TB 拟合原奖励 R(x)"]
    C -->|o_φ(x) < i 属于禁区| E["禁区排斥型轨迹平衡损失<br/>施加排斥项与辅助奖励 r(x)=1"]
    D --> F["各模型本地独立更新<br/>并向协调器上报 (B_i, i, Z_i)"]
    E --> F
    F -->|每隔 T_C 步按 Z_i·a_i 加权更新| C
    F --> G["归一化常数加权集成采样<br/>ω_i = Z_i / Σ Z_j 还原目标分布"]
```

### 关键设计

**1. 分层所有权划分：用优先级秩序消除多模型重复竞争**

如果多个并行 GFlowNet 平等竞争同一搜索空间，它们往往会共同瓜分最先触达的局部模态，而对远处模态视而不见。为此，HCG 对 $K+1$ 个模型施加全序优先级 $G_0 \succ G_1 \succ \cdots \succ G_K$：每个终止状态归属于覆盖它的最高优先级模型，所有权区域自然构成总支持集的不相交划分。

具体来说，最高优先级模型 $G_0$ 的允许探索区域是整个终止空间，没有任何禁区；而任意低优先级模型 $G_i$ 的禁区则是所有更高优先级模型 $G_0, \dots, G_{i-1}$ 当前所有权区域的并集。这种划分并非静态预设，而是随各模型在有限采样预算下的经验支持动态演化：一旦高优先级模型发现并占据新模态，该区域就会立即对下层模型关闭，迫使下层模型转向尚未被探索的空白区域。

**2. 质量驱动的分层所有权推断：用共享分类器替代 $O(NK^2)$ 两两查询**

若直接用每个模型的前向/后向策略蒙特卡洛估计某终止状态是否被更高优先级模型覆盖，每轮 $N$ 个样本需要 $O(NK^2)$ 次跨模型评估，且把跨模型通信卡在局部梯度更新路径上。HCG 改用一个中心化的共享分类器 $C_\phi(i \mid x)$，直接从各模型上报的终止样本中摊销推断分层所有权，使各 GFlowNet 仅需与协调器交互，天然支持异步和分布式并行训练。

分类器的关键在于样本加权机制。若不加权直接训练分类器，覆盖范围广、单点采样概率低的模型会被集中在窄区域的模型压制；因此，HCG 将模型 $G_i$ 的样本权重设为 $Z_i a_i$，其中归一化常数 $Z_i$ 用于补偿不同模型间采样集中度的差异（使权重反映真实覆盖质量而非局部密度），而严格单调递减的优先级权重 $a_0 > a_1 > \cdots > a_K > 0$（实验中取衰减因子 $a=0.5$）确保在覆盖重叠区域严格偏向高优先级模型。分类器的加权交叉熵损失为：

$$\mathcal{L}_{C}(\phi) = -\sum_{i=0}^{K} Z_i a_i \, \mathbb{E}_{X \sim P_{\top}^{i}} \left[\log C_{\phi}(i \mid X)\right]$$

理论证明（Proposition 4.4）指出，当覆盖状态 $x$ 的模型局部满足轨迹平衡时，都有 $Z_i P_\top^i(x) = R(x)$，真实奖励在分类器最优后验中自动抵消，最优分类器对重叠状态的预测概率仅由 $a_i$ 决定，从而 $\arg\max_i C^\star(i \mid x)$ 严格还原分层所有权 $o(x)$。

**3. 禁区排斥型轨迹平衡损失：在保持允许区精确拟合的同时驱离禁区**

标准 GFlowNet 平衡条件要求奖励严格为正，因此无法直接把禁区奖励设为 $0$ 来驱逐低优先级模型（取对数会发散无定义）。HCG 构造了带禁区指示项的修正轨迹平衡损失，对终止于 $x$ 的完整轨迹 $\tau$ 定义：

$$\mathcal{L}(\tau; D, r) = \left[\log\left(\frac{Z P_F(\tau)}{\left[R(x)\mathbf{1}\{x \notin D\} + r(x)\mathbf{1}\{x \in D\}\right] P_B(\tau \mid x)} + \mathbf{1}\{x \in D\}\right)\right]^2$$

当 $x$ 位于允许区（$x \notin D$）时，该损失精确退化为标准轨迹平衡，保证模型在允许区内学习与原奖励 $R(x)$ 成正比的分布。当 $x$ 落在禁区（$x \in D$）时，对数内多出的 $+1$ 项使得只要前向轨迹概率大于零，损失就严格大于零，从而持续产生将概率质量推出禁区的梯度；与此同时，将禁区内的分母奖励由原奖励 $R(x)$ 替换为常数辅助奖励 $r(x)=1$，切断了低优先级模型对高优先级已占领高峰的吸引力。理论证明（Proposition 4.1 与 4.3）表明，只要允许区非空，全局最优解在禁区内概率严格为零，在允许区内精确恢复受限目标分布且 $Z^\star = \sum_{x \notin D} R(x)$；即使整片空间暂时均被划为禁区，固定 $Z$ 下的在策略最优分布也正比于 $r(x)=1$（均匀分布），促使模型向外部探索而非困守旧模态。

**4. 归一化常数加权集成采样：无偏还原全局目标分布**

由于每个模型只在其所有权区域 $O_i$ 上匹配受限分布 $P_\top^i(x) \propto R(x)\mathbf{1}\{x \in O_i\}$，单个模型或均匀混合都无法还原全局目标（不同区域包含的总奖励质量差异很大）。HCG 推理时先按各模型学得的归一化常数比例 $\omega_i = Z_i / \sum_{j=0}^K Z_j$ 抽取成员 $G_i$，再从其前向策略采样。

Proposition 3.1 证明，当所有权区域不相交覆盖整个空间且各模型局部校准时，$Z_i$ 恰好等于区域 $O_i$ 的总奖励质量，混合中的 $Z_i$ 与 $1/Z_i$ 严格消去，集成分布精确等于全局目标 $P_{\mathrm{ens}}(x) = R(x)/Z$。即便训练后期 $G_0$ 最终覆盖了整个空间，其余模型的有效归一化常数 $Z_i \to 0$，其混合权重自动归零，集成平滑退化为 $G_0$ 而不引入偏差。

### 损失函数 / 训练策略
训练采用并发交替协调流程（Algorithm 1）：每轮迭代中，所有 $K+1$ 个 GFlowNet 并行从各自策略采样批次 $\mathcal{B}_i$，通过当前共享分类器判定归属 $o_\phi(x) = \arg\max_j C_\phi(j \mid x)$ 并构造局部禁区 $D_i = \{x : o_\phi(x) < i\}$，各自独立最小化 $\mathcal{L}(\tau; D_i, 1)$；随后各模型将 $(\mathcal{B}_i, i, Z_i)$ 发送给协调器存入按模型均衡维护的经验回放池。每隔 $T_C$ 步，协调器从回放池中按类别均衡抽样，以 $Z_i a_i$ 为权重对 $C_\phi$ 做若干步梯度更新。默认配置取优先级衰减 $a=0.5$、每次更新 $s=4$ 步（DiffGrid 上为 $10$ 步）；在 Quadratic Knapsack、Bit Sequences 和消融实验中，HCG 甚至在严格在策略（$\epsilon=0$）下即可稳定发现新模态，无需依赖外部随机探索噪声。

## 实验关键数据

### 主实验
作者在四类基准上与单模型轨迹平衡（TB）、Sibling-augmented GFlowNets（SA）和 Adaptive Complementary Exploration（ACE）对比：二维离散网格分布采样 DiffGrid（$81\times 81$ 网格，4 种奖励地形，5 个随机种子，HCG 用 8 个成员）、NP-hard 组合优化 Quadratic Knapsack（$n \in \{256, 512\}$，HCG 用 2 个成员，对齐每步总轨迹数）、多峰位序列生成 Bit Sequences（$M \in \{32, 64\}$，HCG 用 2 个成员）以及抗菌肽发现 AMP Discovery（搜索空间约 $10^{13}$，HCG 用 4 个成员）。

| 任务 / 数据集 | 指标 | HCG (本文) | ACE (最强基线) | SA | TB |
|---|---|---|---|---|---|
| DiffGrid - 8 Gaussians | Final TV ($\downarrow$) | **0.3054 ± 0.1249** | 0.4946 ± 0.3282 | 0.8241 ± 0.0939 | 0.8750 ± 0.0000 |
| DiffGrid - Rings | Final TV ($\downarrow$) | **0.3324 ± 0.2637** | 0.5994 ± 0.3190 | 0.6894 ± 0.1492 | 0.6143 ± 0.2650 |
| DiffGrid - Moons | Final TV ($\downarrow$) | **0.1703 ± 0.1534** | 0.1795 ± 0.1855 | 0.5071 ± 0.2526 | 0.5590 ± 0.1027 |
| DiffGrid - Spiral | Final TV ($\downarrow$) | 0.1340 ± 0.0873 | **0.1057 ± 0.0635** | 0.3345 ± 0.1218 | 0.3446 ± 0.1217 |
| Bit Sequences ($M=64$) | Top-200 平均奖励 ($\uparrow$) | **> 6×10^7** | 提前平台期 (< 6×10^7) | < 10^7 | < 10^7 |
| Rings ($31\times 31$, 3 成员对比) | 精确 TV ($\downarrow$) | **0.0816 ± 0.0243** | — | — | 0.7996（3 个独立 TB 混合） |

在 Quadratic Knapsack（$n=256, 512$）和 Bit Sequences（$M=32, 64$）全部 4 个配置中，HCG 均取得最高 Top-200 平均奖励，且问题规模越大优势越显著；在 AMP 发现任务中，HCG 在前百次迭代内即超越 TB 和 SA 的最终有效肽累计数量，全程保持稳定增长且跨种子方差远小于呈阶跃式波动的 ACE。此外，在相同墙钟时间（wall-clock time）预算下（Appendix D），并行训练 8 个成员的 HCG 在 8 Gaussians 和 Rings 上仍以明显优势领先全部基线。

### 消融实验
Appendix C 在 $M=128$、包含 1024 个模态的 Bit Sequences 上对分类器更新周期 $c$ 与每次更新步数 $s$ 进行了系统消融（2 个成员，2000 轮迭代，3 个种子）：

| 配置（更新周期 $c$ / 策略） | 分类器总更新步数 | Top-200 平均奖励 ($\times 10^6, \uparrow$) | 相对 $c=1$ 增益 $\Delta$ | Pooled TV ($\downarrow$) |
|---|---|---|---|---|
| TB 基线 ($\epsilon=0.1$) | 0 | 1.59 ± 0.03 | — | **0.1677 ± 0.0006** |
| HCG 默认 ($c=1, s=4$) | 8000 | 5.26 ± 1.14 | — | 0.1748 ± 0.0044 |
| HCG 固定步数 ($c=10, s=4$) | 800 | 5.93 ± 1.64 | +0.67 ± 0.54 | 0.1731 ± 0.0041 |
| HCG 固定步数 ($c=25, s=4$) | 320 | **8.01 ± 1.28** | **+2.75 ± 1.61** | 0.1715 ± 0.0047 |
| HCG 固定步数 ($c=100, s=4$) | 80 | 6.32 ± 2.44 | +1.06 ± 1.36 | 0.1726 ± 0.0048 |
| HCG 算力匹配 ($c=25, s=100$) | 8000 | 6.14 ± 0.91 | +0.88 ± 0.86 | 0.1783 ± 0.0051 |
| HCG 算力匹配 ($c=100, s=400$) | 8000 | 4.70 ± 0.79 | -0.56 ± 1.80 | 0.1850 ± 0.0239 |

### 关键发现
- **模态分离度决定增益幅度**：在模态彼此孤立、奖励稀疏的地形（如 8 Gaussians、Rings、64-bit 序列和 AMP 设计）上，HCG 优势最明显；而在奖励连通的地形（如 Moons 和 Spiral）上，单采样器即可沿高奖励流形游走，HCG 与 ACE 基本持平。
- **组件数扩展直接转化为更广覆盖**：在 8 Gaussians 上将成员数从 1 增至 2、4、8 时，发现的模态数随集成规模单调增加、TV 距离持续下降，证明 HCG 有效把并行算力转化为互补探索；反观 3 个独立 TB 模型在 $31\times 31$ Rings 上给外环分配的概率均小于 $2.4\times 10^{-10}$，任何凸组合都无法挽救。
- **分类器过拟合陈旧缓存比更新稀疏更有害**：在相同更新周期 $c=100$ 下，仅更新 80 步的固定步数方案（奖励 $6.32\times 10^6$，TV 0.1726）明显优于一次性突发更新 400 步、总计 8000 步的算力匹配方案（奖励 $4.70\times 10^6$，TV 0.1850），且 $c=25, s=4$ 相比默认 $c=1$ 减少了 25 倍分类器更新却反将奖励提升至 $8.01\times 10^6$，说明分布式松耦合通信不仅可行，还能避免分类器过度锐化到陈旧回放数据上。

## 亮点与洞察
- **用加权分类器把 $O(NK^2)$ 密度比估计摊销成单次前向查询**：通过将模型样本按 $Z_i a_i$ 加权训练共享分类器，利用局部轨迹平衡下 $Z_i P_\top^i(x) = R(x)$ 的恒等关系自动消去未知目标奖励，既消除了多模型两两交叉评估，又从理论上保证了分类器 argmax 精确恢复优先级所有权。
- **禁区排斥损失对数内 $+1$ 与常数辅助奖励的精巧解耦**：在严格正奖励约束的 GFlowNet 框架下，直接置零目标会导致对数损失崩坏；对数内加入指示项 $+1$ 实现了合法的排斥零点，同时用 $r(x)=1$ 替换禁区内的 $R(x)$ 让被排斥的模型在禁区内部趋向均匀探索而非继续吸附在已被占领的高峰周围。
- **天然适配分布式并行与可迁移的多采样器协同范式**：因为各模型只依赖共享分类器的离散归属信号，无需交换轨迹或梯度，墙钟时间接近单模型训练；这种“优先级层次 + 质量加权共享分类器 + 禁区排斥”的协同思路同样可迁移到并行 MCMC、扩散采样器或多智能体探索策略中。

## 局限与展望
- **禁区内逃逸速度仍有优化空间**：本文目前在禁区中仅使用常数辅助奖励 $r(x)=1$（诱导均匀分布），虽然有效避免了高奖励吸引，但并未主动提供指向允许区边界的梯度方向；设计能够加速模型逃离禁区的自适应辅助奖励是作者明确指出的改进方向。
- **共享分类器的结构归纳偏置与表达瓶颈**：实验中的分类器均为作用在原始终止状态向量上的普通 MLP，在图结构、三维分子或长文本等复杂结构化终止空间上，如何为分类器引入与环境匹配的归纳偏置（如 GNN 或 Transformer）及评估分类误判对局部平衡的扰动尚待研究。
- **动态非平稳性与局部校准假设**：Proposition 3.1 与 4.4 依赖各模型已达到局部轨迹平衡且 $Z_i$ 准确；训练早期 $Z_i$ 估计不准时可能引发所有权边界震荡，且论文尚未系统探讨在成员数很大（如 $K \gg 8$）时，指数衰减优先级权重 $a_i = a^i$ 是否会导致低层级样本在分类器训练中梯度过小、数值下溢的问题。

## 相关工作与启发
- **vs Boosted GFlowNets (Dall'Antonia et al., 2026b)**：两者均使用归一化常数加权集成恢复全局目标分布，但 Boosted GFlowNets 必须串行逐个训练并冻结前序成员，耗时随成员数线性增加；HCG 通过动态分层所有权与共享分类器实现全员并行训练，代价是所有权边界随训练动态漂移，而非静态残余目标。
- **vs Adaptive Complementary Exploration (ACE, Dall'Antonia et al., 2026a) & Sibling-augmented GFlowNets (SA, Madan et al., 2025)**：ACE 与 SA 将单个主模型和单个辅助探索器配对，且主模型需要依赖探索器轨迹做交替更新，既难以扩展到多于两个并行采样器，又引入了串行迭代瓶颈；HCG 通过中心化分类器支持任意数量成员并行协同，在孤立多峰任务和跨种子稳定性上明显优于 ACE 与 SA，但在连通流形任务（如 Spiral）上增益相对有限。
- **vs 分布式/分解式 GFlowNets (Silva et al., 2024; 2025)**：已有分布式 GFlowNet 依赖贝叶斯后验对数可加性或人工预设的状态图划分；HCG 无需任何先验奖励分解或手工边界，完全基于采样经验动态划分搜索空间，适用面显著更广。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将多 GFlowNet 并行探索抽象为“优先级分层所有权 + 质量加权共享分类器 + 禁区排斥 TB 损失”，机制简洁且理论自洽。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖合成多峰网格、NP-hard 组合优化、位序列与抗菌肽设计，并补充了分类器更新频率、墙钟时间及独立集成对照，但部分基准（QKP、BitSeq、AMP）仅以曲线展示未给出精确汇总表。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机清晰，理论命题（目标恢复、受限最优、辅助奖励偏置、所有权恢复）与算法实现环环相扣，附录细节详实。
- 价值: ⭐⭐⭐⭐☆ 为 GFlowNet 突破探索瓶颈提供了真正可横向扩展的并行训练范式，对药物发现与组合搜索等高维多峰采样场景具有较强实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] AlphaSAGE: Structure-Aware Alpha Mining via GFlowNets for Robust Exploration](../../ICLR2026/reinforcement_learning/alphasage_structure-aware_alpha_mining_via_gflownets_for_robust_exploration.md)
- [\[ICML 2025\] Hierarchical Reinforcement Learning with Targeted Causal Interventions](../../ICML2025/reinforcement_learning/hierarchical_reinforcement_learning_with_targeted_causal_interventions.md)
- [\[NeurIPS 2025\] Structural Information-based Hierarchical Diffusion for Offline Reinforcement Learning](../../NeurIPS2025/reinforcement_learning/structural_information-based_hierarchical_diffusion_for_offline_reinforcement_le.md)
- [\[NeurIPS 2025\] Adaptive Cooperative Transmission Design for URLLC via Deep RL](../../NeurIPS2025/reinforcement_learning/adaptive_cooperative_transmission_design_for_ultra-reliable_low-latency_communic.md)
- [\[ICLR 2026\] When Is Diversity Rewarded in Cooperative Multi-Agent Learning?](../../ICLR2026/reinforcement_learning/when_is_diversity_rewarded_in_cooperative_multi-agent_learning.md)

</div>

<!-- RELATED:END -->
