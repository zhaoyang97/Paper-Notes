---
title: >-
  [论文解读] Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization
description: >-
  [ICLR 2027][Reasoning][GRPO] 本文从在策略（on-policy）自回归轨迹目标出发，推导出带有非线性的 GRPO 组归一化效用与逐 token $f$-散度正则化的精确策略梯度，提出在组内优势计算之后解耦叠加未来 KL 累积惩罚（FRPO），在 Qwen3-30B-A3B-Base 的数学推理基准上将 MATH500 和 AIME25 的 pass@16 分别提升至 96.07% 与 45.23%（较最优基线最高提升近 18 个百分点）。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "GRPO"
  - "KL 正则化"
  - "过程级信用分配"
  - "$f$-散度"
  - "强化学习推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization

**会议**: ICLR 2027  
**arXiv**: [2601.10201](https://arxiv.org/abs/2601.10201)  
**OpenReview**: [https://openreview.net/forum?id=Q5xY8DQkzw](https://openreview.net/forum?id=Q5xY8DQkzw)  
**领域**: LLM 推理  
**关键词**: GRPO, KL 正则化, 过程级信用分配, $f$-散度, 强化学习推理  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/](https://papernotes.org/ICLR2027/llm_reasoning/future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/)  

## 一句话总结
本文从在策略（on-policy）自回归轨迹目标出发，推导出带有非线性的 GRPO 组归一化效用与逐 token $f$-散度正则化的精确策略梯度，提出在组内优势计算之后解耦叠加未来 KL 累积惩罚（FRPO），在 Qwen3-30B-A3B-Base 的数学推理基准上将 MATH500 和 AIME25 的 pass@16 分别提升至 96.07% 与 45.23%（较最优基线最高提升近 18 个百分点）。

## 研究背景与动机
基于结果验证器的强化学习（RL）已成为大语言模型数学推理后训练的核心范式，其中 GRPO 通过在同一提示词下采样多条回复并做组内奖励归一化，省去了独立训练的价值模型（critic）。为了防止策略在优化稀疏二元奖励时过度偏离参考策略并丧失通用推理模式，现有 GRPO 流水线普遍引入 KL 正则化，通常采用 $k_3$ 采样估计器直接作为逐 token 的可微损失惩罚项（KL-loss）加在目标函数上，或在部分框架中将 KL 惩罚折入奖励再做归一化（KL-reward）。然而，近期关于 KL 正则化策略梯度的分析主要聚焦于过期采样（stale rollout）导致的分布失配或采样估计器的梯度偏差，却忽略了一个更基础的在策略目标问题：在自回归语言生成中，正则化本身应当如何跨 token 分配信用？

这一问题的核心矛盾在于自回归序列依赖与 GRPO 组归一化非线性的双重交织。一方面，即便在完全在策略采样下，早期生成的某个 token 不仅产生自身的局部 KL 代价，还会改变后续前缀的分布，从而影响之后所有位置上的正则化代价；经典的损失端局部 KL 惩罚只对当前采样 token 求导，遗漏了整条后续轨迹的正则化“未来回报（return-to-go）”。另一方面，标准最大熵 RL 或 PPO/GAE 能够把奖励与 KL 直接合并进同一增广奖励，是因为它们的期望奖励目标是线性的；而 GRPO 对二元验证器奖励做组内标准化后，其隐式优化的提示词级目标并非线性通过率 $p$，而是非线性的反正弦效用 $\ell(p) = 2\arcsin\sqrt{p}$。这种非线性使得奖励与 KL 无法直接融合：若在组归一化前把 KL 塞进奖励（KL-in-reward），不仅会改写组内均值与标准差、扭曲隐式 arcsin 目标（实验中直接导致训练崩溃），还会把逐 token 的 KL 信息压扁成一个整条轨迹共享的标量。

本文的切入角度是直接对“非线性效用 $\ell$ + 逐 token $f$-散度正则化”的轨迹级在策略目标求梯度，厘清奖励项与正则化项在梯度结构上的不对称性。**核心 idea：在反向 KL 正则化下，保留 GRPO 基于原始二元验证器奖励的组内归一化结果优势以维护轨迹排序，并在优势构造之后解耦减去从当前 token 到序列末尾的未来 KL 累积和（FRPO），从而在无需价值模型的前提下实现细粒度的过程级信用分配。**

## 方法详解

### 整体框架
FRPO（Future-KL Regularized Policy Optimization）在标准 GRPO 的采样子循环与策略更新之间，对优势构造阶段做了一次轻量化但结构上必要的改造。给定一批提示词，先用旧策略采样一组回复并由验证器打分，沿着两条解耦的支路分别计算“组内结果优势”和“逐 token 未来 KL 累积惩罚”，随后将两者在停止梯度（stop-gradient）下合并为 token 级优势，最后统一送入带重要性采样比率截断的 PPO 代理目标完成参数更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示词批量采样<br/>旧策略生成组内 G 条回复"] --> B["非线性效用与解耦优势<br/>二元奖励组内标准化得 GRPO 优势"]
    A --> C["过程级未来 KL 累积<br/>计算每 token 对数似然比并反向累加"]
    B --> D["解耦拼接与截断更新<br/>优势减去未来 KL 后经 PPO 比率截断"]
    C --> D
    D --> E["更新当前策略参数"]
```

### 关键设计

**1. 非线性效用与解耦优势：避免 KL 破坏 GRPO 的隐式 arcsin 目标**

针对直接将 KL 折入奖励再做组归一化（KL-in-reward）会导致训练崩溃的痛点，作者首先刻画了二元奖励下 GRPO 组归一化的真实优化目标。在总体极限下，将单条回复的二元验证器奖励 $r(x,a)\in\{0,1\}$ 减去通过率 $p_\theta(x)$ 再除以标准差 $\sqrt{p_\theta(x)(1-p_\theta(x))}$，所得到的期望策略梯度恰好等价于对非线性效用 $\ell(p_\theta(x)) = 2\arcsin\sqrt{p_\theta(x)}$ 求导。该变换是伯努利均值的方差稳定化变换，使得奖励项在策略梯度中携带了一个依赖提示词难度的增益因子 $\ell'(p) = 1/\sqrt{p(1-p)}$。

一旦在归一化之前把轨迹 KL 减进奖励中，组内标准差会混入 KL 的方差以及奖励与 KL 的协方差，不仅使 KL 梯度被错误地乘上 $\ell'(p)$，还破坏了原始结果奖励的方差稳定化性质，且这种结构性偏差只有在 $\ell$ 为仿射函数（线性目标）时才会消失。因此，FRPO 坚持将原始验证器结果奖励单独送入组内标准化，完整保留 GRPO 对整条轨迹的排序能力与隐式 arcsin 效用，不让正则化项干扰组内均值与标准差。

**2. 过程级未来 KL 累积：补齐自回归轨迹缺失的因果回报项**

针对传统损失端 KL 惩罚（KL-loss）只对单个采样 token 求导、无法把下游偏移代价归因给上游关键决策 token 的痛点，作者对一般逐 token $f$-散度正则化目标 $Q_f(\theta) = \mathbb{E}_x \ell(\mathbb{E}_{a\sim\pi_\theta} r(x,a)) - \beta \mathbb{E}_x \mathbb{E}_{a\sim\pi_\theta} \sum_{i=1}^T f(u_i)$（其中 $u_i = \pi_{\rm ref}(a_i\mid s_i)/\pi_\theta(a_i\mid s_i)$）推导了精确的在策略策略梯度。微分该目标会产生两项贡献：当前位置局部代价的直接导数 $-f'(u_i)u_i$，以及源于自回归状态分布依赖的分数函数（score-function）项 $\sum_{j=1}^T f(u_j)$；再利用历史项在当前动作条件期望下为零的性质消去 $j<i$ 的过去项，即可得到每个 token 的因果正则化权重：

$$\mathrm{reg}_i = \sum_{j \ge i} f(u_j) - f'(u_i)u_i = \sum_{j > i} f(u_j) + f(u_i) - f'(u_i)u_i$$

当具体化到反向 KL（取 $f(u) = -\log u$，即默认采用无偏且带符号的 $k_1$ 对数似然比估计器 $\delta_{i,j} = \log\frac{\pi_\theta(a_{i,j}\mid s_{i,j})}{\pi_{\rm ref}(a_{i,j}\mid s_{i,j})}$）时，局部导数项化为常数并在分数函数恒等式下消去，剩余权重退化为从当前位置到序列结尾的反向累积和 $\sum_{j=t}^{T_i} \delta_{i,j}$。作者同时从熵正则化 RL 的最优策略条件给出互补视角：最优策略满足 $r(x,a) - \beta\log\frac{\pi^*(a\mid x)}{\pi_{\rm ref}(a\mid x)} = C(x)$，将其按自回归展开后，前缀 $a^{(t)}$ 对应的最优过程奖励恰好等于最终结果奖励减去未来所有步的 KL 对数比率之和。相比默认非负的 $k_3$ 估计器（其累加和永远单边施压），带正负号的 $k_1$ 未来累积和能更自然地区分有益与有害的局部偏离。

**3. 解耦拼接与截断更新：兼顾结构正确性与一阶离策略修正**

综合上述两条支路的梯度不对称性（奖励项受 $\ell'$ 缩放而正则项不受 $\ell'$ 缩放），唯一与在策略梯度一致的插入位置是在组归一化优势构造之后直接做逐 token 减法，并对组合后的优势施加停止梯度：

$$\hat{A}_{i,t}^{\rm FRPO} = \operatorname{sg}\!\left(\hat{A}_i^{\rm GRPO} - \beta \sum_{j=t}^{T_i} m_{i,j}\delta_{i,j}\right)$$

其中 $m_{i,j}$ 为回复 token 掩码（排除提示词与填充 token）。这一改动在工程上仅需在现有 GRPO 训练器中增加约十行代码（一次反向 `cumsum`），无需额外前向传播或独立 critic。更重要的是，把未来 KL 修正折叠进优势而非留在独立加性损失中后，整个 token 权重在 PPO 代理目标中会统一乘上重要性采样比率 $\rho_{i,t} = \pi_\theta(a_{i,t}\mid s_{i,t}) / \pi_{\theta_{\rm old}}(a_{i,t}\mid s_{i,t})$ 并接受截断，使得正则化信号在多 mini-batch 更新带来的轻度离策略（off-policy）场景下，也能自动获得与奖励项一致的一阶分布校正。

### 损失函数 / 训练策略
FRPO 直接复用标准的 PPO 截断代理目标进行参数更新，不再额外叠加独立的损失端 KL 项：

$$\mathcal{L}_{i,t}^{\rm PPO}(\theta) = \min\!\left(\rho_{i,t}\hat{A}_{i,t}^{\rm FRPO},\ \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_{i,t}^{\rm FRPO}\right)$$

在训练配置上，所有基座模型（Qwen3-1.7B-Base、Qwen3-4B-Base 与 MoE 架构的 Qwen3-30B-A3B-Base）均在过滤后的约 12,000 道 DAPO-Math-17k 数学题上训练，使用学习率 `1e-6`、最大提示长度 `2048`、最大回复长度 `8192`、采样温度 `1.0`、组大小 $G=5$、训练批次 `256`、PPO mini-batch 大小 `64`、PPO epoch 数为 `1`（单次 rollout 拆成 4 个 mini-batch 依次更新），FRPO 的 KL 系数统一设为 $\beta = 0.01$。

## 实验关键数据

### 主实验
在 6 个数学推理基准上，作者使用 1,000 次自助法（bootstrap）重采样汇报 pass@16（%）均值与标准差（下表摘录核心对比结果；所有模型上 `GRPO KL-reward` 均直接发生训练崩溃）：

| 模型与方法 | MATH500 | AIME24 | AIME25 | AMC23 | OlympiadBench | MinervaMath |
|---|---|---|---|---|---|---|
| Qwen3-1.7B-Base | 69.65 (2.48) | 12.94 (2.87) | 7.15 (2.45) | 52.76 (4.01) | 38.80 (0.75) | 36.02 (1.16) |
| + GRPO (no KL) | 78.62 (2.01) | 25.82 (2.92) | 16.76 (2.72) | 69.73 (2.97) | 57.23 (0.58) | **48.60 (0.83)** |
| + GRPO KL-loss | 77.07 (1.68) | **27.15 (2.65)** | 18.33 (3.26) | **81.56 (3.23)** | 54.90 (0.56) | 46.36 (0.90) |
| + GRPO KL-reward | collapse | / | / | / | / | / |
| + **FRPO (Ours)** | **85.30 (3.00)** | 27.00 (2.53) | **20.31 (3.73)** | 74.47 (3.00) | **59.13 (0.65)** | 47.15 (1.03) |
| Qwen3-4B-Base | 70.99 (1.08) | 21.08 (2.37) | 22.26 (3.17) | 71.39 (3.27) | 52.27 (0.68) | 46.98 (0.90) |
| + GRPO (no KL) | 86.15 (0.85) | 29.43 (2.87) | 34.16 (2.48) | 85.73 (2.67) | 64.28 (0.51) | 55.07 (0.79) |
| + GRPO KL-loss | 91.11 (1.36) | **46.53 (2.83)** | **50.89 (3.65)** | 90.10 (2.11) | **72.50 (0.48)** | **58.64 (0.87)** |
| + GRPO KL-reward | collapse | / | / | / | / | / |
| + **FRPO (Ours)** | **92.93 (1.70)** | 41.09 (3.43) | 42.17 (4.03) | **92.41 (2.16)** | 72.23 (0.51) | 58.56 (0.76) |
| Qwen3-30B-A3B-Base | 87.77 (2.08) | 35.31 (3.38) | 21.04 (2.39) | 76.67 (2.44) | 61.36 (0.76) | 51.68 (0.95) |
| + GRPO (no KL) | 91.63 (0.87) | 53.06 (2.99) | 27.45 (2.30) | 91.44 (1.31) | 66.33 (0.49) | 57.46 (0.68) |
| + GRPO KL-loss | 90.23 (1.17) | 51.25 (4.52) | 22.04 (3.05) | 89.06 (2.57) | 62.86 (0.49) | 55.51 (0.70) |
| + GRPO KL-reward | collapse | / | / | / | / | / |
| + **FRPO (Ours)** | **96.07 (1.54)** | **63.88 (3.86)** | **45.23 (3.41)** | **94.25 (1.35)** | **77.71 (0.47)** | **58.65 (0.71)** |

在平均准确率指标 mean@16（%）上，FRPO 在 Qwen3-30B-A3B-Base 上同样全面领先（MATH500 88.13% vs GRPO no-KL 87.10% / KL-loss 84.83%，AIME24 32.08% vs 24.17%，AIME25 24.17% vs 17.71%，OlympiadBench 58.32% vs 51.00%）。

### 消融实验
在 Qwen3-1.7B-Base 上，作者对比了前向/反向 KL 与非负 $k_3$ 估计器是否减去朴素剩余长度基线 $b_i = (T-i)\cdot\overline{\mathbb{D}_{\rm KL}}$ 的效果（指标为 pass@16 %）：

| 配置 | MATH500 | AIME24 | AIME25 | AMC23 | OlympiadBench | MinervaMath |
|---|---|---|---|---|---|---|
| Forward $k_3$ with baseline | 75.21 (2.37) | 20.68 (2.39) | 10.45 (2.52) | 72.66 (2.95) | 52.50 (0.60) | 46.86 (0.90) |
| Forward $k_3$ without baseline | 75.62 (2.55) | 22.32 (3.22) | 18.94 (3.31) | 70.55 (2.84) | 53.05 (0.66) | 46.37 (0.98) |
| Reverse $k_3$ with baseline | 68.27 (0.75) | 20.63 (2.55) | 19.89 (2.89) | 76.36 (3.23) | 54.14 (0.60) | 47.82 (1.01) |
| Reverse $k_3$ without baseline | **84.82 (3.43)** | **32.23 (4.29)** | 11.76 (1.91) | **79.16 (3.83)** | **58.57 (0.62)** | **48.02 (1.02)** |
| FRPO (Reverse $k_1$, 默认配置) | **85.30 (3.00)** | 27.00 (2.53) | **20.31 (3.73)** | 74.47 (3.00) | **59.13 (0.65)** | 47.15 (1.03) |

### 关键发现
- **大模型与 MoE 架构收益最显著**：在 Qwen3-30B-A3B-Base 上，FRPO 在全部 6 个基准上全面胜出，AIME24 和 AIME25 分别比最强基线高出 +10.82% 和 +17.78%，OlympiadBench 高出 +11.38%。作者指出这源于大基座模型本身已具备较强的长思维链（CoT）推理能力，且 MoE 结构更容易出现离策略波动，而 FRPO 能在保持更低 PPO-KL 漂移和更高收敛熵的前提下稳定激发长 CoT。
- **验证了 KL-in-reward 的结构性崩溃**：在 1.7B、4B、30B 三个规模上，直接将反向 KL 写入奖励再做 GRPO 归一化（`GRPO KL-reward`）无一例外发生训练崩溃，与命题 3.2 对非线性效用不可融合的理论预测完全吻合。同时在 30B 模型上与“KL-in-reward + GAE”对比（图 4）显示，保留 GRPO 结果级归一化并后置未来 KL 依然更优。
- **反向 KL 与 $k_1$ 估计器优于前向 KL 与 $k_3$**：前向 KL 具有覆盖多峰（mode-covering）的特性，会维持过高的策略熵而不利于数学推理收敛；非负的 $k_3$ 在累加后始终施加单向负惩罚，且用全局均值乘剩余长度的粗糙基线扣除反而降低了 MATH500 和 AIME24 表现，因此默认选用带符号的反向 $k_1$ 估计器。
- **中小模型表现存在分化**：在 Qwen3-1.7B-Base 上 FRPO 在 MATH500（+6.68%）和 OlympiadBench 上领先，但在 Qwen3-4B-Base 上 AIME24/AIME25 低于 `GRPO KL-loss`（41.09% vs 46.53%，42.17% vs 50.89%），说明在当前固定超参 $\beta=0.01$ 与训练预算下，优势尚未在所有中等规模模型上一致放大。

## 亮点与洞察
- **厘清了“在策略目标缺失”与“离策略采样失配”两条正交轴**：过去社区多从重要性采样或 $k_2$/$k_3$ 估计器梯度偏差角度修补 GRPO 的 KL 项，本文尖锐指出即便完全在策略（$\pi_{\theta_{\rm old}} = \pi_\theta$），损失端局部 KL 依然漏掉了自回归未来状态的分数函数梯度，从根本上区分了“估计器偏差”与“目标定义错误”。
- **揭示 GRPO 与 MaxEnt RL 的本质结构差异**：借由二元奖励组归一化对应 $\ell(p) = 2\arcsin\sqrt{p}$ 这一隐式非线性效用，作者解释了为何经典 RLHF 中习以为常的“KL-in-reward”搬到 GRPO 会直接失效，并证明奖励项与正则项分居 $\ell'$ 不对称性的两侧，为后续任何面向 GRPO 的过程奖励或正则化接入提供了明确的放置准则。
- **极低工程成本换取双重收益**：仅通过一行对逐 token 对数比率的反向累加并放进优势端，既免费获得了类似最优过程奖励模型（PRM）的因果信用分配，又顺带让正则化项自动进入 PPO 的重要性采样比率 $\rho_{i,t}$ 截断路径，可直接迁移至所有基于 GRPO 的可验证推理任务（如代码生成、工具调用与形式化证明）以及其他 $f$-散度正则器。

## 局限与展望
- **模型族与超参覆盖有限**：作者承认受算力限制，实验仅在 Qwen3 系列的三个基座模型（1.7B、4B、30B-A3B）和单一数学数据集（DAPO-Math-17k）上开展，且未针对不同模型规模调整 $\beta=0.01$，导致 4B 模型在 AIME 竞赛题上落后于 `GRPO KL-loss` 的原因尚待进一步排查。
- **未系统探索方差缩减基线与推理-训练失配**：使用 $k_1$ 未来累积和虽然无偏且带符号，但随着长 CoT 长度增加到 8K 甚至更长，累计和的方差可能显著放大；论文仅测试了极为粗糙的常数均长基线（且无效），如何构造低方差的 token 级或状态依赖基线，以及未来 KL 与训练-推理数值失配（如 FP16/BF16 引擎差异）的耦合效应仍未展开研究。
- **组大小偏小且缺少非数学任务验证**：实验统一采用较小的组大小 $G=5$ 和单一 PPO epoch，在大组大小、多 epoch 离策略更新以及代码/逻辑推理等其他可验证领域上的泛化性有待后续工作验证。

## 相关工作与启发
- **vs DeepSeekMath / 原始 GRPO（Shao et al., 2024）**：原始 GRPO 用 $k_3$ 估计器在损失端叠加局部逐 token KL 惩罚，忽略了早期 token 对后续前缀 KL 的因果影响，且在离策略更新时不受 PPO 比率 $\rho_{i,t}$ 修正；FRPO 将其替换为优势端解耦的未来 KL 累积和，在保持无 critic 简洁性的同时恢复过程级信用分配。
- **vs REINFORCE-Ada（Xiong et al., 2025b）**：REINFORCE-Ada 同样指出了二元奖励标准化对应 $\ell(p)=2\arcsin\sqrt{p}$ 隐式目标，并将其用于自适应采样；本文则进一步挖掘了该非线性对 KL 正则化位置的约束，证明奖励与 KL 在非仿射 $\ell$ 下不可融合。
- **vs KL 正则化策略梯度估计器分析（Zhang et al., 2025b）与 verl $k_3^+$**：前者主要关注离策略采样失配以及局部 KL 估计器的值无偏与梯度无偏问题（如用 $k_2$ 反向梯度替代 $k_3$ 梯度）；本文指出这些问题与自回归未来回报缺失相互正交，即便局部梯度完全无偏，不加未来项依然无法优化轨迹级 KL 正则目标。
- **vs PPO + KL-in-reward + GAE（Ouyang et al., 2022; Sheng et al., 2024）**：在带价值模型的线性奖励目标下，将 KL 折入逐 token 奖励并经由 GAE 回传能够自然捕获未来 KL；FRPO 则面向无 critic 且具有非线性隐式效用的 GRPO 范式，避免了训练昂贵价值模型与 KL-in-reward 引发的组归一化畸变。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从非线性 arcsin 效用与自回归分数函数导数双视角厘清 GRPO 中 KL 正则化的正确位置与未来项，理论洞察清晰且切中要害。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖了三个规模的稠密/MoE 模型及 6 个数学基准并包含关键消融，但仅限 Qwen3 单一模型族、单一超参 $\beta$，且 4B 模型的 AIME 结果存在回撤。
- 写作质量: ⭐⭐⭐⭐☆ 理论推导严谨、命题与实验现象高度呼应，但文中部分图表（如训练曲线与基线对比）未在正文给出对应数值汇总。
- 价值: ⭐⭐⭐⭐☆ 仅需约十行代码即可无痛接入现有 GRPO 训练框架，对大规模 MoE 推理模型的稳定性与 pass@k 提升具有很高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] On the Design of KL-Regularized Policy Gradient Algorithms for LLM Reasoning](../../ICLR2026/llm_reasoning/on_the_design_of_kl-regularized_policy_gradient_algorithms_for_llm_reasoning.md)
- [\[NeurIPS 2026\] Credit Assignment with Resets in Language Model Reasoning](../../NeurIPS2026/llm_reasoning/credit_assignment_with_resets_in_language_model_reasoning.md)
- [\[ACL 2026\] N-GRPO: Embedding-Level Neighbor Mixing for Enhanced Policy Optimization](../../ACL2026/llm_reasoning/n-grpo_embedding-level_neighbor_mixing_for_enhanced_policy_optimization.md)
- [\[NeurIPS 2025\] Segment Policy Optimization: Effective Segment-Level Credit Assignment in RL for Large Language Models](../../NeurIPS2025/llm_reasoning/segment_policy_optimization_effective_segment-level_credit_assignment_in_rl_for_.md)
- [\[NeurIPS 2025\] Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning](../../NeurIPS2025/llm_reasoning/stop_summation_minform_credit_assignment_is_all_process_rewa.md)

</div>

<!-- RELATED:END -->
