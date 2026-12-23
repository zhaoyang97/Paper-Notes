---
title: >-
  [论文解读] Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States
description: >-
  [NeurIPS 2026][强化学习][强化学习 / RLVR / 基线估计 / 内部状态探针 / 策略优化] 针对多领域强化学习中 GRPO 依赖同 prompt 组采样损害批次多样性、以及 PPO 引入独立 Critic 模型计算开销翻倍的问题，本文提出 POISE 算法，直接从 Actor 前向传播的内部隐状态与 token 熵训练轻量线性探针预测基线值，并通过独立的跨轨迹（cross-rollout）构建消除策略梯度偏差，在仅需单 prompt 采样 2 条轨迹的极低预算下实现了更低的梯度方差与更优的跨领域推理表现。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "强化学习 / RLVR / 基线估计 / 内部状态探针 / 策略优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States

**会议**: NeurIPS 2026  
**arXiv**: [2605.07579](https://arxiv.org/abs/2605.07579)  
**论文**: [https://arxiv.org/abs/2605.07579](https://arxiv.org/abs/2605.07579)  
**代码**: [https://github.com/holi-lab/poise](https://github.com/holi-lab/poise)  
**领域**: 强化学习  
**关键词**: 强化学习 / RLVR / 基线估计 / 内部状态探针 / 策略优化  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati/](https://papernotes.org/NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati/)  

## 一句话总结
针对多领域强化学习中 GRPO 依赖同 prompt 组采样损害批次多样性、以及 PPO 引入独立 Critic 模型计算开销翻倍的问题，本文提出 POISE 算法，直接从 Actor 前向传播的内部隐状态与 token 熵训练轻量线性探针预测基线值，并通过独立的跨轨迹（cross-rollout）构建消除策略梯度偏差，在仅需单 prompt 采样 2 条轨迹的极低预算下实现了更低的梯度方差与更优的跨领域推理表现。

## 研究背景与动机
在大语言模型与长链思维推理模型的后训练中，可验证奖励强化学习（RLVR）已成为激发模型复杂推理能力的核心手段。然而，强化学习在多任务混合训练时极易发生训练不稳定现象，尤其在包含数学、代码、逻辑等多源任务的异质数据集中，不同领域的样本会诱导截然不同的梯度尺度与方向。为了降低策略梯度的方差，现代 RL 算法普遍依赖优势估计机制，即从采样奖励中减去一个基准值（baseline）以衡量相对表现。然而，如何以可承受的开销获取一个高准确度且保持训练稳定的基线，始终是多领域 RLVR 面临的未解难题。

当前主流方案在基线估计上面临不可调和的结构性权衡。以 GRPO 为代表的无 Critic 方法通过对同一个 prompt 重复采样 $G$ 条轨迹并计算其均值奖励作为经验基线；然而在固定的总生成计算预算下，若为了基线准确度而增大组采样数 $G$，每个批次中所能覆盖的不同 prompt 数量便会被迫大幅缩减，从而牺牲了至关重要的批次多样性，理论与实验均证明其会导致策略梯度方差显著上升。另一侧，PPO 算法虽无需组内重复采样，但必须额外训练一个参数量与 Actor 等大的 Critic 模型来对每条生成序列做值评估，直接令显存占用与前向优化开销翻倍；而基于历史重访奖励的表格追踪法，在大规模单轮遍访的训练集上又根本无法初始化未见 prompt 的估值。

面对这一困境，研究者观察到大语言模型在生成过程中的内部隐状态本身就隐含了丰富的任务难度、能力边界感知与不确定性信号。既然这些信号在 Actor 的常规前向传播中已经被顺带计算出来，便无需额外搭建庞大的外部 Critic。**核心 idea：直接将 Actor 前向传播的内部隐状态转化为值函数预测源，通过轻量级在线线性探针估计状态基线，并设计跨轨迹（cross-rollout）特征对调机制消解样本内依赖，在仅需 2 条采样的开销下兼顾基线精度、梯度无偏性与极高的 prompt 多样性。**

## 方法详解

### 整体框架
POISE（Policy Optimization with Internal State Value Estimation）旨在不增加额外大模型前向的前提下完成精确优势估计。其核心闭环包含三个核心阶段：针对当前批次的每个 prompt 独立采样两条候选轨迹；在 Actor 执行常规自回归 log-likelihood 计算时，通过前向钩子（forward hooks）无感捕获残差流隐状态与 token 熵特征；随后利用在滑动缓冲池上在线更新的轻量岭回归探针相互预测对侧轨迹的基线值，进而计算无偏优势并更新策略模型。

整个推理与训练的数据流向如下所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    P["输入 Prompt 集合 x"] --> R["独立采样双轨迹<br/>y(1), y(2) ~ π_old"]
    R --> F["前向残差流提取<br/>Prompt/推理隐状态 + Token 熵"]
    F --> C["跨轨迹基线与优势估计<br/>b(1)=gf(ϕ(2)), b(2)=gf(ϕ(1))"]
    C --> U["策略模型 PPO 裁剪更新<br/>最大化代理目标 L(θ)"]
    C --> B["在线滑动缓冲池更新<br/>拟合轻量探针 gf"]
```

### 关键设计

**1. 内部状态特征抽取与轻量值估计探针：从前向传播残差流中提取免额外前向的基线信号**

传统 Critic 网络需要单独为生成序列执行一次庞大的 Transformer 前向计算，而 POISE 发现 Actor 计算策略重要性权重比值时本就必须对 prompt 与 response 跑一次强制教学（teacher-forced）前向传播。POISE 在这一固有计算步骤中于模型固定层（如第 19 层）注册前向钩子，拼接三类互补特征构建紧凑的输入向量 $\phi_\theta = [h_{\theta,p}; h_{\theta,r}; u_\theta]$：其一是 Prompt 尾部若干 token 的隐状态均值 $h_{\theta,p}$，用以捕捉模型在生成前对问题难度与自身能力边界的预判；其二是推理链（Reasoning tokens）末尾状态均值 $h_{\theta,r}$，反映轨迹层面的演进质量；其三是整个序列、推理段和答案段词表预测熵的均值标量 $u_\theta$，捕捉局部解码的不确定性。特征提取后直接输入至带有特征标准化的岭回归模型 $g_f$ 进行标量值预测。这种设计将特征提取开销压缩至近乎零附加耗时，并规避了庞大网络的显存占用。

**2. 跨轨迹基线与优势估计：解耦生成依赖以保证策略梯度无偏性**

若直接使用某条轨迹自身生成的隐状态与熵来预测其自身基线 $b(x, y^{(i)})$，该基准值便与当前更新样本 $y^{(i)}$ 产生了条件相关性，破坏了经典策略梯度定理中的条件期望无偏条件 $\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[b(x) \nabla_\theta \log \pi_\theta(y \mid x)] = 0$，进而导致策略收敛于次优点。POISE 采用极简而严格的跨轨迹（cross-rollout）设计：对每个 prompt $x$ 仅独立采样两条轨迹 $y^{(1)}$ 和 $y^{(2)}$，并使用第 2 条轨迹提取的特征 $\phi^{(2)}$ 来作为第 1 条轨迹的基线，反之亦然：
$$b^{(1)}(x) = g_f(\phi^{(2)}), \quad b^{(2)}(x) = g_f(\phi^{(1)})$$
由此导出的优势估计 $A^{(i)}(x) = R(x, y^{(i)}) - b^{(i)}(x)$ 在数学上严格保证基线相对于当前轨迹的条件独立性，既充分利用了响应内部丰富轨迹特征带来的预测精度，又在理论上保留了 REINFORCE 类估计的完全无偏性。

**3. 在线滑动缓冲池训练与域自适应路由：低开销追踪策略演进**

强化学习训练过程中策略模型分布处于持续非平稳演化（non-stationary），若探针固化或缺乏历史样本支撑，易因短期策略漂移而发散。POISE 维护一个有限容量的滑动历史轨迹缓冲池 $\mathcal{B}_V$。在每个优化步中，模型先使用当前探针 $g_f$ 计算当前批次优势并送入策略更新流水线，随后将新采集的对偶监督对 $\{(\phi^{(1)}, r^{(2)}), (\phi^{(2)}, r^{(1)})\}$ 写入缓冲池，并解出新的岭回归闭式解或快速迭代解更新探针参数 $f$。在多领域混合训练时，POISE 进一步根据 prompt 所属的领域标签进行领域自适应路由，分别维护数学、代码以及常规逻辑混合三个专有回归器，各轨迹仅路由至单探针更新，无需任何额外的模型计算即可自适应消除跨领域奖励尺度的剧烈冲突。

### 损失函数 / 训练策略
策略模型参数 $\theta$ 采用标准的 PPO 裁剪代理目标（Clipped Surrogate Objective）进行优化，将序列平均后做最大化更新：
$$\mathcal{L}(\theta) = \mathbb{E}_{x, y^{(1)}, y^{(2)}} \left[ \frac{1}{2} \sum_{i=1}^2 \frac{1}{|y^{(i)}|} \sum_{t=1}^{|y^{(i)}|} \min \left( r_t^{(i)}(\theta) A^{(i)}(x), \, \text{clip}(r_t^{(i)}(\theta), 1-\epsilon, 1+\epsilon) A^{(i)}(x) \right) \right]$$
其中 $r_t^{(i)}(\theta) = \frac{\pi_\theta(y_t^{(i)} \mid x, y_{<t}^{(i)})}{\pi_{\theta_{\text{old}}}(y_t^{(i)} \mid x, y_{<t}^{(i)})}$ 为重要性采样权重。轻量探针 $g_f$ 则在缓冲池上优化均方误差损失：
$$\mathcal{L}_{\text{value}}(f) = \sum_{(\phi, \tilde{r}) \in \mathcal{B}_V \cup \mathcal{S}_V} \left( g_f(\phi) - \tilde{r} \right)^2$$
在训练前 16 个 warmup 步中，算法直接退化为以配对轨迹的真实奖励作为基线（即 RLOO 模式），在零额外采样的前提下迅速填满历史缓冲池，随后无缝切换为探针在线估计。

## 实验关键数据

### 主实验
实验在 GURU 六领域（数学、代码、科学、逻辑、模拟、表格推理）可验证奖励数据集上训练，并在 17 个覆盖对应领域及泛化领域的基准上全面评测，对比基座模型、同等样本数（$m=2$）的无探针基线 RLOO，以及主流组采样方法 DAPO（$m=8$）。

| 骨干模型 | 方法 | 采样数 $m$ | 代码均值 | 数学均值 | 科学均值 | 逻辑均值 | 模拟均值 | 表格均值 | 全局综合均值 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | Base | – | 63.33 | 50.35 | 39.72 | 7.14 | 61.71 | 53.48 | 50.16 |
| Qwen3-4B | RLOO | 2 | 69.37 | 64.62 | 47.57 | 22.95 | 62.25 | 55.83 | 56.42 |
| Qwen3-4B | DAPO | 8 | 68.49 | 68.85 | 48.98 | 23.64 | 61.46 | 55.50 | 56.75 |
| Qwen3-4B | **POISE (本文)** | 2 | **71.75** | 67.72 | **50.18** | 22.28 | **64.62** | **57.09** | **58.10** |
| OLMo-3-7B-Instruct-DPO | Base | – | 25.02 | 48.27 | 33.35 | 9.53 | 46.58 | 28.51 | 34.79 |
| OLMo-3-7B-Instruct-DPO | RLOO | 2 | 62.54 | 61.17 | 37.62 | 13.31 | 58.17 | 41.80 | 48.32 |
| OLMo-3-7B-Instruct-DPO | DAPO | 8 | 61.41 | 62.63 | 36.36 | 15.14 | 55.33 | 40.42 | 47.96 |
| OLMo-3-7B-Instruct-DPO | **POISE (本文)** | 2 | **63.96** | **64.02** | **39.69** | **17.08** | **58.63** | **42.84** | **49.92** |

### 消融实验
消融实验首先在固定策略检查点下评测不同输入特征对值函数预测精度的影响（对比真实 8 次采样均值 Oracle），随后在端到端数学推理强化学习任务中验证各关键架构设计的下游表现贡献。

**特征组件消融（Qwen3-4B 离线值预测质量）**：

| 特征配置 | MAE (↓) | Pearson 相关系数 $r$ (↑) | 说明 |
|---|---|---|---|
| 仅 Prompt 隐状态 | 0.234 | 0.569 | 仅能感知静态输入难度，缺少生成动态 |
| 仅 推理链隐状态 | 0.132 | 0.821 | 轨迹内部表达包含主要成败信号 |
| 仅 平均 Token 熵 | 0.152 | 0.780 | 局部解码不确定性能有效表征价值 |
| 仅 响应序列长度 | 0.251 | 0.494 | 表层长度统计相关性较弱 |
| **完整特征组合 (POISE)** | **0.126** | **0.838** | 多维互补信号融合带来最高精度 |

**端到端 RL 架构消融与大 Critic 对比（Qwen3-4B 数学推理 Avg@32）**：

| 方法配置 | 单 Prompt 采样数 $m$ | 七项数学基准 Avg@32 | 说明 |
|---|---|---|---|
| 基座模型 (Base Model) | – | 25.8 | 未经强化学习后训练基线 |
| POISE (无轨迹特征，仅 Prompt 状态) | 1 | 47.5 | 具备最大 prompt 多样性但基线估计较粗 |
| POISE (无跨轨迹机制，同轨迹自估计) | 1 | 40.7 | 破坏梯度无偏性导致策略退化严重 |
| PPO (全尺寸 Token-level Critic) | 1 | 49.3 | 引入全尺寸模型，计算与显存开销翻倍 |
| **POISE (本文完整方法)** | 2 | **50.1** | 兼具低开销、高多样性与无偏优势，超越大 Critic |

### 关键发现
- **梯度方差与批次 prompt 多样性成强正相关**：在理论证明与实测 Adam 矩方差代理指标中，将固定计算预算分配给 $m=1$ 或 $m=2$ 的高 prompt 多样性设置，其梯度方差显著低于组采样 $m=8$ 的 DAPO。在多任务异质数据下，DAPO 的梯度方差随着训练步数呈现发散上漂趋势，而 POISE 始终维持最低的平稳方差。
- **跨轨迹机制是消除自相关偏差的决定性支柱**：在消融实验中，若强行在单条轨迹内使用其自身内部状态估计基线（无跨轨迹），最终模型得分从 50.1 断崖式下跌至 40.7，证明破坏条件独立性假设会对策略更新带来严重的系统性误导。
- **轻量探针性能完全匹敌独立大尺寸 Critic 模型**：参数量不足万分之一的线性岭回归探针，在下游强化学习最终得分上以 50.1 超越了全尺寸 Critic PPO 的 49.3，且在线训练过程中与 8 采样 Oracle 的相关系数始终稳定维持在 0.84 左右，没有因为策略非平稳演化而失效。

## 亮点与洞察
- **将内部隐状态从推理期诊断推进为训练期核心算子**：以往表征工程主要将 LLM 隐状态用于测试期探测幻觉、置信度感知或动态早停；POISE 首次将 Actor 自身的残差流与生成熵作为 RL 核心值函数估计器，彻底摆脱了外置 Critic 的笨重负担。
- **极具工程美感的零前向开销设计**：巧用 Actor 计算 log-likelihood 的必然前向通路，通过 forward hook 提取浅层特征，辅以闭式解更新的轻量岭回归，几乎以零额外显存和计算吞吐代价换取了高保真价值基线。
- **跨轨迹特征对调的无偏巧思**：巧妙利用强化学习批量采样中的独立重复轨迹，通过对向特征查询破除了特征复用引入的梯度偏差，为利用响应后特征构建基线开辟了严谨的理论可行路径。

## 局限与展望
- **基线估计粒度仍停留在序列级别**：当前探针仅能给出整条 prompt-response 的标量期望值，尚无法支持 token 级别的细粒度信用分配（Credit Assignment）。对于动辄数千 token 的超长思考链，若能将其扩展至步进式内部状态追踪将进一步提升强化学习效率。
- **目前仅在确定性可验证奖励场景验证**：论文基于二值规则判别器（正确/错误）展开，对于依赖 LLM 裁判或打分细则（Rubrics）的开放生成任务，内部隐状态能否同样鲁棒地表征连续带有噪声的主观奖励仍有待检验。

## 相关工作与启发
- **vs GRPO / DAPO**: GRPO 系列依赖大组采样（$m=8 \sim 16$）计算组内均值基线，在多任务混合训练时严重稀释了 prompt 多样性，导致高梯度方差；POISE 仅需 $m=2$ 即可借由探针预测精准基线，在同等算力下成倍提升 prompt 覆盖度。
- **vs PPO**: 传统 PPO 依赖一个参数规模等同于 Actor 的 Critic 模型来做值估计与 GAE，显著增加显存峰值并带来额外反向传播负担；POISE 证明 Actor 自身的表征足以替代独立 Critic，且在训练稳定性和最终指标上更胜一筹。
- **vs 表格化历史追踪算法（如 Free-RL / Selective Rollout）**: 历史追踪法依赖 prompt 在多轮训练中被反复复访以累积经验均值；POISE 作为参数化泛化探针，能利用语义隐状态对从未见过的全新 prompt 做出零样本泛化基线估计。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次将 Actor 内部状态在线探针与跨轨迹对调机制引入 RLVR 基线估计，思路新颖且理论严密]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 6 大领域 17 项基准，兼具理论协方差分解推导、优化方差跟踪、特征消融及独立 Critic 横向对比]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑层层递进，动机阐释清晰有力，数学定义规范且消融设计针对性极强]
- 价值: ⭐⭐⭐⭐⭐ [对大模型强化学习（尤其是高显存受限下的长推理模型对齐）具有极高的工业界落地与算法参考价值]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] One More Time: Revisiting Neural Quantum States from a Reinforcement Learning Perspective](https://papernotes.org/NeurIPS2026/reinforcement_learning/one_more_time_revisiting_neural_quantum_states_from_a_reinforcement_learning_per/)
- [\[NeurIPS 2026\] Mirror Descent Actor-Critic Methods for Entropy Regularised MDPs in General State and Action Spaces: Stability and Convergence](https://papernotes.org/NeurIPS2026/reinforcement_learning/mirror_descent_actor_critic_methods_for_entropy_regularised_mdps_in_general/)
- [\[NeurIPS 2026\] Jointly Reinforcing Diversity and Quality in Language Model Generations](jointly_reinforcing_diversity_and_quality_in_language_model_generations.md)
- [\[ICLR 2026\] Flow Actor-Critic for Offline Reinforcement Learning (FAC)](../../ICLR2026/reinforcement_learning/flow_actor-critic_for_offline_reinforcement_learning.md)
- [\[NeurIPS 2026\] Low-Rank Adaptation for Critic Learning in Off-Policy Reinforcement Learning](https://papernotes.org/NeurIPS2026/reinforcement_learning/low_rank_adaptation_for_critic_learning_in_off_policy_reinforcement_learnin/)

</div>

<!-- RELATED:END -->
