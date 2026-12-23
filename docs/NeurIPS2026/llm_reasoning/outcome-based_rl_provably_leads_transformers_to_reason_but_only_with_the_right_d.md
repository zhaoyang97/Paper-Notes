---
title: >-
  [论文解读] Outcome-Based RL Provably Leads Transformers to Reason, but Only With the Right Data
description: >-
  [NeurIPS 2026][Reasoning][强化学习] 通过理论证明与跨模型实验揭示：基于稀疏最终答案奖励的强化学习仅在训练分布包含足够简单样本时，才能驱动 Transformer 学会逐步迭代的思维链推理并实现外推泛化，否则策略梯度学习将在指数时间内停滞。 近年来以 DeepSeek-R1 为代表的前沿大语言模型展…
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "强化学习"
  - "思维链"
  - "策略梯度"
  - "图遍历"
  - "隐式偏差"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/outcome-based_rl_provably_leads_transformers_to_reason_but_only_with_the_right_d/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/outcome-based_rl_provably_leads_transformers_to_reason_but_only_with_the_right_d/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Outcome-Based RL Provably Leads Transformers to Reason, but Only With the Right Data

**会议**: NeurIPS 2026  
**arXiv**: [2601.15158](https://arxiv.org/abs/2601.15158)  
**OpenReview**: [https://openreview.net/forum?id=ctcKsexBkZ](https://openreview.net/forum?id=ctcKsexBkZ)  
**领域**: LLM 推理  
**关键词**: 强化学习、思维链、策略梯度、图遍历、隐式偏差  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/outcome-based_rl_provably_leads_transformers_to_reason_but_only_with_the_right_d/](https://papernotes.org/NeurIPS2026/llm_reasoning/outcome-based_rl_provably_leads_transformers_to_reason_but_only_with_the_right_d/)  

## 一句话总结
通过理论证明与跨模型实验揭示：基于稀疏最终答案奖励的强化学习仅在训练分布包含足够简单样本时，才能驱动 Transformer 学会逐步迭代的思维链推理并实现外推泛化，否则策略梯度学习将在指数时间内停滞。

## 研究背景与动机
近年来以 DeepSeek-R1 为代表的前沿大语言模型展现出令人瞩目的推理能力：仅凭最终答案正确性的稀疏结果奖励（outcome-based RL，如 GRPO 或 PPO），模型就能自发涌现出冗长而精细的思维链（Chain-of-Thought, CoT）推理轨迹。然而，在只有序列末尾二元奖励的极弱监督信号下，策略梯度算法究竟通过何种动力学机制发现系统性、结构化的逐步推理算法，在理论上一直缺乏严格解释。

更关键的矛盾在于，强化学习的策略空间中并不仅存唯一的全局最优解。对于多步推理任务，模型理论上完全可以通过随机游走、频繁回溯等极其冗长低效的方式在极长序列后偶然撞中正确答案，获得满分奖励。为什么标准策略梯度会偏好高效逐节点的图遍历而非低效的退化解？同时，经验观察表明这种推理涌现对训练分布极度敏感，往往必须混合不同复杂度的任务，但其背后的数学根源尚未被阐明。

本文选择图遍历中的双链终点识别任务（Chain Identification）作为极简而严谨的理论切入点，系统刻画单层 Transformer 在策略梯度流下的连续动力学。**核心 idea：证明了结果奖励驱动的策略梯度对高效逐步推理具备隐式偏差，但该偏差的成立严格取决于训练分布中低步数「简单样本」的测度——充足的简单样本引导梯度在多项式时间内消除回溯与跳链并外推至更长链，而缺乏简单样本会导致策略梯度指数级衰减并陷入停滞。**

## 方法详解

### 整体框架
本文构建了一个双不相交有向链终点识别任务：给定包含顶点集 $\mathcal{V}=[2n]$ 与边集 $\mathcal{E}$ 的两个不相交链 $\mathcal{C}_a=(a_1,\dots,a_n)$ 和 $\mathcal{C}_b=(b_1,\dots,b_n)$，以及一个起始顶点 $v_{\text{start}}$，目标是输出该顶点所在链的终点（$a_n$ 或 $b_n$）。根据计算复杂度理论，固定深度的 Transformer 无法在一步内直接输出答案（因该问题在对数精度下为 $\mathrm{NC}^1$-complete，不在常数深度电路 $\mathrm{TC}^0$ 内），但单层 Transformer 配合自回归 CoT 可以完美求解。

整个求解动力学可映射为正则两链马尔可夫链的状态转移过程。模型在每一步从当前顶点自回归生成下一 token，根据参数 $\theta=(A, V)$ 计算注意力权重并对边进行聚合。整个系统在策略梯度引导下的优化演化如下图所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入序列：无序边集 + 起始顶点"] --> B["前向动力学分解<br/>单步前向/后退/跳链概率参数化"]
    B --> C["简单样本锚定驱动<br/>利用近终点样本提供非退化梯度"]
    C --> D["参数单调演化与自强化<br/>前向权重上升且后退/跳链权重抑制"]
    D --> E["最终策略：高效逐节点链遍历<br/>收敛至最优 CoT 推理并跨长度外推"]
```

### 关键设计

**1. 动力学投影与长跳吸收分解：将连续注意力矩阵映射至标量马尔可夫链**

针对全参数矩阵优化难以直接分析的痛点，本文利用置换对称性初始化（Symmetric Initialization）与单层 Transformer 结构，证明了对偶链上的自回归生成严格等价于一个时齐马尔可夫链，其注意力转移行为完全由三个标量参数决定：$\alpha(t)$（关注源节点相符的前向边）、$\beta(t)$（关注目标节点相符的后退边）以及 $\gamma(t)$（关注不相关边的背景噪音）。为了精确追踪吸收概率关于参数的导数，本文提出将状态转移分解为局部相邻转移与深度差大于等于 2 的「长跳」（Long Jump, LJ）。通过引入吸收态 $e$，同侧吸收概率 $S(v)$ 可精确拆解为：
$$S(v) = (1 - h(v))\bar{S}^{NL}(v) + \frac{1}{2}h(v)$$
其中 $h(v)$ 是发生长跳的概率，$\bar{S}^{NL}(v)$ 是无长跳条件下的同侧吸收概率。该分解的关键洞察在于长跳发生后系统完全丧失同向记忆，左右对称使最终同侧吸收概率严格退化为 $1/2$，从而将全局吸收概率的敏感度完全转化为沿轨迹的源函数累积。

**2. 简单样本存在性判定：由 $s$-简单性质量决定的多项式收敛定理**

针对策略梯度为何不会陷入长轨迹冗余解的难题，本文形式化定义了分布的简单性质量（Simplicity Mass）：若输入起始节点距离链末端距离不超过 $s$ 的概率测度为 $c > 0$，则称训练分布具备 $s$-简单性质量 $c$。在 Theorem 2 中，作者证明只要 $c > 0$，梯度流 $\frac{dA(t)}{dt} = \nabla_A \mathcal{R}(\mathcal{D}, A(t))$ 在多项式时间 $t = O(n^2 c^{-1} \varepsilon^{-2})$ 内即可保证模型在任意测试分布（即使是全长复杂链）的每一步自回归采样中，以前向推导概率至少 $1-\varepsilon$ 沿链前进。
由于靠近终点的样本仅需极少步即可获得正反馈，单步敏感性分析表明其局部梯度方向恒满足 $\dot{\alpha}(t) \geq 0$、$\dot{\beta}(t) \leq 0$、$\dot{\gamma}(t) \leq 0$。这种梯度更新迅速压低了逆向回溯与跨链错误，且一旦前向优势建立，就会在更深节点上发生自强化连锁反应，从而在根本上绕过了低效的冗余解空间。

**3. 纯难样本下的指数停滞：由首达灵敏度衰减证明的难解性**

针对实际大模型在难任务上强化学习容易出现「奖励黑客」或完全学不动的问题，Theorem 3 证明了逆命题：当训练分布完全排除简单样本（即 $\lceil an \rceil$-简单性质量为 0，所有训练样本都至少需要 $O(n)$ 步推理时），在任意时间 $t < \varepsilon^2 e^{\kappa n}$ 内，模型诱导的生成轨迹分布与初始化分布的全变差距离恒满足：
$$\mathrm{TV}(p_{\text{roll}}(\theta(t)), p_{\text{roll}}(\theta(0))) < \varepsilon$$
其理论机制在于：当初始模型尚未掌握多步确定性策略时，每走一步都有恒定概率偏离正轨或发生长跳；对于长度为 $O(n)$ 的纯难样本，轨迹在撞中正确终点前发生长跳的概率极高，导致同侧吸收概率与最终奖励极其接近 $1/2$。根据马尔可夫灵敏度分析，损失函数关于注意力参数的梯度范数以 $O(\frac{n}{\zeta}e^{-cn})$ 随链长指数级衰减，策略梯度陷入平坦的高维鞍区，证明了仅靠难样本在计算上是不可行的。

### 损失函数 / 训练策略
训练目标完全基于轨迹末端二元结果奖励：
$$\mathcal{R}(\mathcal{D}, \theta) = \mathbb{E}_{s_{1:L_0}\sim\mathcal{D}} \mathbb{E}_{\tau\sim p_{\text{roll}}(\theta)} [\mathbb{1}\{s_{L_{\text{term}}} = y^*(s_{1:L_0})\}]$$
其中中间 CoT 步骤完全无任何显式监督。在连续时间理论分析中采用梯度流动力学 $\frac{dA}{dt} = \nabla_A \mathcal{R}(\mathcal{D}, A)$ 并保持 $V$ 固定；在扩展实验中则采用 GRPO 与离散策略梯度算法（REINFORCE / AdamW），使用 KL 散度约束项 $\beta=10^{-4}$，采样温度 0.9，并基于批次均值计算优势函数。

## 实验关键数据

### 主实验
为了验证理论洞察在真实大语言模型上的成立性，作者在合成方程推理任务（有向无环依赖图 DAG 上的算术方程求解）上对比了不同后训练数据分布的表现。主实验涵盖两套系统：真实预训练基座 Qwen2.5-3B-Instruct（目标复杂度 $n=15$）与合成 CoT 预训练模型（目标复杂度 $n=20$）。

| 预训练基座 | 训练分布类型 | 测试集配置 | 本文测试准确率 (Ours) | 基线准确率 (Hard 独训) | 绝对提升 |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | Mixed-15 (含全段简单-复杂样本) | Hard-15 (复杂度 15) | 96.2% | 52.9% | +43.3% |
| Qwen2.5-3B-Instruct | Mixed-10 (仅含不超过10步样本) | Hard-15 (复杂度 15) | 91.6% | 52.9% | +38.7% |
| 合成 CoT 预训练模型 | Mixed-20 (含全段简单-复杂样本) | Hard-20 (复杂度 20) | 82.2% | 45.6% | +36.6% |
| 合成 CoT 预训练模型 | Mixed-17 (仅含不超过17步样本) | Hard-20 (复杂度 20) | 79.6% | 45.6% | +34.0% |

### 消融实验
在合成图遍历基准与 Llama-3.2-3B-Instruct 跨模型实验中，验证了模型规模、简单样本截断以及隐式算法结构的一致性：

| 模型 / 任务环境 | 训练配置 (Config) | 关键评估指标 | 说明 (Note) |
|---|---|---|---|
| 单层线性 Transformer ($n=4$) | 均匀分布训练 (含简单样本) | 测试准确率: 100% / 链遍历: 100% | 完美涌现逐步前向遍历算法 |
| 单层线性 Transformer ($n=8$) | 均匀分布训练 (含简单样本) | 测试准确率: 100% / 链遍历: 99.3% | 高效推理算法在更长链上保持稳定 |
| 单层线性 Transformer ($n=12$) | 均匀分布训练 (含简单样本) | 测试准确率: 99.3% / 链遍历: 94.2% | 仅凭最终奖励学会高效单步推进 |
| 单层线性 Transformer ($n=12$) | 仅用 $s \leq 4$ 简单样本训练 | 长度 11 复杂测试集准确率: 100% | 证明具备完全的跨复杂度外推能力 |
| Llama-3.2-3B-Instruct | Hard-15 (仅难样本独训) | Hard-15 测试准确率: 50.2% | 缺少简单样本导致真实开源模型学习停滞 |
| Llama-3.2-3B-Instruct | Mixed-15 (混合简单与难样本) | Hard-15 测试准确率: 99.3% | 引入简单样本后准确率翻倍并接近饱和 |
| Llama-3.2-3B-Instruct | Mixed-10 (完全无目标长度样本) | Hard-15 测试准确率: 98.6% | 零样本长度外推泛化能力极强 |

### 关键发现
- **纯难样本训练导致严重停滞**：无论在单层理论模型还是 3B 参数的 Qwen/Llama 模型中，仅使用目标难度的样本进行训练均表现出梯度平缓和收敛缓慢，Qwen 的准确率仅为 52.9%，Llama 仅为 50.2%，与理论中 Theorem 3 预言的指数级动力学停滞高度吻合。
- **简单样本带来跨任务外推（Length Extrapolation）**：即使训练集中完全不包含目标长度的样本（例如仅使用 Mixed-10 训练），模型在 Hard-15 上的测试准确率依然高达 91.6%（Qwen）与 98.6%（Llama），且合成单层 Transformer 达到 100% 准确率，证明模型学习到的是可通用的原子化推导规则，而非记忆固定长度模板。
- **自发涌现逆向追踪再前向求解的高效算法**：在单依赖链子任务中，对 Qwen 生成的 100 个正确推理轨迹进行 LLM 结构标注，发现 98% 的样本自发采用了「先沿依赖链逆向回溯定位源头输入，再顺向计算数值」的严格结构化算法，证实了结果驱动 RL 对高效推理算法的强隐式偏差。

## 亮点与洞察
- **理论奠基性**：首次从策略梯度流与马尔可夫吸收理论的视角，严格证明了单凭最终二元结果奖励即可诱导 Transformer 涌现结构化 CoT 推理，填补了结果监督 RL 理论机制的核心空白。
- **反直觉的数据配比法则**：打破了「在目标分布上微调效果最好」的传统教条，证明了故意引入向简单样本倾斜的分布偏移（Distribution Shift）反而是激发策略梯度成功优化和外推泛化的必要前提。
- **可复用的课程设计指导**：为大语言模型后训练阶段（RL Post-Training）的提示工程与题目难度采样提供了扎实的理论支点，指导实践中应构建包含渐进式推导步数的基础题库，而非全盘堆砌难题。

## 局限与展望
- **理论假设的简化约束**：理论分析目前聚焦于单层线性注意力 Transformer、对数精度的极简图遍历以及连续时间梯度流；对于多层非线性深度网络与更复杂的语言语义推理，理论推广尚待完善。
- **简单样本边界的精细刻画**：Theorem 2 证明了简单样本的存在性充分条件，但现实中混合比例的理论最优点、临界简单样本阈值以及纯极简样本与难样本之间的相变边界仍未彻底解明。
- **更通用真实推理场景的验证**：实际数学竞赛题与代码生成常包含分支回溯、多种等价求解路径及更具歧义的奖励函数，后续工作需进一步探索多分支图搜索中的 RL 隐式偏差。

## 相关工作与启发
- **vs. Lyu et al. (2025)**：他们研究了 RL 驱动下 Transformer 学习稀疏布尔函数，但依赖于 CoT 每一步的密集即时奖励（dense rewards）；本文完全基于序列终点的稀疏二元结果奖励，设置更加贴近 DeepSeek-R1 等实际系统。
- **vs. Bu et al. (2025)**：他们虽然使用结果奖励，但预先设定了前缀逐步增长的显式课程，并在每个阶段仅做单步梯度更新；本文研究的是在固定混合分布下的完整端到端策略梯度动力学。
- **vs. Zhang et al. (2025)**：他们从实验上提出了「能力边缘（edge of competence）」假说并探讨预训练与 RL 交互；本文则建立严格的数学框架证明了为何简单样本必不可少，并证明即便在没有目标难度的前提下也能实现外推。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从动力学理论严格证明纯结果监督 RL 诱发 Transformer 涌现 CoT 的隐式偏差与数据依赖性。
- 实验充分度: ⭐⭐⭐⭐⭐ 兼备严密数学定理推导、合成控制实验以及基于 3B 规模开源 LLM 的实证对照。
- 写作质量: ⭐⭐⭐⭐⭐ 理论主线清晰，马尔可夫分解叙述流畅，实验设计针对性极强。
- 价值: ⭐⭐⭐⭐⭐ 对理解 o1/R1 类推理模型的后训练数据配比与课程学习具有重要的方法论指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] One-Layer Transformers Provably Learn In-Context K-Nearest Neighbor Prediction with Chain-of-Thought](https://papernotes.org/NeurIPS2026/llm_reasoning/one_layer_transformers_provably_learn_in_context_k_nearest_neighbor_prediction_w/)
- [\[NeurIPS 2026\] Asking the Right Questions: Improving Reasoning with Generated Stepping Stones](https://papernotes.org/NeurIPS2026/llm_reasoning/asking_the_right_questions_improving_reasoning_with_generated_stepping_stones/)
- [\[NeurIPS 2026\] Rationale-Guided Policy Optimization: Learning to Reason with Adaptive Rationale Scaffolding](https://papernotes.org/NeurIPS2026/llm_reasoning/rationale_guided_policy_optimization_learning_to_reason_with_adaptive_r/)
- [\[NeurIPS 2026\] What are Key Factors for Updates in RL for LLM Reasoning?](https://papernotes.org/NeurIPS2026/llm_reasoning/what_are_key_factors_for_updates_in_rl_for_llm_reasoning/)
- [\[NeurIPS 2025\] Unlabeled Data Can Provably Enhance In-Context Learning of Transformers](../../NeurIPS2025/llm_reasoning/unlabeled_data_can_provably_enhance_in-context_learning_of_transformers.md)

</div>

<!-- RELATED:END -->
