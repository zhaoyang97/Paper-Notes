---
title: >-
  [论文解读] Learning to Explore with Parameter-Space Noise: A Deep Dive into Parameter-Space Noise for Reinforcement Learning with Verifiable Rewards
description: >-
  [NeurIPS 2026][强化学习][参数空间噪声] 针对基于可验证奖励的强化学习（RLVR）在长程推理中存在的探索天花板与策略坍缩问题，本文提出在采样阶段对策略参数（特别是 Transformer 的 MLP 层）施加参数空间噪声（PSN），结合截断重要性采样（TIS）矫正分布漂移，并构建基于语义多样性与自确定度的轻量实时自适应噪声调度器，在不破坏全局思维链逻辑一致性的前提下显著拓宽了推理模型的探索能力边界。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "参数空间噪声"
  - "可验证奖励"
  - "长程推理"
  - "探索边界"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning to Explore with Parameter-Space Noise: A Deep Dive into Parameter-Space Noise for Reinforcement Learning with Verifiable Rewards

**会议**: NeurIPS 2026  
**arXiv**: [2602.02555](https://arxiv.org/abs/2602.02555)  
**代码**: [https://github.com/hkust-nlp/simpleRL-reason](https://github.com/hkust-nlp/simpleRL-reason)  
**领域**: 强化学习  
**关键词**: 强化学习, 参数空间噪声, 可验证奖励, 长程推理, 探索边界  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/](https://papernotes.org/NeurIPS2026/reinforcement_learning/learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/)  

## 一句话总结
针对基于可验证奖励的强化学习（RLVR）在长程推理中存在的探索天花板与策略坍缩问题，本文提出在采样阶段对策略参数（特别是 Transformer 的 MLP 层）施加参数空间噪声（PSN），结合截断重要性采样（TIS）矫正分布漂移，并构建基于语义多样性与自确定度的轻量实时自适应噪声调度器，在不破坏全局思维链逻辑一致性的前提下显著拓宽了推理模型的探索能力边界。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR）已成为后训练阶段激发大语言模型复杂推理能力的核心范式，在数学推导与程序合成等具备确定性正确性信号的任务中展现出强劲性能，推动了以 DeepSeek-R1 为代表的高性能推理系统的发展。主流方法普遍依托策略梯度算法（如 PPO 或 GRPO），通过单元测试或形式化符号校验器提供的二值/数值奖励直接优化生成轨迹。然而，近期大量理论分析与实证证据表明，现有 RLVR 训练管线正面临显著的“探索天花板”：模型性能的大幅提升往往表现为采样效率的优化（即 pass@1 快速攀升），但在高采样预算下（如 pass@256）模型解决全新复杂问题的能力边界几乎没有实质外延。RLVR 在很大程度上充当了分布重加权机制，仅放大了预训练分布内已存的正确轨迹，却极难跳出原有分布发掘定性全新的解题策略，伴随而来的往往是输出语义多样性与算子操作多样性的剧烈坍缩。

突破这一探索瓶颈的核心矛盾在于：如何在长程思维链（CoT）推理中引入深度探索的同时，维持跨时间步的长期逻辑连贯性与状态依赖。现有的探索机制主要集中在解码时动作空间扰动（如提高采样温度或 Top-p 截断）、目标函数正则化（如熵惩罚或 pass@k 优化）以及外部数据扩增。然而，动作空间扰动本质上是在离散 token 级别施加独立随机游走，各时间步之间的噪声互不相关；在数百乃至数千步的多步骤推理链中，微小的局部随机波动会迅速积累为无序漂移，破坏全局逻辑上下文，导致思维链在状态层级断裂失效。目标函数正则与外部数据扩增则分别受制于代理信号的脆弱敏感性以及高昂的外部生成与清洗成本。

参数空间噪声（PSN）在连续控制和机器人强化学习中曾被证明能够诱导全局状态相关的长期探索——通过在整条轨迹采样前扰动模型权重，扰动后的策略在整个采样周期内充当一个具有特定推理偏置但内部逻辑自洽的“临时智能体”。**核心 idea：将参数空间噪声引入大语言模型可验证奖励强化学习（PSN-RLVR），在采样前对 Transformer 的 MLP 参数注入全局一致性扰动以诱发轨迹级连贯探索，利用截断重要性采样消除采样策略与更新策略间的分布漂移，并结合语义多样性与自确定度设计零采样浪费的轻量级实时自适应噪声调度器。**

## 方法详解

### 整体框架
PSN-RLVR 框架主要由四个紧密协作的阶段构成：首先，根据当前批次问题的难度与模型探索需求，调度器实时决定高斯扰动尺度；其次，将扰动注入当前策略参数（重点针对全连接层 MLP），冻结得到采样策略并在整个 rollout 周期生成完整的思维链推理轨迹；接着，环境与验证器计算轨迹级可验证奖励，并在组内标准化计算相对优势值；最后，利用截断重要性采样（TIS）调整更新权重，将带有探索偏置的样本梯度无偏且低方差地回传至未扰动的干净主策略参数中。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入查询 batch"] --> B["实时自适应噪声调度<br/>语义多样性 + 归一化自确定度"]
    B --> C["MLP 参数空间扰动<br/>生成轨迹级一致性采样策略"]
    C --> D["采样生成完整推理轨迹<br/>长程思维链 Rollouts"]
    D --> E["截断重要性采样矫正<br/>限制权重方差并更新干净策略"]
    E --> F["输出更新后的强探索能力模型"]
```

### 关键设计

**1. 参数空间噪声注入与结构选型：维持长程轨迹逻辑自洽**

动作空间扰动（如 Temperature Sampling）在每个解码生成步引入局部非相关的独立随机扰动，随着生成步数增加，这种累积的 token 级抖动极易导致推理逻辑偏离主线，造成长程 CoT 的推理断裂。为了实现时间一致性（Temporally Consistent）的深度探索，PSN-RLVR 在每次策略迭代开始前，对当前主策略参数向量施加加性高斯噪声：
$$\tilde{\theta} = \theta + \varepsilon, \quad \varepsilon \sim \mathcal{N}\left(0, \sigma^2 I\right)$$
扰动后的参数 $\tilde{\theta}$ 在生成单个查询的整条推理轨迹期间保持严格冻结。这意味着模型在整个多步推导过程中由同一个特定的“扰动智能体”驱动，其在所有中间推理步骤中保持内在统一的决策逻辑偏置，从而避免了局部随机游走对全局连贯性的破坏。

在扰动结构的定位上，受经典参数噪声在规范化层间表现最优的理论启发，本文系统探究了整网全层、语言建模头（lm_head）以及前馈网络（MLP）三种注入位点。实验与分析表明，Transformer 中的 MLP 块在前后残差与 LayerNorm 的约束下，承载了模型绝大部分事实知识与算子关联，对其注入扰动能够最有效地激发出具有实质意义的推理操作变体，而在注意力头或 lm_head 注入极易破坏注意力模式或引发浅层文本退化。因此，PSN-RLVR 选定仅对 MLP 子层参数注入扰动。

**2. 截断重要性采样（TIS）：消除异策略采样漂移**

引入参数空间噪声后产生了一个内生矛盾：数据由带有探索偏置的扰动策略 $\pi_{\tilde{\theta}}$ 采样生成，但优化目标是更新未被加噪的干净主策略 $\pi_\theta$。如果直接套用同策略的策略梯度（如标准 GRPO 目标），采样的异策略分布与更新策略之间的分布不匹配会导致梯度估计出现严重偏差。为了纠正这一离线采样分布漂移，PSN-RLVR 在组相对策略优化目标中引入重要性采样权重，并将目标函数修正为：
$$\mathcal{J}_{\text{PSN}}(\theta) = \mathbb{E}_{q \sim P(Q), o \sim \pi_{\tilde{\theta}}}\left[\frac{1}{|o|} \sum_{t=1}^{|o|} w_t \cdot \ell_t^{\text{clip}}(\theta)\right]$$
其中 $\ell_t^{\text{clip}}(\theta) = \min\left(r_t(\theta) A_t, \operatorname{clip}(r_t(\theta), 1-\varepsilon_{\text{clip}}, 1+\varepsilon_{\text{clip}}) A_t\right)$ 为裁剪后的代理目标。

然而，大语言模型的高维词表中概率比率可能极其发散。当扰动策略 $\pi_{\tilde{\theta}}$ 与干净策略 $\pi_\theta$ 在某些稀疏 token 处出现较大分歧时，标准重要性权重会引发梯度方差爆炸，导致训练彻底崩塌。为此，设计了截断重要性采样机制：
$$w_t := \min\left(\frac{\pi_\theta(a_t)}{\pi_{\tilde{\theta}}(a_t)}, C\right)$$
通过引入硬截断上界 $C$（默认设为 10），有效控制了极值重要性比率的方差上界，既保留了扰动策略所探索到的高价值推理轨迹对主策略的有效梯度指导，又确保了长文本训练过程中的数值稳定性。

**3. 实时自适应噪声调度：语义多样性与自确定度驱动**

固定噪声尺度无法适应不同难度梯度的数学问题：过小的噪声无法打破简单问题的探索惰性，而过大的噪声则会使原本复杂的长难题目推理完全瓦解。传统的参数噪声调整策略通常采用事后回溯式的 KL 散度调控，但该方案存在两大严重缺陷：一是计算扰动策略与主策略间的全局 KL 散度开销极大，若额外采样会导致 rollout 耗时翻倍；二是后验更新存在严重的反馈滞后，由于批次间题目难度方差极大，上一批难题计算得出的降噪建议会错误地施加给下一批简单题目。

为解决这一难题，PSN-RLVR 提出了一种基于前置探测与轻量代理信号的实时自适应调度器。对于每个查询 $q$，利用干净策略 $\pi_\theta$ 预先轻量生成两条探测样本 $o^{(1)}, o^{(2)}$，并从中提取两维互补特征：
1. **语义相似度**：利用固定句子嵌入模型提取两序列嵌入并计算余弦相似度，得到批次均值 $\overline{d}_{\text{sem}}$。相似度越高，表明当前模型生成的解题路径高度趋同，亟需加大扰动激发多样性。
2. **归一化自确定度**：通过度量模型词表预测分布偏离均匀先验的集中程度来刻画模型置信度：
$$\text{Self-certainty}(o \mid q) = \frac{1}{|o|} \sum_{i=1}^{|o|} \mathrm{KL}\left(U \,\|\, p_{\pi_\theta}(\cdot \mid q, o_{<i})\right)$$
利用滑动历史极值极差将其归一化至 $[0, 1]$ 得到 $\overline{\text{SC}}^{\text{norm}}$。置信度极高往往对应着模式固化。

综合指标定义为 $\text{Ind}_t = \overline{\text{SC}}^{\text{norm}}_t + \overline{d}_{\text{sem}, t}$。将其与滑动历史均值 $\overline{\text{Ind}}$ 比较，按固定步长比例系数 $\beta$（取 1.01）对下一采样的扰动方差实施自适应缩放：
$$\sigma_k = \begin{cases} \beta \sigma_{k-1}, & \text{若 } \overline{\text{Ind}} \le \text{Ind}_t \\ \frac{1}{\beta} \sigma_{k-1}, & \text{否则} \end{cases}$$
该调度器不仅完全消除了额外全量 rollouts 的算力负担（实际端到端吞吐仅下降约 8%），而且实现了对题目难度和当前探索瓶颈的实时、无延迟精准校准。

## 实验关键数据

### 主实验
实验基于开源 `SimpleRL-Zoo` 架构，使用 `Qwen2.5-Math-7B` 作为主力基座模型，在 NuminaMath 数据集上进行 RLVR 训练，在 AIME 2024、AIME 2025、AMC 2023、OlympiadBench 及 Minerva Math 上展开广泛评测。主要对比标准 GRPO 训练（GRPO-Train）、训练时动作空间温度扰动（B.Train）以及评测时温度搜索（B.Eval）。

| 数据集 | 平均长度 | 方法 | pass@64 | pass@128 | pass@256 |
|---|---|---|---|---|---|
| AMC 23 | 738 | **PSN-GRPO (Ours)** | **96.9%** | **99.3%** | **100.0%** |
| AMC 23 | 738 | B.Train (动作空间噪声) | 95.7% (+1.2%) | 98.5% (+0.8%) | 99.9% (+0.1%) |
| AMC 23 | 738 | B.Eval (评测时温度) | 94.6% (+2.3%) | 97.0% (+2.3%) | 99.6% (+0.4%) |
| OlympiadBench | 923 | **PSN-GRPO (Ours)** | **73.5%** | **77.0%** | **80.1%** |
| OlympiadBench | 923 | B.Train (动作空间噪声) | 72.0% (+1.5%) | 75.0% (+2.0%) | 77.9% (+2.2%) |
| OlympiadBench | 923 | B.Eval (评测时温度) | 72.6% (+0.9%) | 75.8% (+1.2%) | 78.7% (+1.3%) |
| AIME 25 | 1030 | **PSN-GRPO (Ours)** | **49.9%** | **56.1%** | **62.2%** |
| AIME 25 | 1030 | B.Train (动作空间噪声) | 47.3% (+2.6%) | 54.1% (+2.0%) | 61.6% (+0.6%) |
| AIME 25 | 1030 | B.Eval (评测时温度) | 48.6% (+1.3%) | 53.9% (+2.2%) | 61.3% (+0.9%) |
| AIME 24 | 1978 | **PSN-GRPO (Ours)** | **65.2%** | **73.0%** | **81.6%** |
| AIME 24 | 1978 | B.Train (动作空间噪声) | 64.6% (+0.6%) | 69.0% (+4.0%) | 72.7% (+8.9%) |
| AIME 24 | 1978 | B.Eval (评测时温度) | 58.9% (+6.3%) | 64.7% (+8.3%) | 71.7% (+9.9%) |

### 消融实验
消融实验重点验证了：(1) 截断重要性采样（TIS）对稳定性与性能的关键作用；(2) 调度策略（实时自适应 Variant II vs. 滞后自适应 Variant I vs. 固定噪声）；(3) 与已有探索方法 Pass@k 优化的正交融合能力。

| 配置 | pass@1 | pass@2 / pass@128 | pass@256 | 说明 |
|---|---|---|---|---|
| PSN-GRPO (无 TIS) | 36.01% | 71.10% (pass@128) | 74.33% | 忽略采样更新分布漂移，梯度方差大 |
| **PSN-GRPO (带 TIS)** | **36.15%** | **73.07%** (pass@128) | **76.94%** | TIS 消除异策略漂移，pass@256 大幅提升 +2.61% |
| GRPO Train (基线) | - | 42.7% (pass@2) | 74.7% | 传统基线，高预算探索能力受限 |
| PSN Fixed ($\sigma=0.004$) | - | 43.6% (pass@2) | 77.1% | 固定噪声虽提升上限，但低预算精度略损 |
| PSN Var-I (滞后 KL 调度) | - | 42.5% (pass@2) | 75.1% | 反馈延迟导致噪声与题目难度失配，甚至劣于固定噪声 |
| **PSN Var-II (实时自适应调度)** | - | **44.1%** (pass@2) | **79.5%** | 实时校准，低预算保可靠性，高预算突破上限 (+4.8%) |
| GRPO-pass@K (强基线) | - | 73.48% (pass@128) | 76.37% | 目标级探索优化 |
| **PSN-GRPO-pass@K (正交融合)** | - | **74.82%** (pass@128) | **79.12%** | 参数空间探索与目标级探索正交互补，提升 +2.75% |

### 关键发现
- **长程推理优势呈放大趋势**：在平均响应长度较短的简单任务（如 AMC 23，平均 738 tokens）上，PSN 与动作空间扰动性能相近（差距 $<1\%$）；但在高难长程任务（如 AIME 24，平均 1978 tokens）中，动作空间噪声因局部抖动累积造成推理逻辑断裂（pass@256 止步于 72.7%），而 PSN-GRPO 维持了轨迹级的严密连贯性，在 pass@256 上取得了高达 **81.6%** 的突破，超出基准达 **+8.9%**。
- **MLP 块是最佳噪声注入位点**：在全模型各层注入噪声会导致表征退化，在 lm_head 注入易破坏浅层分类，而在受 LayerNorm 保护的 MLP 层注入噪声能够在最平稳保证语法正确性的同时，激发出多样的算子操作序列。
- **反馈延迟是自适应调度的隐形杀手**：回溯式 KL 散度调度（Variant I）由于跨批次计算延迟，其表现甚至低于固定噪声；而轻量预采样驱动的实时调度（Variant II）能够精准捕捉当前题目的探索饱和度，不仅使 pass@2 提升 +1.4%，而且使 pass@256 跨越至 79.5%。
- **定性发现全新解题路径**：在模型完全无法解决（300 次采样成功率为 0）的 AIME 难题子集上，PSN 诱导出至少一条成功解法，定性分析证明其采用了解题视角截然不同的全新代数或几何构造，证明其并非简单重排已有轨迹概率，而是实质性拓展了解空间。

## 亮点与洞察
- **将参数扰动转化为长程逻辑护城河**：传统的 token 级温度采样如同每走一步都掷骰子，长序列必然大概率走偏；而参数空间噪声类似于在进入迷宫前给智能体换了一套自洽的“直觉偏好”，在步步推导中始终维持前后逻辑锁步。
- **零额外采样负担的轻量实时调度机制**：巧妙规避高方差且开销巨大的策略级 KL 计算，利用仅需生成 2 个样本即可计算的“语义余弦相似度 + 词表概率集中度（自确定度）”作为探索饥渴度的无偏代理指标，且因减轻长尾延迟，端到端开销仅增加约 8%。
- **即插即用的探索正交性**：作为数据生成阶段的物理扰动机制，PSN 与修改损失目标的 Pass@k 优化或负样本惩罚机制天然正交，实验证明二者叠加能够产生稳健的超加性提升。

## 局限与展望
- **短程任务边际收益有限**：对于数步即可得出结论的浅层模式识别或短文本任务，动作空间随机性已足以提供足够多样性，PSN 的轨迹级一致性优势难以充分施展。
- **对初始基座能力具备强依赖**：PSN 的本质是激活并重组基座模型潜藏的推理参数组合，若基座模型本身完全不具备某领域的基础推理概念，仅凭高斯参数扰动仍然无法“凭空创造”出从未见过的物理定律或数学定理。
- **未来方向**：探索非均匀/低秩参数空间扰动（例如将噪声约束在特定秩的 LoRA 适配层或特定关键注意力头上），进一步压低计算显存占用并实现受控的定向领域探索。

## 相关工作与启发
- **vs. 解码时动作空间扰动 (Temperature / Nucleus Sampling)**：以往方法在生成时逐 token 扰动 logits，缺乏时间步维度的相关性，极易累积为语义漂移破坏长思维链；PSN 在采样前冻结权重，使整条思维链在同一扰动策略下保持全局语义与推理结构自洽。
- **vs. 目标级探索正则 (Pass@k 优化 / 熵惩罚)**：以往方法试图通过调整损失函数或奖励设计强行促使多样性，但极易陷入代理指标过拟合或因奖励稀疏失效；PSN 直接从生成端拓展数据支撑集，二者互不冲突且能协同叠加。
- **vs. 外部数据扩增 (QuestA / RL-plus)**：以往方法依赖模型自我合成新题或引入外部大模型蒸馏指导，计算代价与数据清洗成本极高；PSN 纯靠模型自身参数空间的随机平移实现探索，无需外部监督信号。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将参数空间噪声系统性引入大语言模型可验证奖励强化学习（RLVR），打破了传统动作空间采样的局限。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 大顶尖数学竞赛 benchmark，全面探索了注入位点、噪声尺度、截断重要性采样、自适应调度器及正交融合验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题剖析深刻，数学建模规范严谨，图表对比详尽且极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 为解决 Reasoning LLM 在大规模强化学习中的策略坍缩与探索饱和问题开辟了全新的低成本高潜能路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Multi-Step Likelihood-Ratio Correction for Reinforcement Learning with Verifiable Rewards](https://papernotes.org/NeurIPS2026/reinforcement_learning/multi_step_likelihood_ratio_correction_for_reinforcement_learning_with_veri/)
- [\[NeurIPS 2026\] Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards](noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards.md)
- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[NeurIPS 2026\] VIGOR: Zero-Shot Visual Generalization via Latent-Space Consistency in Model-Based Reinforcement Learning](https://papernotes.org/NeurIPS2026/reinforcement_learning/vigor_zero-shot_visual_generalization_via_latent-space_consistency_in_model-base/)
- [\[ICLR 2026\] Parameter-Efficient Reinforcement Learning using Prefix Optimization](../../ICLR2026/reinforcement_learning/parameter-efficient_reinforcement_learning_using_prefix_optimization.md)

</div>

<!-- RELATED:END -->
