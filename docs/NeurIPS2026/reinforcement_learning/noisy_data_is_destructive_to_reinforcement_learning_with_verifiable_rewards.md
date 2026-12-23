---
title: >-
  [论文解读] Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards
description: >-
  [NeurIPS 2026][强化学习][强化学习验证奖励] 揭示先验研究中宣称 RLVR 对 100% 标签噪声鲁棒实为测试集/训练集中包含正确答案的污染所致；通过严谨的数据重验证流水线清洗后证实纯噪声对 RLVR 具有破坏性，现有算法改进无法弥补噪声，且真实 Text2SQL 标注错误导致 5-12% 的性能衰退。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "强化学习验证奖励"
  - "RLVR"
  - "数据质量"
  - "GRPO"
  - "数学推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards

**会议**: NeurIPS 2026  
**arXiv**: [2603.16140](https://arxiv.org/abs/2603.16140)  
**OpenReview**: [https://openreview.net/forum?id=UY4F6bcSSP](https://openreview.net/forum?id=UY4F6bcSSP)  
**论文**: [https://arxiv.org/abs/2603.16140](https://arxiv.org/abs/2603.16140)  
**代码**: [https://github.com/uiuc-kang-lab/noisy-rlvr](https://github.com/uiuc-kang-lab/noisy-rlvr)  
**领域**: 强化学习  
**关键词**: 强化学习验证奖励, 标注噪声, 数据质量, GRPO, 确认偏差循环  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/](https://papernotes.org/NeurIPS2026/reinforcement_learning/noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/)  

## 一句话总结
针对近期学术界认为可验证奖励强化学习（RLVR）对标注噪声具有强鲁棒性的结论，本文通过严谨的多阶段数据重验证流水线指出前序研究所用“100% 噪声数据”存在严重的真实正确标签污染（污染率达 16.4%）；在剔除污染构建真正无污染的噪声数据集后，系统实证表明噪声数据对 RLVR 具有破坏性影响，现有算法改进无法弥补真实噪声带来的性能崩塌，且真实世界标注错误会导致 5–12% 的严重性能损失。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR，如 DeepSeek-R1、GRPO 系列）已成为提升大语言模型复杂推理能力的核心后训练（post-training）范式。然而，在大规模数据上获取用于奖励判别的精确真值标注成本高昂，且难以保证零标注错误。近期一系列研究（如 Shao et al., Spurious Rewards; Lv et al., 2025）提出了一个高度反直觉且引人瞩目的“噪声鲁棒性假说”：他们声称利用改进的 RLVR 算法（如奖励整形、目标校正、梯度截断机制），模型即便在 100% 错误标注或高达 40% 的随机反转奖励下，仍能实现与纯净数据相当的推理能力提升（例如在 MATH-500 上仅相差不到 5%）。这一论调迅速引发了后训练范式的重心转移，使得学界产生了一种“数据质量已退居次席、算法设计足以包容一切数据缺陷”的乐观错觉。

然而，这种乐观结论与强化学习的基本优化理论存在尖锐的核心矛盾。RLVR 的优化信号高度依赖优势函数估计，而优势函数直接由输出与真值标注的等价性比对给出。若标注完全错误，策略梯度理应沿着错误方向引导模型。本文作者在深入剖析前序工作所开源的“100% 噪声数据集”（基于 DeepScaleR 数据集与 Qwen2.5-Math-7B 错误生成构建）时，敏锐地发现了严重的“假性噪声污染”：由于人工给定的标准答案往往存在多个合法形式（真值覆盖不全），或者基于符号比对的判别器无法识别格式各异的语义等价表达，导致大量被标记为“错误”的样本实际上是完全正确的数学解。正是这部分隐蔽的“正确答案污染”，在暗中支撑着前序实验中模型的性能提升。

为了拨开假性鲁棒性的迷雾并彻底厘清数据质量与算法改进在 RLVR 中的真实作用边界，本文开展了系统性的批判性实证研究。**核心 idea：构建一套融合前沿大模型全真值发现、符号代数检验、LLM-as-a-Judge 与双重人工审计的多阶段数据重验证流水线，剔除假性噪声样本以得到真正无污染的纯噪声数据集，进而跨 6 个基座模型、6 大评测基准和 5 类前沿算法全景证明纯噪声与真实世界标注错误对 RLVR 具有破坏性影响，破除算法能够替代高质量数据的认知误区。**

## 方法详解

### 整体框架
本文的方法流程围绕两大切入点展开：一是构建真正无污染的合成噪声数据集与纠正真实世界标注噪声；二是在严控变量的实验基准下，全方位评测不同噪声模型、噪声比例以及前沿算法改进的真实表现。整个数据重验证与评测流水线输入先验研究中所谓的“噪声数学数据”与存在自然人类错误的 Text2SQL 标注，输出经过多轮形式与语义清洗的可靠训练集，并在 SkyRL 与 Tinker 训练系统上执行严密的对比实验。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始标注数据集<br/>DeepScaleR 噪声子集 / BIRD 标注"] --> B["多阶段数据重验证流水线<br/>全真值挖掘与语义等价性清洗"]
    B --> C["噪声建模与训练集划分<br/>纯净/纯噪声/随机/格式奖励/真实修正"]
    C --> D["RLVR 多算法对比优化<br/>GRPO / Dr. GRPO / TIS / DAPO / SAPO / PGFC"]
    D --> E["双重维度动力学与极限评测<br/>Pass@k 解题边界、生成长度与确认偏差分析"]
```

### 关键设计

**1. 多阶段数据重验证流水线：消除真值不全与等价判别缺陷导致的假性噪声污染**

针对前序工作噪声数据集中存在的两大核心漏洞——多解漏标（一个数学问题可能具备多种合法等价解，但原始标注仅包含单一形式）与弱符号验证器误判（如 math-verify 无法捕捉格式差异巨大的同解），本文设计了四阶段严密重验证流水线：
- **GPT-5 Pro 全真值挖掘**：输入问题题干与初始单标答案，促使前沿模型找出该问题所有潜在的数学有效等价形式，扩充真值解集集合；
- **增强符号等价性初筛**：使用 math-verify 工具将待判定的“错误样本”与扩充后的真值解集进行代数与符号比对；
- **LLM-as-a-Judge 语义过滤**：对于通过符号筛选的样本，调用 GPT-5 扮演裁判，结合针对性设计的评判 Prompt 判断候选标注是否在语义或数学本质上等价于真值集中的任一答案；
- **双重迭代人工审计**：随机抽取 100 个样本执行人工复核。当发现裁判误判时，提取错误模式迭代更新评判 Prompt。在最终轮抽样中，人工审计错误率为 0%，在二项式比例检验下以 95% 置信度将真实错误率严格控制在上界 3% 之内。

该流水线发现先验噪声数据集中 9.0% 存在真值标注不全，总计排除了 16.4% 的假性错误样本，最终提炼出包含 12,769 道题目的真正无污染纯噪声数学数据集。

**2. 真实世界人类标注噪声的系统纠偏：基于 Text2SQL 的双盲修正协议**

为了验证结论在真实场景下的普适性，本文选取公认存在严重人类标注噪声的 Text2SQL 数据集 BIRD。由于自然语言多义性与数据库多表关联的复杂性，真实标注中的 SQL 语句往往存在逻辑纰漏或过拟合特定数据切片。本文随机采样 BIRD 训练集中的 600 个样本构建 `BIRD-600-Original`，并由作者团队执行独立修正与交叉验证：一名作者独立提出修正 SQL，另一名作者独立复核执行结果，若产生分歧则引入第三名作者裁决，直至达成一致。经该协议审计，原始 600 条样本中高达 372 条（62%）存在真实标注错误，由此构造出完全纯净的基准子集 `BIRD-600-Corrected`，为评估真实人类标注错误对 RLVR 的破坏力提供了可信的参照物。

**3. 确认偏差循环诊断：揭示模型在噪声数据下虚假收敛的机理**

为了深入阐明纯噪声如何彻底摧毁模型能力，本文跟踪了训练动态中的平均奖励（Average Reward）与策略熵（Policy Entropy）：
- 当在模型自身生成的错误标注上进行 RLVR 训练时，模型并非在学习新的逻辑，而是在利用预训练分布中原本就具备较高概率的错误先验；
- 实验测得模型在纯噪声数据上的平均奖励比在纯净数据上高出 149%，但策略熵下降速度比纯净数据高出 9%。这种现象构成了“确认偏差循环（Confirmation Bias Loop）”：模型轻而易举地迎合了其内在的错误偏见，丧失了在广阔解空间中探索正确推理链条的动力，进而导致生成序列长度锐减、解题边界萎缩。

### 损失函数 / 训练策略

在数学推理任务中，核心优化基于分组相对策略优化（GRPO），对于问题-答案对 $(q, a)$，策略 $\pi_{\theta}$ 采样包含 $G$ 个候选解的分组 $\{\tau_1, \ldots, \tau_G\}$，其截断重要性采样目标为：
$$\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|\tau_i|}\sum_{t=1}^{|\tau_i|}\left(\min\left(r_{i,t}\hat{A}_i, \text{clip}(r_{i,t}, 1\pm\epsilon)\hat{A}_i\right)\right)\right]$$
其中优势值 $\hat{A}_i$ 经由组内奖励标准化得到：
$$\hat{A}_i = \frac{R(\tau_i, a) - \text{mean}\left(\{R(\tau_j, a)\}_{j=1}^G\right)}{\text{std}\left(\{R(\tau_j, a)\}_{j=1}^G\right)}$$
针对前沿对比算法，实验纳入了三类核心机制：
1. **梯度偏差消除**：包括针对策略损失长度偏差的 Dr. GRPO（采用序列均值损失聚合）、消除非在策略偏差的截断重要性采样（TIS，截断上限设为 2.0），以及基于真实噪声率 $\rho$ 进行奖励修正的前向策略梯度校正（PGFC）；
2. **动态采样**：如 DAPO 与 TIS，自动剔除组内奖励全 0 或全 1 的无信息分组，仅保留具有探索梯度的样本组；
3. **自适应与非对称截断**：DAPO 采用非对称截断（$\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$），SAPO 采用基于组优势的自适应参数（$\tau_+=1.0, \tau_-=1.05$）。

## 实验关键数据

### 主实验

实验基于 Qwen2.5-Math-7B（数学推理）以及涵盖 Qwen3-235B-A22B、DeepSeek-V3.1、Qwen3-32B、GPT-OSS-120B-A5、Llama-3.3-70B 的 5 款前沿大模型（Text2SQL），在严格去污染的评测集上进行了全面评测。

**表 1：Qwen2.5-Math-7B 在数学基准上的纯净 vs. 纯噪声对比（Greedy Pass@1, %）**

| 数据与训练配置 | MATH-500 | AIME (2024/2025) | AMC (2023/2024) | 平均准确率 | 相对纯净差距 |
|---|---|---|---|---|---|
| 基础模型 (Base) | 79.8 | 16.7 | 48.8 | 48.4 | - |
| GRPO (纯净数据 Clean) | **83.6** | **23.3** | **57.5** | **54.8** | 基准 |
| GRPO (格式奖励 Format-only) | 76.0 | 16.7 | 51.2 | 48.0 | -6.8% |
| GRPO (100% 真正纯噪声 Noisy) | 74.6 | 13.3 | 49.0 | 45.6 | **-9.2%** |
| GRPO (纯随机标签 Random) | 52.0 | 0.0 | 42.1 | 31.4 | -23.4% |

**表 2：Text2SQL (BIRD Mini-Dev 修正集) 真实人类噪声对不同基座模型的破坏影响（Execution Accuracy, %）**

| 基座模型 | BIRD-Corrected-600 (纯净) | BIRD-Original-600 (真实噪声) | PGFC 噪声校正算法 | 真实噪声造成的性能损失 |
|---|---|---|---|---|
| Qwen3-235B-A22B-Instruct | **72.1** | 62.4 | 62.0 | -9.7% |
| DeepSeek-V3.1 | **70.5** | 64.8 | 63.9 | -5.7% |
| Qwen3-32B | **66.8** | 56.7 | 56.2 | -10.1% |
| GPT-OSS-120B-A5 | **68.4** | 56.3 | 52.1 | **-12.1%** |
| Llama-3.3-70B-Instruct | **64.2** | 57.5 | 58.1 | -6.7% |

### 消融实验

**表 3：不同前沿算法改进在 50% 噪声环境下的抗噪能力对比（数学基准测试）**

| 算法机制分类 | 评测算法 | MATH-500 (%) | AIME (%) | AMC (%) | 结论与表现 |
|---|---|---|---|---|---|
| 基准方法 | GRPO (Clean 100%) | 83.6 | 23.3 | 57.5 | 性能上限 |
| 基准方法 | GRPO (50% 噪声) | 78.4 | 16.7 | 52.5 | 噪声基准线 |
| 偏差消除 | Dr. GRPO (序列均值) | 78.8 | 16.7 | 53.0 | 与普通 GRPO 差异 <0.5% |
| 偏差消除 + 动态采样 | TIS (重要性采样截断) | 78.2 | 16.7 | 52.0 | 无统计显著改善 |
| 理论奖励校正 | PGFC (已知真值噪声率) | 79.0 | 18.3 | 53.2 | 仅微弱提升，仍落后纯净数据 4.3% |
| 动态采样 + 非对称截断 | DAPO | 78.6 | 16.7 | 52.8 | 无法阻止解题边界萎缩 |
| 自适应截断 | SAPO | 78.4 | 16.7 | 52.2 | 无法缓解性能下降 |

### 关键发现
- **纯噪声对推理边界造成不可逆萎缩**：在 $k>1$ 的 Pass@k 评测中，纯净数据训练使模型在多轮采样下的解题空间显著扩大（超出 Base 模型 4.6–16.6%）；然而在 100% 噪声下，模型仅在 $k=1$ 贪婪采样下勉强持平 Base，当 $k>1$ 时性能反而落后 Base 模型达 6.1%，证明其推理探索边界遭到了不可逆的实质破坏。
- **噪声导致推理链条发生“长思维塌缩”**：随着数据中噪声比例从 10% 提升至 100%，模型在复杂基准 AIME 上的输出长度呈现单调剧烈萎缩，从纯净数据的平均 1343 tokens 暴跌至 932 tokens（萎缩幅度达 30.6%），表明模型在错误奖励诱导下主动放弃了深度推理探索。
- **算法改进在真实非 i.i.d. 噪声面前全面失效**：现有算法在设计时通常假设噪声独立同分布且整体噪声率已知；但在真实场景下，标注错误与问题本身的难度和语义高度耦合，导致精心设计的截断与校正方法最终只能达到与原版 GRPO 几乎重合的轨迹。

## 亮点与洞察
- **尖锐的批判性视角与证伪价值**：论文直面近年来 RLVR 领域中“数据质量不再重要、算法可化腐朽为神奇”的流行假象，以严谨的数据审计精准抓住了“未标记的多解”与“弱符号判别器”所引入的真值污染漏洞，有力纠正了学界的错误认知。
- **确认偏差循环的机理剖析**：不仅给出了宏观指标下降的数字，更从优化动力学视角揭示了“模型在错误数据上奖励提升 149%、策略熵却过早坍塌 9%”的反常现象，证明强化学习机制若脱离真实真值，会沦为放大模型内在错误先验的自负催化剂。
- **从合成到现实的双重证据链闭环**：不仅在 DeepScaleR 数学推理上进行了严格的形式重构，还深入 Text2SQL 真实人类错误数据进行双盲逐题精细修正，打通了从学术基准到工业级数据质量评估的完整证据链。

## 局限与展望
- **作者承认的局限**：目前研究主要聚焦于基于结果验证（Outcome-based Reward）的确定性答案任务（如离散数学与 SQL 执行），未涵盖开放式主观生成任务，也未评测过程奖励模型（PRM）在分步噪声下的表现。
- **评测维度的可延伸性**：研究主要对比了强化学习后训练阶段的噪声敏感度，未展开探讨监督微调（SFT）阶段与 RL 阶段在面对相同噪声分布时的鲁棒性容忍差异。
- **未来改进方向**：在未来的后训练工程中，应当将算力预算优先倾斜于开发更高精度的自动化多解等价性检验器（如结合形式化证明语言 Lean/Isabelle）与多智能体交叉校验清洗系统，而非盲目增加强化学习算法参数的复杂度。

## 相关工作与启发
- **vs. Shao et al. (Spurious Rewards, 2025)**：Shao 等人声称使用 100% 错误生成依然能提升 24% 的推理准确率，并将原因归结为预训练先验的激活；本文证实其数据集中有至少 16.4% 的样本在数学上完全正确，剔除污染后其结论不复成立。
- **vs. Lv et al. (The Climb Carves Wisdom Deeper, 2025)**：Lv 等人基于随机翻转奖励（Stochastic Noise）认为截断机制可以抵抗噪声；本文指出其实际工业 RLVR 面对的是确定性的系统标注偏差（Deterministic Annotation Error），随机翻转模型无法反映真实的奖励破坏。
- **vs. Cai et al. (PGFC, 2025) & Mansouri et al. (Noise-Corrected GRPO, 2025)**：这类理论校正工作依赖全局 i.i.d. 噪声率假设；而在真实复杂任务中，错误往往是问题依存型（Question-dependent）的，因而在实战中无法提供显著增益。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 敏锐切中热门假说的致命漏洞，通过多阶段重验证流水线从根源上完成了强有力的证伪。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 个基座大模型、5 种前沿算法、长短序列动力学、Pass@k 边界分析以及真实 Text2SQL 人工精细修正。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑框架严密，论证层层递进，批判客观且有坚实数据支撑。
- 价值: ⭐⭐⭐⭐⭐ 为大模型后训练社区敲响了警钟，对重新树立“高质量数据是 RL 成功基石”的研发导向具有里程碑式的指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[ICLR 2026\] Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](../../ICLR2026/reinforcement_learning/rubrics_as_rewards_reinforcement_learning_beyond_verifiable_domains.md)
- [\[ICLR 2026\] Towards High Data Efficiency in Reinforcement Learning with Verifiable Reward](../../ICLR2026/reinforcement_learning/towards_high_data_efficiency_in_reinforcement_learning_with_verifiable_reward.md)
- [\[NeurIPS 2026\] DUET: Optimize Token-Budget Allocation for Reinforcement Learning with Verifiable Rewards](https://papernotes.org/NeurIPS2026/reinforcement_learning/duet_optimize_token_budget_allocation_for_reinforcement_learning_with_verifiable/)
- [\[NeurIPS 2026\] Multi-Step Likelihood-Ratio Correction for Reinforcement Learning with Verifiable Rewards](https://papernotes.org/NeurIPS2026/reinforcement_learning/multi_step_likelihood_ratio_correction_for_reinforcement_learning_with_veri/)

</div>

<!-- RELATED:END -->
