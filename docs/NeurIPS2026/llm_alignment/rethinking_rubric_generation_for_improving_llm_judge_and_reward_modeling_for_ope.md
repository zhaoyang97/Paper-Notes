---
title: >-
  [论文解读] Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks
description: >-
  [NeurIPS 2026][LLM对齐][评分细则生成] 提出了递归评分细则分解（RRD）框架，通过递归分解粗粒度准则、过滤方向偏差与冗余项并采用白化空间均匀加权，构建出高信息量、高覆盖度且无冗余的评分细则集合，显著提升了大模型裁判的偏好判决准确率，并为开放式生成任务的强化微调（RFT）提供了强效稳定的奖励信号。
tags:
  - "NeurIPS 2026"
  - "LLM对齐"
  - "评分细则生成"
  - "大语言模型裁判"
  - "奖励建模"
  - "强化微调"
  - "白化加权"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_alignment/rethinking_rubric_generation_for_improving_llm_judge_and_reward_modeling_for_ope/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_alignment/rethinking_rubric_generation_for_improving_llm_judge_and_reward_modeling_for_ope/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks

**会议**: NeurIPS 2026  
**arXiv**: [2602.05125](https://arxiv.org/abs/2602.05125)  
**OpenReview**: [https://openreview.net/forum?id=HY04Lr2rBq](https://openreview.net/forum?id=HY04Lr2rBq)  
**领域**: 对齐/RLHF  
**关键词**: 评分细则生成、大语言模型裁判、奖励建模、强化微调、白化加权  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_alignment/rethinking_rubric_generation_for_improving_llm_judge_and_reward_modeling_for_ope/](https://papernotes.org/NeurIPS2026/llm_alignment/rethinking_rubric_generation_for_improving_llm_judge_and_reward_modeling_for_ope/)  

## 一句话总结
提出了递归评分细则分解（RRD）框架，通过递归分解粗粒度准则、过滤方向偏差与冗余项并采用白化空间均匀加权，构建出高信息量、高覆盖度且无冗余的评分细则集合，显著提升了大模型裁判的偏好判决准确率，并为开放式生成任务的强化微调（RFT）提供了强效稳定的奖励信号。

## 研究背景与动机
大语言模型作为裁判（LLM-as-a-Judge）在开放式文本生成（如创意写作、复杂规划与角色扮演）的评估中扮演着日益核心的角色，但由于此类任务的生成质量具有高度主观性与多维度特征，传统依靠模型直接输出整体裁决（Holistic Verdict）的方式表现出严重的脆弱性、位置与长度偏置以及有限的可解释性。近期，将基于可验证奖励的强化学习（RLVR）拓展至开放式非可验证领域的尝试（如将二元正确性转换为成对偏好标签进行强化微调 RFT）愈发普及，但这直接受制于大模型偏好标注的质量瓶颈。在此背景下，利用结构化评分细则（Rubrics）指导裁判模型打分并作为生成式奖励（Rubrics-as-Rewards）成为备受瞩目的前沿方向。

然而，现有的评分细则生成方法面临两项根本性缺陷：其一是覆盖度不足（Coverage Deficiency），LLM 往往只能生成高层级、宽泛通用的宏观维度，无法捕捉候选回答之间细微但决定性的质量差异；其二是评估噪声严重（Noisy Evaluation Outcomes），朴素生成的细则容易混入与人类偏好方向相反的错位准则（Misaligned）、语义重叠的冗余准则，以及高度共线的相关准则，导致评分聚合时严重失真。实验表明，朴素生成的细则甚至会导致 GPT-4o 在 JudgeBench 上的判决准确率从 55.6% 骤降至 42.9%，比完全不用细则低了近 13 个百分点，这揭示出粗糙的细则生成机制反而会向裁判与强化学习注入剧烈的有害噪声。

针对这一困境，真实世界中的专家级诊断评判过程提供了关键启示：当一项高层测试（如炎症指标）被多种不同病因共同满足时，专业医师绝不会直接下定论，而是递归开展更细粒度的鉴别性测试，同时对高度相关的生化指标进行降权去重，避免重复计数。**核心 idea：本文提出了递归评分细则分解（RRD）框架，在理论上将裁判误判率上界推导为细则有效信息增益与协方差的信噪比函数，并以此为指引，通过递归分解粗粒度细则以扩展覆盖度、过滤偏好错位与冗余细则以保障正向增益，最后在无标注白化空间中进行去相关加权，系统化解决细则生成的覆盖度、正确性与共线性难题。**

## 方法详解

### 整体框架
RRD 针对开放式任务中评价维度分散、无单一主导细则且缺乏真实偏好标签的难点，构建了包含初始提议、递归分解与过滤循环、以及白化权重分配三个阶段的闭环管线。系统首先由大模型针对任务提示词与少量候选响应生成初始细则集合；随后引入递归分解循环，一旦某条细则被多个响应同时满足（区分度不足），即触发自适应分解为更具体的子准则，并在每一轮中结合偏好错位过滤器（以强弱模型对比为代理）和语义去重过滤器剔除无效项；最后，通过估计细则在无标注样本上的协方差结构，在白化坐标系下执行均匀加权以消除共线冗余，形成最终的判决与奖励模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：任务提示词与候选响应采样"] --> B["初始评分细则提议<br/>基于任务提示词与多模型候选生成候选细则集合"]
    B --> C["递归细则分解<br/>对命中响应数大于等于阈值的粗粒度细则细化拆解"]
    C --> D["双重细则过滤机制<br/>强弱模型方向校验过滤错位项，语义重叠检测过滤冗余项"]
    D --> E["终止判定与收敛<br/>自适应累积拒绝次数达到阈值后停止迭代"]
    E --> F["白化空间均匀加权<br/>基于样本协方差矩阵白化消除共线过拟合"]
    F --> G["输出：判决评分与强化微调奖励"]
```

### 关键设计

**1. 递归细则分解：自适应识别不具区分度的高层准则并向细粒度拆解**  
针对初始细则往往过于泛化、无法拉开高质量候选回答差距的问题，RRD 借鉴了差分诊断的思想。设提示词为 $P$，候选响应集合为 $\mathcal{R}(P)=\{R_1, \dots, R_M\}$。每条评分细则定义为一个二元谓词 $g(P, R) \in \{0, 1\}$。如果某条细则 $g_m$ 被多于 $n$ 个候选响应同时满足（实验中设 $n=2$），即 $|\{R_i: g_m(P, R_i)=1\}| \geq n$，则说明该准则过于宽泛，不足以作为决定性判据。此时，RRD 触发生成模型 $\Psi$，将 $g_m$ 结合这些被命中的候选响应进一步细化分解为若干更具针对性的子维度 $\mathcal{G}_m^{\text{new}} \leftarrow \Psi(g_m, \mathcal{R}_m)$。这一递归过程允许不同复杂度的问题自适应展开不同深度的细则树，简单任务数轮即收敛，而复杂主观任务则能自底向上挖掘出多达 20 条细粒度准则。

**2. 双重细则过滤机制：剔除方向错位与语义重叠准则以保障信息增益**  
单纯展开细则极易引入偏好反转或近义词复述，破坏理论推导中的正向信息增益假设。为此，RRD 设立了两道严格的守门过滤器：第一道是偏好方向错位过滤（Misalignment Filtering），利用模型能力先验作为代理，若某条候选细则给出的偏好判定系统性地偏向弱模型（如 Llama-3-8B）而非强模型（如 GPT-4o），则判定该细则大概率与主流人类偏好相悖并予以剔除；第二道是语义冗余过滤（Redundancy Filtering），通过 LLM 审视当前细则池，检测并剪除与已有准则在评估意图上实质重合的项。此外，引入基于拒绝上限的早停机制：当连续被过滤丢弃的细则数量超过设定阈值 $N=15$ 时，说明该提示词下的新颖有效细则已趋于饱和，终止循环，防止无限制细化导致过拟合于候选样本的偶发特征。

**3. 白化空间均匀加权：在无标签条件下利用二阶协方差消除共线准则的权重扭曲**  
在开放式任务中，偏好往往分散在多项指标中，并不存在压倒性的主导细则，直接采用加权平均极易受到相关指标重复累加的干扰。理论分析表明，裁判的误判概率上界为：
$$
\mathbb{P}(\widehat{Y} \neq Y) \leq \exp\left(-\frac{1}{2} \frac{(\bm{w}^\top \bm{\mu})^2}{\bm{w}^\top \bm{\Sigma} \bm{w}}\right)
$$
其中 $\bm{\mu}$ 为每条细则提供真实偏好的有效边际增益（Edge），$\bm{\Sigma}$ 为细则判决误差的协方差矩阵。在缺乏标注偏好标签无法直接估计 $\bm{\mu}$ 的现实约束下，RRD 证明了最差情况下的信噪比最优化问题等价于在白化坐标系下的投影。具体而言，利用未标注样本估计细则评分的样本协方差矩阵 $\widehat{\bm{\Sigma}}$，构造权重：
$$
\bm{w}_{\text{WU}} \propto \widehat{\bm{\Sigma}}^{-1/2} \mathbf{1}
$$
该权重映射（Whitened Uniform, WU）等价于先在空间上去除细则间的相关性，再在正交基上赋予相等权重，使得高度共线的细则簇自动分摊权重，避免同质准则被“双重计算”，显著增强了综合判决与奖励估计的鲁棒性。

### 损失函数 / 训练策略
在下游策略模型的强化微调（RFT）中，RRD 产生的加权评分直接作为环境奖励函数。设策略模型为 $\pi_\theta$，生成响应为 $o$，轨迹级标量奖励由各细则得分按白化权重求和得出：
$$
R(q, o) = \sum_{k=1}^m w_k g_k(q, o)
$$
训练采用消除了优化偏差的 Dr.GRPO 算法，对每个输入问题采样 $G=8$ 个候选响应组成组，去除标准 GRPO 中引入的单样本长度归一化 $1/|o_i|$ 与组内方差除法项，以获得无偏的策略梯度估计。优化器使用 AdamW，在 8 卡 NVIDIA H100 集群上采用 PyTorch FSDP 并行训练，固定学习率为 $1 \times 10^{-6}$，KL 散度系数设为 $1 \times 10^{-3}$，训练步数为 1000 步。

## 实验关键数据

### 主实验
在 LLM 裁判偏好判决评估中，作者在包含复杂开放式问答的 JudgeBench（GPT-4o 难度子集）和包含真实人类偏好对的 PPE 基准上展开对比；在策略模型微调评估中，利用 WildChat 提示词结合 Dr.GRPO 微调 Qwen3-4B 与 Llama3.1-8B，并在通用指令评估 BiGGen Bench 和高风险临床对话 HealthBench-Hard 上测试综合得分（采用宏平均百分比）。

**表 1：不同评分策略下大模型裁判在 JudgeBench 与 PPE 上的偏好判决准确率 (%)**

| 裁判模型 | 评判配置 / 方法 | JudgeBench | PPE | 相比 Base 提升 |
|---|---|---|---|---|
| **GPT-4o** | Base Model (无细则直接判决) | 55.6 | 67.1 | - |
| GPT-4o | LLM Rubrics (仅根据提示词生成) | 42.9 | 55.2 | -12.7 |
| GPT-4o | LLM Rubrics (结合候选响应生成) | 66.8 | 64.7 | +11.2 |
| GPT-4o | Chasing the Tail (SOTA 迭代细则优化) | 67.6 | 66.4 | +12.0 |
| GPT-4o | $\text{RRD}_{\text{uniform}}$ (RRD + 均匀权重) | 70.0 | 71.2 | +14.4 |
| GPT-4o | $\text{RRD}_{\text{LLM}}$ (RRD + LLM启发式权重) | 72.4 | 72.6 | +16.8 |
| GPT-4o | **$\text{RRD}_{\text{WU}}$ (RRD + 白化均匀权重)** | **73.3** | **73.7** | **+17.7** |
| **Llama3.1-405B** | Base Model (无细则直接判决) | 57.4 | 66.9 | - |
| Llama3.1-405B | LLM Rubrics (仅根据提示词生成) | 41.5 | 56.7 | -15.9 |
| Llama3.1-405B | Chasing the Tail | 56.9 | 66.3 | -0.5 |
| Llama3.1-405B | **$\text{RRD}_{\text{WU}}$ (RRD + 白化均匀权重)** | **64.8** | **70.9** | **+7.4** |

**表 2：以不同奖励源进行 RFT 后，策略模型在下游基准上的评测表现 (%)**

| 基座模型 | 奖励模型方法 | BiGGen Bench 总体 | HealthBench-Hard 总体 | 训练总奖励提升幅值 |
|---|---|---|---|---|
| **Qwen3-4B** | Pre-RFT Base Model | 77.9 | 55.9 | - |
| Qwen3-4B | LLM Judge as Reward (直接打分) | 78.5 | 57.0 | ~15% |
| Qwen3-4B | LLM Rubrics (w. resp.) | 79.2 | 59.3 | ~20% |
| Qwen3-4B | Chasing the Tail | 78.6 | 58.7 | ~20% |
| Qwen3-4B | **$\text{RRD}_{\text{WU}}$** | **82.8** | **61.7** | **~160%** |
| **Llama3.1-8B** | Pre-RFT Base Model | 67.0 | 37.1 | - |
| Llama3.1-8B | LLM Judge as Reward | 66.3 | 44.1 | ~10% |
| Llama3.1-8B | Chasing the Tail | 67.3 | 47.5 | ~18% |
| Llama3.1-8B | **$\text{RRD}_{\text{WU}}$** | **71.1** | **49.3** | **~60%** |

### 消融实验

**表 3：在 JudgeBench 上关于终止阈值 $N$ 与候选响应生成源的消融研究 (GPT-4o 裁判准确率 %)**

| 消融维度 | 具体配置 | $\text{RRD}_{\text{uniform}}$ | $\text{RRD}_{\text{LLM}}$ | $\text{RRD}_{\text{WU}}$ |
|---|---|---|---|---|
| **终止阈值 $N$** | 阈值 $N=5$ (浅层分解) | 68.6 | 69.7 | 71.4 |
| | 阈值 $N=10$ | 67.4 | 69.1 | 72.0 |
| | 阈值 $N=15$ (默认配置) | 70.0 | 72.4 | **73.3** |
| | 阈值 $N=20$ (深层分解) | 66.3 | 67.1 | 73.1 |
| **候选响应生成器** | GPT-4o + Gemini 2.5-Pro (强强混合) | 70.0 | 72.4 | **73.3** |
| | Gemini 2.5-Pro Only (单跨模型强源) | 66.6 | 71.0 | 72.4 |
| | GPT-4o Only (自身模型自举采样) | 57.4 | 61.4 | 62.3 |
| | GPT-4o + Llama3.1-8B (强弱混合源) | 54.3 | 60.0 | 60.3 |

### 关键发现
- **深层细化与共线平抑的协同性**：消融数据显示，当拒绝阈值提升至 20 时，普通均权和 LLM 启发式加权均发生精度下滑（分别跌落 3.7% 和 5.3%），这是细则数量增多导致相关性噪声放大的典型表现；而 $\text{RRD}_{\text{WU}}$ 仍稳定在 73.1%，说明白化加权能有效对冲深层探索带来的共线过拟合风险。
- **跨模型异构候选响应对细则发现至关重要**：当仅使用 GPT-4o 自采样时，判决准确率由 73.3% 暴跌至 62.3%；若引入弱模型 Llama-8B 混合，更进一步下滑至 60.3%。这是因为两个强模型（GPT-4o + Gemini 2.5-Pro）展现了互补的优质推理风格，能够充分暴露出细则“被两个优质回答同时满足”的假阳性状态，迫使细则生成器挖掘更深层的质量分水岭。
- **强化学习奖励饱和瓶颈的突破**：在 WildChat 的 RFT 训练过程中，传统细则方法在 50–100 步即陷入奖励平台期，总增幅仅 10%–20%；而 RRD 提供了更高信噪比与细粒度的梯度信号，使得 Qwen3-4B 的累计奖励增幅达到 160%，且训练曲线更加平滑稳定。

## 亮点与洞察
- **将临床诊断思维严谨形式化为细则工程**：类比医生遇到广谱炎症指标时通过特异性化验逐层排查的鉴别诊断流程，设计出“高覆盖触发细化、强弱先验过滤错位、协方差白化去重”的闭环机制，逻辑自洽且具有极强的工程可解释性。
- **理论推导导向无标签白化加权**：摆脱了传统方法过度依赖有监督偏好标签或大模型盲目打分的困局，证明了细则间的误差协方差是可在无标注生成样本上直接计算的二阶固有属性，利用逆平方根协方差加权以极小的开销实现了理论最优的信噪比。
- **通用的开放式生成可验证化范式**：不仅适用于 LLM-as-a-Judge 评估场景，更作为“生成式验证器”（Generative Verifier）成功填补了开放式主观任务缺乏类似数学/代码 RLVR 式二元校验器的空白，为后续大模型在复杂非受限领域的对齐演进提供了标准基建。

## 局限与展望
- **计算与推理调用开销相对较大**：递归分解过程需要进行多轮候选响应采样、细则生成与多次过滤，在提示词复杂时单题细则生成调用多达数十次模型 API，在离线构建奖励标注时成本较高，难以直接以在线交互形式部署。
- **强弱模型过滤代理的价值敏感脆弱性**：依靠“强模型（GPT-4o）优于弱模型（Llama-8B）”作为方向错位判决准则虽然实用，但在涉及安全拒绝、长短文本偏好或文化伦理等高度分歧的任务上，强模型本身亦存在系统性偏见，可能误杀具有独到审慎见解的细则。
- **未来方向**：探索轻量化细则生成蒸馏小模型，以及在细则空间构建动态自洽的层次化有向无环图（DAG），从而在更低算力预算下完成细粒度奖励生成。

## 相关工作与启发
- **vs LLM Rubrics (Hashemi et al., 2024)**：LLM Rubrics 仅依赖提示词单次推导静态、粗粒度评价项，容易在开放式场景下出现偏好不一致与过度宽泛，甚至损害基础裁判性能；RRD 引入基于候选响应重合度的递归分解和错位过滤，显著提升了细则判别的特异性。
- **vs Chasing the Tail (Zhang et al., 2025a)**：Chasing the Tail 通过极大化高分回答与次优回答的得分差值来启发式优化细则；而 RRD 具备严密的亚高斯误判界理论支撑，并引入白化去相关权重，有效克服了其在细则增多时易受共线噪声主导的缺陷。
- **vs RLVR (DeepSeek-R1 / Guo et al., 2025)**：RLVR 在数学与代码等领域凭借编译器/答案等客观校验器取得了辉煌成功，但在开放式生成中难以推行；RRD 则通过高置信度的结构化细则为开放式生成构建了等效的验证器，成功将类似 GRPO 的强化微调泛化至主观复杂任务。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从理论误判上界出发系统形式化了细则生成的三大要素，并提出了自适应递归分解与白化空间加权算法。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 JudgeBench/PPE 判决基准、WildChat RFT 策略训练动态，以及 BiGGen Bench 与 HealthBench-Hard 跨域泛化，验证极具说服力。
- 写作质量: ⭐⭐⭐⭐⭐ 动机阐述自然生动，理论证明推导严谨自洽，方法论与实验分析环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 为大模型裁判去噪以及开放式任务的强化微调对齐开辟了兼具理论深度与实用效能的新路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] ModeX: Evaluator-Free Best-of-N Selection for Open-Ended Generation](../../ACL2026/llm_alignment/modex_evaluator-free_best-of-n_selection_for_open-ended_generation.md)
- [\[NeurIPS 2026\] Visual-ERM: Reward Modeling for Visual Equivalence](visual-erm_reward_modeling_for_visual_equivalence.md)
- [\[ECCV 2026\] Omni-RRM: Advancing Omni Reward Modeling via Automatic Rubric-Grounded Preference Synthesis](https://papernotes.org/ECCV2026/llm_alignment/omni-rrm_advancing_omni_reward_modeling_via_automatic_rubric-grounded_preference/)
- [\[ICLR 2026\] Chasing the Tail: Effective Rubric-based Reward Modeling for Large Language Model Post-Training](../../ICLR2026/llm_alignment/chasing_the_tail_effective_rubric-based_reward_modeling_for_large_language_model.md)
- [\[ICLR 2026\] Evaluating and Improving Cultural Awareness of Reward Models for LLM Alignment](../../ICLR2026/llm_alignment/evaluating_and_improving_cultural_awareness_of_reward_models_for_llm_alignment.md)

</div>

<!-- RELATED:END -->
