---
title: >-
  [论文解读] Defeating the Training-Inference Mismatch via FP16
description: >-
  [ICLR 2027][强化学习][强化学习微调] 本文指出大模型强化学习微调中“训练-推理不一致”导致训练崩溃的根源在于默认 BF16 精度过低，只需将训练与推理精度统一改回 FP16，即可在几乎零额外开销下消除失配、闭合部署差距，并在多种算法、框架与模型规模上显著提升稳定性与推理性能。 强化学习（RL）已成为提升大语言模…
tags:
  - "ICLR 2027"
  - "强化学习"
  - "强化学习微调"
  - "训练-推理不一致"
  - "混合精度"
  - "FP16"
  - "BF16"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/defeating_the_training-inference_mismatch_via_fp16/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/defeating_the_training-inference_mismatch_via_fp16/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Defeating the Training-Inference Mismatch via FP16

**会议**: ICLR 2027  
**arXiv**: [2510.26788](https://arxiv.org/abs/2510.26788)  
**OpenReview**: [https://openreview.net/forum?id=VCa6ExL3Zg](https://openreview.net/forum?id=VCa6ExL3Zg)  
**代码**: [https://github.com/sail-sg/Precision-RL](https://github.com/sail-sg/Precision-RL)  
**领域**: 强化学习  
**关键词**: 强化学习微调, 训练-推理不一致, 混合精度, FP16, BF16  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/defeating_the_training-inference_mismatch_via_fp16/](https://papernotes.org/ICLR2027/reinforcement_learning/defeating_the_training-inference_mismatch_via_fp16/)  

## 一句话总结
本文指出大模型强化学习微调中“训练-推理不一致”导致训练崩溃的根源在于默认 BF16 精度过低，只需将训练与推理精度统一改回 FP16，即可在几乎零额外开销下消除失配、闭合部署差距，并在多种算法、框架与模型规模上显著提升稳定性与推理性能。

## 研究背景与动机
强化学习（RL）已成为提升大语言模型复杂推理能力的核心范式，但现代 RL 后训练系统普遍面临严重的训练不稳定与中途崩溃问题。为了追求吞吐，主流框架（如 VeRL、Oat）通常把采样（rollout）与梯度更新拆给两套不同的计算引擎——例如用 vLLM 做高效自回归推理，用 PyTorch FSDP 或 DeepSpeed ZeRO 做并行训练。即便两者加载的是完全相同的模型权重，底层算子优化、并行切分与自回归/并行计算模式的差异，仍会让推理策略与训练策略输出的概率分布出现数值偏差，即“训练-推理不一致”（training-inference mismatch）。

现有工作主要沿着“算法打补丁”和“工程硬对齐”两条路线缓解这一问题，但始终未能根治。在算法侧，以 GRPO 为底座的 token 级截断重要性采样（TIS）仍因梯度有偏而在中后期崩溃；序列级掩码重要性采样（MIS）虽能稳住训练，却因长序列概率比方差极大而收敛缓慢。更麻烦的是，这类基于 GRPO 的修正方案普遍存在两项硬伤：一是需要额外做一次前向传播来计算训练引擎在旧权重下的概率，带来约 25% 的训练计算开销；二是它们只修正了训练梯度，最终参数仍是针对训练引擎分布优化的，在推理引擎上部署时依然存在显著的“部署差距”（deployment gap）。在工程侧，单改 FP32 语言模型头不足以阻止崩溃，手动对齐双端内核则高度依赖特定框架且难以迁移，强制推理确定性又会带来沉重的速度代价。

本文跳出复杂的算法修补与脆弱的工程对齐，直接追问数值失配的底层元凶：浮点数精度本身。当前大模型训练几乎无条件沿用预训练阶段的 BF16 标准，但 RL 微调阶段权重与激活的动态范围已经稳定，BF16 宽广的指数范围成了冗余，反倒是它仅有的 7 位尾数在长序列自回归采样中不断放大舍入误差，最终撕裂训练与推理策略。**核心 idea：将大模型 RL 微调的训练与推理精度从 BF16 统一切换回拥有 10 位尾数的 FP16，用成熟的动态损失缩放兜底动态范围限制，从而从源头上消除训练-推理不一致并闭合部署差距。**

## 方法详解

### 整体框架
本文并非设计新的复杂 RL 算法或网络结构，而是提出一种精度层面的基础替换方案与配套诊断方法：将 RL 框架中推理引擎与训练引擎的混合精度配置统一由 BF16 切换为 FP16，利用主流训练框架内置的动态损失缩放（dynamic loss scaling）防止梯度下溢，从而把原本因数值失配被迫变成离策略（off-policy）的问题拉回近乎同策略（on-policy）的状态。当训练策略 $\pi(\cdot|\theta)$ 与推理策略 $\mu(\cdot|\theta)$ 在数值上高度一致时，无需任何 GRPO 补丁或额外前向传播，最基础的重要性加权策略梯度就能稳定高效收敛。为客观检验各类算法与精度方案的真实可靠性，作者还构造了一套基于“可完美化数据集”的 RL 算法健全性测试（sanity test），并在离线分析、单机诊断以及 MoE、LoRA、大稠密模型和跨模型家族的大规模 RL 场景中系统验证了这一结论。

### 关键设计

**1. 精度的根因诊断：以 FP16 的尾数精度替代 BF16 的冗余动态范围**

训练-推理不一致会在优化中同时引发两大后果：一是用推理引擎 $\mu(\cdot|\theta)$ 采样却对训练引擎 $\pi(\cdot|\theta)$ 求导导致策略梯度有偏；二是参数最终收敛到训练引擎而非推理引擎的最优点，留下算法补丁无法消除的部署差距。作者对比了同为 16 位的两种浮点格式：BF16 分配了 8 位指数与 7 位尾数，动态范围与 FP32 相当（约 $1.2 \times 10^{-38}$ 至 $3.4 \times 10^{38}$），但大于 1 的下一个可表示数为 $1 + 2^{-7} \approx 1.007812$；FP16 分配了 5 位指数与 10 位尾数，动态范围较窄（约 $6.1 \times 10^{-5}$ 至 $6.6 \times 10^{4}$），但尾数精度达到 BF16 的 8 倍（$1 + 2^{-10} \approx 1.000977$）。

在预训练阶段，模型权重与激活值剧烈波动，BF16 的宽动态范围至关重要；但在 RL 微调阶段，预训练模型已经把数值范围稳定在温和区间内，此时 BF16 粗糙的尾数反而成为主要短板——训练与推理引擎之间微小的算子或并行差异在 BF16 下产生不同的舍入误差，并在长推理链的自回归生成中逐 token 累积，最终让同一份权重在两套引擎下给出的序列概率呈指数级偏离。切换至 FP16 后，更高的尾数保真度天然吸收了双端实现差异，离线测量显示 FP16 将序列级对数概率比的失配幅度压低了约 24 倍，从根源上阻断了策略发散。

**2. 借助动态损失缩放稳住 FP16 训练，回归最简无偏策略梯度**

历史上社区放弃 FP16 转向 BF16，主要是因为 FP16 的 5 位指数容易触发梯度下溢，在分布式训练中还需要跨卡同步检查溢出状态。但在今天的 PyTorch、Megatron 和 DeepSpeed 等主流框架中，动态损失缩放已是高度成熟的内置能力：前向后先将损失乘以缩放因子 $S$ 再反向传播，把微小梯度抬升进 FP16 可表示区间；若连续多步无溢出则自动调大 $S$，一旦检测到无穷大梯度则立即调小 $S$；最后在参数更新前将梯度除以 $S$ 还原。因此在 VeRL 或 Oat 等 RL 框架中启用 FP16 往往只需修改几行配置，几乎不增加工程复杂度，也没有推理吞吐损失。

更关键的连锁反应发生在算法侧。在 BF16 下，序列级重要性权重 $\pi(y|x,\theta)/\mu(y|x,\theta')$ 方差极大，迫使研究者在 GRPO 上叠加截断（TIS）或掩码（MIS）补丁；而在 FP16 下，由于失配大幅收窄，重要性权重分布变得高度集中，经典无偏策略梯度估计器（无需 GRPO 的额外前向传播与复杂裁剪）即可直接稳定工作，不仅省去了约 25% 的额外训练计算，还同步消除了部署差距。

**3. 基于可完美化数据集的 RL 算法健全性测试**

常规数学基准同时混杂了初始模型已经轻松做对的简单题和能力之外的难题，一旦训练表现不佳，很难分辨究竟是 RL 算法有缺陷还是基座模型能力封顶。为此，作者设计了一套高效的健全性测试（sanity test）：用初始模型 DeepSeek-R1-Distill-Qwen-1.5B 对 MATH 数据集每道题采样 40 条回答，剔除初始正确率低于 20%（过难）和高于 80%（过易）的样本，筛选出 1,460 道“可解但非平凡”的题目组成可完美化数据集（perfectible dataset）。

在该数据集上，理论上任何可靠的 RL 算法都应能引导模型逼近 100% 训练准确率；作者将收敛训练准确率超过 95% 作为通过门槛。这一诊断基准规模小、算力开销可控，能够清晰暴露不同算法与精度设置在长程训练中的崩溃点、收敛速度差异以及在未见测试集（如 AIME 2024）上的真实部署差距。

### 损失函数 / 训练策略
在消除数值失配后，作者对比了多种基于重要性采样的策略梯度目标，其中最简洁的标准重要性加权策略梯度（PG-IS）形式为：

$$\nabla_{\theta}\mathcal{J}_{\text{pg-is}}(x)=\mathbb{E}_{y\sim\mu(\cdot|x,\theta^{\prime})}\left[\frac{\pi(y|x,\theta)}{\mu(y|x,\theta^{\prime})}\nabla_{\theta}\log\pi(y|x,\theta)\cdot A(x,y)\right]$$

其中 $A(x,y)=R(x,y)-B(x)$ 为组内去均值优势函数（同 GRPO/RLOO）。相比之下，现有框架中主流的 GRPO-Token-TIS 和 GRPO-Seq-MIS 均是在 Dr.GRPO 裁剪目标外额外乘以 $\pi(\cdot|\theta')/\mu(\cdot|\theta')$ 修正项，需要额外执行一次前向计算获取 $\pi(\cdot|\theta')$。在健全性测试中，所有方法均在 8 张 NVIDIA A100 80G GPU 上训练，上下文长度 8,000，每次策略迭代批大小 64 题（每题 8 次采样）、执行 4 步梯度更新，GRPO 族默认 `clip_higher=0.28`，重要性采样裁剪阈值 $C=3$；大规模 MoE（Qwen3-30B-A3B-Base）与大稠密模型（Qwen3-14B-Base）实验在 8 机 64 卡上使用 VeRL + vLLM 0.10.0，最大生成长度 20,480，学习率 $1\times 10^{-6}$。

## 实验关键数据

### 主实验
下表汇总了在可完美化 MATH 数据集（1,460 题）上以 DeepSeek-R1-Distill-Qwen-1.5B 为基座、分别在 VeRL 与 Oat 两个独立框架中进行的健全性测试主结果，以及 AIME 2024 评测对比：

| 方法 | 精度 | VeRL 峰值训练准确率 | Oat 峰值训练准确率 | AIME 2024 评测 | 训练状态与现象 |
|------|------|---------------------|--------------------|----------------|----------------|
| Vanilla GRPO (Dr.GRPO) | BF16 | 73% | 84% | 崩溃前即退化 | 早期迅速崩溃 |
| GRPO + Token-TIS | BF16 | 82% | 88% | 崩溃前即退化 | 略微延缓但最终仍崩溃 |
| GSPO | BF16 | 高于 Token-TIS | 高于 Token-TIS | 优于 Token-TIS | VeRL 在 1,200 步后梯度范数变为 NaN |
| GRPO + Seq-MIS | BF16 | 95% | 95% | 34% | 唯一未崩溃的 BF16 方案，但收敛慢且存在部署差距 |
| **PG-IS（标准无偏策略梯度）** | **FP16** | **99%** | **99%** | **39%** | **全程稳定、收敛最快，无额外前向开销** |

为排除“FP16 仅靠提升推理本身质量获益”的可能，作者先在离线环境下用 DeepSeek-R1-Distill-Qwen-1.5B（每题采样 32 次，temperature 0.6，top-p 0.95）对比了不同推理精度的基座评测得分：

| 推理精度 | AMC23 (8K) | AIME24 (8K) | AMC23 (32K) | AIME24 (32K) |
|----------|------------|-------------|-------------|--------------|
| BF16 | 50.38 | 22.60 | 62.35 | 29.90 |
| FP16 | 50.60 | 20.10 | 63.10 | 30.94 |
| FP32 | 51.54 | 22.30 | 62.42 | 28.44 |

### 消融实验
作者在 VeRL（vLLM 推理 + PyTorch FSDP 训练）上对训练与推理精度组合进行了消融，并在多种真实扩展场景下验证了 FP16 的泛化性：

| 配置 / 场景 | 设置说明 | 关键结果与现象 |
|-------------|----------|----------------|
| Train BF16 + Infer BF16 | 现代框架默认精度组合 | 训练-推理失配大，训练早期崩溃 |
| Train BF16 + Infer FP16 | 仅提高推理侧精度 | 稳定性与奖励较 BF16/BF16 有所改善，但仍不及双端 FP16 |
| Train BF16 + Infer FP32 | 推理侧升至 FP32 | 训练完全稳定无崩溃，但推理速度慢约 3 倍，难以实用 |
| **Train FP16 + Infer FP16** | **本文推荐方案** | **失配最低、最稳定，逼近 100% 训练准确率且无速度损失** |
| MoE RL（Qwen3-30B-A3B-Base） | DAPO-Math-17k，3 种算法 | GRPO-Seq-MIS / Token-TIS / PG-Seq-TIS 在 FP16 下训练与验证均持续更高 |
| LoRA RL（Qwen2.5-Math-1.5B） | MATH，rank=32，$\alpha$=64，lr=$4\times 10^{-5}$ | BF16 约 600 步后崩溃，FP16 全程稳定 |
| 大稠密模型（Qwen3-14B-Base） | 54.4k 数学数据，DAPO 算法 | FP16 训练奖励上升更快，AIME 2024 验证准确率更高 |
| 跨模型家族（OctoThinker-3B） | Llama3.2-3B 中期训练基座，GRPO | BF16 约 150 步后失稳崩溃，FP16 平滑收敛 |

### 关键发现
- **纯提升推理精度本身不涨点，核心收益来自消除训练-推理失配**：离线评测表显示 BF16、FP16 与 FP32 在 AMC23 和 AIME24 上表现基本持平，说明 FP16 在 RL 后训练中的巨大优势并非来自推理质量本身，而是将序列级失配缩小约 24 倍后释放出的优化红利。
- **FP16 让不同 RL 算法之间的差距几乎消失**：在 FP16 下重新评测 GRPO、GSPO、Token-TIS、Seq-MIS 与标准 PG-IS，各算法曲线几乎重合——因为数值失配消除后问题退化为近乎同策略优化，复杂的离策略修正变得多余。
- **训练-推理失配可作为崩溃预警信号**：在 BF16 下，所有最终崩溃的算法在崩溃前都出现失配持续扩大，同一份权重下两套引擎给出的 token 概率差 $\pi(\cdot|\theta')-\mu(\cdot|\theta')$ 甚至趋近 $\pm 1$；同时框架后端也有细微影响（DeepSpeed ZeRO 的 Oat 初始失配略小于 PyTorch FSDP 的 VeRL）。
- **FP16 打破了 BF16 下的偏差-方差两难**：BF16 中低方差但有偏的方法（GRPO、Token-TIS、GSPO）前期冲得快但必然崩溃，低偏但高方差的方法（Seq-MIS）稳得住却慢且有上限；FP16 同时压低了失配偏差与重要性采样方差，直接化解了这一权衡。

## 亮点与洞察
- **大道至简的根因定位**：没有顺着“给 GRPO 打更复杂的数学补丁”内卷，而是回到 IEEE 754 浮点位分配的第一性原理，发现 RL 微调并不需要 BF16 的超大动态范围，真正稀缺的是尾数精度。只需改动几行配置就能同时干掉 25% 额外前向开销和部署差距，性价比极高。
- **精准隔离变量的诊断方法论**：先用离线同权重评测证明 FP16 推理本身不涨点，再构造 1,460 题“可完美化数据集”把算法可靠性测试变成可证伪的 95% 门槛实验，并在 VeRL 与 Oat 双框架、MoE/LoRA/14B/Llama 系基座上交叉验证，论证链条非常扎实。
- **可迁移的工程直觉**：这一洞察不仅适用于文本数学推理 RL，同样可直接迁移到多模态 VLM 强化学习、长上下文 Agent 多轮轨迹 RL 以及 MoE 路由敏感型后训练中——凡是“自回归长序列采样 + 异构训练推理引擎”的范式，都应优先审视 BF16 尾数舍入误差而非盲目调参或加 KL 惩罚。

## 局限与展望
- **超大规模模型下的溢出风险**：作者坦承 FP16 仅 5 位指数的动态范围在超大规模模型（如数百 B 参数）或极端激活值架构上可能面临溢出与损失缩放调优挑战，尽管大规模 FP8 训练的工程经验表明这类数值问题可解，但仍需更大规模实证。
- **定量指标以曲线为主且缺少跨任务验证**：论文大量核心对比（包括 MoE、LoRA、14B、OctoThinker 及精度的详细消融）以训练/验证曲线图呈现，正文给出的精确最终数值表较少；此外所有实验均围绕数学推理任务展开，在代码生成、开放式对话对齐（RLHF）或多轮工具调用场景下的表现仍有待检验。
- **与低比特量化推理（如 FP8）的协同问题**：工业界为了极致吞吐正加速推进 FP8 rollout，如何在 FP8/FP16 混合精度下兼顾高吞吐与低训练-推理失配，是一个极具实用价值的后续方向。
- **文本小瑕疵**：正文 5.3 节与附录表 3 写明大稠密模型使用 `Qwen3-14B-Base`，但附录 A.2 正文一处误写为 `Qwen2.5-14B-Base`（⚠️ 以原文为准）。

## 相关工作与启发
- **vs Token-level TIS（Yao et al., 2025）**：他们在 GRPO 上引入 token 级截断重要性采样以缓解离策略失配，本文直接从浮点精度根除失配；前者仍因梯度有偏而崩溃且多花约 25% 前向算力，后者更稳、更快且无部署差距。
- **vs Sequence-level MIS（Liu et al., 2025a）**：他们用序列级掩码重要性采样获得了 BF16 下的无偏稳定训练，但付出高方差慢收敛与 34% vs 39%（AIME 2024）的部署差距代价；本文通过 FP16 同时压低偏差与方差，在速度与上限上全面领先。
- **vs 工程对齐与确定性推理（Team et al., 2025a; He, 2025）**：前者手动对齐双端内核但缺乏通用性，后者牺牲大量吞吐实现推理确定性却未直接消除训练-推理差异；本文方案仅依赖框架原生 FP16 与动态损失缩放，具备极强的即插即用通用性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 跳出算法补丁惯性，直指 BF16 尾数精度这一被行业忽视的底层根因，洞察犀利且反直觉。
- 实验充分度: ⭐⭐⭐⭐☆ 横跨双框架、多算法、MoE、LoRA、14B 稠密模型与 Llama 系基座，但部分实验缺精确汇总表且局限于数学推理。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰流畅，从浮点位宽到离线诊断再到健全性测试层层递进，极易复现与落地。
- 价值: ⭐⭐⭐⭐⭐ 几行配置即可解决大模型 RL 微调最棘手的崩溃与部署差距痛点，对学术界与工业界均有极高即时实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Rethinking GFlowNet Training: Negative Reinforce Dynamics](rethinking_gflownet_training_negative_reinforce_dynamics.md)
- [\[ICML 2026\] Safe Reinforcement Learning with Preference-Based Constraint Inference](../../ICML2026/reinforcement_learning/safe_reinforcement_learning_with_preference-based_constraint_inference.md)
- [\[ICLR 2026\] Optimistic Task Inference for Behavior Foundation Models](../../ICLR2026/reinforcement_learning/optimistic_task_inference_behavior_models.md)
- [\[ICLR 2026\] Learning Human Habits with Rule-Guided Active Inference](../../ICLR2026/reinforcement_learning/learning_human_habits_with_rule-guided_active_inference.md)
- [\[NeurIPS 2025\] ALINE: Joint Amortization for Bayesian Inference and Active Data Acquisition](../../NeurIPS2025/reinforcement_learning/aline_joint_amortization_for_bayesian_inference_and_active_data_acquisition.md)

</div>

<!-- RELATED:END -->
