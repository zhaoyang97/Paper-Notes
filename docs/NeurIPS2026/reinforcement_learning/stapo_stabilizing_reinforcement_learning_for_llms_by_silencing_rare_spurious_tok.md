---
title: >-
  [论文解读] STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing Rare Spurious Tokens
description: >-
  [NeurIPS 2026][强化学习][大语言模型推理] 针对大语言模型强化学习推理训练后期的熵失控与性能崩塌，STAPO 揭示了约 0.01% 的罕见非因果“伪标记”（spurious tokens）凭借全序列奖励放大梯度的根本原因，提出静默伪标记（S2T）机制自适应屏蔽低概率低熵标记更新，在 Qwen 1.7B 到 14B 模型上实现优异的熵稳定性并显著提升数学推理准确率。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "大语言模型推理"
  - "强化学习稳定性"
  - "伪标记抑制"
  - "策略熵崩塌"
  - "组相对策略优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing Rare Spurious Tokens

**会议**: NeurIPS 2026  
**arXiv**: [2602.15620](https://arxiv.org/abs/2602.15620)  
**OpenReview**: [https://openreview.net/forum?id=xnL7HqJSHm](https://openreview.net/forum?id=xnL7HqJSHm)  
**代码**: [https://github.com/didi/STAPO](https://github.com/didi/STAPO)  
**领域**: 强化学习  
**关键词**: 大语言模型推理, 强化学习稳定性, 伪标记抑制, 策略熵崩塌, 组相对策略优化  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/](https://papernotes.org/NeurIPS2026/reinforcement_learning/stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/)  

## 一句话总结
针对大语言模型强化学习推理训练后期的熵失控与性能崩塌，STAPO 揭示了约 0.01% 的罕见非因果“伪标记”（spurious tokens）凭借全序列奖励放大梯度的根本原因，提出静默伪标记（S2T）机制自适应屏蔽低概率低熵标记更新，在 Qwen 1.7B 到 14B 模型上实现优异的熵稳定性并显著提升数学推理准确率。

## 研究背景与动机
在大语言模型（LLM）的复杂数学与代码推理训练中，基于强化学习（RL）直接面向最终结果正确性进行端到端优化（如 RLVR、GRPO）已成为激发长程链式思考（CoT）与自省能力的核心手段。然而，这类强化学习微调在实际训练中经常遭遇后期性能急剧滑坡与崩溃现象：模型要么过早发生策略熵崩塌（entropy collapse）导致过早收敛并失去探索能力，要么在 DAPO、SAPO 和 20-Entropy 等激进探索策略下引发熵爆炸，致使长推理轨迹退化为浅层、死循环、语法紊乱或无意义的重复乱码输出。

造成这种优化不稳定的根本矛盾在于粗粒度信用分配与词级多样性之间的失配。现有以结果正确性验证为导向的强化学习方法给整条序列分配均一的奖励值；只要最终答案正确，生成轨迹中所有中间标记（token）都会继承相同的正向优势估计。在这些正确解答中，往往混杂着少量不合理的中间词（如语法倒置、错别字、与最终答案碰巧吻合的计算幻觉或无效排版符），它们不仅对最终正确推理毫无贡献，反而在预训练语言模型中属于低先验概率词。由于策略梯度范数与词先验概率成反比，这些罕见标记在继承全序列正优势时被赋予不成比例的巨大梯度更新，从而强烈扰乱优化轨迹并诱发灾难性熵增长。

现有的稳定化手段多从全局视角切入，例如加入全局熵正则项、优势重加权或对所有低概率词进行一刀切屏蔽。然而，实验证明直接粗暴地掩盖所有低概率词（如 JustRL-FullMask）会扼杀模型有价值的探索分叉，诱发彻底的策略熵衰竭；而全局正则又难以甄别个体标记的异构角色。**核心 idea：将低概率标记依据局部生成状态的熵值细分为“正向探索标记”与“破坏性伪标记”，提出静默伪标记（S2T）机制仅屏蔽低概率且处于低熵确定性状态的罕见无意义标记（约占全序列 0.01%），在保留探索能力的同时切断梯度震荡源，从微观词级根治强化学习训练崩塌。**

## 方法详解

### 整体框架
STAPO（Spurious-Token-Aware Policy Optimization，伪标记感知策略优化）构建在无值函数网络的组相对策略优化（GRPO / DAPO）框架之上。对每个输入提示词，策略模型采样一组候选输出序列，由规则验证器和轻量评估模型赋予稀疏结果奖励并计算组内标准化优势值。随后，模型在反向传播计算逐词策略梯度前，通过引入词级二元掩码 $\mathbb{I}^{\mathrm{S2T}}_{i,t}$ 精确判定并置零伪标记的梯度贡献，并在微批次损失归一化中动态剔除这些被屏蔽的标记。

方法的整体工作流与核心模块数据流如下所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入数学提示词 x<br/>采样组输出序列 {y_1, ..., y_G}"] --> B["结果检验与优势估计<br/>计算组内标准化优势 A_hat_i"]
    B --> C["词级状态统计计算<br/>提取预测概率 p_i,t 与分布熵 h_i,t"]
    C --> D["S2T 伪标记甄别机制<br/>正优势 + 低概率 + 分布动态分位数低熵判定"]
    D --> E["动态归一化自适应掩码优化<br/>置零伪标记损失并重新统计有效标记基数"]
    E --> F["稳定更新策略网络 π_θ<br/>抑制梯度爆炸并保持高分位数探索熵"]
```

### 关键设计

**1. 伪标记微观机理与梯度范数理论界：阐明破坏性更新的根源**
在基于稀疏结果验证奖励的序列强化学习中，并非所有低概率词都属于探索。论文通过数学推导建立了策略梯度对 Logit 向量的平方 $\ell_2$ 范数与当前预测概率 $\pi_{\theta}(y_{i,t})$ 以及分布香农熵 $\mathcal{H}(\pi_{\theta})$ 的严格理论界：
$$|w_{i,t}|^{2}\Bigl(1-2\pi_{\theta}(y_{i,t})+e^{-\mathcal{H}(\pi_{\theta})}\Bigr) \leq \|\nabla_{\bm{a}_{i,t}}\mathcal{J}\|^{2} \leq |w_{i,t}|^{2}\Bigl(2-2\pi_{\theta}(y_{i,t})-C_{V}\mathcal{H}(\pi_{\theta})^{2}\Bigr)$$
其中 $C_{V}=\frac{|\mathcal{V}|-1}{|\mathcal{V}|(\ln|\mathcal{V}|)^{2}}$。该理论界揭示出一个关键规律：当目标标记的采样概率极低且所在位置分布熵也很低时，其对应的 Logit 梯度范数达到峰值。物理意义在于，在低熵状态下，模型本已有高度确信、先验合理的主候选词；此时若因随机采样掷中了极低概率词，纯属偶然扰动。如果整个序列碰巧答对，全序列正优势会将巨大的放大权重 $w_{i,t}$ 强加给该低概率词，使其梯度范数急剧膨胀，进而驱动语言模型偏离预训练的合法语义流。

**2. S2T 静默伪标记甄别机制：自适应剥离伪标记并保留探索标记**
为避免粗暴掩盖所有低概率词导致有效探索信号丢失，论文设计了双轴四象限分类准则，将低概率词解耦为处于高熵环境的“探索标记”（如证明步骤转换词 Let, Wait, So）与处于低熵环境的“伪标记”（如手误符号、排版残留、局部算术幻觉）。S2T 机制定义二元过滤掩码：
$$\mathbb{I}^{\mathrm{S2T}}_{i,t}=\begin{cases}0,&\text{若 } \hat{A}_{i}>0 \land \pi_{\theta}(y_{i,t}\mid\bm{x},\bm{y}_{i,<t}) < \tau_{p} \land \mathcal{H}(\pi_{\theta}(\cdot\mid\bm{x},\bm{y}_{i,<t})) < \tau_{h}^{(q)},\\ 1,&\text{其他}\end{cases}$$
其中概率门限固定为绝对稀疏阈值 $\tau_{p}=0.002$；熵阈值 $\tau_{h}^{(q)}$ 并非静态人工指定，而是在每个训练 mini-batch 内部，对所有处于正确响应且满足低概率的候选词动态计算其香农熵的第 $q$ 百分位数（默认设为 $q=75\%$）。该机制自动静默处于破坏性区间的后 $q$ 比例标记，而保留前 $1-q$ 比例处于高不确定性分支的高熵探索词。

**3. 动态归一化伪标记感知目标函数：保障梯度期望无偏**
在将二元掩码整合入非对称裁剪（Clip-Higher）的组优化目标时，如果简单地将对应词损失置零而不调整分母归一化项，会系统性低估批次梯度的真实有效尺度。STAPO 将目标函数定义为：
$$\mathcal{J}_{\mathrm{STAPO}}(\theta)=\mathbb{E}_{\bm{x}\sim\mathcal{D},\{\bm{y}_{i}\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}}\left[\frac{1}{\sum_{i=1}^{G}\sum_{t=1}^{|\bm{y}_{i}|}\mathbb{I}^{\mathrm{S2T}}_{i,t}}\sum_{i=1}^{G}\sum_{t=1}^{|\bm{y}_{i}|}\mathbb{I}^{\mathrm{S2T}}_{i,t}\cdot\min\left(\rho_{i,t}(\theta)\hat{A}_{i},\,\mathrm{clip}(\rho_{i,t}(\theta),1-\epsilon_{\mathrm{low}},1+\epsilon_{\mathrm{high}})\hat{A}_{i}\right)\right]$$
该设计使反向传播损失精确在合法有效标记集合上重新均摊，既彻底剔除了低概率低熵伪标记对策略参数的误导性大幅更新，又防止了有效标记因样本被截断而发生梯度衰减。

### 损失函数 / 训练策略
训练过程不采用额外的价值网络 Critic 与显式 KL 散度惩罚，完全依赖组内标准化优势与非对称裁剪比例 $[1-\epsilon_{\mathrm{low}}, 1+\epsilon_{\mathrm{high}}]=[0.8, 1.28]$ 限制策略偏离。优化器使用 AdamW，设置恒定学习率 $1\times 10^{-6}$，梯度全局裁剪阈值 1.0，学习率预热 10 步。采样环境采用 vLLM 推理后端，每题生成 $G=8$ 条轨迹，最大生成长度达 15k tokens，在 DAPO-MATH-17K 上以全局批大小 256 进行分布式训练。

## 实验关键数据

### 主实验
在六大数学推理评测集（AIME24、AIME25、AMC23、MATH500、Minerva、OlympiadBench）上对 Qwen 1.7B、8B 和 14B Base 模型进行全量强化学习训练评估。评测采用对齐训练配置（$\rho_{\mathrm{T}}=1.0, \text{top-}p=1.0$）与标准贪婪受限配置（$\rho_{\mathrm{T}}=0.7, \text{top-}p=0.9$）：

| 骨干模型与算法 | AIME24 | AIME25 | AMC23 | MATH500 | Minerva | Olympiad | 六项平均 (1.0/1.0) | 六项平均 (0.7/0.9) |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-1.7B** | | | | | | | | |
| GRPO | 7.60 (10.42) | 3.33 (3.33) | 37.81 (39.84) | 65.90 (66.40) | 33.73 (34.83) | 31.16 (31.42) | 29.92 | 31.04 |
| 20-Entropy | 11.98 (17.40) | 6.67 (11.67) | 42.66 (47.58) | 63.70 (64.90) | 21.23 (24.45) | 31.34 (32.31) | 29.60 | 33.05 |
| JustRL | 9.17 (15.73) | 6.67 (9.28) | 43.20 (48.28) | 66.25 (70.10) | 30.61 (32.08) | 30.71 (32.90) | 31.10 | 34.73 |
| **STAPO (本文)** | **18.44** (19.27) | **10.00** (13.33) | **54.22** (53.12) | **73.10** (71.80) | 28.40 (26.10) | **36.94** (36.80) | **36.85** | **36.74** |
| **Qwen3-8B** | | | | | | | | |
| GRPO | 31.25 (32.50) | 24.69 (24.17) | 75.23 (74.14) | 88.90 (88.85) | 55.88 (53.58) | 61.50 (58.34) | 56.24 | 55.26 |
| 20-Entropy | 31.25 (36.15) | 27.50 (27.39) | 79.92 (80.00) | 89.85 (89.85) | 54.78 (54.23) | 62.50 (60.39) | 57.63 | 58.00 |
| JustRL | 25.21 (35.83) | 21.98 (26.04) | 73.52 (81.48) | 84.90 (87.55) | 47.33 (51.03) | 51.26 (56.57) | 50.70 | 56.42 |
| **STAPO (本文)** | **38.33** (41.04) | **33.33** (29.37) | **83.12** (80.23) | **90.95** (91.40) | **56.80** (55.70) | **63.20** (63.32) | **60.96** | **60.18** |
| **Qwen3-14B** | | | | | | | | |
| GRPO | 41.04 (42.40) | 35.00 (26.67) | 80.08 (82.81) | 91.60 (91.00) | 57.35 (56.89) | 63.87 (63.39) | 61.49 | 60.53 |
| 20-Entropy | 42.08 (48.96) | 34.06 (39.48) | 84.45 (87.73) | 91.65 (92.30) | 51.10 (54.78) | 61.30 (63.95) | 60.77 | 64.53 |
| JustRL | 34.48 (50.83) | 18.33 (38.33) | 76.41 (89.06) | 89.10 (93.30) | 54.60 (59.93) | 61.54 (68.81) | 55.74 | 66.71 |
| **STAPO (本文)** | **51.04** (52.81) | **41.67** (41.15) | **89.63** (90.78) | **93.60** (93.70) | **59.74** (59.38) | **70.92** (68.95) | **67.76** | **67.80** |

### 消融实验
在 Qwen3-1.7B-Base 骨干网络上对低概率正优势标记的不同掩码策略及分位数超参敏感性进行系统对比：

| 掩码配置与策略 | AIME24 准确率 (%) | 策略熵动态趋势 | 机制说明 |
|---|---|---|---|
| **STAPO (低熵掩码, q=75%)** | **18.44** | 稳定且高分位可控 | 仅静默确定性状态下的偶发错误标记，完备保留探索信号 |
| 随机掩码 (Random Mask) | 12.10 | 缓慢衰减 | 不加区分地随机丢弃相同比例低概率标记，探索与稳定性受损 |
| 高熵掩码 (High-Entropy Mask) | 5.20 | 迅速下挫崩塌 | 误杀具有分支探索意义的启发式标记，破坏长程推理能力 |
| 全量掩码 (JustRL-FullMask) | 3.10 | 彻底归零崩塌 | 对所有低概率词一刀切置零，策略过早退化至局部最优 |
| 无掩码基线 (JustRL Default) | 9.17 | 后期严重熵爆炸 | 伪标记梯度放大导致训练后期生成重复胡言乱语 |

### 关键发现
- **屏蔽极少数标记即可换取全局稳定**：在整个 1.7B、8B 与 14B 模型的强化学习生命周期中，满足静默条件的伪标记比例始终稳定在 0.01% 以下（见原文图 6），但正是这不到万分之一的标记决定了策略梯度的稳定性。
- **高熵标记保留是推理能力的生命线**：高熵掩码与全量掩码实验证实，处于高不确定性分支处的低概率标记包含了数学证明中关键的自省与转向逻辑（如“Let”、“Wait”）；若强行抑制会导致严重的熵崩塌并丧失推理能力。
- **内生分布鲁棒性超越启发式采样技巧**：在非受限解码配置（$\rho_{\mathrm{T}}=1.0, \text{top-}p=1.0$）下，STAPO 相对强基线的性能领先优势更为突出（1.7B 提升 18.49%、14B 提升 10.20%），证明其模型分布本身收敛到了更干净平滑的状态，不再过度依赖贪婪截断等后处理推理技巧。

## 亮点与洞察
- **显微镜视角的强化学习诊断**：跳出了过往仅在序列级别引入 KL 正则或在批次级别调整优势权重的宏观调控模式，首次将注意力对准产生梯度冲击的微观词元，定点清除了强化学习过程中的“毒瘤标记”。
- **精妙的熵-概率双变量协同解耦**：发现单纯使用概率阈值无法区分“探索”与“噪音”，通过结合局部条件分布的香农熵动态分位数，精准锚定了偶发性低概率破坏项与探索性低概率分支项的边界。
- **即插即用且开销极低**：S2T 机制仅需在后向传播时做简单的概率与熵比较并生成布尔掩码，不需要额外的辅助网络前向或反向计算，能够零成本无缝集成进 GRPO、DAPO、GSPO 等现有主流 LLM 强化学习框架中。

## 局限与展望
- **当前仅覆盖正优势样本**：目前的 S2T 机制仅针对 $\hat{A}_i > 0$ 正奖励轨迹中的伪标记进行静默，尚未深入探索在负优势（失败）轨迹中错误标记的信度惩罚机制。
- **任务领域局限于数学形式化验证**：现有实验主要依托 DAPO-MATH-17K 及各类数学奥数评测集，对于长文本自由生成、代码调试或具身智能多轮交互等软反馈环境下的表现仍有待进一步拓展检验。
- **动态阈值设计的可自适应化**：当前概率阈值 $\tau_p=0.002$ 仍为固定常数，未来若能根据模型训练进度与词表动态漂移进行在线自适应学习，将有望进一步增强泛化性能。

## 相关工作与启发
- **vs GRPO / DAPO**: GRPO 和 DAPO 分别引入了组内标准化优势与非对称裁剪，但在训练后期均存在熵崩塌或爆炸的隐患。STAPO 直接继承并改进了其优化目标，通过动态剔除伪标记构建了当前更稳健的 RLVR 训练基础范式。
- **vs 20-Entropy**: 20-Entropy 强调高熵少数标记驱动有效强化学习并激进鼓励探索，但极易引发不可逆的晚期性能滑坡；STAPO 则更辩证地保留高熵探索标记、定向屏蔽低熵非因果标记，兼顾了探索广度与训练平稳性。
- **vs Low-Probability Regularization (Lp-Reg)**: Lp-Reg 仅依赖单一的标量概率阈值进行梯度衰减，无法区分处于高确定性状态下的采样错误与处于发散分支上的真正探索；STAPO 通过引入局部香农熵分位数实现了细粒度二元甄别。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示并严谨证明了全序列信用分配下极稀疏伪标记破坏强化的微观机制，概念清晰且见解深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 1.7B/8B/14B 三种规格骨干与六大权威奥数基准，微观梯度、词云分布与消融对比详尽完备。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严密规范，理论界分析与实证观察呼应紧凑，图表表现力与分类体系清晰明了。
- 价值: ⭐⭐⭐⭐⭐ 为开源大模型后训练阶段日益困扰业界的后期熵崩塌与胡言乱语提供了极具工程落地价值的高效解决方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Stabilizing Policy Optimization via Logits Convexity](https://papernotes.org/NeurIPS2026/reinforcement_learning/stabilizing_policy_optimization_via_logits_convexity/)
- [\[NeurIPS 2026\] Stochastic Matching Bandits with Rare Optimization Updates](https://papernotes.org/NeurIPS2026/reinforcement_learning/stochastic_matching_bandits_with_rare_optimization_updates/)
- [\[ICLR 2026\] Do Not Let Low-Probability Tokens Over-Dominate in RL for LLMs](../../ICLR2026/reinforcement_learning/do_not_let_low-probability_tokens_over-dominate_in_rl_for_llms.md)
- [\[ICLR 2026\] BAPO: Stabilizing Off-Policy Reinforcement Learning for LLMs via Balanced Policy Optimization with Adaptive Clipping](../../ICLR2026/reinforcement_learning/bapo_stabilizing_off-policy_reinforcement_learning_for_llms_via_balanced_policy_.md)
- [\[NeurIPS 2026\] Evolutionary System Prompt Learning for Reinforcement Learning in LLMs](evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms.md)

</div>

<!-- RELATED:END -->
