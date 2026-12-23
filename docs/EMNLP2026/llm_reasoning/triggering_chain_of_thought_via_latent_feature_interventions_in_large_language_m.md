---
title: >-
  [Paper Note] Triggering Chain-of-Thought via Latent Feature Interventions in Large Language Models
description: >-
  [EMNLP 2026][llm_reasoning][Sparse Autoencoder] 通过稀疏自编码器定位大模型中关联推理行为的稀疏潜特征，仅在首个生成步进行残差特征干预，即可在直接提示下激发连贯多步思维链并取得逼近CoT的准确率。
tags:
  - EMNLP 2026
  - llm_reasoning
  - Sparse Autoencoder
  - Chain-of-Thought
  - Activation Steering
date: 2026-11-08
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/triggering_chain_of_thought_via_latent_feature_interventions_in_large_language_m/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/triggering_chain_of_thought_via_latent_feature_interventions_in_large_language_m/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Triggering Chain-of-Thought via Latent Feature Interventions in Large Language Models

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.102/)  
**代码**: [https://github.com/Zhenghao-He/LatentCoT](https://github.com/Zhenghao-He/LatentCoT)  
**领域**: LLM 推理  
**关键词**: 思维链激发、稀疏自编码器、激活导向、潜特征干预、因果验证  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/triggering_chain_of_thought_via_latent_feature_interventions_in_large_language_m/](https://papernotes.org/EMNLP2026/llm_reasoning/triggering_chain_of_thought_via_latent_feature_interventions_in_large_language_m/)  

## 一句话总结
本文利用稀疏自编码器（SAE）从大语言模型中解耦出驱动思维链的核心潜特征，仅在第一个解码步对极少数推理特征实施规范化残差注入，即可在无需显式 CoT 提示词（甚至包含抑制思考指令）的情况下激发出紧凑高效的完整多步推理链。

## 研究背景与动机
思维链（Chain-of-Thought, CoT）提示已成为提升大语言模型复杂多步推理的标准范式，在数学运算、符号逻辑及常识推导等任务上取得了公认的性能跃升。然而，社区对 CoT 究竟如何从内部激发推理行为的底层机理依然缺乏清晰解释：显式生成逐步推导的文本，究竟是模型完成多步推理不可替代的必要计算载体，抑或仅仅是激活模型内部潜在推理能力的一种外部表层触发器？

若推理本质上对应于模型内部的一种特定计算状态，那么理论上完全可以通过非文本提示的内部表示干预来激活该状态。此前基于表示工程的对比激活加法（如 ActAdd、CAA）尝试通过计算 CoT 与直接提示（Direct Prompt）的均值隐状态差向量来引导模型，但这种稠密方向不可避免地将核心推理信号与提示词句式、标点风格、输出冗长程度等表面格式假象深度纠缠在一起，导致跨任务泛化能力极差，甚至在遇到带格式控制符（如 `<no_think>`）的模型时彻底失效。

为了打破这种表层伪特征的缠绕，本文将视角转向基于稀疏自编码器（SAE）的字典学习与可解释性干预。**核心 idea：利用预训练 SAE 将模型深层激活分解为解耦的单义潜特征，通过对比 CoT 与直接提示筛选出因果关联推理模式的极少数关键潜特征，仅在首个生成步向残差流注入特征调制，从而在直接提示下无缝触发高效紧凑的内部推理模式。**

## 方法详解

### 整体框架
本文提出了一个用于识别并干预大模型推理潜特征的两阶段框架：第一阶段为差分特征发现（Differential Feature Discovery），通过对比直接提示与 CoT 提示在相同输入下的首步 SAE 潜特征激活统计量，筛选出对推理提示最敏感的候选特征子集；第二阶段为基于因果验证的潜特征导向（Causal Validation via Latent Steering），通过在模型前向传播中执行尺度规范化的预激活加法与无偏残差注入，在单特征干预粒度下验证其因果效应，并锁定制胜特征。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["直接提示输入<br/>p_dir 与问题 x"] --> B["差分特征发现<br/>对比 CoT 与 Direct 激活分布筛选 Top-K 特征"]
    B --> C["规范化残差注入<br/>首步预激活调制并经解码器映射回隐藏流"]
    C --> D["首步推理触发<br/>改变初始 token 分布并切换至推理模式"]
    D --> E["输出生成<br/>输出紧凑多步思维链与最终答案"]
```

### 关键设计

**1. 基于 SAE 的提示敏感差分特征发现：解耦推理潜信号与提示格式表象**
直接使用两类提示在 Transformer 隐藏层激活向量的平均差值（Dense Direction）往往充斥着句式长短与措辞噪声。为了提取纯粹的推理计算信号，本文引入在模型对应层预训练好的稀疏自编码器，将隐藏激活 $h_{l,t}^{(p)}$ 映射为高维稀疏潜特征 $z_{l,t}^{(p)} = \phi(W_{enc} h_{l,t}^{(p)} + b_{enc})$。针对数据集 $\mathcal{D}$ 中的每道题目，分别在直接提示 $p_{dir}$ 与思维链提示 $p_{CoT}$ 下提取第一个解码步（$t=1$）的潜特征表示，并计算各特征维度 $k$ 的经验均值差：
$$\Delta z_k = \mu_k(p_{CoT}) - \mu_k(p_{dir}) = \frac{1}{|\mathcal{D}|}\sum_{x \in \mathcal{D}} \tilde{z}_k(x; p_{CoT}) - \frac{1}{|\mathcal{D}|}\sum_{x \in \mathcal{D}} \tilde{z}_k(x; p_{dir})$$
通过选取绝对差值最大的前 $K$ 个维度构成候选特征集合 $S_K = \arg\max_{S \subseteq \{1,\dots,m\}, |S|=K} \sum_{k \in S} |\Delta z_k|$。该过程完全无监督，无需训练任何分类探针，仅依赖稀疏基底自身的单义性来滤除与逐步推理无关的上下文假象。

**2. 规范化预激活干预与残差注入：无重构偏差的单步激活触发**
获得候选特征后，干预阶段直接操纵 SAE 编码器的预激活值（pre-activation）$a_{l,t,k}(x)$。采用加性干预而非乘性放大，从而确保即便该特征在直接提示下初始未被激活（处于失活状态），也能被外部有效点燃：
$$\tilde{a}_{l,t,k}^{steer}(x; S) = \begin{cases} a_{l,t,k}(x) + \alpha \cdot \mathbb{E}[|a_{l,t,k}(x)|], & k \in S \\ a_{l,t,k}(x), & k \notin S \end{cases}$$
其中 $\alpha$ 为控制干预强度的标量系数，乘以该特征激活尺度的经验期望 $\mathbb{E}[|a_{l,t,k}(x)|]$，保证了干预幅度在不同模型与特征尺度间的严格归一化。此外，由于 SAE 存在不可避免的重构误差，若直接将重构向量 $\hat{h}^{steer} = W_{dec}\tilde{z}^{steer} + b_{dec}$ 替换原有激活，会引入有害的重构偏置。本文设计了精巧的残差修正注入方案：
$$\tilde{h}_{l,t}(x) = h_{l,t}(x) + \left(\hat{h}_{l,t}^{steer}(x) - \hat{h}_{l,t}(x)\right)$$
其中 $\hat{h}_{l,t}(x) = \text{Dec}(\phi(a_{l,t}(x)))$ 为原始激活的自重构结果。这种差分残差注入保证了干预高度局域化，只将特征被激活带来的增量变化传递给主干网络，最大限度保留了模型原有的语言建模能力。

**3. 首步介入与单特征触发范式：早发式推理模式引导**
作者通过时序激活分析发现，与推理相关的潜特征在解码初期（首 1-5 步）达到峰值，随后迅速衰减。因此，干预操作被严格限制在第 1 个生成步（$t=1$）的中后层位置，后续自回归解码步骤完全保持冻结与自由生成。实验表明，仅对单个最优特征（例如 LLaMA-3.1-8B-Instruct 的 #8629 特征，或 LLaMA-3.3-70B-Instruct 的 #13709 特征）在首步施加干预，就足以将模型的首 token 采样概率分布从直接答案类的符号（如数字、“$”）强行扭转为推理引导词（如“Let”），驱动注意力与隐藏状态整体切入推理动力学轨迹。

### 训练策略与干预参数
所有评测模型均在冻结参数的纯推理模式下运行。对于 LLaMA-3 系列（8B、70B）与 Gemma-3 系列（4B、12B），直接采用开源预训练的 SAE 权重（Goodfire 与 Gemma Scope 2）；对于 Qwen3 系列（0.6B、4B），使用 SmolLM2-135M-10B 语料库及 `sparsify` 库训练了 Top-K 稀疏度的独立 SAE（Qwen3-4B 维度 26,624，Top-K=192）。干预参数固定如下：LLaMA-3.1-8B 选择第 19 层单一特征 #8629（$\alpha=15$）；LLaMA-3.3-70B 选择第 50 层单一特征 #13709（$\alpha=20$）；Qwen3-4B 选择第 29 层的 5 个特征组合（$\alpha=70$）；Gemma-3-12B 选择第 31 层 10 个特征（$\alpha=25$）。

## 实验关键数据

### 主实验
实验覆盖 3 个模型家族的 6 个模型（0.6B 到 70B），在数学推理（GSM8K）、科学问答（GPQA Diamond）和符号逻辑（BBH logical deduction）三个基准上与直接生成、标准 CoT 提示展开全面对照。

| 模型 | 推理策略 | GSM8K 准确率 (%) (↑) | GSM8K 长度 (#Tok) (↓) | GPQA 准确率 (%) (↑) | BBH 准确率 (%) (↑) |
|---|---|---|---|---|---|
| LLaMA-3.1-8B-Instruct | Direct | 24.5 | 17±34 | 28.7 | 50.8 |
| LLaMA-3.1-8B-Instruct | Steered Direct | **73.3** | **83±53** | 28.2 | **61.6** |
| LLaMA-3.1-8B-Instruct | CoT | 79.3 | 234±70 | 20.7 | 77.2 |
| LLaMA-3.1-8B-Instruct | Steered CoT | 84.1 | 227±68 | 22.2 | 78.4 |
| LLaMA-3.3-70B-Instruct | Direct | 46.7 | 12±22 | 41.9 | 94.0 |
| LLaMA-3.3-70B-Instruct | Steered Direct | **88.8** | **53±30** | **44.9** | **93.6** |
| LLaMA-3.3-70B-Instruct | CoT | 96.1 | 268±63 | 19.7 | 100.0 |
| LLaMA-3.3-70B-Instruct | Steered CoT | 96.5 | 257±66 | 18.6 | 100.0 |
| Qwen3-4B | Direct | 34.5 | 32±25 | 32.8 | 83.2 |
| Qwen3-4B | Steered Direct | **60.0** | **141±127** | 27.7 | **88.4** |
| Qwen3-4B | CoT | 61.1 | 421±101 | 18.8 | 98.8 |
| Qwen3-4B | Steered CoT | 62.5 | 422±101 | 19.2 | 97.6 |
| Gemma-3-12B-Instruct | Direct | 18.2 | 5±2 | 32.3 | 86.4 |
| Gemma-3-12B-Instruct | Steered Direct | **70.9** | **101±98** | **33.3** | **95.6** |
| Gemma-3-12B-Instruct | CoT | 92.7 | 181±75 | 24.4 | 95.2 |
| Gemma-3-12B-Instruct | Steered CoT | 92.8 | 168±71 | 22.2 | 96.8 |

### 消融实验
为了验证稀疏解耦相比传统表示工程（稠密差向量导向）的必要性，以及确证所选特征与推理行为之间的刚性因果关系，论文开展了稠密方向对比与特征抑制实验。

**稠密表示导向与稀疏 SAE 特征导向对比（直接提示下）**：

| 模型 | 策略配置 | GSM8K 准确率 (%) | GSM8K Token 长度 | BBH 准确率 (%) | BBH Token 长度 |
|---|---|---|---|---|---|
| LLaMA-3.1-8B-Instruct | Direct (无干预) | 24.5 | 17±34 | 50.8 | 3±0 |
| LLaMA-3.1-8B-Instruct | Dense Steering | 68.4 | 88±65 | 56.0 | 3±0 |
| LLaMA-3.1-8B-Instruct | **SAE Feature Steering** | **73.3** | 83±53 | **61.6** | 53±29 |
| Qwen3-4B | Direct (无干预) | 34.5 | 32±25 | 83.2 | 13±2 |
| Qwen3-4B | Dense Steering | 34.6 | 32±29 | 83.6 | 13±2 |
| Qwen3-4B | **SAE Feature Steering** | **60.0** | 141±127 | **88.4** | 74±138 |
| Gemma-3-4B-Instruct | Direct (无干预) | 8.4 | 6±17 | 59.6 | 5±0 |
| Gemma-3-4B-Instruct | Dense Steering | 16.2 | 46±118 | 59.6 | 5±0 |
| Gemma-3-4B-Instruct | **SAE Feature Steering** | **74.0** | 243±158 | **65.6** | 191±203 |

**CoT 提示下抑制 Top-25 推理特征的反向因果消融（Qwen3-4B）**：

| 评测基准 | 策略设置 | 准确率 (%) | 平均生成 Token 数 | 影响说明 |
|---|---|---|---|---|
| GSM8K | CoT 基准 | 61.1 | 421 | 正常多步思维链生成 |
| GSM8K | CoT + 特征抑制 (Suppression) | **12.1** | 479 | 暴跌 49.0%，但生成长度未崩塌（仍为长文本） |
| BBH | CoT 基准 | 98.8 | 458 | 正常符号逻辑推导 |
| BBH | CoT + 特征抑制 (Suppression) | **62.8** | 401 | 大幅下降 36.0%，维持逻辑长篇推导能力退化 |
| GPQA | CoT 基准 | 18.8 | 510 | 检索密集任务，CoT 增益原本有限 |
| GPQA | CoT + 特征抑制 (Suppression) | 21.7 | 476 | 微幅上升，证实该任务不依赖多步数学推导链 |

### 关键发现
- **稀疏解耦击败稠密向量**：SAE 稀疏特征干预在所有模型上全面超越稠密激活加法。在 Qwen3 包含 `<no_think>` 显式抑制标签时，稠密方向几乎完全失效（GSM8K 从 34.5% 微升到 34.6%），而 SAE 特征干预依然能穿透表面格式限制飙升至 60.0%。
- **特征具有真正因果性而非伴随表象**：抑制这些特征后，模型的 CoT 准确率断崖式下跌（GSM8K 由 61.1% 降至 12.1%），但输出长度并没有缩短（479 vs 421 tokens）。这证明模型并不是退化成了短答案，而是输出了解释性长文本却丧失了正确推导能力，反驳了“长生成就等于有效推理”的表面假设。
- **与输出冗长和格式词严格解耦**：使用伪 CoT 提示（要求模型插入“First”、“Next”、“Therefore”但不要做任何计算），目标特征的激活量甚至低于直接提示；而在“Think carefully”、“Explain how”等不同提示下该特征均高度激活，说明它表征的是内部推导行为而非特定词汇。
- **指示“推理模式”而非“答案正确性”**：点二列相关性分析显示，特征激活强度强力区分 CoT 与 Direct 模式（$r=0.14, p=0.006$），但在固定模式内部与答案正确与否毫无相关性（CoT 内 $r=-0.02, p=0.80$）。这说明干预扮演的是打开推理计算大门的“总闸开关”，而非直接给模型注入正确答案。

## 亮点与洞察
- **极简干预撬动全局行为**：仅需在解码首步向单一潜特征（如 LLaMA-70B 的 #13709）施加一次标量偏移，即可改变整个后续数百步的生成分布，以仅占 CoT 20% 的 Token 开销达成相近精度。
- **残差修正化解 SAE 重构缺陷**：直接将解耦自编码器的输出投回主干容易损坏自回归流，本文设计的 $\hat{h}^{steer} - \hat{h}$ 差分注入为基于字典学习的表示干预提供了优雅范式。
- **跨任务可迁移的推理启动器**：从 GSM8K 纯数学题中抽取的推理特征能够成功迁移至 BBH 符号逻辑推理任务；从科学问答 GPQA 抽取的特征虽不能提升 GPQA 自身，却能在 GSM8K 和 BBH 上带来显著提升，揭示了跨模态认知任务共享通用底层推导触发器的机制。

## 局限与展望
- **特征未实现完全解耦**：作者明确指出当前的 SAE 只是部分解耦了内部计算与表面语言化表述，并不能证明该特征即为推理机制的孤立全部。
- **不适用于知识检索密集型任务**：在依赖复杂领域事实而非多步逻辑推导的 GPQA 上，无论 CoT 提示还是潜特征导向均难以奏效，甚至强行引导会导致模型拒绝推理。
- **未来方向**：可进一步探索在连续“软思考”（Soft-thought）中结合强化学习自适应调控特征干预强度，实现动态推理预算分配。

## 相关工作与启发
- **vs ActAdd / CAA (Rimsky et al., 2024; Turner et al., 2024)**：以往对比激活加法直接在全维度残差流做向量差分，极易吸纳 prompt 措辞与字数长度等虚假关联；本文通过 SAE 稀疏基底筛选单义维度，泛化性与抗干扰能力更强。
- **vs 隐式思维链 (Implicit CoT, Deng et al., 2023; SoftCoT, Xu et al., 2025)**：隐式 CoT 通常需要专门知识蒸馏或端到端微调软思考 token；本文方法完全在冻结的通用大模型上零样本后验干预，无需任何重训即可验证推理的内在可触发性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从稀疏自编码器角度系统证明思维链可由单个潜特征因果触发，打破了对文本 CoT 的固有认知。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 大模型、3 个主流基准、稠密对比、双向因果消融（导向与抑制）及伪 CoT 措辞控制实验。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑层层推进，从现象发现到因果验证闭环完整，概念图示与机制解释清晰明了。
- 价值: ⭐⭐⭐⭐⭐ 为大模型内部机制可解释性与测试时计算（test-time compute）高效推理提供了极具前景的非侵入式路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Are Reasoning LLMs Robust to Interventions on Their Chain-of-Thought?](../../ICLR2026/llm_reasoning/are_reasoning_llms_robust_to_interventions_on_their_chain-of-thought.md)

</div>

<!-- RELATED:END -->
