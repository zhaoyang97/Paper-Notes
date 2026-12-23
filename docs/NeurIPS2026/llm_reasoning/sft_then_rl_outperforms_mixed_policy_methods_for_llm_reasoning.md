---
title: >-
  [论文解读] SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning
description: >-
  [NeurIPS 2026][Reasoning][强化学习] 揭示了近年多篇 LLM 推理混合策略优化论文因底层分布式训练框架（DeepSpeed 优化器 CPU 卸载与 OpenRLHF 损失聚合）的隐式 Bug 导致 SFT 基线大幅虚低，证明经正确修复后的经典两阶段 SFT-then-RL 在数学推理任务上全面碾压所有现有混合策略方法，且仅需 50 步 RL 即可实现更高性能与更少算力消耗。
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "强化学习"
  - "监督微调"
  - "数学推理"
  - "混合策略优化"
  - "基准缺陷纠偏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning

**会议**: NeurIPS 2026  
**arXiv**: [2604.23747](https://arxiv.org/abs/2604.23747)  
**OpenReview**: [https://openreview.net/forum?id=pWkCETOQnA](https://openreview.net/forum?id=pWkCETOQnA)  
**代码**: [https://github.com/alek6kun/sft_then_rl](https://github.com/alek6kun/sft_then_rl)  
**领域**: LLM 推理  
**关键词**: 强化学习, 监督微调, 数学推理, 混合策略优化, 基准缺陷纠偏  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/](https://papernotes.org/NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/)  

## 一句话总结
揭示了近年多篇 LLM 推理混合策略优化论文因底层分布式训练框架（DeepSpeed 优化器 CPU 卸载与 OpenRLHF 损失聚合）的隐式 Bug 导致 SFT 基线大幅虚低，证明经正确修复后的经典两阶段 SFT-then-RL 在数学推理任务上全面碾压所有现有混合策略方法，且仅需 50 步 RL 即可实现更高性能与更少算力消耗。

## 研究背景与动机
在大语言模型复杂数学与科学推理的后训练中，自 OpenAI o1 以及 DeepSeek-R1 开创以来，先利用高质量专家思维链进行监督微调（SFT）注入领域知识与输出格式，再通过可验证奖励强化学习（RLVR）引导探索更优推理策略的两阶段「SFT-then-RL」流水线，已成为业界公认的标准范式。然而，学术界近期涌现出大量探索「混合策略优化」（Mixed-Policy Optimization）的方法，如 LUFFY、ReLIFT、SRFT、Prefix-RFT 以及 HPT 等。这些方法普遍认为两阶段模式存在固有割裂：在极困难问题上纯 On-Policy RL 面临极其稀疏的奖励信号，而单纯 SFT 又容易引发记忆过拟合而缺乏自主探索能力，因此主张将 SFT 演示与 RL 采样进行动态交织、混合加权或前缀引导，并在论文中宣称其效果显著超越了标准的 SFT 与 SFT-then-RL 基线。

然而，这种对传统范式的颠覆建立在脆弱且存在系统性偏差的实验对比之上。通过深入追踪主流开源训练框架的底层实现，可以发现被广泛引用的基准实验普遍依赖了存在严重系统缺陷的 SFT 实现，尤其是 DeepSpeed ZeRO-2 在 CPU 卸载优化器模式下的梯度丢失缺陷，以及分布式数据并行环境下的非等权损失聚合 Bug。这两项隐式 Bug 导致此前文献中的 SFT 与 SFT-then-RL 基线性能被严重人为压缩，从而制造出混合策略显著优越的实验假象。

面对这一系统性误区，本文旨在通过跨框架严格审计与端到端复现，正本清源地厘清 SFT 与 RL 的协同机制。**核心 idea：彻底修复分布式训练框架中导致中间微批次梯度丢失与批次损失失真的底层缺陷，证明在公平准确的基线条件下，先通过 SFT 扎实构建高奖励探索先验、再通过 RL 进行策略锐化的经典 SFT-then-RL 范式，在推理性能、跨领域泛化性及训练能效上均全面超越各类复杂的混合策略方法。**

## 方法详解

### 整体框架
本文深入剖析了制约 SFT 基线性能的两大开源框架隐式 Bug，提出严谨的代码级修复方案，并重构了公平、透明的 SFT-then-RL 评测基准。整个研究流程分为底层系统级缺陷定位与跨框架验证、标准两阶段后训练流水线重塑，以及与各代表性混合策略方法在计算效率与推理能力上的严格对齐。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入数据：OpenR1-Math-46k 提示与 R1 专家解答"] --> B["分布式训练底层缺陷修复<br/>修复 DeepSpeed 卸载与 OpenRLHF 损失聚合"]
    B --> C["阶段一：标准化 SFT 知识冷启动<br/>全量演示监督学习构建高成功率策略先验"]
    C --> D["阶段二：可验证奖励强化学习 RLVR<br/>GRPO 算法针对高奖励起点做策略锐化与去冗余"]
    D --> E["输出模型：高性能数学与逻辑推理模型"]
```

### 关键设计

**1. 梯度累积优化器通信缺陷修复：解决跨设备中间微批次梯度静默丢失**  
在分布式 SFT 训练中，为在有限显存下微调 7B/8B 级长上下文推理模型，主流工作（如基于 OpenRLHF 或 Llama-Factory 的方案）通常采用 DeepSpeed ZeRO Stage 2 搭配 CPU-offloaded Adam 优化器。然而，DeepSpeed 源码（`deepspeed/runtime/zero/stage_1_and_2.py`，自 PR #6550 引入）中存在一个极其隐蔽的分支逻辑错误：负责将显卡梯度拷贝至内存的 `copy_gradients_to_cpu()` 函数被误置于仅当 `micro_step_id == 0`（即首个微批次）才触发的条件分支内部。这意味着在进行多步梯度累积时，后续微批次在 GPU 上计算的累积梯度根本没有同步给 CPU 端的优化器；当优化器执行更新时，实际上只使用了第一个微批次的梯度，中间所有微批次的梯度被完全静默丢弃。本文给出的修复方案是将梯度拷贝调用移出条件判断，确保每次微批次累积后均能正确更新 CPU 端的梯度缓冲区，使梯度范数与真实值完全对齐。

**2. 分布式全局动态长度损失聚合校准：纠正变长推理文本的非等权平均失真**  
在大语言模型推理微调中，不同样本的链式思考推导长度差异巨大。传统的预训练代码库通常采用 Packed Data 保证各 Rank 和各批次活跃 token 数一致，因此可以直接采用各设备/微批次局部均值的二次平均（mean of means）。但在推理微调场景下，padding 与 prompt token 被掩码去除，各 DP rank 和各个 mini-batch 包含的有效响应 token 数量 $n_k$ 差异显著。OpenRLHF 等框架直接对各个 rank 计算的局部平均损失进行 AllReduce 均值计算，实质上赋予了短文本序列过高的损失权重，扭曲了优化方向并引入了强烈的训练方差。本文的校准算法显式统计每个 DP 节点上的有效损失总和 $S_k = \sum_{i} (-\ell_i \cdot m_i)$ 与有效 token 数 $n_k = \sum_{i} m_i$，通过全局求和 $N = \text{AllReduce}(\sum n_k)$ 得到全局真实活跃 token 总量，并将各节点的反向传播损失标准化为：
$$\mathcal{L}_k = \dfrac{S_k}{N} \times D$$
其中 $D$ 为分布式数据并行大小。该项修正彻底消除了梯度聚合偏差，显著稳定了 SFT 训练曲线。

**3. SFT-then-RL 解耦与轻量化强化学习：充分释放高密度奖励的收敛潜力**  
混合策略优化的核心前提假设是：在训练初期，模型无法自主生成正确推理链，因而 RL 信号极其稀疏，需要实时插入或混合 SFT 信号辅助。然而本文证实，这一假设仅在 SFT 阶段因系统缺陷而欠拟合时才成立。经过正确修复后，仅经 SFT 的模型在数学基准上的平均解题能力便已超过多数混合策略方法；进入第二阶段强化学习时，初始训练奖励即高达 80%（Qwen）或 60%（Llama），处于高密度奖励区间。在此条件下，RL 的职能不再是盲目探索，而是对已有策略空间进行「策略锐化」（policy sharpening）并剪除冗余的表述长度（思维链长度从初始约 5k tokens 自行收敛至 3.7k tokens）。进一步实验表明，仅需将学习率调高至 $5 \times 10^{-6}$ 并运行 50 步截断式 RL，即可释放出超过 500 步 RL 的 95% 以上性能增益，以极少计算代价大幅反超所有混合策略方法。

### 损失函数 / 训练策略
1. **SFT 阶段**：基于 OpenR1-Math-46k-8192 数据集进行 3 个 epoch 的全量微调，Batch size 为 64，采用 AdamW 优化器（$\beta_1=0.9, \beta_2=0.999$，权重衰减 0.01），最大学习率设为 $5 \times 10^{-5}$，搭配 Cosine 衰减调度（10% warmup，最小学习率比例 0.1）。
2. **RL 阶段**：采用改进版 GRPO 算法，去除 KL 惩罚项、长度归一化与标准误归一化，使用不对称梯度截断（$\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$）与 token-level 损失计算。每个 prompt 采样 8 个 rollout，rollout batch size 为 128，mini-batch size 为 64，采样温度设为 1.0。完整训练为 500 步（学习率 $1 \times 10^{-6}$），快速截断训练设为 50 步（学习率 $5 \times 10^{-6}$）。

## 实验关键数据

### 主实验
在 Qwen2.5-Math-7B 与 Llama-3.1-8B 上，将修复后的 SFT-then-RL 与五个主流混合策略方法（LUFFY、ReLIFT、SRFT、Prefix-RFT、HPT）进行端到端对比评测。评估涵盖 6 个分布内数学基准（AIME24、AIME25、AMC、MATH-500、Minerva、OlympiadBench）以及 3 个域外泛化基准（ARC-Challenge、GPQA-Diamond、MMLU-Pro）。

| 模型与方法 | AIME 24 | AIME 25 | AMC | MATH-500 | Minerva | Olympiad | 域内平均 (ID Avg) | 域外平均 (OOD Avg) |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-Math-7B** | | | | | | | | |
| LUFFY (复现) | 25.0 | 16.9 | 64.2 | 85.2 | 35.7 | 50.8 | 46.3 | 58.0 |
| ReLIFT (复现) | 25.6 | 21.0 | 63.0 | 86.2 | 41.5 | 55.6 | 48.8 | 56.2 |
| LUFFY (原论文报告) | 29.4 | 23.1 | 65.6 | 87.6 | 37.5 | 57.2 | 50.1 | 57.8 |
| ReLIFT (原论文报告) | 28.3 | 22.9 | 65.1 | 87.9 | – | 57.3 | – | 59.5 |
| SRFT (原论文报告) | 35.3 | 21.6 | 74.3 | 89.8 | 39.7 | 58.3 | 53.2 | **62.5** |
| Prefix-RFT (原论文报告) | 31.8 | 26.4 | 68.2 | 88.4 | 40.3 | 55.7 | 51.8 | 58.4 |
| HPT (原论文报告) | 33.0 | 21.9 | 69.4 | 89.2 | 46.0 | 56.9 | 52.7 | 59.0 |
| **SFT (本文纠偏修复)** | 33.6 | 28.2 | 65.4 | 90.0 | 40.6 | 55.7 | 52.2 | 52.4 |
| **SFT-then-RL (50 步截断)** | 37.1 | 29.4 | 70.3 | 91.7 | **44.1** | 61.3 | 55.6 | 59.2 |
| **SFT-then-RL (完整 500 步)** | **40.4** | **29.8** | 73.2 | **92.0** | 43.9 | **62.8** | **57.0** | 59.9 |
| **Llama-3.1-8B** | | | | | | | | |
| LUFFY | 0.8 | – | 13.1 | 34.6 | 12.5 | 10.8 | 14.4 | – |
| ReLIFT | 0.6 | – | 14.5 | 35.4 | 14.7 | 12.8 | 15.6 | – |
| SRFT | 1.9 | – | 14.3 | 40.1 | 15.3 | 9.5 | 16.2 | – |
| Prefix-RFT | 1.3 | – | 13.3 | 40.6 | 18.1 | 11.9 | 17.0 | – |
| HPT | 2.1 | – | 18.6 | 47.8 | 18.8 | 20.4 | 21.5 | – |
| **SFT (本文纠偏修复)** | 7.0 | – | 40.4 | 68.4 | 17.3 | 36.2 | 33.9 | – |
| **SFT-then-RL (完整 500 步)** | **16.5** | – | **53.9** | **78.6** | **20.7** | **48.5** | **43.7** | – |

### 消融实验

**1. OpenRLHF 底层 Bug 逐项剥离消融（Qwen2.5-Math-7B SFT）**

| 配置与修复项 | AIME 24 | AIME 25 | AMC | MATH-500 | Olympiad | MMLU-Pro | 平均分 (Avg) |
|---|---|---|---|---|---|---|---|
| OpenRLHF 原生基线（含两项 Bug） | 25.8 | 25.2 | 59.0 | 85.9 | 50.4 | 43.8 | 48.3 |
| + 仅修复损失聚合 Bug | 28.7 | 24.4 | 60.1 | 85.5 | 51.8 | 44.0 | 49.1 (+0.8) |
| + 仅修复 CPU 卸载优化器 Bug | 35.1 | 26.9 | 64.9 | 88.6 | 55.3 | 49.4 | 53.4 (+5.1) |
| + 两项 Bug 完全修复 | 34.9 | 28.2 | 65.5 | 89.7 | 55.6 | 49.8 | **54.0 (+5.7)** |
| 独立 verl 框架基线对照 | 33.6 | 28.2 | 65.4 | 90.0 | 55.7 | 50.2 | 53.8 |

**2. 训练步数与计算 FLOPs 效益分析（Qwen2.5-Math-7B）**

| 训练方案 | 域内数学平均 (ID) | 域外综合平均 (OOD) | 训练总算力消耗 (FLOPs, $\times 10^{19}$) | 算力相对比率 |
|---|---|---|---|---|
| LUFFY | 46.3 | 58.0 | 6.65 | 1.83× |
| ReLIFT | 48.8 | 56.2 | 8.76 | 2.41× |
| **SFT-then-RL (50 步截断)** | **55.6** | **59.2** | **3.63** | **1.00× (最省)** |
| SFT-then-RL (500 步全量) | 57.0 | 59.9 | ~12.0 | 3.30× |

### 关键发现
- **优化器通信 Bug 是性能被严重压制的主因**：仅修复 DeepSpeed 优化器 CPU 卸载时的累积拷贝错误，即可使 SFT 评分直接从 48.3 跃升至 53.4（绝对提升 +5.1），贡献了超过 90% 的基线回升幅度；而损失聚合 Bug 主要导致训练 loss 的剧烈震荡，完全修复后进一步提高至 54.0，彻底补齐与独立原生 verl 实现（53.8）的鸿沟。
- **混合策略在弱底座模型上暴露机制性失效**：在未经大量数学领域预训练的 Llama-3.1-8B 上，混合策略方法因无法从自身 Rollout 中获得足够奖励信号而陷入停滞（训练奖励全流程低于 30%，评测均分仅 14~21 分）；而 SFT-then-RL 依靠前序 SFT 赋予模型完备的解题能力，使 RL 阶段直接从 60% 奖励冷启动并持续提升，最终取得 43.7 的均分，以 +22.2 点的压倒性优势领先。
- **50 步 RL 即可超越所有混合策略**：在 SFT 充分提供强先验后，仅需 50 步 RLVR 即可取得 55.6 的均分，超越此前最佳混合策略（SRFT 53.2）达 2.4 分，且算力消耗仅为 LUFFY 的 54.5% 和 ReLIFT 的 41.4%。

## 亮点与洞察
- **深刻揭示了系统软件缺陷对机器学习算法结论的系统性污染**：开源训练基础设施中的静默代码缺陷足以系统性拉低基线达 5.7 分，制造出多篇顶级会议论文的虚假 SOTA。
- **清晰确立了后训练中「知识注入」与「策略锐化」的二阶段分工边界**：SFT 负责高密度注入推理知识与格式，RL 负责在有效解空间内锐化高胜率路径并去除思维冗余；在模型尚未掌握解题能力前强行混合探索，只会互相干扰并徒增无效算力消耗。
- **极具复用价值的跨框架验证准则**：机器学习实证研究应当在 verl、OpenRLHF、FSDP 等不同系统栈间进行 cross-framework 验证，避免将分布式工程 Bug 误判为算法创新。

## 局限与展望
- 实验范围主要集中于 7B/8B 尺度的开源模型及数学推理任务，尚未在更大参数规模（如 70B+）以及代码生成、一般逻辑规划等更广泛的领域进行验证。
- 论文将混合策略方法作为 SFT-then-RL 的单阶段替代方案进行批判，并未深入探讨若在「正确修复的 SFT 检查点之上」再执行混合策略是否能够带来额外增益。
- 未来可进一步探索针对更难前沿问题时，SFT 之后高阶在线主动检索与 RL 探索的有机结合。

## 相关工作与启发
- **vs LUFFY / ReLIFT**: LUFFY 试图在 GRPO 中混入非策略专家轨迹，ReLIFT 频繁交替 SFT 与 RL；本文证明其优势完全源于对比了存在 Bug 的 SFT 基线，真实条件下单阶段混合策略既不稳定也更浪费算力。
- **vs SRFT / HPT**: SRFT 依靠损失权重平衡，HPT 依靠门控切换；但 SRFT 的基线采用了过低的学习率（降了 10 倍），修整超参数与框架缺陷后，经典 SFT-then-RL 均能显著胜出。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 极具敏锐洞察力的严谨实证解构工作，精准击中多篇顶会论文依赖的系统缺陷命门。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 2 个模型族、9 项综合基准、跨节点多 GPU 严格端到端复现、消融与 FLOPs 详尽测算。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑缜密，叙事引人入胜，实验分析直击要害。
- 价值: ⭐⭐⭐⭐⭐ 对 LLM 后训练领域具有拨乱反正的标杆价值，纠偏了整个社区的研究航向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Beyond Two-Stage Training: Cooperative SFT and RL for LLM Reasoning](../../ICML2026/llm_reasoning/beyond_two-stage_training_cooperative_sft_and_rl_for_llm_reasoning.md)
- [\[NeurIPS 2026\] Memorize Theorems, Not Instances: Probing SFT Generalization through Mathematical Reasoning](https://papernotes.org/NeurIPS2026/llm_reasoning/memorize_theorems_not_instances_probing_sft_generalization_through_mathemat/)
- [\[NeurIPS 2026\] What are Key Factors for Updates in RL for LLM Reasoning?](https://papernotes.org/NeurIPS2026/llm_reasoning/what_are_key_factors_for_updates_in_rl_for_llm_reasoning/)
- [\[NeurIPS 2026\] ExpLang: Improved Exploration and Exploitation in LLM Reasoning with On-Policy Thinking Language Selection](https://papernotes.org/NeurIPS2026/llm_reasoning/explang_improved_exploration_and_exploitation_in_llm_reasoning_with_on_policy_th/)
- [\[NeurIPS 2026\] Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex](listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l.md)

</div>

<!-- RELATED:END -->
