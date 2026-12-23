---
title: >-
  [论文解读] One for All: Update Parameterized Knowledge Across Multiple Models with Once Edit
description: >-
  [ACL 2025][LLM 其他][知识编辑] 提出 OnceEdit，通过编辑一个轻量级插件模型并利用异构模型集成技术将编辑后的知识迁移到多个 LLM，实现"一次编辑，多模型更新"，在 ZsRE 和 Counterfact 数据集上显著超越现有方法。 大语言模型虽然在预训练阶段编码了大量世界知识，但随着现实信息的动态变化…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "知识编辑"
  - "模型集成"
  - "多模型更新"
  - "参数化知识"
  - "LLM"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/one_for_all_update_parameterized_knowledge_across_multiple_models_with_once_edit/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/one_for_all_update_parameterized_knowledge_across_multiple_models_with_once_edit/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# One for All: Update Parameterized Knowledge Across Multiple Models with Once Edit

**会议**: ACL 2025  
**arXiv**: [2506.00817](https://arxiv.org/abs/2506.00817)  
**代码**: 有（即将公开）  
**领域**: 其他  
**关键词**: 知识编辑, 模型集成, 多模型更新, 参数化知识, LLM  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/one_for_all_update_parameterized_knowledge_across_multiple_models_with_once_edit/](https://papernotes.org/ACL2025/llm_nlp/one_for_all_update_parameterized_knowledge_across_multiple_models_with_once_edit/)  

## 一句话总结

提出 OnceEdit，通过编辑一个轻量级插件模型并利用异构模型集成技术将编辑后的知识迁移到多个 LLM，实现"一次编辑，多模型更新"，在 ZsRE 和 Counterfact 数据集上显著超越现有方法。

## 研究背景与动机

大语言模型虽然在预训练阶段编码了大量世界知识，但随着现实信息的动态变化，这些知识会逐渐过时，导致错误和幻觉。知识编辑（Knowledge Editing）提供了一种比重训练更高效的知识更新方案——直接修改模型中特定的参数来更新知识。

但现有知识编辑方法面临两个核心痛点：

**只能编辑单个模型**：ROME、MEMIT、MEND 等方法都是针对单一模型设计的。在实际场景中，一个组织可能部署了多个不同的 LLM（如 Llama2、Mistral、GPT-J），当需要更新某条事实知识时，就必须对每个模型分别执行编辑操作——这不仅成本高昂，而且需要为每个模型调整超参数。

**跨模型表现不稳定**：现有方法对超参数设置高度敏感，在不同模型上的编辑效果差异显著。例如 MEMIT 在 GPT-J-6B 上表现不错但在 Llama2-7B 上效果一般，这限制了其在新模型上的扩展能力。

OnceEdit 的核心洞察是：**与其为每个模型都执行一次编辑，不如编辑一个统一的小模型，然后将编辑后的知识通过模型集成迁移到所有目标模型**。

## 方法详解

### 整体框架

OnceEdit 分为两个阶段：

1. **编辑阶段（Editing Stage）**：对一个轻量级插件模型（如 TinyLlama）进行知识编辑
2. **集成阶段（Ensemble Stage）**：将编辑后的插件模型与各个目标 LLM 进行集成，实现知识迁移

基于 DEEPEN（异构模型集成方法），引入两个关键改进机制。

### 关键设计

#### 1. **动态权重机制（Dynamic Weight Mechanism）**

功能：为每个输入实例动态分配插件模型和目标 LLM 的集成权重

核心问题：传统集成方法使用固定权重，但在知识编辑场景中，对于**编辑相关**的输入应该更多使用插件模型的知识，而对于**无关输入**则应该依赖原始 LLM。

解决方案：在插件模型的词汇表中引入一个特殊 `[WEIGHT]` token，该 token 的输出 logit 经过 sigmoid 后作为集成权重 $\alpha$：

$$\alpha = \phi(\text{logit}_w(x))$$

训练时同时优化生成损失和权重预测损失：

$$\mathcal{L}_{\text{edit}}(\theta) = \mathcal{L}_{\text{gen}}(\theta) + \lambda \cdot \mathcal{L}_{\text{weight}}(\theta)$$

其中权重预测使用 BCE 损失，编辑相关输入标签为 1，无关输入标签为 0。

**设计动机**：这样编辑相关查询会获得更高的插件模型权重，而无关查询会保持对原始 LLM 的依赖，从而在更新知识的同时保护未编辑的知识。

#### 2. **集成增强机制（Ensemble Enhancement）**

原始 DEEPEN 在解码时以 LLM 的输出分布为初始搜索点，将集成分布视为对 LLM 的"微扰"。这在传统集成中可行（因为模型输出相似），但在知识编辑中，插件模型和 LLM 可能有**截然不同**的输出分布——LLM 还保留旧知识，插件模型已更新为新知识。以 LLM 分布初始化会导致解码结果过度依赖旧知识。

两个策略：

**Search-space Zero Initialization**：不再以 LLM 的分布初始化，而是从零向量开始搜索：

$$\textbf{p}_{init} = \text{zeros\_like}(\textbf{p}_l)$$

**Target Augmentation**：将聚合分布转化为 one-hot 向量（取概率最高的 token），强化对融合后知识的锐化表达：

$$\bar{\mathbf{P_o}} = \begin{cases} 1, & i = \arg\max_j \bar{\mathbf{P}}_j \\ 0, & \text{otherwise} \end{cases}$$

这两个策略协同工作：零初始化消除了对旧知识的偏向，Target Augmentation 确保新知识在解码时有明确的"投票"。

### 损失函数 / 训练策略

- 生成损失 $\mathcal{L}_{\text{gen}}$：标准的语言模型交叉熵
- 权重损失 $\mathcal{L}_{\text{weight}}$：BCE 损失，用于训练 `[WEIGHT]` token 区分编辑相关/无关输入
- 两者通过超参数 $\lambda$ 平衡，实验表明 $\lambda$ 对性能影响不敏感

## 实验关键数据

### 主实验（Teacher-forced 设定，1000条编辑）

| 方法 | Llama2-7B Avg | Mistral-7B Avg | GPT-J-6B Avg | 总体Score | 编辑次数 |
|------|-------------|----------------|-------------|-----------|---------|
| FT-L | 0.23 | 0.50 | 0.23 | 0.32 | 3 |
| MEND | 0.00 | 0.00 | 0.00 | 0.00 | 3 |
| ROME | 0.05 | 0.01 | 0.01 | 0.02 | 3 |
| MEMIT | 0.69 | 0.77 | 0.89 | 0.78 | 3 |
| WISE | 0.87 | 0.77 | 0.81 | 0.82 | 3 |
| **OnceEdit** | **0.97** | **0.93** | **0.87** | **0.92** | **1** |

ZsRE 数据集结果。OnceEdit 仅需 1 次编辑即可更新 3 个模型，总分领先第二名 10%+。

### 消融实验（组件贡献）

| 方法 | Llama2-7B | Mistral-7B | GPT-J-6B | 总分 |
|------|-----------|------------|----------|------|
| DEEPEN（基线） | 0.57 | 0.47 | 0.18 | 0.41 |
| + 动态权重 (DW) | 0.88 | 0.78 | 0.46 | 0.71 |
| **+ DW + 集成增强 (EE)** | **0.96** | **0.91** | **0.86** | **0.91** |

ZsRE 数据集。动态权重机制主要提升 Locality（保护未编辑知识），集成增强机制大幅提升 Reliability 和 Generality。

### 扩展实验（更多/更大模型）

| 模型 | ZsRE Avg | Counterfact Avg |
|------|---------|----------------|
| Llama3-8B | 0.93 | 0.69 |
| Mistral-7B-v0.3 | 0.94 | 0.69 |
| Qwen2.5-7B | 0.85 | 0.70 |
| Llama3-70B | 0.80 | 0.56 |

使用同一个 TinyLlama 插件模型，OnceEdit 可以稳定编辑各种不同的 LLM，包括 70B 规模的模型。

### 编辑效率对比

| 方法 | Llama2 | Mistral | GPT-J | 总计(归一化) |
|------|--------|---------|-------|------------|
| FT-L | 0.69x | 0.71x | 0.73x | 2.13x |
| DEFER | 1.49x | 1.47x | 1.40x | 4.36x |
| WISE | 1.35x | 1.33x | 1.26x | 3.94x |
| **OnceEdit** | **1x** | **1x** | **1x** | **1x** |

OnceEdit 编辑 3 个模型的总时间最少——其他方法需要 2-4 倍的时间。

### 关键发现

1. **效果与效率双赢**：OnceEdit 在 ZsRE 上领先 WISE（第二名）14%，同时只需要 1/3 的编辑操作
2. **跨模型稳定性强**：其他方法（如 MEMIT）在不同模型/数据集上表现波动大（0.20~0.92），OnceEdit 保持一致
3. **两个机制各有贡献**：动态权重机制保护未编辑知识（Locality +显著），集成增强机制提升编辑效果（Reliability/Generality +显著）
4. **插件模型选择有影响但不关键**：TinyLlama 优于 Qwen2.5-1.5B，但两者都超越所有基线
5. **迁移成本低**：构建新模型的相对转换矩阵仅相当于前向传播约 600-1000 个 token 的计算量
6. **可扩展到 70B 模型**：虽然效果随模型增大有所下降，但仍展现了可行性

## 亮点与洞察

- **解决了一个真实的工程痛点**："一家公司部署了 5 个不同的 LLM，某个事实需要更新"——OnceEdit 将编辑次数从 5 次降为 1 次
- **`[WEIGHT]` token 的设计巧妙**：用一个特殊 token 来预测"当前输入是否与编辑相关"，将路由决策嵌入到模型本身而非外部判断
- **零初始化策略的简洁有效**：仅仅将搜索初始点从 LLM 分布改为零向量，就大幅提升了新知识的传递效果——说明在知识有冲突时，去除先验比添加信息更重要
- **方法框架的正交性**：OnceEdit 对插件模型的编辑可以用任何现有的知识编辑方法（目前用全量微调），未来可以替换为更先进的方法

## 局限与展望

1. 引入插件模型增加了推理开销（需要同时运行两个模型），虽然可以并行解码但仍有成本
2. 仅在批量编辑（batch editing）设定下测试，未探索序列编辑（sequential editing）和多跳编辑（multi-hop editing）
3. 插件模型的编辑目前使用全量微调，可能在大量编辑下出现知识退化
4. 在 Counterfact 数据集上所有方法的 Locality 都偏低，这是反事实数据的固有挑战
5. 70B 模型上的效果有所下降，大规模模型的适配需要进一步研究

## 相关工作与启发

- **ROME/MEMIT**：基于因果追踪的 locate-then-edit 方法，是最流行的单模型编辑方法
- **DEEPEN**：异构模型集成的基础方法，OnceEdit 在此基础上进行了知识编辑场景的适配
- **GRACE/WISE**：基于记忆的编辑方法，在序列编辑中表现较好但泛化性有限
- OnceEdit 的核心启发是将知识编辑从"模型内部参数修改"重新定义为"外部知识模块 + 集成融合"

## 评分

- **新颖性**: ⭐⭐⭐⭐⭐ — "多模型一次编辑"是一个全新的问题定义，基于集成的解决方案思路清新
- **实验充分度**: ⭐⭐⭐⭐ — 3+4 个模型、2 个数据集、多种评估设定、效率分析齐全；但缺少序列编辑和多跳编辑
- **写作质量**: ⭐⭐⭐⭐ — 动机清晰，方法描述完整，图表设计好；但部分数学符号较密集
- **价值**: ⭐⭐⭐⭐⭐ — 解决了实际部署中的多模型知识同步更新需求，方法通用且高效

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Can we Retrieve Everything All at Once? ARM: An Alignment-Oriented LLM-based Retrieval Method](can_we_retrieve_everything_all_at_once_arm_an_alignment-oriented_llm-based_retri.md)
- [\[ACL 2025\] Analyzing LLMs' Knowledge Boundary Cognition Across Languages Through the Lens of Internal Representations](knowledge_boundary_crosslingual.md)
- [\[ACL 2025\] Efficient Ensemble for Fine-tuning Language Models on Multiple Datasets](efficient_ensemble_for_fine-tuning_language_models_on_multiple_datasets.md)
- [\[CVPR 2025\] MG-MotionLLM: A Unified Framework for Motion Comprehension and Generation across Multiple Granularities](../../CVPR2025/llm_nlp/mg-motionllm_a_unified_framework_for_motion_comprehension_and_generation_across_.md)
- [\[ACL 2025\] Knowledge Boundary of Large Language Models: A Survey](knowledge_boundary_survey.md)

</div>

<!-- RELATED:END -->
