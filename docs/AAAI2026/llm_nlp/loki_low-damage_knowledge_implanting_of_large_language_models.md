---
title: >-
  [论文解读] LoKI: Low-damage Knowledge Implanting of Large Language Models
description: >-
  [AAAI 2026][LLM 其他][参数高效微调] 提出LoKI，一种基于Transformer知识存储机制理解的参数高效微调方法，通过知识向量归因（KVA）评估FFN中各知识向量的贡献度，选择低贡献向量进行层均衡的知识植入，在获得强任务性能的同时显著缓解灾难性遗忘。 领域现状： LLM在预训练中积累了丰富的世界知识…
tags:
  - "AAAI 2026"
  - "LLM 其他"
  - "参数高效微调"
  - "灾难性遗忘"
  - "知识向量归因"
  - "层均衡策略"
  - "FFN知识存储"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_nlp/loki_low-damage_knowledge_implanting_of_large_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_nlp/loki_low-damage_knowledge_implanting_of_large_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LoKI: Low-damage Knowledge Implanting of Large Language Models

**会议**: AAAI 2026  
**arXiv**: [2505.22120](https://arxiv.org/abs/2505.22120)  
**代码**: [https://github.com/Nexround/LoKI](https://github.com/Nexround/LoKI)  
**领域**: LLM微调 / 灾难性遗忘  
**关键词**: 参数高效微调, 灾难性遗忘, 知识向量归因, 层均衡策略, FFN知识存储  
**网页版**: [https://papernotes.org/AAAI2026/llm_nlp/loki_low-damage_knowledge_implanting_of_large_language_models/](https://papernotes.org/AAAI2026/llm_nlp/loki_low-damage_knowledge_implanting_of_large_language_models/)  

## 一句话总结

提出LoKI，一种基于Transformer知识存储机制理解的参数高效微调方法，通过知识向量归因（KVA）评估FFN中各知识向量的贡献度，选择低贡献向量进行层均衡的知识植入，在获得强任务性能的同时显著缓解灾难性遗忘。

## 研究背景与动机

**领域现状**: LLM在预训练中积累了丰富的世界知识，微调可适配下游任务，参数高效微调（PEFT）方法如LoRA大幅降低了微调成本。

**现有痛点**: 微调过程伴随灾难性遗忘（CF），传统PEFT方法对Transformer各模块进行无差别更新，忽略了关键知识存储权重的位置，可能不可逆地破坏已有知识。

**核心矛盾**: 需要在下游任务性能和预训练通用能力保持之间取得平衡。现有方法要么牺牲任务性能保知识（如正交子空间方法），要么牺牲通用能力换任务性能。已有的知识定位和编辑研究（ROME、KN等）尚未有效融入PEFT流程。

**本文目标**: 利用LLM知识存储的机制理解，找到可以安全用于植入新知识的低贡献参数，实现"低损害"的知识注入。

**切入角度**: 从FFN层作为"键值记忆"的可解释性研究出发——$W_{down}$的每一行是一个"知识向量"，不同向量对模型通用能力的贡献差异巨大，低贡献向量可被重新利用。

**核心idea**: 先分析（KVA量化每个知识向量的贡献），再选择（层均衡策略选低贡献向量），最后植入（仅更新选中向量，冻结其余），三阶段流程将知识定位研究转化为实用微调方法。

## 方法详解

### 整体框架

LoKI分三个阶段：分析（Analyzing）→ 选择（Selecting）→ 植入（Implanting）。

1. 在MMLU数据集上运行KVA，量化所有层所有知识向量的贡献度
2. 使用层均衡策略选出总量q%的低贡献向量作为可训练参数
3. 冻结所有其他参数，仅更新选中的知识向量进行下游微调

### 关键设计

1. **知识向量归因 (KVA)**:

    - 基于积分梯度（Integrated Gradients）的归因方法
    - 对每个FFN层的每个知识输出节点，计算其对目标logit的路径积分贡献
    - 公式：$Attr_{l,j}(\mathbf{x}) = \int_0^1 \frac{\partial \mathcal{L}(\alpha \mathbf{z}_{l,j})}{\partial \mathbf{z}_{l,j}} d\alpha$
    - 用Riemann近似（m=7步）计算，每个样本在RTX4090上耗时约9.69秒
    - 在MMLU上运行一次即可，与下游任务无关

2. **层均衡策略 (Layer-Balanced Strategy)**:

    - 关键发现：高贡献和低贡献知识向量都密集聚集在相同的层中（非均匀分布）
    - 设计动机：如果不做层均衡，朴素选择会集中更新少数层，破坏Transformer的层级知识结构
    - 方法：给每层分配相等的可训练配额$k_l = \lfloor T/L \rfloor$，在每层内选贡献最低的$k_l$个向量
    - 频率聚合：在多个样本上统计向量被选中的频率，取最稳定的低贡献向量

3. **知识植入 (Implanting)**:

    - 将每层$W_{down}$分解为$W_{\mathcal{S}}$（可训练）和$W_{\setminus\mathcal{S}}$（冻结）
    - 可选与LoRA结合：$\Delta W_{\mathcal{S}} = A_l B_l$，进一步降低参数量
    - 实现为模块级操作，可轻松集成到现有训练流程

### 损失函数 / 训练策略

- 训练时仅更新$W_{\mathcal{S}}$，使用标准下游任务损失函数
- 可训练参数比例由超参数q控制（如q=5%表示仅更新5%的$W_{down}$参数）
- KVA分析仅需运行一次，后续可用于多个下游任务

## 实验关键数据

### 主实验

**实验一：ToolACE Function-Calling（Llama3.1-8B-Instruct）**

| 方法 | Overall Acc | Single Turn Acc | Multi Turn | 幻觉率 |
|------|-----------|----------------|-----------|--------|
| ToolACE全参数微调 | 58.32 | 87.56 | 76.10 | — |
| LoKI | 可比或超越全参数微调 | — | — | 更低 |
| LoRA/DoRA等PEFT | 较低 | — | — | 更高 |

**实验二：LB Reranker（Qwen2.5-0.5B-Instruct）**

- LoKI在保持任务性能的同时，通用能力保持显著优于其他PEFT方法

### 消融实验

- **层均衡 vs 全局排序**: 移除层均衡后CF显著加剧，验证了层均衡策略的关键性
- **高贡献 vs 低贡献向量**: 更新高贡献向量导致更严重的CF
- **KVA采样量**: 全量MMLU和采样子集的选中节点重叠达97.57%
- **与LoRA结合**: LoKI+LoRA进一步降低参数量，性能保持

### 关键发现

- 高贡献和低贡献知识向量在Transformer中的层分布呈现出惊人的共定位现象——两者密集出现在相同层中
- 层均衡策略对缓解CF至关重要，证实了Transformer层级知识组织的实际意义
- LoKI仅修改$W_{down}$中少量向量即可获得与全参数微调可比的任务性能
- 远层修改（如修改早期层）可能"覆盖"中层的知识流（与Hase et al.发现一致）

## 亮点与洞察

- 将知识定位/编辑的可解释性研究成功转化为实用的PEFT方法，桥接了两个子领域
- KVA方法优雅且高效：一次分析，任务无关，可复用
- 层均衡策略的提出有充分的理论和实验支撑，是对"如何选参数"问题的精细回答
- 发现了知识向量贡献度在层间的共定位现象，对理解Transformer内部知识组织有启发价值

## 局限与展望

- 仅在两种模型架构（Llama3.1-8B、Qwen2.5-0.5B）上实验，泛化性待验证
- KVA依赖MMLU作为通用能力代理，对非英语或专业领域模型可能不适用
- 仅针对$W_{down}$，未探索注意力层和$W_{up}$的知识向量特性
- 层均衡策略假设每层配额相同，但不同层的知识密度可能不同，自适应配额可能更优
- 与知识编辑方法（ROME等）在FFN操作上有重叠，理论区分不够清晰

## 相关工作与启发

- ROME/KN/AlphaEdit 等知识编辑方法聚焦特定事实修正，LoKI将思路推广到通用微调
- CorDA 冻结主要奇异方向、O-LoRA 使用正交子空间，LoKI的KVA提供了更直接的知识贡献量化
- Geva et al. 的"FFN即键值记忆"理论是LoKI的理论基石
- 该方法的分析-选择-植入范式可推广到其他需要精细控制参数更新的场景

## 评分

⭐⭐⭐⭐ (4/5)

方法动机清晰、设计精巧，将可解释性研究成果转化为实用PEFT方法，具有很好的创新性。KVA和层均衡策略的组合在理论和实验上都得到了充分验证。不足在于实验模型规模偏小，且知识向量共定位现象的深入分析留给了未来工作。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] DenseLoRA: Dense Low-Rank Adaptation of Large Language Models](../../ACL2025/llm_nlp/denselora_dense_low-rank_adaptation_of_large_language_models.md)
- [\[AAAI 2026\] ProFuser: Progressive Fusion of Large Language Models](profuser_progressive_fusion_of_large_language_models.md)
- [\[ACL 2025\] Knowledge Boundary of Large Language Models: A Survey](../../ACL2025/llm_nlp/knowledge_boundary_survey.md)
- [\[ACL 2025\] TableLoRA: Low-rank Adaptation on Table Structure Understanding for Large Language Models](../../ACL2025/llm_nlp/table_lora_structure_understanding.md)
- [\[ACL 2025\] Acquisition and Application of Novel Knowledge in Large Language Models](../../ACL2025/llm_nlp/acquisition_and_application_of_novel_knowledge_in_large_language_models.md)

</div>

<!-- RELATED:END -->
