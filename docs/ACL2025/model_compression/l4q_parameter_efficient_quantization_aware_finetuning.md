---
title: >-
  [论文解读] L4Q: Parameter Efficient Quantization-Aware Fine-Tuning on Large Language Models
description: >-
  [ACL 2025][模型压缩][量化感知训练] 提出 L4Q，将量化感知训练 (QAT) 与 LoRA 深度整合：先合并权重与LoRA参数再统一量化，通过定制反向传播路径消除权重梯度存储开销，实现联合优化量化与微调参数，在4-bit和3-bit量化下显著超越现有方法。 LLM 的部署面临高内存和计算成本问题…
tags:
  - "ACL 2025"
  - "模型压缩"
  - "量化感知训练"
  - "LoRA"
  - "低精度推理"
  - "内存优化"
  - "LLM压缩"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/model_compression/l4q_parameter_efficient_quantization_aware_finetuning/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/model_compression/l4q_parameter_efficient_quantization_aware_finetuning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# L4Q: Parameter Efficient Quantization-Aware Fine-Tuning on Large Language Models

**会议**: ACL 2025  
**arXiv**: [2402.04902](https://arxiv.org/abs/2402.04902)  
**领域**: 模型压缩 / 大语言模型量化 / 参数高效微调  
**关键词**: 量化感知训练, LoRA, 低精度推理, 内存优化, LLM压缩  
**网页版**: [https://papernotes.org/ACL2025/model_compression/l4q_parameter_efficient_quantization_aware_finetuning/](https://papernotes.org/ACL2025/model_compression/l4q_parameter_efficient_quantization_aware_finetuning/)  

## 一句话总结

提出 L4Q，将量化感知训练 (QAT) 与 LoRA 深度整合：先合并权重与LoRA参数再统一量化，通过定制反向传播路径消除权重梯度存储开销，实现联合优化量化与微调参数，在4-bit和3-bit量化下显著超越现有方法。

## 研究背景与动机

LLM 的部署面临高内存和计算成本问题，量化（降低参数位宽）和参数高效微调（如 LoRA）分别从推理和训练角度缓解这一问题。现有将两者结合的方法存在根本性缺陷：

**现有方法的三大局限**：

**QLoRA/LoftQ 方案**：先PTQ量化，再LoRA微调。高精度LoRA参数无法与低精度量化权重合并，推理时产生额外的混合精度开销

**QA-LoRA 方案**：通过约束LoRA矩阵结构使其可整合到量化偏置中，但这种约束限制了微调能力

**两阶段割裂问题**：量化和微调分开优化，量化参数更新不会影响LoRA参数，反之亦然，无法实现全局最优

**核心矛盾**：QAT能有效减少量化误差但内存开销巨大（7B模型需要约80GB），LoRA能降低训练成本但直接集成会削弱各自优势。

## 方法详解

### 整体框架

L4Q 的核心思想是**"先合并，再量化"**：

1. 将原始冻结权重 $W_0$ 与 LoRA 参数 $\alpha BA$ 合并为 $W_{comb} = W_0 + \alpha BA$
2. 对合并后的权重统一进行量化：$\tilde{w} = \text{round}(\text{clamp}(\frac{W_{comb}-b}{s}, Q_N, Q_P))$
3. 推理时仅使用全量化权重 $W_q$：$Y = W_q X$

这与 QAT-LoRA（分别维护量化权重和LoRA参数，推理时需要两路计算）形成本质区别。

### 关键设计

**1. 全量化线性层**：与QA-LoRA不同，L4Q不对LoRA矩阵结构施加任何约束。由于量化在合并之后进行，推理时只需一个全量化前向路径 $Y = W_q X$，消除了混合精度推理的额外开销。

**2. 内存高效的QAT反向传播**：
- 传统 QAT 需要存储完整的权重梯度 $\frac{\partial L}{\partial W_q}$ 用于更新量化参数 $s$ 和 $b$
- L4Q 在反向传播中**局部计算**权重梯度 $\frac{\partial L}{\partial W_q} = \frac{\partial L}{\partial Y} X^\top$，用于更新量化参数后**立即释放**
- 权重梯度同时被**复用**于LoRA参数梯度计算，避免重复计算

**3. LoRA梯度通过量化函数传播**：
- 由于量化在LoRA之后施加，LoRA的梯度需要通过非线性量化函数反向传播
- 使用 STE (Straight-Through Estimator) 近似舍入函数的导数
- 梯度公式：$\frac{\partial L}{\partial A} = \frac{\partial L}{\partial W_q} \cdot \frac{\partial W_q}{\partial A}$，其中 $\frac{\partial W_q}{\partial A} = \alpha B^\top$（在非溢出区间）

**4. 联合优化**：由于 $\frac{\partial L}{\partial W_q}$ 同时参与量化参数和LoRA参数的梯度计算，LoRA参数的变化自然影响量化调整，反之亦然，实现了真正的联合优化。

**5. L4Qinit 量化参数初始化**：
- 针对LLM中激活离群值问题，设计保守的对称量化初始化方案
- $s = \text{Max}(|\frac{\text{Min}(W)}{Q_N}|, |\frac{\text{Max}(W)}{Q_P}|)$
- 相比 LSQ+init（基于标准差）和 asymmetric init（min-to-max范围），L4Qinit有效减少了训练过程中的截断误差

## 实验关键数据

### 主实验

**4-bit 量化精度对比 (CSQA 准确率%)**：

| 模型 | 预训练(16-bit) | LoRA(16-bit) | GPTQ(4) | OmniQ(4) | QLoRA*(4&16) | QA-LoRA(4) | L4Q(4) |
|------|----------------|--------------|---------|----------|--------------|------------|--------|
| OpenLLaMA 3B | 54.8 | 55.9 | 50.7 | 54.1 | 54.4 | 54.5 | **55.0** |
| LLaMA-3 8B | 65.6 | 67.2 | 57.9 | 64.9 | 58.6 | 58.0 | **66.8** |
| LLaMA-1 7B | 61.7 | 63.4 | 59.4 | 58.1 | 61.3 | 61.3 | **62.7** |
| LLaMA-2 7B | 61.9 | 63.3 | 60.7 | 59.5 | 61.3 | 61.0 | **63.6** |
| LLaMA-2 13B | 65.0 | 66.5 | 64.4 | 59.9 | 64.0 | 64.5 | **65.8** |
| Mistral 7B | 66.2 | 66.4 | 65.3 | 64.7 | 65.8 | 65.4 | **66.1** |

**3-bit 量化精度对比（CSQA）**：

| 模型 | GPTQ(3) | OmniQ(3) | QLoRA*(3&16) | QA-LoRA(3) | L4Q(3) |
|------|---------|----------|--------------|------------|--------|
| OpenLLaMA 3B | 52.2 | 50.0 | 51.0 | 51.5 | **54.0** |
| LLaMA-3 8B | 53.5 | 58.7 | — | — | **显著领先** |

**训练内存开销对比 (GB, NVIDIA A100)**：

| 模型 | LoRA | QAT（传统） | QAT-LoRA | L4Q |
|------|------|-----------|----------|-----|
| LLaMA-1 7B | 25.1 | 79.5 | 41.9 | **25.4** |
| LLaMA-1 13B | 43.8 | OOM | 70.6 | **44.3** |
| LLaMA-1 33B | 71.9 | OOM | OOM | **73.2** |

### 关键发现

1. **L4Q训练内存与LoRA几乎相当**：7B模型仅多0.3GB（25.4 vs 25.1），而传统QAT需要79.5GB，QAT-LoRA需要41.9GB
2. **3-bit量化优势更明显**：在更极端的低精度设置下，L4Q的联合优化优势更加突出，与其他方法的差距拉大
3. **推理速度不打折**：全量化模型享受与最先进量化方法相当的推理加速，无混合精度的额外开销
4. **规模可扩展**：传统QAT在13B就OOM，QAT-LoRA在33B OOM，而L4Q可以扩展到33B
5. **LLaMA-1 7B 4-bit MMLU 0-shot**: L4Q达34.9%，优于QLoRA(32.8%)、QA-LoRA(34.5%)和QAT-LoRA(33.8%)

## 亮点与洞察

- **"先合并再量化"的简洁设计**：一个看似简单的操作顺序调整（量化施加在合并后的权重上而非分开），解决了混合精度推理、优化割裂、LoRA结构约束三大问题
- **梯度复用的工程智慧**：权重梯度在计算量化参数梯度后被复用于LoRA参数梯度计算，然后立即释放，既保持了QAT的优化能力，又不增加内存开销
- **L4Qinit的实用性**：识别了LLM中离群值对量化初始化的特殊影响，LSQ+的标准差方法在CNN有效但在LLM上失效
- **实际部署友好**：生产的全量化模型无需LoRA的额外路径，可直接用标准量化推理kernel加速

## 局限性

1. **仅评估了Instruction Tuning场景**：使用Stanford-Alpaca数据集，未评估其他微调场景（如代码生成、数学推理）
2. **仅支持 weight-only 量化**：未涉及激活量化，而实际部署中激活量化同样重要
3. **LoRA rank 较小**（默认r=4）：在需要大幅适应的任务上可能受限
4. **训练时需要展开完整权重矩阵**：虽然不存储权重梯度，但每步需要计算 $W_0 + \alpha BA$ 的完整合并

## 相关工作

- **PTQ方法**: GPTQ, OmniQuant, SmoothQuant——无需训练但精度损失难以恢复
- **QAT方法**: LSQ, LSQ+——精度优秀但内存开销过大，无法直接应用于LLM
- **量化感知PEFT**: QLoRA（PTQ+LoRA，混合精度推理）, QA-LoRA（约束LoRA结构）, LoftQ（SVD近似量化误差）
- **参数高效微调**: LoRA, Prefix Tuning, Adapter——L4Q在LoRA基础上整合了QAT的优化能力

## 评分

- **创新性**: ⭐⭐⭐⭐ — "先合并再量化"和梯度路径的精心设计展现了对问题本质的深刻理解
- **技术深度**: ⭐⭐⭐⭐ — 反向传播路径的推导完整，STE在复合函数链中的应用有技术含量
- **实验充分度**: ⭐⭐⭐⭐ — 覆盖多模型(3B-33B)、多精度(3/4-bit)、多基准(CSQA/MMLU)、内存和推理速度全面对比
- **实际价值**: ⭐⭐⭐⭐⭐ — 在LLM量化部署中非常实用，解决了QLoRA族方法的核心痛点
- **总体推荐**: ⭐⭐⭐⭐ — 工程品味优秀的工作，在量化+微调的交叉领域提出了真正实用的统一方案

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] FedEx-LoRA: Exact Aggregation for Federated and Efficient Fine-Tuning of Large Language Models](fedex_lora_federated_exact_aggregation.md)
- [\[ACL 2025\] EfficientQAT: Efficient Quantization-Aware Training for Large Language Models](efficientqat.md)
- [\[ACL 2025\] C3A: Parameter-Efficient Fine-Tuning via Circular Convolution](parameter-efficient_fine-tuning_via_circular_convolution.md)
- [\[ACL 2025\] State-offset Tuning: State-based Parameter-Efficient Fine-Tuning for State Space Models](state_offset_tuning_ssm_peft.md)
- [\[ACL 2025\] BlockPruner: Fine-grained Pruning for Large Language Models](blockpruner_fine-grained_pruning_for_large_language_models.md)

</div>

<!-- RELATED:END -->
