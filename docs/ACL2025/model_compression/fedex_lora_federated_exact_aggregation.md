---
title: >-
  [论文解读] FedEx-LoRA: Exact Aggregation for Federated and Efficient Fine-Tuning of Large Language Models
description: >-
  [ACL 2025][模型压缩][LoRA] FedEx-LoRA 发现联邦学习中独立平均 LoRA 的 A 和 B 矩阵会导致不精确的全局更新（"乘积的均值≠均值的乘积"），通过在冻结权重矩阵中加入残差误差项实现精确聚合，在多个推理和 NLU 任务上一致优于 FedIT 和 FFA-LoRA。 领域现状：LoRA 是 LL…
tags:
  - "ACL 2025"
  - "模型压缩"
  - "LoRA"
  - "联邦学习"
  - "精确聚合"
  - "参数高效微调"
  - "残差修正"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/model_compression/fedex_lora_federated_exact_aggregation/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/model_compression/fedex_lora_federated_exact_aggregation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FedEx-LoRA: Exact Aggregation for Federated and Efficient Fine-Tuning of Large Language Models

**会议**: ACL 2025  
**arXiv**: [2410.09432](https://arxiv.org/abs/2410.09432)  
**代码**: [https://github.com/RaghavSinghal10/fedex-lora](https://github.com/RaghavSinghal10/fedex-lora)  
**领域**: 模型压缩  
**关键词**: LoRA, 联邦学习, 精确聚合, 参数高效微调, 残差修正  
**网页版**: [https://papernotes.org/ACL2025/model_compression/fedex_lora_federated_exact_aggregation/](https://papernotes.org/ACL2025/model_compression/fedex_lora_federated_exact_aggregation/)  

## 一句话总结
FedEx-LoRA 发现联邦学习中独立平均 LoRA 的 A 和 B 矩阵会导致不精确的全局更新（"乘积的均值≠均值的乘积"），通过在冻结权重矩阵中加入残差误差项实现精确聚合，在多个推理和 NLU 任务上一致优于 FedIT 和 FFA-LoRA。

## 研究背景与动机

**领域现状**：LoRA 是 LLM 高效微调的主流方法，通过低秩矩阵分解 $\Delta W = BA$ 大幅减少可训练参数。联邦学习 (FL) 中，FedIT 是当前 SOTA，使用标准 FedAvg 分别对各客户端的 A 和 B 矩阵求平均。

**现有痛点**：FedIT 分别对 $A_i$ 和 $B_i$ 求均值后再相乘得到全局更新 $\bar{B}\bar{A}$，但理想的全局更新应该是各客户端乘积的均值 $\frac{1}{k}\sum B_iA_i$。数学上，"乘积的均值 ≠ 均值的乘积"，导致联邦聚合引入偏差。

**核心矛盾**：直接对 $B_iA_i$ 的均值做聚合会得到高秩矩阵，失去 LoRA 低秩结构带来的效率优势。对高秩结果做低秩分解又会随通信轮次指数级增长秩。FFA-LoRA 冻结 A 矩阵来绕过问题，但限制了模型表达力。

**本文目标** 在保持 LoRA 低秩效率的前提下，实现联邦 LoRA 的精确聚合。

**切入角度**：将聚合误差（理想更新与实际更新之差）作为残差项吸收到已经是高秩的预训练冻结权重矩阵中，无需额外训练。

**核心 idea**：把"均值的乘积"与"乘积的均值"之间的残差误差加到冻结基础权重上，既保持 LoRA 低秩训练又实现精确聚合。

## 方法详解

### 整体框架
FedEx-LoRA 的 pipeline：服务器分发全局模型 + LoRA 模块 → 各客户端独立训练 A, B → 客户端上传 A, B 到服务器 → 服务器计算平均 A, B + 残差修正项 → 残差加到冻结权重上 + 新 A, B 下发给客户端 → 重复。输入输出与标准联邦 LoRA 一致，关键区别在聚合步骤。

### 关键设计

1. **残差误差项 $\Delta W_{res}$**:

    - 功能：补偿联邦平均中"均值的乘积 vs 乘积的均值"的偏差
    - 核心思路：
    $\Delta W_{res}^j = \frac{1}{k}\sum_{i=1}^{k}(B_i^j A_i^j) - \frac{1}{k}\sum_{i=1}^{k}B_i^j \times \frac{1}{k}\sum_{i=1}^{k}A_i^j$
      将此残差加到冻结权重上：$W_0^{j+1} \leftarrow W_0^j + \Delta W_{res}^j$
    - 设计动机：残差本身是高秩的（秩最高 $k \cdot r$），无法放入低秩 LoRA 适配器中，但冻结权重矩阵本就是高秩的，加入残差不影响其结构。残差无需训练，纯计算得到。

2. **通信协议优化**:

    - 功能：降低传输残差矩阵的通信开销
    - 核心思路：$\Delta W_{res}$ 的秩上界为 $k \cdot r$，可用 Gram-Schmidt 正交化分解为两个低秩矩阵传输，而非直接传高维矩阵
    - 设计动机：避免通信开销随模型维度平方增长。实验表明与 FedIT 相比通信开销仅增加 2-8%

3. **最优非精确近似（用于超多客户端场景）**:

    - 功能：当客户端数量很多时，用截断 SVD 近似残差
    - 核心思路：对 $\Delta W_{res}$ 做截断 SVD 保留前 $r'$ 个奇异值，根据 Eckart-Young 定理这是最优低秩近似
    - 设计动机：精确聚合通信成本随客户端数线性增长，超多客户端时用近似可控制通信量

4. **多种赋值策略分析**:

    - 功能：证明存在多种精确聚合的赋值策略
    - 核心思路：对 $A_i$ 和 $B_i$ 的聚合可以有不同组合方式（如只平均 A 保留 B、只平均 B 保留 A 等），每种都能通过调整残差实现精确聚合
    - 设计动机：实验验证了同时平均 A 和 B + 残差修正的策略效果最佳

### 损失函数 / 训练策略
训练策略与标准 LoRA 完全一致，FedEx-LoRA 的改动仅在聚合步骤，不引入任何额外训练开销。

## 实验关键数据

### 主实验

常识推理（Llama-3.2 3B, r=32）:

| 方法 | BoolQ | PIQA | SIQA | HellaS. | WinoG. | ARC-e | ARC-c | OBQA | Avg |
|------|-------|------|------|---------|--------|-------|-------|------|-----|
| Centralized LoRA | 73.45 | 89.65 | 82.23 | 94.41 | 87.97 | 93.88 | 82.76 | 86.60 | 86.37 |
| FedIT | 70.73 | 87.59 | 79.17 | 91.06 | 83.42 | 92.71 | 81.31 | 82.68 | 83.57 |
| FFA-LoRA | 65.78 | 84.22 | 72.41 | 82.27 | 72.53 | 90.36 | 76.28 | 75.00 | 77.35 |
| **FedEx-LoRA** | **73.21** | **89.01** | **81.98** | **94.29** | **87.29** | **93.68** | **82.33** | **86.20** | **85.99** |

算术推理（r=32）:

| 模型 | 方法 | GSM8K | MATH |
|------|------|-------|------|
| Mistral-7B | FedIT | 56.94 | 14.96 |
| Mistral-7B | FFA-LoRA | 56.41 | 14.88 |
| Mistral-7B | **FedEx-LoRA** | **62.62** | **16.54** |
| Gemma-2 9B | FedIT | 74.57 | 37.16 |
| Gemma-2 9B | **FedEx-LoRA** | **76.19** | **39.00** |

### 消融实验

NLU 任务（RoBERTa-base, GLUE, r=4）:

| 方法 | CoLA | RTE | MRPC | SST-2 | QNLI | STS-B | Avg |
|------|------|-----|------|-------|------|-------|-----|
| Centralized LoRA | 64.31 | 75.45 | 87.99 | 94.61 | 92.75 | 90.73 | 84.31 |
| FedIT | 60.82 | 73.64 | 88.48 | 94.61 | 92.07 | 90.91 | 83.42 |
| FFA-LoRA | 59.34 | 70.04 | 87.50 | 94.27 | 91.37 | 90.26 | 82.13 |
| **FedEx-LoRA** | **62.82** | **75.09** | **89.95** | **94.84** | **92.66** | **90.95** | **84.39** |

通信开销（相对 FedEx-LoRA 的参数传输比）:

| 模型 | Full FT | FedEx-LoRA | FedIT | FFA-LoRA |
|------|---------|-----------|-------|----------|
| RoBERTa-base | 7.03× | 1× | 0.98× | 0.97× |
| GPT-2 | 9.48× | 1× | 0.92× | 0.89× |

### 关键发现
- FedEx-LoRA 在所有任务上一致优于 FedIT 和 FFA-LoRA，常识推理平均精度比 FFA-LoRA 高 8.63%、比 FedIT 高 2.42%
- 在 Mistral-7B/GSM8K 上，FedEx-LoRA (62.62) 几乎追平了 Centralized LoRA (62.77)，说明精确聚合基本消除了联邦化造成的性能损失
- 通信开销仅比 FedIT 多 2-8%，远小于全量微调的 7-10×
- 聚合偏差分析显示：偏差随训练轮次增加且在不同层有不同模式，量化了精确聚合的必要性
- 在 r=1 这种极低秩设置下效果更明显（此时聚合偏差占比更大）

## 亮点与洞察
- **问题洞察简洁深刻**："乘积的均值 ≠ 均值的乘积"——一句话揭示了联邦 LoRA 的根本问题。这种数学上简洁的观察转化为实际改进，是优秀工作的标志。
- **解决方案极致简单**：不改变训练过程，不引入超参数，仅在聚合步骤加一个残差。方法的可附加性（plug-in）使其可无缝集成到现有联邦学习框架。
- **可迁移性强**：该思路可直接迁移到 ViT、VLM 等其他模型的联邦微调，也可与差分隐私等隐私保护技术结合。

## 局限与展望
- 超多客户端场景（k 很大）时精确聚合的通信成本线性增长，虽然提出了截断 SVD 近似但未充分验证
- 未在差分隐私设置下测试，虽然作者预期表现良好
- 所有实验均为 IID 数据分布，Non-IID 联邦场景的表现有待验证
- 仅对 NLP 任务做了验证，视觉/多模态任务未覆盖

## 相关工作与启发
- **vs FedIT**: FedIT 直接 FedAvg 平均 A, B 矩阵，存在聚合偏差。FedEx-LoRA 通过残差修正消除偏差，在所有任务上一致超越
- **vs FFA-LoRA**: FFA-LoRA 冻结 A 矩阵来避免偏差，但限制表达力，非隐私场景下效果差。FedEx-LoRA 保留双矩阵训练的灵活性
- **vs 集中式 LoRA**: FedEx-LoRA 几乎追平集中式 LoRA 性能，说明精确聚合基本弥合了联邦与集中式的差距

## 评分
- 新颖性: ⭐⭐⭐⭐ 问题洞察优秀，解决方案虽简单但有数学严谨性
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 RoBERTa 到 Gemma-2 9B 多个模型，多任务多 rank 设置，通信开销分析详尽
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机清晰，数学推导严谨，图表直观
- 价值: ⭐⭐⭐⭐ 联邦 LoRA 的实用改进，方法简单可落地，但应用场景相对垂直

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] L4Q: Parameter Efficient Quantization-Aware Fine-Tuning on Large Language Models](l4q_parameter_efficient_quantization_aware_finetuning.md)
- [\[ACL 2025\] C3A: Parameter-Efficient Fine-Tuning via Circular Convolution](parameter-efficient_fine-tuning_via_circular_convolution.md)
- [\[NeurIPS 2025\] Data Efficient Adaptation in Large Language Models via Continuous Low-Rank Fine-Tuning](../../NeurIPS2025/model_compression/data_efficient_adaptation_in_large_language_models_via_continuous_low-rank_fine-.md)
- [\[NeurIPS 2025\] RefLoRA: Refactored Low-Rank Adaptation for Efficient Fine-Tuning of Large Models](../../NeurIPS2025/model_compression/reflora_refactored_low-rank_adaptation_for_efficient_fine-tuning_of_large_models.md)
- [\[ICML 2025\] Parameter-Efficient Fine-Tuning of State Space Models](../../ICML2025/model_compression/parameter-efficient_fine-tuning_of_state_space_models.md)

</div>

<!-- RELATED:END -->
