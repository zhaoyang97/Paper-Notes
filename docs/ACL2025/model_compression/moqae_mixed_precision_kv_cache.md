---
title: >-
  [论文解读] MoQAE: Mixed-Precision Quantization for Long-Context LLM Inference via Mixture of Quantization-Aware Experts
description: >-
  [ACL 2025][模型压缩][量化] MoQAE 创造性地将不同量化比特宽度配置视为 MoE 中的"专家"，通过轻量路由器学习每个 chunk 的最优量化策略，结合路由冻结和路由共享机制，在几乎不损失精度的情况下大幅减少长上下文推理的 KV cache 内存。 领域现状：长上下文 LLM 推理中，KV cache 是内存…
tags:
  - "ACL 2025"
  - "模型压缩"
  - "量化"
  - "mixed-precision"
  - "MoE"
  - "long-context inference"
  - "routing"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/model_compression/moqae_mixed_precision_kv_cache/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/model_compression/moqae_mixed_precision_kv_cache/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MoQAE: Mixed-Precision Quantization for Long-Context LLM Inference via Mixture of Quantization-Aware Experts

**会议**: ACL 2025  
**arXiv**: [2506.07533](https://arxiv.org/abs/2506.07533)  
**代码**: 无  
**领域**: 模型压缩 / LLM效率  
**关键词**: KV cache quantization, mixed-precision, MoE, long-context inference, routing  
**网页版**: [https://papernotes.org/ACL2025/model_compression/moqae_mixed_precision_kv_cache/](https://papernotes.org/ACL2025/model_compression/moqae_mixed_precision_kv_cache/)  

## 一句话总结
MoQAE 创造性地将不同量化比特宽度配置视为 MoE 中的"专家"，通过轻量路由器学习每个 chunk 的最优量化策略，结合路由冻结和路由共享机制，在几乎不损失精度的情况下大幅减少长上下文推理的 KV cache 内存。

## 研究背景与动机

**领域现状**：长上下文 LLM 推理中，KV cache 是内存瓶颈——128k 上下文时 Llama2-13B 的 KV cache 可达 100GB。现有优化方法包括：剪枝（H2O/StreamingLLM）、系统级管理（vLLM/S3）、量化（KIVI/Atom/KVQuant）。量化是最直接有效的方法。

**现有痛点**：(1) 均匀量化（如 INT4/INT2）对所有 token 用相同比特宽度，重要 token 精度损失大；(2) 混合精度量化（KVQuant/MiKV）可以给重要 token 高比特，但需要复杂耗时的搜索过程来确定最优配置；(3) 现有方法无法兼顾效果和效率。

**核心矛盾**：要确定最优混合精度配置需要搜索（慢），要快就只能均匀量化（精度差）。

**本文目标** 快速且有效地确定 KV cache 的混合精度量化配置。

**切入角度**：将混合精度选择问题转化为 MoE 路由问题——路由器天然具有快速训练和高效推理的特性。

**核心 idea**：用 MoE 路由器自动学习每个 chunk 应该用几比特量化，结合综合损失函数平衡精度和内存。

## 方法详解

### 整体框架
输入文本 → 分成等长 chunk → 每个 LLM block 中，chunk 进入路由器 → 路由器输出每个 token 对各"量化专家"的选择概率 → chunk 内多数投票确定该 chunk 的量化比特宽度 → KV cache 按选定比特宽度量化 → 正常 attention 计算。

### 关键设计

1. **Quantization-Aware Experts**:

    - 功能：将不同量化配置（FP16, INT4, INT2）视为 MoE 中的专家
    - 核心思路：路由器 MLP 接收 chunk $C \in \mathbb{R}^{N \times D}$，输出概率 $\mathcal{P} = f(CW_1 \cdot CW_2)W_3 \in \mathbb{R}^{N \times M}$，每个 token 选最高概率专家，chunk 内多数投票决定该 chunk 的量化策略
    - 设计动机：传统 MoE 逐 token 路由太慢，改为逐 chunk 路由更高效且符合分块处理的实际场景
    - 与传统 MoE 的区别：专家不是 FFN 层而是量化配置，路由结果不激活子网络而是决定量化精度

2. **综合损失函数**:

    - 功能：训练路由器平衡模型精度和内存使用
    - $L = \lambda L_{model} + (1-\lambda) L_{mem}$
    - $L_{model}$：将 NLL 损失乘以路由概率并用 $1/B_j$ 惩罚（低比特专家惩罚更大，因为低比特对精度影响更大）
    - $L_{mem}$：用 $16/B_j$ 惩罚（高比特专家惩罚更大，因为高比特占更多内存）
    - $\lambda$ 控制精度-内存权衡，用户可据需求调整

3. **路由冻结（Routing Freezing, RF）**:

    - 功能：固定第一个 chunk 的量化策略为 FP16
    - 设计动机：LLM 初始 token 的 attention 权重较高（"attention sink"现象），对模型输出有关键影响。冻结初始 chunk 保护这些重要 token 的精度

4. **路由共享（Routing Sharing, RS）**:

    - 功能：不同 LLM block 共享同一路由器的量化策略
    - 设计动机：减少路由器的参数量和推理开销。实验表明不同层的最优量化策略有相似性

### 训练策略
- 冻结 LLM 所有参数，仅微调路由器
- 使用小规模校准数据集
- 训练非常高效轻量

## 实验关键数据

### 主实验：Wikitext2 困惑度（4~16 bit range）

| 方法 | AvgBit | LLaMA-7B | LLaMA-13B | LLaMA2-7B | LLaMA2-13B |
|------|--------|---------|----------|----------|-----------|
| FP16 | 16.00 | 5.68 | 5.09 | 5.11 | 4.57 |
| INT4 | 4.00 | 7.40 | 6.82 | 7.31 | 6.59 |
| KVQuant-4b | 4.00 | 7.13 | 6.65 | 6.70 | 6.11 |
| QoQ-4b-gs128 | 4.00 | 5.89 | 5.25 | 5.89 | 5.24 |
| MiKV | 5.50 | 6.25 | 5.58 | 5.89 | 5.33 |
| **MoQAE-λ0.5** | **4.13** | **5.76** | **5.15** | **5.22** | **4.65** |

### 消融实验

| 配置 | 效果 | 说明 |
|------|------|------|
| MoQAE 完整（RF + RS） | 最佳 | 路由冻结+路由共享 |
| w/o RF（不冻结初始 chunk） | 掉点 | 初始 token 被低比特量化导致精度下降 |
| w/o RS（每层独立路由） | 略好但慢 | 更细粒度但路由开销增加 |
| λ=0.8（偏重精度） | 精度高，内存大 | 更多 chunk 被分配高比特 |
| λ=0.2（偏重内存） | 精度低，内存小 | 更多 chunk 被分配低比特 |

### 关键发现
- **几乎无损的量化**：MoQAE 在平均 4.13 bit 下 PPL 仅比 FP16 略高（5.76 vs 5.68），远优于均匀 INT4（7.40）
- **超越高平均比特的方法**：MoQAE（4.13 bit）优于 MiKV（5.50 bit），说明智能分配比均匀高比特更有效
- **路由冻结对精度保护至关重要**：验证了 attention sink 现象在量化场景下的重要性
- **λ 提供灵活控制**：用户可根据部署场景在精度和内存间灵活权衡

## 亮点与洞察
- **将量化配置搜索转化为 MoE 路由的创意**：这个类比非常巧妙——传统混合精度需要搜索找最优配置，而 MoE 路由本质上就是"为每个输入选择最优处理方式"。这种跨领域的概念迁移值得学习
- **chunk-by-chunk 路由**：比 token-by-token 更高效，且同一 chunk 内 token 通常有相似的重要性，符合局部性假设
- **训练仅微调路由器**：整个 LLM 参数冻结，训练开销极低，部署友好
- **λ 可调的灵活性**：不同部署场景可以用不同 λ，一次训练多场景可用

## 局限与展望
- chunk 大小是固定超参数，不同任务/上下文长度可能需要不同 chunk 大小
- 路由共享可能在层间量化需求差异大时丢失精度
- 仅在 KV cache 上做混合精度，未扩展到权重量化
- 路由器引入的额外计算开销虽小但在极端延迟敏感场景可能不可忽略
- 未与最新的 KV cache 压缩方法（如 MLA/GQA）结合探索

## 相关工作与启发
- **vs KIVI (Liu et al., 2024)**: KIVI 发现 key cache 有 outlier channel 需要 per-channel 量化。MoQAE 在 chunk 粒度做混合精度，二者可互补
- **vs MiKV (Yang et al., 2024)**: MiKV 用 H2O 的 attention score 标准确定重要 token，但搜索慢。MoQAE 用训练好的路由器直接选择，推理时零搜索开销
- **vs MoICE (Lin et al., 2024)**: MoICE 用 MoE 做 RoPE 的基底选择，启发了 MoQAE 用 MoE 做量化配置选择

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将量化配置视为 MoE 专家的创意非常新颖
- 实验充分度: ⭐⭐⭐⭐ 多模型多数据集对比全面，消融充分
- 写作质量: ⭐⭐⭐⭐ 整体清晰，方法描述详细
- 价值: ⭐⭐⭐⭐ 为长上下文推理的 KV cache 压缩提供了实用方案

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] APB: Accelerating Distributed Long-Context Inference by Passing Compressed Context Blocks across GPUs](apb_distributed_long_context.md)
- [\[ACL 2025\] EfficientQAT: Efficient Quantization-Aware Training for Large Language Models](efficientqat.md)
- [\[ICCV 2025\] MixA-Q: Revisiting Activation Sparsity for Vision Transformers from a Mixed-Precision Quantization Perspective](../../ICCV2025/model_compression/mixa-q_revisiting_activation_sparsity_for_vision_transformers_from_a_mixed-preci.md)
- [\[NeurIPS 2025\] ChunkKV: Semantic-Preserving KV Cache Compression for Efficient Long-Context LLM Inference](../../NeurIPS2025/model_compression/chunkkv_semanticpreserving_kv_cache_compression_for_efficien.md)
- [\[ACL 2025\] EAC-MoE: Expert-Selection Aware Compressor for Mixture-of-Experts Large Language Models](eac_moe_expert_aware_compression.md)

</div>

<!-- RELATED:END -->
