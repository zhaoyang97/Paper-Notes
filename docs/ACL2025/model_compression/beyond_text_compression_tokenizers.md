---
title: >-
  [论文解读] Beyond Text Compression: Evaluating Tokenizers Across Scales
description: >-
  [ACL 2025][模型压缩][tokenizer evaluation] 本文系统评估了 6 种 tokenizer 在 350M 和 2.7B 参数模型上的影响，发现 tokenizer 选择对英文任务影响极小但对多语言任务（如机器翻译）有显著且跨尺度一致的影响，并提出了基于 Zipf 定律的新型内在评估指标，比文本压缩率能更好地预测多语言场景下的下游性能。
tags:
  - "ACL 2025"
  - "模型压缩"
  - "tokenizer evaluation"
  - "scaling consistency"
  - "Zipf's law"
  - "multilingual"
  - "text compression"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/model_compression/beyond_text_compression_tokenizers/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/model_compression/beyond_text_compression_tokenizers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Text Compression: Evaluating Tokenizers Across Scales

**会议**: ACL 2025  
**arXiv**: [2506.03101](https://arxiv.org/abs/2506.03101)  
**代码**: 无  
**领域**: LLM效率 / 模型压缩 / Tokenizer评估  
**关键词**: tokenizer evaluation, scaling consistency, Zipf's law, multilingual, text compression  
**网页版**: [https://papernotes.org/ACL2025/model_compression/beyond_text_compression_tokenizers/](https://papernotes.org/ACL2025/model_compression/beyond_text_compression_tokenizers/)  

## 一句话总结
本文系统评估了 6 种 tokenizer 在 350M 和 2.7B 参数模型上的影响，发现 tokenizer 选择对英文任务影响极小但对多语言任务（如机器翻译）有显著且跨尺度一致的影响，并提出了基于 Zipf 定律的新型内在评估指标，比文本压缩率能更好地预测多语言场景下的下游性能。

## 研究背景与动机

**领域现状**：Tokenizer 是 LLM 训练的基础决策，但实践中很多模型直接复用已有 tokenizer（如 Llama 用 Phi-3-mini 的），很少有系统的选择依据。

**现有痛点**：
   - **外在评估太贵**：要训练完整模型才能评估 tokenizer 质量，无法快速迭代
   - **压缩率不可靠**：文本压缩率常被当作 tokenizer 质量的代理指标，但近期研究质疑其鲁棒性
   - **多语言评估不足**：已有评估多局限于单语或分类任务

**核心矛盾**：需要低成本的内在指标来预测 tokenizer 对下游任务的影响，但现有指标（主要是压缩率）在多语言和生成任务上预测性差

**本文目标** (1) tokenizer 差异是否跨模型尺度一致？(2) 什么内在指标能可靠预测下游性能？

**切入角度**：利用 scaling consistency——如果 tokenizer 差异真的重要，那么在小模型上就应该能观察到，并且这种差异在大模型上应该保持一致

**核心 idea**：用 350M 模型的 tokenizer 性能排序来预测 2.7B 模型的排序（节省 85% 计算成本），并提出基于 Zipf 定律的内在指标族来替代单一压缩率。

## 方法详解

### 整体框架
6 种 tokenizer（4 种英文为主 + 2 种多语言）× 2 种模型规模（350M/2.7B）→ 在 3 类下游任务（选择题/摘要/翻译）上评估 → 与 5 种内在指标进行相关性分析。

### 关键设计

1. **Scaling Consistency 实验设计**：

    - 功能：隔离 tokenizer 影响——所有模型使用相同架构、数据、训练配置，唯一变量是 tokenizer
    - 核心思路：在同一数据（FineWeb 100B token）上训练 12 个模型（6 tokenizer × 2 scale），比较性能排序的跨尺度一致性（用 Kendall's τ 度量）
    - 设计动机：小模型（350M）训练成本仅为大模型（2.7B）的 ~15%，如果排序一致，就可以低成本筛选 tokenizer

2. **基于 Zipf 定律的内在指标**：

    - 功能：提出 4 种新指标补充文本压缩率
    - **Cardinality（唯一 token 数）**：分词后产生的唯一 token 种类数，反映词表覆盖度和是否过度依赖 byte-level fallback
    - **Rank-frequency AUC**：log-log 秩-频率曲线下面积（Simpson 法则积分）
    - **Slope**：log-log 秩-频率的线性拟合斜率，理想 Zipfian 分布为 -1
    - **Power Law**：拟合线性函数的 MAE，度量 token 分布偏离 Zipf 定律的程度
    - 设计动机：自然语言的词频分布遵循 Zipf 定律，token 分布越接近 Zipfian，越有利于语言模型学习

3. **两阶段预测框架**：

    - 功能：组合多个内在指标形成可靠的 tokenizer 评估框架
    - 核心思路：先用各指标独立排名，再通过组合（如多指标投票/加权）得到综合排名
    - 与传统方法的区别：不依赖单一压缩率指标，而是捕获 tokenizer 行为的多个方面

### 训练策略
- 基于 GPT-3 配置的 decoder-only Transformer
- 350M 参数：24 层，1024 维，16 头；2.7B 参数：32 层，2560 维，32 头
- 训练数据：FineWeb 100B GPT-2 token 子集（英文为主）
- 所有模型固定 batch size = 2M token

## 实验关键数据

### 主实验（选择题 benchmark）

| Tokenizer | 类型 | 350M Avg(R) | 2.7B Avg(R) | 英文影响 |
|-----------|------|-----------|-----------|---------|
| Phi-3-mini | 英文 | 48.0 | 54.7 | 微小 |
| GPT-2 | 英文 | 49.0 | 55.3 | 微小 |
| GPT-NeoX | 英文 | 48.8 | 55.6 | 微小 |
| Falcon | 英文 | 48.7 | **56.3** | 微小 |
| tiktoken | 多语 | 48.9 | 55.9 | 微小 |
| Aya 23 | 多语 | 49.2 | 56.0 | 微小 |

机器翻译（MetricX ↓ = 越低越好）：

| Tokenizer | 350M MT Avg | 2.7B MT Avg | 排名变化 |
|-----------|------------|------------|---------|
| Aya 23 | **8.7** | **6.8** | 一致第1 |
| GPT-2 | 14.5 | 9.6 | |
| GPT-NeoX | 11.3 | 8.7 | |
| Phi-3-mini | 10.0 | 7.2 | |

### 内在指标与下游性能的 Spearman 相关性

| 指标 | 选择题 | 摘要 | 机器翻译 |
|------|--------|------|----------|
| compression | **-0.59** | -0.09 | 0.77** |
| cardinality | 0.29 | -0.09 | **-0.79** |
| auc | 0.19 | 0.14 | 0.77** |
| power law | 0.0 | 0.14 | 0.78** |
| slope | 0.0 | -0.43 | -0.44 |

### 关键发现
- **Tokenizer 选择对英文任务几乎无影响**：6 种 tokenizer 在选择题和摘要任务上性能差异极小，且排序不跨尺度一致
- **对多语言任务影响显著且跨尺度一致**：机器翻译中 Kendall's τ = 0.87（显著），排序在 350M 和 2.7B 间高度一致
- **Aya 23（多语言 tokenizer）在 350M 上的翻译性能可媲美甚至超过 GPT-2 在 2.7B 上的性能**——好 tokenizer 能弥补 5 倍的参数差距
- **Cardinality 是最强的多语言预测指标**（ρ = -0.79），比传统压缩率更可靠
- **压缩率对英文生成任务无预测力**（ρ = -0.09），挑战了"压缩率越好，性能越好"的传统认知

## 亮点与洞察
- **"Tokenizer 选择对英文不重要"这一发现本身就很有价值**：意味着英文场景下可以放心使用多语言 tokenizer 而不损失性能，为构建universal tokenizer 提供了实证支持
- **Zipf 定律视角评估 tokenizer 的新思路很有启发性**：将语言学统计规律引入 tokenizer 评估，提供了超越压缩率的理论依据。可迁移到其他序列建模的"vocabulary"评估（如 codebook 评估）
- **实验设计非常干净**：严格控制变量，12 个模型只有 tokenizer 不同，是 tokenizer 研究的好范例

## 局限与展望
- **训练数据以英文为主**：FineWeb 是英文数据，多语言 tokenizer 的优势可能在多语言预训练数据上更大
- **只测了 350M 和 2.7B 两个尺度**：不确定在 7B+ 规模是否仍有同样的 scaling consistency
- **Zipfian 指标在英文上无效**：所有 tokenizer 在英文文本上的 Zipf 分布都很相似，指标失去区分度
- **未考虑训练效率**：大词表（Aya 23 256k）虽然翻译性能好，但训练和推理成本更高

## 相关工作与启发
- **vs Goldman et al. (2024)**：Goldman 认为压缩率强预测英文生成性能，本文用更大规模实验证伪了这一结论
- **vs Ali et al. (2024)**：Ali 的多语言 tokenizer 评估局限于分类任务，本文扩展到生成任务并发现了更强的影响
- **vs Schmidt et al. (2024)**：两者都质疑压缩率的可靠性，本文进一步提出了替代指标

## 评分
- 新颖性: ⭐⭐⭐⭐ Zipf 定律指标是新颖的切入角度，scaling consistency 实验设计精巧
- 实验充分度: ⭐⭐⭐⭐⭐ 6 tokenizer × 2 scale × 3 task 类型，非常系统全面
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，统计分析严谨，表格丰富
- 价值: ⭐⭐⭐⭐ 对 LLM 开发者选择 tokenizer 有直接指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Low-Rank Interconnected Adaptation across Layers](low-rank_interconnected_adaptation_across_layers.md)
- [\[ACL 2025\] APB: Accelerating Distributed Long-Context Inference by Passing Compressed Context Blocks across GPUs](apb_distributed_long_context.md)
- [\[CVPR 2025\] MXNorm: Reusing MXFP block scales for efficient tensor normalisation](../../CVPR2025/model_compression/mxnorm_reusing_mxfp_block_scales_for_efficient_tensor_normalisation.md)
- [\[ACL 2025\] Beyond Logits: Aligning Feature Dynamics for Effective Knowledge Distillation](beyond_logits_aligning_feature_dynamics_for_effective_knowledge_distillation.md)
- [\[ACL 2025\] Flipping Knowledge Distillation: Leveraging Small Models' Expertise to Enhance LLMs in Text Matching](flipping_kd_small_to_large.md)

</div>

<!-- RELATED:END -->
