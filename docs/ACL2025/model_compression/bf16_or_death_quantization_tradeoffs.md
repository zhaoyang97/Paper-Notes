---
title: >-
  [论文解读] "Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization
description: >-
  [ACL 2025][模型压缩][量化] 这是迄今最全面的 LLM 量化实证研究，在 Llama-3.1 全系列（8B/70B/405B）上对 FP8/INT8/INT4 进行了超过 50 万次评估，发现 FP8 几乎无损、INT8 仅降 1-3%、INT4 出奇地有竞争力，并给出了不同部署场景的量化格式选择建议。
tags:
  - "ACL 2025"
  - "模型压缩"
  - "量化"
  - "FP8"
  - "INT8"
  - "INT4"
  - "inference benchmark"
  - "vLLM"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/model_compression/bf16_or_death_quantization_tradeoffs/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/model_compression/bf16_or_death_quantization_tradeoffs/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# "Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization

**会议**: ACL 2025  
**arXiv**: [2411.02355](https://arxiv.org/abs/2411.02355)  
**代码**: 无  
**领域**: 模型压缩 / LLM效率  
**关键词**: LLM quantization, FP8, INT8, INT4, inference benchmark, vLLM  
**网页版**: [https://papernotes.org/ACL2025/model_compression/bf16_or_death_quantization_tradeoffs/](https://papernotes.org/ACL2025/model_compression/bf16_or_death_quantization_tradeoffs/)  

## 一句话总结
这是迄今最全面的 LLM 量化实证研究，在 Llama-3.1 全系列（8B/70B/405B）上对 FP8/INT8/INT4 进行了超过 50 万次评估，发现 FP8 几乎无损、INT8 仅降 1-3%、INT4 出奇地有竞争力，并给出了不同部署场景的量化格式选择建议。

## 研究背景与动机

**领域现状**：LLM 量化已成为最主流的推理加速技术。主要量化格式包括 W8A8-FP（Hopper GPU）、W8A8-INT（Ampere GPU）、W4A16-INT（权重 4 比特）。但不同格式的精度-性能权衡缺乏系统性基准测试。

**现有痛点**：(1) 先前研究（如 Lee et al., 2024b）声称 W8A8-INT 性能显著差于 FP8，导致社区误解（如对 405B 量化模型的怀疑）；(2) 大多数评估仅使用学术基准，不反映真实部署场景；(3) 研究中超参数不优导致误导性结论（如 AWQ 优于 GPTQ 的结论）；(4) 缺乏结合推理性能（延迟/吞吐量）的综合分析。

**核心矛盾**：社区对量化存在 "BF16 or nothing" 的偏见——不确定量化是否足够好，导致了部署浪费。

**本文目标** 提供数据驱动的量化格式选择指南：各格式精度损失到底多少？在不同硬件/场景下哪个格式最优？

**切入角度**：构建覆盖学术/真实/文本相似性的全面评估体系，在 3 种 GPU（A6000/A100/H100）上做推理性能测试。

**核心 idea**：通过超 50 万次评估回答"量化到底损失多少"——答案是：远比大家想象的少。

## 方法详解

### 整体框架
这不是方法论文，而是系统性实证研究。框架：三种量化格式（W8A8-FP/W8A8-INT/W4A16-INT）× Llama-3.1 全系列（8B/70B/405B）× 多维度评估（学术基准/真实任务/文本相似性/推理性能）× 三种 GPU。

### 关键设计

1. **评估体系**:

    - **学术基准**：Open LLM Leaderboard V1（GSM/MMLU/ARC/Winogrande/HellaSwag/TruthfulQA）+ V2（MMLU-Pro/GPQA/BBH/MuSR/MATH/IFEval）
    - **真实基准**：Arena-Hard-Auto（500 复杂提示）、HumanEval/HumanEval+（代码生成）、RULER（长上下文 4k-128k）
    - **文本相似性**：ROUGE-1/ROUGE-L/BERTScore/STS，分析量化模型与原始模型在相同提示下输出的语义/结构一致性

2. **量化算法优化**:

    - **W8A8-FP**：动态逐 token 激活量化 + 对称权重量化，无需校准数据
    - **W8A8-INT**：GPTQ 对称权重量化 + 动态逐 token 激活量化 + SmoothQuant（对 70B 必要）
    - **W4A16-INT**：GPTQ + MSE 最优裁剪 + 128 元素分组 + 高质量校准数据（OpenPlatypus）
    - 纠正先前 AWQ vs GPTQ 的误解：GPTQ 配合 MSE 裁剪和好的校准数据，在真实任务上胜出

3. **推理性能评估**:

    - 7 种部署场景：同步/异步、不同并发数
    - vLLM 框架，3 种 GPU：A6000/A100/H100

## 实验关键数据

### 主实验：学术与真实基准精度

| 量化格式 | Llama-3.1-8B Leaderboard V1/V2 | Arena-Hard | HumanEval |
|---------|-------------------------------|-----------|-----------|
| BF16 | 74.06 / 27.62 | 25.8 | 67.3 |
| W8A8-FP | ≈BF16（误差范围内） | ≈BF16 | ≈BF16 |
| W8A8-INT | 73.x / 27.x（1-3%↓） | 24.x | 65.x |
| W4A16-INT(GPTQ) | 73.11 / 26.53 | 24.0 | 67.1 |
| W4A16-INT(AWQ) | 72.69 / 27.40 | 22.3 | 63.0 |

### 消融：GPTQ vs AWQ

| 对比维度 | GPTQ | AWQ | 说明 |
|---------|------|-----|------|
| 学术基准平均 | ≈AWQ | ≈GPTQ | 基本持平 |
| Arena-Hard | +1.7 | 基线 | 真实任务 GPTQ 更好 |
| HumanEval | +4.1 | 基线 | 代码生成 GPTQ 显著更好 |
| MBPP | +3.0 | 基线 | 代码生成再次验证 |

### 关键发现
- **FP8 几乎无损**：在所有模型规模和所有基准上，FP8 结果在评估误差范围内等同于 BF16。仅需 RTN 量化无需校准数据
- **INT8 远好于先前报告**：先前声称的 10+% 下降实际只有 1-3%，关键在于正确使用 SmoothQuant 和高质量校准数据
- **INT4 出奇地好**：W4A16-INT 与 W8A8-INT 精度相当甚至更好，且只需一半权重内存
- **GPTQ > AWQ 在真实任务**：MSE 最优裁剪 + 高质量校准是关键，推翻了社区 AWQ 更好的假设
- **文本相似性**：大模型量化后的文本输出与原始几乎一致（BERTScore >0.95），小模型有中等结构变异但语义保持
- **部署建议**：同步场景用 W4A16（最低延迟），异步高吞吐用 W8A8（最大吞吐），混合场景视具体比例决定

## 亮点与洞察
- **"超参数很重要"的教训**：很多先前研究关于量化格式的结论其实是超参数没调好（如 GPTQ 默认 absmax 而非 MSE 裁剪，用 C4 而非高质量数据）。这提醒我们做对比实验时要确保基线足够强
- **实证驱动的部署指南**：不是理论分析而是 50 万次实际评估得出的结论，可直接指导工业部署
- **打破 "BF16 or nothing" 迷思**：用大量证据表明量化并不可怕，FP8 无损、INT8 近无损，为社区降低了量化采用的心理门槛
- **文本相似性分析**：超越传统的准确率指标，分析生成文本的结构和语义一致性，是评估量化影响的新维度

## 局限与展望
- 仅评估了 Llama-3.1 系列，其他架构（如 Qwen、Mistral）的结论可能不同
- FP8 结论仅适用于 Hopper 架构 GPU，较旧 GPU 无法使用
- 未评估更极端的低比特（2-bit/3-bit）量化
- 推理性能测试基于 vLLM 特定版本（0.6.4），框架优化可能影响结论
- 未考虑量化模型的微调场景

## 相关工作与启发
- **vs Lee et al. (2024b)**: 之前最接近的研究，但声称 W8A8-INT 显著劣于 FP8。本文通过正确调参将差距从 10+ 点缩小到 0.7 点
- **vs AWQ (Lin et al., 2024)**: AWQ 在学术论文中被广泛推荐，但本文证明 GPTQ+MSE 裁剪+好数据在真实任务上更优
- **vs SmoothQuant (Xiao et al., 2022)**: SmoothQuant 解决了激活量化的异常值问题，本文证实它对 W8A8-INT 中大模型（70B）是必要的

## 评分
- 新颖性: ⭐⭐⭐ 不是方法创新而是实证贡献，但全面性前所未有
- 实验充分度: ⭐⭐⭐⭐⭐ 50 万次评估，覆盖学术/真实/文本/推理四维度，三种 GPU
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，发现明确，部署建议实用
- 价值: ⭐⭐⭐⭐⭐ 对工业界量化部署决策有直接指导价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] MoQAE: Mixed-Precision Quantization for Long-Context LLM Inference via Mixture of Quantization-Aware Experts](moqae_mixed_precision_kv_cache.md)
- [\[ICML 2025\] FlatQuant: Flatness Matters for LLM Quantization](../../ICML2025/model_compression/flatquant_flatness_matters_for_llm_quantization.md)
- [\[ACL 2025\] Compression in Transformer Language Models Has a Surprising Relationship with Performance](compression_in_transformer_language_models_has_a_surprising_relationship_with_pe.md)
- [\[ICLR 2026\] Multi-View Encoders for Performance Prediction in LLM-Based Agentic Workflows](../../ICLR2026/model_compression/multi-view_encoders_for_performance_prediction_in_llm-based_agentic_workflows.md)
- [\[ACL 2025\] EfficientQAT: Efficient Quantization-Aware Training for Large Language Models](efficientqat.md)

</div>

<!-- RELATED:END -->
