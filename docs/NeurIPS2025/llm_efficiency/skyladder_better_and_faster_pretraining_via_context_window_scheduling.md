---
title: >-
  [论文解读] SkyLadder: Better and Faster Pretraining via Context Window Scheduling
description: >-
  [NeurIPS 2025][LLM效率][上下文窗口调度] 通过上下文窗口短到长的渐进式调度策略 SkyLadder，在固定计算量下实现更优的预训练效率（节省 22% 训练时间）和更好的模型性能（+3.7%），反驳了"长上下文=好性能"的业界信念。 领域现状：LLM 的上下文窗口不断扩大（GPT 512→Llama-3 8…
tags:
  - "NeurIPS 2025"
  - "LLM效率"
  - "上下文窗口调度"
  - "预训练效率"
  - "长上下文"
  - "注意力机制"
  - "训练稳定性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_efficiency/skyladder_better_and_faster_pretraining_via_context_window_scheduling/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_efficiency/skyladder_better_and_faster_pretraining_via_context_window_scheduling/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SkyLadder: Better and Faster Pretraining via Context Window Scheduling

**会议**: NeurIPS 2025  
**arXiv**: [2503.15450](https://arxiv.org/abs/2503.15450)  
**代码**: [https://github.com/sail-sg/SkyLadder](https://github.com/sail-sg/SkyLadder)  
**领域**: LLM效率  
**关键词**: 上下文窗口调度, 预训练效率, 长上下文, 注意力机制, 训练稳定性  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_efficiency/skyladder_better_and_faster_pretraining_via_context_window_scheduling/](https://papernotes.org/NeurIPS2025/llm_efficiency/skyladder_better_and_faster_pretraining_via_context_window_scheduling/)  

## 一句话总结
通过上下文窗口短到长的渐进式调度策略 SkyLadder，在固定计算量下实现更优的预训练效率（节省 22% 训练时间）和更好的模型性能（+3.7%），反驳了"长上下文=好性能"的业界信念。

## 研究背景与动机

**领域现状**：LLM 的上下文窗口不断扩大（GPT 512→Llama-3 8K→128K+），但缺乏固定 token 预算下的公平对比实验。

**现有痛点**：在严格控制条件下，短上下文模型在标准基准上*始终*优于长上下文模型——这与业界普遍认知相悖。

**核心矛盾**：模型需要同时具备标准任务表现和长序列处理能力，但两者在固定预算下的平衡策略未系统探索。

**本文目标**：如何既充分利用短上下文的训练效率优势，又保证模型最终获得长序列理解能力？

**切入角度**：类比课程学习——从短上下文（简单）渐进到长上下文（复杂），让模型先学好基础再扩展能力。

**核心 idea**：通过修改注意力掩码实现短到长的渐进式窗口调度，不改变数据、不改架构，仅调度策略即可双赢。

## 方法详解

### 整体框架
SkyLadder 将预训练分为渐进式阶段：从极短窗口（32 token）开始，线性扩展至目标窗口（8K/32K），通过块状注意力掩码 $M_{ij}$ 控制每步的有效上下文长度。

### 关键设计

1. **线性窗口扩展策略**:

    - 功能：按固定速率逐步增大有效上下文窗口
    - 核心思路：$w(t) = \min(w_e, w_s + \lfloor\alpha t\rfloor)$，其中 $w_s=32$（初始），$w_e$=目标窗口，$\alpha=1/8$（扩展速率）。通过块状注意力掩码实现，不改变数据打包
    - 设计动机：线性调度在 6 种策略（线性/正弦/指数/阶梯/连续微调/Dataset Decomposition）中表现最优

2. **块状注意力掩码**:

    - 功能：限制每个位置只能 attend 到当前窗口内的前序 token
    - 核心思路：$M_{ij} = 0$ if $\lfloor i/w \rfloor \cdot w \leq j \leq i$, else $-\infty$。可与 IntraDoc Mask 等策略正交组合
    - 设计动机：掩码实现的优势——不需要重新打包数据，不引入领域偏差（vs Dataset Decomposition 按长度分段会偏向书籍等长文本领域）

3. **训练稳定性增益**:

    - 功能：短窗口阶段提供更稳定的训练动态
    - 核心思路：短窗口时损失波动度 0.023 vs 长窗口 0.041（×1.78），梯度范数更低更一致
    - 设计动机：注意力 logits 在长序列时容易爆炸，渐进扩展让模型平稳适应

### 损失函数 / 训练策略
标准语言模型损失，无额外损失项。核心超参：$w_s=8$（更大调度空间），$\alpha=1/8$（平衡短长任务），线性调度。与学习率调度正交。

## 实验关键数据

### 主实验（1B模型，100B tokens）

| 方法 | 平均准确度 | ARC-E | HellaSwag | MMLU | 提升 |
|------|----------|-------|----------|------|------|
| Random 基线 | 46.3% | 58.0 | 43.0 | 29.9 | - |
| **+ SkyLadder** | **50.0%** | **65.4** | **47.0** | **32.4** | **+3.7%** |
| IntraDoc 基线 | 47.4% | 61.8 | 45.6 | 30.5 | - |
| + SkyLadder | 49.3% | 64.8 | 47.9 | 31.8 | +1.9% |

### 消融实验

| 扩展速率 $\alpha$ | 标准任务 | 长任务 | 训练时间节省 |
|---|---|---|---|
| 1/12 (最慢) | 46.8 | 13.1 | 15% |
| **1/8 (默认)** | **48.6** | **14.1** | **13.1%** |
| 1 (最快) | 47.2 | 12.3 | 8% |

### 规模扩展性

| 模型大小 | 基线 | + SkyLadder | 提升 |
|---------|------|-----------|------|
| 120M | 40.1% | 41.2% | +1.1% |
| 360M | 47.2% | 49.6% | +2.4% |
| **3B** | **57.0%** | **60.5%** | **+3.5%** |

模型越大提升越明显。32K 窗口场景：训练时间节省 22.2%，FLOPs 节省 26.3%。

### 关键发现
- **反直觉**：固定 token 预算下，短上下文模型在标准基准上始终优于长上下文模型
- **双赢**：SkyLadder 同时提升性能和效率——3B 模型 +3.5% 准确率且省 22% 时间
- **IntraDoc 本质**：成功不是因为去噪，而是隐式产生了更短的窗口分布
- **训练稳定性**：短窗口训练更稳定（损失波动低 44%，梯度范数低 20%）

## 亮点与洞察
- **颠覆认知**：严格对照实验证明"更大上下文≠更好性能"，对预训练策略有根本性启示
- **极致简洁**：仅修改注意力掩码，不改数据/架构/损失函数，3 个超参数即可使用
- **训练稳定性视角**：首次量化短窗口的稳定性优势（损失波动、梯度范数、注意力 logits），解释了性能提升的机制

## 局限与展望
- 最大模型规模仅 3B，未在 13B/70B 级别验证
- 缺乏理论解释：为什么线性调度最优？
- 长任务评估依赖合成基准（RULER），自然长文本评估不足
- 超参数与模型大小/数据质量的关系未系统探索

## 相关工作与启发
- **vs Dataset Decomposition**: 按长度分段数据会引入领域偏差（长文=书籍），SkyLadder 不改变数据分布
- **vs 连续微调方案**（YaRN, ProLong）：从零训练 vs 微调已有模型，SkyLadder 避免微调成本
- **vs GrowLength (Jin 2023)**: 仅在 400M 模型验证，SkyLadder 首次在 3B 规模系统验证

## 评分
- 新颖性: ⭐⭐⭐⭐ 思想源于课程学习不算全新，但颠覆长上下文认知的实证发现有创新价值
- 实验充分度: ⭐⭐⭐⭐⭐ 控制变量严谨，消融全面，120M→3B 跨规模验证，代码公开
- 写作质量: ⭐⭐⭐⭐ 逻辑清晰，图表信息密度高，训练稳定性的量化分析深入
- 价值: ⭐⭐⭐⭐⭐ 直接可用的工程方案，22%加速+3.7%提升的双重收益，对工业界预训练直接适用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](../../ACL2025/llm_efficiency/smarter_better_faster_longer_a_modern_bidirectional_encoder_for_fast_memory_effi.md)
- [\[NeurIPS 2025\] FlowMoE: A Scalable Pipeline Scheduling Framework for Distributed Mixture-of-Experts Training](flowmoe_a_scalable_pipeline_scheduling_framework_for_distributed_mixture-of-expe.md)
- [\[NeurIPS 2025\] Advancing Expert Specialization for Better MoE](advancing_expert_specialization_for_better_moe.md)
- [\[ICML 2025\] EasyInv: Toward Fast and Better DDIM Inversion](../../ICML2025/llm_efficiency/easyinv_toward_fast_and_better_ddim_inversion.md)
- [\[NeurIPS 2025\] Long-Context Modeling with Dynamic Hierarchical Sparse Attention for On-Device LLMs](long-context_modeling_with_dynamic_hierarchical_sparse_attention_for_on-device_l.md)

</div>

<!-- RELATED:END -->
