---
title: >-
  [论文解读] LIMOPro: Reasoning Refinement for Efficient and Effective Test-time Scaling
description: >-
  [NeurIPS 2025][LLM推理][reasoning refinement] 提出PIR（基于困惑度的重要性精炼）框架，将LRM蒸馏的推理链分为"渐进推理"和"功能性步骤"（验证/多方法验证/纠错）两类，仅裁剪低PIR值的功能性步骤而完整保留渐进推理骨架，使微调后的模型在AIME/AMC/GPQA上准确率提升0.9%-6.6%同时token减少3%-41%，效率最高提升71%。
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "reasoning refinement"
  - "chain-of-thought"
  - "剪枝"
  - "test-time scaling"
  - "efficient reasoning"
  - "PIR"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/limopro_reasoning_refinement_for_efficient_and_effective_test-time_scaling/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/limopro_reasoning_refinement_for_efficient_and_effective_test-time_scaling/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LIMOPro: Reasoning Refinement for Efficient and Effective Test-time Scaling

**会议**: NeurIPS 2025  
**arXiv**: [2505.19187](https://arxiv.org/abs/2505.19187)  
**代码**: [LIMOPro](https://github.com/) (论文中提及)  
**领域**: LLM推理 / 高效推理  
**关键词**: reasoning refinement, chain-of-thought, perplexity-based pruning, test-time scaling, efficient reasoning, PIR  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/limopro_reasoning_refinement_for_efficient_and_effective_test-time_scaling/](https://papernotes.org/NeurIPS2025/llm_reasoning/limopro_reasoning_refinement_for_efficient_and_effective_test-time_scaling/)  

## 一句话总结
提出PIR（基于困惑度的重要性精炼）框架，将LRM蒸馏的推理链分为"渐进推理"和"功能性步骤"（验证/多方法验证/纠错）两类，仅裁剪低PIR值的功能性步骤而完整保留渐进推理骨架，使微调后的模型在AIME/AMC/GPQA上准确率提升0.9%-6.6%同时token减少3%-41%，效率最高提升71%。

## 研究背景与动机
**LRM长推理链冗余严重**：DeepSeek-R1、QwQ等大推理模型产生的CoT包含大量验证、纠错、多方法验证等功能性步骤，模拟了人类解题过程但极大增加了推理开销

**蒸馏传导冗余**：用这些冗长推理链做SFT会让目标模型也学会同样冗长的推理行为，推理时间和算力成本显著增加

**盲目压缩损害质量**：现有方法（如SPIRIT）不区分步骤类型统一按困惑度裁剪，可能误删关键的渐进推理步骤导致准确率下降

**效率-效果权衡未被解决**：test-time scaling的实际部署需要在推理质量和响应延迟间取得平衡

**功能性步骤的价值异质**：同一类型的功能性步骤（如验证）对最终答案的重要性差异很大，需要量化评估而非启发式删除

**跨数据源泛化需求**：不同基础模型蒸馏的推理链有不同特点（Gemini 71.4%为渐进推理 vs DeepSeek-R1仅59.7%），需要通用框架

## 方法详解
PIR框架包含四个阶段的流水线：

### 1. 推理链分割与分类
- 用Claude 3.7 Sonnet将推理链分割为逻辑步骤（每步包含多个连贯句子）
- 二阶段分类：先规则匹配语言标志词（"Let me check"→验证，"I made a mistake"→纠错），再用Claude对无显式标志的步骤做上下文分析
- 四类推理模式：**渐进推理**（前向链式推导，必须保留）、**验证**（检查已有计算）、**多方法验证**（换方法重算）、**纠错**（修正错误）
- 人工验证：随机抽检5%步骤，4名研究生独立评估，93.4%步骤分类正确

### 2. PIR指标计算
- 核心思想：移除某步骤后答案困惑度变化越大，该步骤越重要
- PIR(xi) = log(PPL(R\{xi}) / PPL(R))
- PPL用Qwen2.5-32B-Instruct计算，衡量移除步骤i后模型对正确答案的置信度变化
- PIR值越高→步骤越重要（移除后答案置信度剧降）

### 3. 选择性裁剪
- **核心原则**：所有渐进推理步骤完整保留，仅对功能性步骤按PIR值排序裁剪
- 按预设比例阈值移除PIR值最低的功能性步骤
- 最优裁剪比例在0.2-0.3，过高（0.8）虽然长度减少最多但准确率下降

### 4. 数据集构建与微调
- 将PIR应用于LIMO（DeepSeek-R1蒸馏）、S1K（Gemini蒸馏）、LIMO-V2（QwQ蒸馏）三个数据集
- 生成优化版LIMO-P、S1K-P、LIMO-V2-P用于SFT

## 实验关键数据

| 模型 | AIME ACC↑ | AIME TOK↓ | AIME EFF↑ | AMC ACC↑ | GPQA ACC↑ | GPQA TOK↓ |
|------|-----------|-----------|-----------|----------|-----------|-----------|
| S1-32B | 37.9 | 6646 | 5.71E-5 | 80.9 | 60.7 | 4172 |
| **S1-32B-P** | **42.1**(+4.2) | **4716**(-29%) | **8.92E-5**(+56%) | **83.1**(+2.2) | **61.6**(+0.9) | **2472**(-41%) |
| LIMO | 56.7 | 12497 | 4.53E-5 | 91.9 | 67.2 | 7173 |
| **LIMO-P** | **63.3**(+6.6) | **10588**(-15%) | **5.98E-5**(+32%) | **93.8**(+1.9) | **71.2**(+4.0) | **6969**(-3%) |
| LIMO-V2 | 66.3 | 13896 | − | 94.4 | 70.2 | 8035 |
| **LIMO-V2-P** | **71.2**(+4.9) | **12163**(-12%) | − | **96.6**(+2.2) | **74.2**(+3.0) | **6968**(-13%) |

| 方法对比(S1K) | AIME ACC | AIME TOK | GPQA ACC | GPQA EFF |
|-------------|----------|----------|----------|----------|
| S1-32B (baseline) | 37.9 | 6646 | 60.7 | 1.46E-4 |
| S1-PROMPT | 36.7 | 8013 | 58.0 | 2.03E-4 |
| S1-SPIRIT (全步骤裁剪) | 37.1 | 4906 | 60.1 | 2.13E-4 |
| S1-RULE (随机裁剪功能步骤) | 36.7 | 4807 | 58.1 | 1.51E-4 |
| **S1-32B-P (PIR)** | **42.1** | **4716** | **61.6** | **2.49E-4** |

## 亮点
- **"少即是多"的反直觉发现**：删除低价值推理步骤反而提升准确率，说明冗余功能性步骤可能干扰模型学习
- **区分步骤类型是关键**：PIR明确区分渐进推理和功能性步骤，比SPIRIT的无差别裁剪在AIME上高出5个点
- **效率提升惊人**：S1-32B-P在GPQA上效率提升71%（准确率升+token数近乎减半）
- **跨源泛化**：在Gemini/DeepSeek-R1/QwQ三种来源的数据上均有效，说明PIR捕获的是推理的通用规律
- **跨规模泛化**：3B-32B模型均受益，32B上AIME准确率提升11.8%最为显著

## 局限性
- 仅在数学和科学推理任务上验证，未涉及逻辑推理、常识推理等更广泛领域
- 困惑度可能无法完全捕捉某些步骤的语义贡献，存在信息损失风险
- 最优裁剪比例因任务和模型而异，缺乏自适应策略
- 依赖模型困惑度输出，不适用于闭源模型
- 分类阶段依赖Claude 3.7 Sonnet，引入额外成本和分类器偏差

## 评分
- 新颖性: ⭐⭐⭐⭐ PIR指标和"保留渐进推理+裁剪功能步骤"的思路清晰新颖，但整体框架是在已有工作（SPIRIT）上的改进
- 实验充分度: ⭐⭐⭐⭐⭐ 三个数据源×三个基准×多模型规模×消融实验，非常全面
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰，实验结果展示规范，表格信息量大
- 价值: ⭐⭐⭐⭐ 对LLM推理效率优化有直接实用价值，方法简单可复现

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Atom of Thoughts for Markov LLM Test-Time Scaling](atom_of_thoughts_for_markov_llm_testtime_scaling.md)
- [\[NeurIPS 2025\] Towards Thinking-Optimal Scaling of Test-Time Compute for LLM Reasoning](towards_thinking-optimal_scaling_of_test-time_compute_for_llm_reasoning.md)
- [\[NeurIPS 2025\] Rethinking Optimal Verification Granularity for Compute-Efficient Test-Time Scaling](rethinking_optimal_verification_granularity_for_compute-efficient_test-time_scal.md)
- [\[NeurIPS 2025\] TTS-VAR: A Test-Time Scaling Framework for Visual Auto-Regressive Generation](tts-var_a_test-time_scaling_framework_for_visual_auto-regressive_generation.md)
- [\[NeurIPS 2025\] Sampling-Efficient Test-Time Scaling: Self-Estimating the Best-of-N Sampling in Early Decoding](sampling-efficient_test-time_scaling_self-estimating_the_best-of-n_sampling_in_e.md)

</div>

<!-- RELATED:END -->
