---
title: >-
  [论文解读] LIFT the Veil for the Truth: Principal Weights Emerge after Rank Reduction for Reliable Model Merging
description: >-
  [ICML 2025][模型压缩][sparse fine-tuning] 发现低秩近似后幅值最大的权重（Principal Weights）是微调关键参数，提出 LIFT——仅更新 top 5% 的 Principal Weights 就在推理任务上超越全参数微调，同时保持 LoRA 级别的内存效率。
tags:
  - "ICML 2025"
  - "模型压缩"
  - "sparse fine-tuning"
  - "rank reduction"
  - "principal weights"
  - "LoRA"
  - "reasoning"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/model_compression/lift_the_veil_for_the_truth_principal_weights_emerge_after_rank_reduction_for_re/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/model_compression/lift_the_veil_for_the_truth_principal_weights_emerge_after_rank_reduction_for_re/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LIFT the Veil for the Truth: Principal Weights Emerge after Rank Reduction for Reliable Model Merging

**会议**: ICML 2025  
**arXiv**: [2506.00772](https://arxiv.org/abs/2506.00772)  
**代码**: [github.com/zihanghliu/LIFT](https://github.com/zihanghliu/LIFT)  
**领域**: Model Compression / Fine-tuning  
**关键词**: sparse fine-tuning, rank reduction, principal weights, LoRA, reasoning  
**网页版**: [https://papernotes.org/ICML2025/model_compression/lift_the_veil_for_the_truth_principal_weights_emerge_after_rank_reduction_for_re/](https://papernotes.org/ICML2025/model_compression/lift_the_veil_for_the_truth_principal_weights_emerge_after_rank_reduction_for_re/)  

## 一句话总结
发现低秩近似后幅值最大的权重（Principal Weights）是微调关键参数，提出 LIFT——仅更新 top 5% 的 Principal Weights 就在推理任务上超越全参数微调，同时保持 LoRA 级别的内存效率。

## 研究背景与动机
**领域现状**: 少量高质量数据 SFT 可获得强推理能力，但 Full FT 计算贵且易过拟合/遗忘。

**现有痛点**: 稀疏微调在 LLM 时代落后——难以识别对推理重要的参数。特别是基于幅值的稀疏微调在 LLM 上表现很差。

**核心矛盾**: LoRA 省内存但推理性能不如 Full FT；Full FT 效果好但易遗忘源领域知识。

**本文解决什么**: 找到既超越 Full FT 又保持内存效率且保留源领域知识的方法。

**切入角度**: 低秩近似能"揭示"关键权重——残差中幅值最大的即为 Principal Weights。

**核心 idea**: 基于幅值的稀疏微调本身差，但先做低秩近似再按幅值选择却非常有效——低秩去除了通用结构，残差中的大幅值权重才是任务特化关键。

## 方法详解

### 整体框架
LIFT 流程：SVD 截断 → 计算残差 → 选 top 5% 幅值位置为掩码 → 仅更新掩码内权重。

### 关键设计
1. **低秩揭示关键权重**: 预训练权重的主结构被前几个奇异值捕获（通用知识）。残差 $\mathbf{R} = \mathbf{W} - \mathbf{W}_r$ 中的大幅值元素代表与低秩结构不对齐的"特化结构"。设计动机：直接按幅值选不行是因为大幅值可能是通用结构的一部分，低秩近似去除后才露出真正关键的特化权重。

2. **稀疏度选择**: 5% 的更新率提供 LoRA 级内存效率，且避免了 LoRA 低秩约束对表达能力的限制。

3. **源领域知识保留**: 95% 权重不变，自然保留预训练知识。Full FT 更新所有参数容易遗忘，LoRA 虽参数少但更新方式可能干扰原始结构。

### 损失函数 / 训练策略
标准 SFT 交叉熵，梯度仅作用于 Principal Weights 掩码区域。掩码训练前确定，不变。

## 实验关键数据

### 主实验

| 方法 | GSM8K | MATH | ARC | 平均 | 源域保留 |
|------|-------|------|-----|------|---------|
| Full FT | 较高 | 较高 | 较高 | 基线 | -20% |
| LoRA | 中等 | 中等 | 中等 | 低于FT | 中等 |
| **LIFT (5%)** | **最高** | **最高** | **最高** | **超越FT** | **最佳** |
| 直接幅值 FT | 低 | 低 | 低 | 差 | 中等 |

### 消融实验

| 配置 | 推理性能 | 源域保留 | 说明 |
|------|---------|---------|------|
| LIFT 5% | 最佳 | 最佳(+20%) | 完整方法 |
| 无低秩（直接幅值） | 差 | 中等 | 验证低秩近似关键性 |
| 不同稀疏度 (1/5/10%) | 5%最优 | 越小越好 | 5%是平衡点 |
| 不同秩 r | 较不敏感 | - | 鲁棒性好 |

### 关键发现
- **惊人发现**: 基于幅值稀疏微调在低秩近似后变得高效
- 5% 参数更新超越 100% 更新，精准选择比暴力更新更重要
- 源领域保留比 Full FT 好 20%

## 亮点与洞察
- 揭示"低秩近似+幅值选择"的协同效应
- 方法极简（SVD + threshold），无额外可训练参数
- 为理解权重结构提供新视角：低秩=通用，残差大值=特化

## 局限与展望
- SVD 有一次性开销，超大模型可能需近似
- 仅在推理任务测试，其他任务效果未知
- 与其他 PEFT 方法对比有限

## 相关工作与启发
- 与 LoRA 互补：揭示低秩 vs 稀疏两种"参数高效"范式
- 可考虑 LIFT + LoRA 结合

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 低秩揭示关键权重的发现非常有洞察力
- 实验充分度: ⭐⭐⭐⭐ 多任务消融全面
- 写作质量: ⭐⭐⭐⭐ 动机清晰
- 价值: ⭐⭐⭐⭐⭐ 对 LLM 微调实践有直接指导

---

## 补充思考

### 与领域发展趋势的关系
本文的研究方向与当前 AI 研究的几个大趋势密切相关：(1) 对 LLM 内部机制的深入理解需求日益增长；(2) 模型效率和可访问性的重要性不断提升；(3) AI 安全和可靠性成为核心关注点。从方法论角度看，本文代表了一种从"黑盒使用"到"白盒理解"的研究范式转变。

### 对未来研究的具体建议
1. 可以将本文的核心思路与其他模态（视觉、语音）结合
2. 考虑在更大规模的模型和数据上验证结论的普适性
3. 探索与强化学习和在线学习结合的可能性
4. 开发自动化的评估和优化工具链


---

## 补充思考

### 与领域发展趋势的关系
本文的研究方向与当前 AI 研究的几个大趋势密切相关：模型能力评估与可靠性保证、参数高效微调与模型压缩、以及 AI 安全与对齐。从方法论角度看，本文代表了对 LLM 深层机制的探索，有助于推动从经验驱动到理论驱动的研究范式转变。

### 对未来研究的具体建议
1. 可以将核心思路与其他模态（视觉、语音、多模态）结合，验证方法的跨模态通用性
2. 在更大规模模型（70B+）和更新的架构（Mixture-of-Experts 等）上验证结论
3. 探索与强化学习、在线学习结合的可能性，实现动态适应
4. 开发自动化评估和优化工具，降低方法的使用门槛
5. 考虑与 LLM alignment 研究的交叉，探索安全性和性能的协同优化

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Accurate and Efficient Low-Rank Model Merging in Core Space](../../NeurIPS2025/model_compression/accurate_and_efficient_low-rank_model_merging_in_core_space.md)
- [\[ICML 2025\] From Low Rank Gradient Subspace Stabilization to Low-Rank Weights: Observations, Theories, and Applications](from_low_rank_gradient_subspace_stabilization_to_low-rank_weights_observations_t.md)
- [\[ICML 2025\] BECAME: BayEsian Continual Learning with Adaptive Model MErging](became_bayesian_continual_learning_with_adaptive_model_merging.md)
- [\[ICML 2025\] Bring Reason to Vision: Understanding Perception and Reasoning through Model Merging](bring_reason_to_vision_understanding_perception_and_reasoning_through_model_merg.md)
- [\[ICLR 2026\] AdaRank: Adaptive Rank Pruning for Enhanced Model Merging](../../ICLR2026/model_compression/adarank_adaptive_rank_pruning_for_enhanced_model_merging.md)

</div>

<!-- RELATED:END -->
