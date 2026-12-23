---
title: >-
  [论文解读] Your Model is Overconfident, and Other Lies We Tell Ourselves
description: >-
  [ACL 2025][数据复杂度] 通过对 29 个模型在 ChaosNLI 和 DynaSent 数据集上的全面分析，揭示了标注者分歧、训练动态、模型置信度等数据复杂度指标之间存在相关性但非线性非单调的关系，挑战了"模型不确定性 ≈ 人类分歧"这一常见假设。 在 NLP 评估中，数据的内在难度（intrinsic diff…
tags:
  - "ACL 2025"
  - "数据复杂度"
  - "标注者分歧"
  - "模型不确定性"
  - "校准分析"
  - "内在难度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/your_model_is_overconfident_and_other_lies_we_tell_ourselves/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/your_model_is_overconfident_and_other_lies_we_tell_ourselves/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Your Model is Overconfident, and Other Lies We Tell Ourselves

**会议**: ACL 2025  
**arXiv**: [2503.01235](https://arxiv.org/abs/2503.01235)  
**代码**: 无  
**领域**: 其他  
**关键词**: 数据复杂度, 标注者分歧, 模型不确定性, 校准分析, 内在难度  
**网页版**: [https://papernotes.org/ACL2025/others/your_model_is_overconfident_and_other_lies_we_tell_ourselves/](https://papernotes.org/ACL2025/others/your_model_is_overconfident_and_other_lies_we_tell_ourselves/)  

## 一句话总结

通过对 29 个模型在 ChaosNLI 和 DynaSent 数据集上的全面分析，揭示了标注者分歧、训练动态、模型置信度等数据复杂度指标之间存在相关性但非线性非单调的关系，挑战了"模型不确定性 ≈ 人类分歧"这一常见假设。

## 研究背景与动机

在 NLP 评估中，数据的内在难度（intrinsic difficulty）是一个关键但常被忽视的因素。现有研究通常将以下三个概念混为一谈：
1. **标注者分歧**（annotator disagreement）：多个标注者对同一样本给出不同标签
2. **数据不确定性**（data uncertainty）：数据中固有的随机性或噪声
3. **数据复杂度**（data complexity）：样本结构特征导致的分类困难

文献中常用模型的不确定性（如预测熵、训练动态）代替人类分歧来评估样本难度，隐含假设"模型觉得难的样本，人也觉得难"。但这一假设是否成立？不同复杂度指标之间的关系到底如何？这正是本文深入探究的核心问题。

## 方法详解

### 整体框架

本文提出了一个系统性的实验框架，定义并比较了多种数据复杂度评估指标，分为三大类：
- 基于人类的指标（Human-based）：标注者分歧度、标注分布熵
- 无参考的模型指标（Reference-free model-based）：模型池分歧度/熵、平均模型熵、Conformal Prediction 集合大小
- 依赖参考的模型指标（Reference-dependent model-based）：模型失败率、早期层终止、早期训练终止、训练过程失败率、训练过程概率质量

### 关键设计

1. **多模型池构建策略**: 设计了两种互补的模型池——异构训练池（5 个不同 1B LLM：OLMo、Pythia、Llama 3.2、Falcon、BLOOM，各在 NLI 训练集的不同子集上训练，共 25 个分类器）和同构训练池（不同大小的 BERT 模型在完整数据上训练），从不同角度验证指标的稳定性。

2. **Conformal Prediction 集合大小**: 使用保形预测方法（Least-Ambiguous Set-Valued Classifier）量化分类器达到统计保证所需的歧义程度。集合越大说明样本越模糊。在 α=0.05, 0.1, 0.2 三个风险容忍度下实验。虽然需要标注的校准集，但预测本身不需要标签，因此归类为 reference-free。

3. **早期计算/训练终止指标**: 基于 Baldock et al. 的思路，评估模型在第几层（或第几个训练 checkpoint）开始稳定正确预测。越早稳定说明样本越简单。对 Transformer 模型，巧妙地将中间层表示直接投射到分类头来替代原始 kNN 方法，解决了序列分类任务中表示维度不一致的问题。

### 损失函数 / 训练策略

- 1B 模型池：5 个 LLM × 5 个数据子集 = 25 个分类器，标准交叉熵训练
- BERT 模型池：多个不同大小的 BERT 变体在完整 NLI 数据上微调
- 所有指标均在测试集（ChaosNLI / DynaSent）上计算

## 实验关键数据

### 主实验

在 SNLI 上的人类指标 vs 模型指标 Spearman 相关系数（1B pool）：

| 模型指标 | ℍ_ent | ℍ_dis |
|---------|-------|-------|
| 𝕄_dis (模型池分歧) | 0.244 | 0.218 |
| 𝕄_ent (模型池熵) | 0.278 | 0.243 |
| 𝕄_avg_ent (平均模型熵) | 0.390 | 0.349 |
| 𝕄_fail^ref (模型失败率) | 0.399 | 0.396 |
| 𝕄_1st_ckpt^ref (早期训练终止) | 0.436 | 0.424 |
| 𝕄_avg_ckpt_p^ref (训练过程概率质量) | 0.439 | 0.424 |

在 MNLI 上，异构 1B pool 与人类指标的相关性接近 0（如 𝕄_dis = -0.002），而同构 <1B pool 提供了弱正相关（~0.14-0.25）。

### 消融实验

| 配置 | 关键发现 |
|------|---------|
| Reference-free vs Reference-dependent | Reference-dependent 指标系统性地比 Reference-free 更好关联人类分歧 |
| 异构 1B pool vs 同构 <1B pool | 模型池的构成显著影响指标行为；MNLI 上异构池几乎无相关性 |
| CP 集合大小 vs 训练动态 | 两类指标不对齐；模型认为难的样本不一定人也觉得难 |
| SNLI vs MNLI | 数据集间趋势不完全一致，说明关系高度数据依赖 |

### 关键发现

- 所有模型指标与人类分歧的相关性都较弱（Spearman < 0.45），且关系非线性非单调
- Reference-free 指标（不考虑预测正确性）与人类分歧几乎无相关
- 不同类型的模型复杂度指标之间会产生冲突：conformal prediction 方法与训练动态方法不对齐
- 在 DynaSent 情感分析数据集上，结论同样成立，说明发现具有一般性
- 模型可能在人类高度一致的样本上犯错，也可能在人类分歧大的样本上达成一致

## 亮点与洞察

- 系统性地拆解了三个常被混用的概念（分歧、不确定性、复杂度），实验设计严谨
- 揭示了一个容易被忽视但重要的问题：用模型不确定性代理人类分歧是不可靠的
- 多模型池策略的设计（异构 vs 同构）展示了实验结论的敏感性
- 对主动学习、数据筛选等依赖"模型困难度"的应用场景有重要警示意义

## 局限与展望

- 仅在 NLI 和情感分析任务上验证，未覆盖生成式任务或更多 NLP 任务
- 所有模型均为编码器类（BERT、1B LLM），未探索大规模生成式 LLM 的行为
- 人类标注数量对 ℍ_dis/ℍ_ent 的估计精度有影响，但未充分讨论
- 未提出替代方案——如何更好地估计样本内在难度仍是开放问题

## 相关工作与启发

- Swayamdipta et al. (2020) 的 Dataset Cartography 首次用训练动态刻画样本难度，本文进一步验证了其局限性
- Conformal Prediction 在NLP中的应用是相对新颖的方向
- 启发：在构建评估基准时，不应简单假设标注分歧 = 模型不确定性，需要更精细的数据复杂度建模

## 评分

- 新颖性: ⭐⭐⭐ — 更偏分析性工作，无新方法提出，但分析深入
- 实验: ⭐⭐⭐⭐⭐ — 29 个模型、多数据集、多指标的系统性对比非常扎实
- 写作: ⭐⭐⭐⭐ — 数学符号定义清晰，论证逻辑严密
- 实用性: ⭐⭐⭐ — 对评估和标注实践有指导意义，但无直接可用工具

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] MagicArticulate: Make Your 3D Models Articulation-Ready](../../CVPR2025/others/magicarticulate_make_your_3d_models_articulation-ready.md)
- [\[ACL 2025\] DeepRTL2: A Versatile Model for RTL-Related Tasks](deeprtl2_a_versatile_model_for_rtl-related_tasks.md)
- [\[ICCV 2025\] Doodle Your Keypoints: Sketch-Based Few-Shot Keypoint Detection](../../ICCV2025/others/doodle_your_keypoints_sketch-based_few-shot_keypoint_detection.md)
- [\[ACL 2025\] CoachMe: Decoding Sport Elements with a Reference-Based Coaching Instruction Generation Model](coachme_sport_instruction.md)
- [\[ACL 2025\] EpiCoDe: Boosting Model Performance Beyond Training with Extrapolation and Contrastive Decoding](epicode_boosting_model_performance_beyond_training_with_extrapolation_and_contra.md)

</div>

<!-- RELATED:END -->
