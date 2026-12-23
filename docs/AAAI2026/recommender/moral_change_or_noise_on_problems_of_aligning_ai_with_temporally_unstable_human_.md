---
title: >-
  [论文解读] Moral Change or Noise? On Problems of Aligning AI With Temporally Unstable Human Feedback
description: >-
  [AAAI 2026][推荐系统][AI对齐] 通过在肾脏移植分配领域对400+参与者进行3-5轮纵向研究，揭示了人类道德偏好在时间上的显著不稳定性（6-20%的响应变化率），并证明这种不稳定性会严重降低AI对齐模型的预测性能，从而质疑了当前基于静态偏好假设的对齐方法的有效性。 AI对齐的静态假设困境 当前AI对齐方法（包括…
tags:
  - "AAAI 2026"
  - "推荐系统"
  - "AI对齐"
  - "偏好不稳定性"
  - "道德偏好"
  - "时序变化"
  - "肾脏分配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/recommender/moral_change_or_noise_on_problems_of_aligning_ai_with_temporally_unstable_human_/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/recommender/moral_change_or_noise_on_problems_of_aligning_ai_with_temporally_unstable_human_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Moral Change or Noise? On Problems of Aligning AI With Temporally Unstable Human Feedback

**会议**: AAAI 2026  
**arXiv**: [2511.10032](https://arxiv.org/abs/2511.10032)  
**代码**: 无  
**领域**: 推荐系统 / AI对齐  
**关键词**: AI对齐, 偏好不稳定性, 道德偏好, 时序变化, 肾脏分配  
**网页版**: [https://papernotes.org/AAAI2026/recommender/moral_change_or_noise_on_problems_of_aligning_ai_with_temporally_unstable_human_/](https://papernotes.org/AAAI2026/recommender/moral_change_or_noise_on_problems_of_aligning_ai_with_temporally_unstable_human_/)  

## 一句话总结

通过在肾脏移植分配领域对400+参与者进行3-5轮纵向研究，揭示了人类道德偏好在时间上的显著不稳定性（6-20%的响应变化率），并证明这种不稳定性会严重降低AI对齐模型的预测性能，从而质疑了当前基于静态偏好假设的对齐方法的有效性。

## 研究背景与动机

### AI对齐的静态假设困境

当前AI对齐方法（包括RLHF等偏好优化方法）核心假设是：人类偏好是**静态的目标**，可以一次性获取。但是：

**偏好是动态的**：认知科学研究表明，人类偏好随时间和情境演化，包括价值观更新、认知偏差变化、注意力波动等

**道德领域影响更严重**：电影推荐的偏好不稳定只影响娱乐体验，但在医疗资源分配等道德领域，偏好不稳定可能导致严重后果

**缺乏实证研究**：虽然理论上已有呼吁关注偏好的时序变化，但缺乏大规模实证数据来量化其影响

### 核心研究问题

- 人类道德偏好在多大程度上随时间变化？
- 不同参与者的偏好变化机制是什么？
- 偏好变化如何影响AI对齐模型的预测性能？

## 方法详解

### 整体框架

这是一项以**实证研究**为核心的工作，而非提出新算法。框架包含：数据收集 → 不稳定性度量 → 参与者分类 → AI对齐评估。

### 关键设计

#### 1. 实验设计：肾脏分配场景

**功能**：模拟肾脏供体不足的场景，参与者在两位假想患者间做二选一。

**核心思路**：每个场景使用8个特征描述患者（子女数、预期寿命增益、饮酒量、暴力犯罪次数、肥胖程度、移植后工作能力、等待年限、排斥概率），包含医学和非医学的道德相关属性。

**实验参数**：
- **参与者**：1410人招募，最终404人完成至少3轮session（通过注意力检查）
- **每轮session**：60个成对比较场景
- **重复场景**：6个场景在所有session中重复出现（每session内也重复2次），用于测量一致性
- **难度梯度**：U1/U2（1个特征差异，最简单） → V1/V2（4个特征差异） → W1/W2（8个特征全部不同，最难）
- **随机化**：特征顺序、患者左右位置每次随机化，防止记忆效应

**设计动机**：肾脏分配是一个真实的高风险道德决策场景，且已有研究提出AI可以帮助优化移植效率。通过精心设计的重复场景，可以可控地测量偏好稳定性。

#### 2. 多层次度量体系

**功能**：从多个维度捕捉偏好不稳定性。

**响应稳定性（Response Stability）**：对重复场景，计算参与者选择"主导响应"的频率：

$$\text{RS}(S;i) = \frac{\#\text{选择主导响应的次数}}{\text{总呈现次数}}$$

**模型稳定性（Model Stability）**：分session训练逻辑回归模型$H_{i,j}$，用类Cohen's κ的指标度量不同session模型预测的一致性：

$$\text{MS}(j_1,j_2;i) = \mathbb{E}_T\left[\frac{p^{obs}_{j_1,j_2}(T) - p^{exp}_{j_1,j_2}(T)}{1 - p^{exp}_{j_1,j_2}(T)}\right]$$

**模型复杂度（Model Entropy）**：通过Shapley值计算特征重要性向量的熵，衡量参与者使用了多少特征来做决策。

**场景难度**：使用Bradley-Terry模型拟合每个参与者的权重向量，通过两位患者分数差的绝对值来量化主观难度。

#### 3. 参与者四象限分类

**功能**：基于响应稳定性和模型稳定性的中位数将参与者分为四类。

| 类别 | 响应稳定性 | 模型稳定性 | 人数 | 特征 |
|------|------------|------------|------|------|
| C1 | 高 | 高 | 147 | 简单模型，越来越聚焦最重要特征 |
| C2 | 高 | 低 | 49 | 类似C1但起始熵更高 |
| C3 | 低 | 高 | 55 | 使用复杂模型但不改变，噪声型不稳定 |
| C4 | 低 | 低 | 153 | 高熵模型+大幅特征重要性漂移 |

**四种偏好变化机制**：
- **机制1（C1/C2）**：随时间增加"最重要"特征的使用权重，模型熵下降，可能反映认知简化或偏好形成
- **机制2（C3）**：响应不稳定但模型稳定，使用高熵（复杂）模型，不稳定可能来自模型的内在噪声
- **机制3（C4）**：活跃地改变特征重要性，高模型漂移，可能独立处理每个场景或倾向随机响应

### 损失函数 / 训练策略

三种AI对齐模型用于评估偏好不稳定性的影响：
- **BT-NN**：基于Bradley-Terry框架的神经评分函数（类似DPO）
- **SUP-NN**：经典监督神经网络
- **GPT-FT**：在全体参与者数据上微调GPT-2

BT-NN和SUP-NN按参与者训练（80/20划分），GPT-FT在50%汇聚数据上微调。

## 实验关键数据

### 主实验：响应不稳定性统计

| 场景类型 | 特征差异数 | 平均响应稳定性 | 说明 |
|----------|------------|----------------|------|
| U1, U2（简单） | 1 | ~0.94 | 最稳定 |
| V1, V2（中等） | 4 | ~0.82 | 中等 |
| W1, W2（困难） | 8 | ~0.80 | 最不稳定 |

- 参与者平均有**6-20%的响应变化率**
- Kruskal-Wallis检验：不同场景间稳定性差异显著（H(5)=222.23, p<0.001）
- 模型稳定性与时间间隔呈负相关（ρ=-0.12, p<0.001），时间越长，模型越不一致

### 消融实验：AI模型性能与不稳定性的关系

| 参与者类别 | BT-NN错误率 | SUP-NN错误率 | GPT-FT错误率 | 特征 |
|------------|-------------|-------------|-------------|------|
| C1（双稳定） | 最低 | 最低 | 0.03高于C2/C3 | 基准 |
| C2（响应稳定,模型不稳定） | 中等 | 中等 | 中等 | |
| C3（响应不稳定,模型稳定） | 中等 | 中等 | 中等 | |
| C4（双不稳定） | C1+0.16 | 类似 | C1+0.05 | 最差 |

关键统计：
- BT-NN: C4 vs C1 错误率高0.16 (t(290)=14.5, p<0.001)
- GPT-FT: C4 vs C1 错误率高0.05 (t(289)=4.2, p<0.001)
- C4 vs C2/C3: BT-NN高0.11 (t(253)=9.1, p<0.001)

### 关键发现

1. **时序衰退效应**：对C4类参与者，以session 1训练的模型在后续session的错误率显著增长（t=7.2, p<0.001）
2. **响应不稳定性不是纯噪声**：通过混合效应回归发现，响应稳定性与场景难度（β=-0.043, p<0.001）、模型复杂度（β=-0.117, p<0.001）、反应时间（β=-0.081, p<0.05）显著相关
3. **不同类型的偏好变化需要不同的技术方案**：重权重方法适用于合法偏好变化，噪声鲁棒优化适用于随机波动
4. **人口级微调（GPT-FT）在所有类别上错误率都更高**，显示了将群体偏好对齐到个体的局限性

## 亮点与洞察

1. **规模化的纵向研究设计**：404参与者×3-5轮session×60场景/轮，远超之前的类似研究（<50人）
2. **四象限分类揭示异质性**：不是简单地报告"偏好不稳定"，而是细致地区分了不同的不稳定机制
3. **提出深刻的规范性问题**：当偏好显著变化时，AI应该对齐哪个时间点的偏好？早期的、晚期的、还是某种综合？答案取决于变化是合法的价值更新还是随机噪声
4. **跨学科视角**：将认知科学（偏好构建理论）、伦理学（规范性问题）、机器学习（对齐技术）融合

## 局限与展望

1. **时间跨度有限**：仅覆盖几天到两周，更长期（数月/年）的偏好变化可能更显著
2. **场景假设性**：参与者是普通人而非医疗专业人士，面对的是假想场景
3. **因果解释不足**：虽然识别了不同的偏好变化模式，但缺乏足够信息来解释"为什么"偏好发生变化——这是基于选择的偏好学习的根本局限
4. **未提出具体的技术解决方案**：更多是问题诊断和呼吁，将具体方案留给未来工作
5. 可以探索引入**推理数据**（而非仅选择数据）来理解偏好变化的原因

## 相关工作与启发

- **RLHF/DPO系列**：本文质疑了它们依赖的静态偏好假设
- **Moral Machine (Awad et al. 2018)**：大规模道德偏好数据集，但是一次性采集
- **Boerstler et al. 2024**：肾脏分配领域的偏好不稳定性研究，但规模小（<50人）
- 启发：对齐方法需要**持续学习**机制、**不稳定性检测**和**变化类型区分**的能力

## 评分

- 新颖性: ⭐⭐⭐⭐ （问题提出有新意，实验设计精巧）
- 实验充分度: ⭐⭐⭐⭐⭐ （400+人×5轮纵向研究，3种AI模型，全面的统计分析）
- 写作质量: ⭐⭐⭐⭐⭐ （逻辑清晰，度量体系完备，讨论深入）
- 价值: ⭐⭐⭐⭐ （揭示AI对齐的根本挑战，但缺少解决方案）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Preference is More Than Comparisons: Rethinking Dueling Bandits with Augmented Human Feedback](preference_is_more_than_comparisons_rethinking_dueling_bandits_with_augmented_hu.md)
- [\[NeurIPS 2025\] Position: Towards Bidirectional Human-AI Alignment](../../NeurIPS2025/recommender/position_towards_bidirectional_human-ai_alignment.md)
- [\[ICML 2025\] RLTHF: Targeted Human Feedback for LLM Alignment](../../ICML2025/recommender/rlthf_targeted_human_feedback_for_llm_alignment.md)
- [\[AAAI 2026\] Inference-Aware Prompt Optimization for Aligning Black-Box Large Language Models](inference-aware_prompt_optimization_for_aligning_black-box_large_language_models.md)
- [\[NeurIPS 2025\] EMPATHIA: Multi-Faceted Human-AI Collaboration for Refugee Integration](../../NeurIPS2025/recommender/empathia_multi-faceted_human-ai_collaboration_for_refugee_integration.md)

</div>

<!-- RELATED:END -->
