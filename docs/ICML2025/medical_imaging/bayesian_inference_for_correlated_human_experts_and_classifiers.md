---
title: >-
  [论文解读] Bayesian Inference for Correlated Human Experts and Classifiers
description: >-
  [ICML 2025][医学图像][人机协作] 提出通用贝叶斯框架来建模相关人类专家和分类器之间的联合标注行为，通过潜在表示捕捉专家间相关性，用模拟推断评估额外查询的效用，在医学分类和图像标注中大幅减少专家查询次数同时保持预测准确率。 领域现状：实际 ML 应用中经常需要结合模型输出和人类专家意见进行预测。在医学影像等领域…
tags:
  - "ICML 2025"
  - "医学图像"
  - "人机协作"
  - "贝叶斯推断"
  - "专家查询"
  - "相关性建模"
  - "主动查询"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/medical_imaging/bayesian_inference_for_correlated_human_experts_and_classifiers/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/medical_imaging/bayesian_inference_for_correlated_human_experts_and_classifiers/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bayesian Inference for Correlated Human Experts and Classifiers

**会议**: ICML 2025  
**arXiv**: [2506.05636](https://arxiv.org/abs/2506.05636)  
**代码**: [https://github.com/markellekelly/consensus](https://github.com/markellekelly/consensus)  
**领域**: 医学图像  
**关键词**: 人机协作, 贝叶斯推断, 专家查询, 相关性建模, 主动查询  
**网页版**: [https://papernotes.org/ICML2025/medical_imaging/bayesian_inference_for_correlated_human_experts_and_classifiers/](https://papernotes.org/ICML2025/medical_imaging/bayesian_inference_for_correlated_human_experts_and_classifiers/)  

## 一句话总结
提出通用贝叶斯框架来建模相关人类专家和分类器之间的联合标注行为，通过潜在表示捕捉专家间相关性，用模拟推断评估额外查询的效用，在医学分类和图像标注中大幅减少专家查询次数同时保持预测准确率。

## 研究背景与动机

**领域现状**：实际 ML 应用中经常需要结合模型输出和人类专家意见进行预测。在医学影像等领域，理想情况下应查询所有专家并聚合结果，但成本过高。

**现有痛点**：
   - "学习委托"方法（learn to defer）选择人或 AI 中的一个来做决策——但不处理"查询多个部分专家"的场景
   - 现有预测聚合方法假设专家间独立——但实际中专家之间高度相关（如同一医学院培训的放射科医生）
   - 预测聚合方法通常需要与某个"真实标签"对比——但本文设定中专家共识本身就是真实标签
   - Showalter et al. 最接近但假设专家可交换（不区分个体差异）

**核心矛盾**：查询所有专家太贵，查询太少又不准确——如何智能地选择"查询哪些专家"以最小成本预测专家共识？

**本文目标**：在有预训练分类器辅助的情况下，最小化人类查询次数同时准确预测专家群体的共识标签。

**切入角度**：贝叶斯生成模型+联合潜在表示——对分类器预测和专家投票的联合分布建模，允许从部分观测推断未观测的专家投票。

**核心 idea**：每个样本有一个潜在"真实难度/类别特征"→ 分类器输出和各专家投票都是该潜在特征的有噪声观测 → 观测部分专家后可贝叶斯推断其余专家的投票。

## 方法详解

### 整体框架
在线查询决策流程：
1. 新样本 $x$ 到达 → 获取分类器概率输出 $p(y|x)$（免费/低成本）
2. 基于分类器输出，贝叶斯模型估计：是否需要查询人类专家？查询哪个专家信息增益最大？
3. 查询选定专家 → 更新后验 → 决定是否继续查询
4. 达到置信度阈值后输出预测的共识标签

### 关键设计

1. **联合潜在表示模型**:

    - 功能：建模分类器和 $H$ 个专家的联合标注行为
    - 核心思路：潜在变量 $z$ 编码样本的"本质难度和类别特征"，分类器概率 $p_c$ 和专家投票 $y_i$ 都条件独立于 $z$：$p(p_c, y_1, ..., y_H | z)$
    - 相关性捕捉：通过共享的 $z$——即使条件独立，边际上专家间是相关的
    - 参数化：用混合分布或 Dirichlet-Multinomial 模型参数化 $p(y_i | z)$
    - 设计动机：比假设专家独立更现实——同一培训背景的医生在类似病例上会犯类似错误

2. **模拟推断查询效用**:

    - 功能：评估查询额外专家 $i$ 对预测共识的信息增益
    - 核心思路：蒙特卡洛模拟——从当前后验采样专家 $i$ 的可能投票 → 计算查询后的预期精度提升
    - 贪心策略：每次查询预期信息增益最大的专家
    - 停止条件：当预测共识的置信度超过阈值时停止查询
    - 设计动机：不是平等对待所有专家——不同专家对不同类型样本的信息量不同

3. **在线贝叶斯更新**:

    - 功能：随着新样本的积累，在线更新模型参数
    - 核心思路：对每个新样本，观测到的专家投票更新联合模型的参数 → 模型对专家间关系的估计越来越准
    - 设计动机：不需要预先收集大量标注数据——模型从序列中逐步学习

### 损失函数 / 训练策略
- 贝叶斯推断——无传统损失函数
- 先验：Dirichlet 先验 on 专家混淆矩阵
- 后验更新：给定新的(分类器输出, 专家投票)对
- 在线学习——每个新样本更新一次参数

## 实验关键数据

### 主实验
医学图像分类（皮肤病变 + 胸部 X 光）：

| 方法 | 平均查询数/样本 ↓ | 共识预测准确率 ↑ |
|------|-------------|-------------|
| 全部查询（所有5专家） | 5.0 | 100%（定义上） |
| 随机查询3个 | 3.0 | 89.2% |
| 独立专家模型 | 2.8 | 90.5% |
| Showalter (可交换) | 2.4 | 92.1% |
| **本文 (相关性建模)** | **1.8** | **95.3%** |

### CIFAR-10H / ImageNet-16H

| 数据集 | 本文查询数 ↓ | 独立模型查询数 | 准确率提升 |
|--------|-----------|-----------|---------|
| CIFAR-10H | 2.1 | 3.2 | +3.5% |
| ImageNet-16H | 2.5 | 3.8 | +4.2% |

### 消融实验

| 配置 | 查询数 | 准确率 | 说明 |
|------|--------|--------|------|
| 无分类器（仅专家） | 2.8 | 93.1% | 分类器提供初始信息 |
| 无相关性建模 | 2.4 | 92.1% | 退化为独立假设 |
| **完整模型** | **1.8** | **95.3%** | 相关性+分类器+选择性查询 |
| 随机查询策略 | 2.5 | 91.8% | 不如信息增益选择 |
| **信息增益查询** | **1.8** | **95.3%** | 选择最有信息量的专家 |
| 1个专家+分类器 | 1.0 | 87.5% | 不够准确 |
| 2个精选专家+分类器 | 2.0 | 95.1% | 接近完整方法 |

### 关键发现
- 相关性建模将查询次数从 2.4（独立假设）降到 1.8——相关专家提供的冗余信息可被利用
- 分类器提供"免费的初始信息"——减少了约 0.6 次专家查询
- 信息增益选择策略显著优于随机选择——不同专家对不同样本的信息量差异很大
- 在线学习收敛快——约 50-100 个样本后模型对专家关系的估计就足够准确
- 皮肤病变分类中，某些"困难样本"需要 4-5 个专家，但大部分样本只需 1-2 个

## 亮点与洞察
- **"预测专家而非预测真实标签"**——问题设定本身就很新颖——不是要超越专家，而是要高效地模拟专家群体
- 潜在变量模型优雅地捕捉专家相关性——通过共享潜变量实现条件独立但边际相关
- 贝叶斯不确定性自然驱动查询决策——模型"知道自己不知道什么"时才查询专家
- 方法对分类器无要求——可以是任何黑盒预训练模型
- 对受限资源下的医疗 AI 部署有直接实用价值

## 局限与展望
- 潜在模型假设（如 Dirichlet-Multinomial）可能不适合所有专家行为模式
- 假设专家始终可用且可被标识——匿名专家或专家变化的场景未处理
- 贪心信息增益策略可能不是全局最优查询顺序
- 仅处理分类任务——回归或结构化预测待扩展
- 样本效率在专家数很多（>10）时可能下降

## 相关工作与启发
- **vs Learn to Defer**: 在人/AI 间二选一，不处理部分查询；本文灵活查询子集
- **vs Kim & Ghahramani (2012)**: 建模分类器与真实标签的关系；本文建模专家间的关系
- **vs Showalter et al.**: 假设专家可交换；本文建模个体差异和相关性
- **启发**：人-AI 协作中"什么时候问谁"的问题在更多领域有应用价值（如法律、审计、内容审核）

## 评分
- 新颖性: ⭐⭐⭐⭐ 问题设定新颖，贝叶斯框架优雅
- 实验充分度: ⭐⭐⭐⭐⭐ 医学+CIFAR+ImageNet，多基线对比充分
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰
- 价值: ⭐⭐⭐⭐⭐ 对医疗 AI 等资源受限场景有重要实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] I2MoE: Interpretable Multimodal Interaction-aware Mixture-of-Experts](i2moe_interpretable_multimodal_interaction-aware_mixture-of-experts.md)
- [\[CVPR 2025\] SapiensID: Foundation for Human Recognition](../../CVPR2025/medical_imaging/sapiensid_foundation_for_human_recognition.md)
- [\[NeurIPS 2025\] The Human Brain as a Combinatorial Complex](../../NeurIPS2025/medical_imaging/the_human_brain_as_a_combinatorial_complex.md)
- [\[ICML 2025\] Enhancing Statistical Validity and Power in Hybrid Controlled Trials: A Randomization Inference Approach with Conformal Selective Borrowing](enhancing_statistical_validity_and_power_in_hybrid_controlled_trials_a_randomiza.md)
- [\[NeurIPS 2025\] Multimodal Bayesian Network for Robust Assessment of Casualties in Autonomous Triage](../../NeurIPS2025/medical_imaging/multimodal_bayesian_network_for_robust_assessment_of_casualties_in_autonomous_tr.md)

</div>

<!-- RELATED:END -->
