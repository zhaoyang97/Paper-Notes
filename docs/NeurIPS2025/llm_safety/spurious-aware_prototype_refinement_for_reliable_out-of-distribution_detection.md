---
title: >-
  [论文解读] SPROD: Spurious-Aware Prototype Refinement for Reliable Out-of-Distribution Detection
description: >-
  [NeurIPS 2025][安全][虚假相关] SPROD 是一种后置（post-hoc）OOD 检测方法，专门应对训练数据中的虚假相关——通过将每个类别的原型细分为"正确分类"和"误分类"子组（后者共享虚假特征），配合 K-means 式精炼和距离式（生成式）评分，在 5 个虚假相关 OOD 基准上平均 AUROC 85.1%（+4.8% vs 次优 KNN），FPR@95 49.0%（-9.3% vs 次优）。
tags:
  - "NeurIPS 2025"
  - "安全"
  - "虚假相关"
  - "原型精炼"
  - "生成式评分"
  - "分布外检测"
  - "K-means"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_safety/spurious-aware_prototype_refinement_for_reliable_out-of-distribution_detection/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_safety/spurious-aware_prototype_refinement_for_reliable_out-of-distribution_detection/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SPROD: Spurious-Aware Prototype Refinement for Reliable Out-of-Distribution Detection

**会议**: NeurIPS 2025  
**arXiv**: [2506.23881](https://arxiv.org/abs/2506.23881)  
**代码**: 待确认  
**领域**: 安全  
**关键词**: 虚假相关, 原型精炼, 生成式评分, 分布外检测, K-means  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_safety/spurious-aware_prototype_refinement_for_reliable_out-of-distribution_detection/](https://papernotes.org/NeurIPS2025/llm_safety/spurious-aware_prototype_refinement_for_reliable_out-of-distribution_detection/)  

## 一句话总结
SPROD 是一种后置（post-hoc）OOD 检测方法，专门应对训练数据中的虚假相关——通过将每个类别的原型细分为"正确分类"和"误分类"子组（后者共享虚假特征），配合 K-means 式精炼和距离式（生成式）评分，在 5 个虚假相关 OOD 基准上平均 AUROC 85.1%（+4.8% vs 次优 KNN），FPR@95 49.0%（-9.3% vs 次优）。

## 研究背景与动机

**领域现状**：OOD 检测方法（MSP, Energy, KNN, MDS 等）在标准基准上表现好，但训练数据中的虚假相关（如"水鸟总在水面背景"）严重降低检测性能——模型可能将有虚假特征的 OOD 样本误判为 ID。

**现有痛点**：(a) SP-OOD（共享虚假特征但缺乏核心特征的 OOD）特别难检测——模型靠虚假特征"认出"它们；(b) 现有后置方法不知道训练数据有虚假相关；(c) 微调 backbone 反而使特征空间更依赖虚假特征。

**核心矛盾**：好的 OOD 检测需要使用核心特征（因果），但训练过程中虚假特征被同等甚至更多地学习。需要在不修改模型的前提下区分核心 vs 虚假特征的影响。

**本文目标** 后置方法自动发现训练数据中的虚假子组，构建虚假感知的原型用于 OOD 检测。

**切入角度**：被错误分类的训练样本可能共享虚假特征（如被分为"水鸟"类的"陆鸟"样本可能因为水面背景被误分）。利用误分类模式自动发现虚假子组。

**核心 idea**：误分类分析发现虚假子组 → 类内多原型（正确/误分类子组各一个）→ K-means 精炼 → 距离式（生成式）OOD 评分。

## 方法详解

### 整体框架
冻结 backbone → **Stage 1**: 归一化嵌入 → 每类计算平均原型 → **Stage 2**: 用原型分类训练集 → 正确分类组 $\mathcal{S}_c^{corr}$ + 各误分类方向组 $\mathcal{S}_{c \to m}^{misc}$ → 每组各一个原型（扩展到最多 $C^2$ 个）→ **Stage 3**: K-means 式重分配精炼原型 → 最近原型距离作为 OOD 分数

### 关键设计

1. **误分类驱动的子组发现（Stage 2）**:

    - 功能：自动识别共享虚假特征的样本子组
    - 核心思路：用 Stage 1 原型分类训练样本。类 $c$ 中被误分为类 $m$ 的样本 $\mathcal{S}_{c \to m}^{misc}$ 可能因为共享了类 $m$ 的虚假特征而被误分。为每个 (c,m) 对计算一个原型。每类从 1 个原型扩展到最多 $C$ 个（$C-1$ 个误分类方向 + 1 个正确分类）
    - 设计动机：误分类模式是虚假相关的天然信号——不需要域标签或先验知识

2. **K-means 精炼（Stage 3）**:

    - 功能：重新分配样本到最近的子组原型
    - 核心思路：在每类内部，将样本按距离重新分配到 majority（正确分类原型附近）和 minority（各误分类原型附近）→ 重新计算原型。类似 K-means 一步精炼
    - 设计动机：Stage 2 的误分类可能有噪声（某些误分类不是因为虚假特征），K-means 精炼净化了子组

3. **生成式（距离）vs 判别式（softmax）评分**:

    - 功能：用最近原型距离而非 softmax 概率做 OOD 判断
    - 核心思路：OOD 分数 = 到所有原型的最小距离。理论动机：生成式评分 $p(z|y)$ 在分布偏移下比判别式 $p(y|z)$ 更鲁棒——虚假相关导致 $p_{train}(y|z) \neq p_{test}(y|z)$ 但 $p(z|y)$ 可能更稳定
    - 设计动机：消融显示生成式 AUROC 85.1% vs 判别式 71.8%——差距巨大

### 损失函数 / 训练策略
- 完全后置方法，无训练
- 仅需 backbone 特征 + 类标签
- ResNet-50 backbone（冻结）

## 实验关键数据

### 主实验（5 个虚假相关 OOD 基准）

| 数据集 | SPROD AUROC | 次优 (KNN) AUROC | SPROD FPR@95 |
|--------|------------|-----------------|-------------|
| Waterbirds | **98.8%** | 97.2% | 4.7% |
| CelebA | 61.6% | 56.3% | 93.7% |
| UrbanCars | **97.4%** | 92.1% | 19.0% |
| Animals MetaCoCo | **82.4%** | 78.5% | 69.5% |
| Spurious ImageNet100 | **85.3%** | 77.4% | 58.0% |
| **平均** | **85.1%** | 80.3% | **49.0%** |

相比 19 个 baseline 方法，平均 AUROC +4.8%，FPR@95 -9.3%。

### 消融实验

| 配置 | AUROC | FPR@95 |
|------|-------|--------|
| 生成式评分 | **85.1%** | **49.0%** |
| 判别式评分 | 71.8% | — |
| 微调 backbone | 性能下降 | — |
| 虚假相关率 50% vs 90% | 全部退化但 SPROD 最小 | — |
| 零样本（无文本，纯视觉） | Waterbirds **99.01%** | — |

### 关键发现
- 生成式 vs 判别式评分差距巨大（85.1% vs 71.8%）——虚假相关场景下判别式不可靠
- SPROD 是唯一在所有 5 个虚假相关基准上全部前两名的方法
- 微调 backbone 反而有害——使特征更依赖虚假相关
- 在常规 OOD 基准（CIFAR-10/100, ImageNet）上与 KNN 打平——不以牺牲常规性能为代价
- 虚假相关率越高所有方法都退化，但 SPROD 退化最少

## 亮点与洞察
- **误分类作为虚假信号**是一个简单但深刻的洞察：模型犯的错正好暴露了它依赖的虚假特征
- **生成式评分的鲁棒性**有理论支撑：$p(z|y)$ 在分布偏移下比 $p(y|z)$ 更稳定
- **完全后置 + 无额外标注**：只需要 backbone + 类标签，不需要域标签或虚假相关的先验知识——实用性极强

## 局限与展望
- 需要类标签（标准假设但不是完全无监督）
- 在 CelebA 上效果较差（61.6%）——噪声标签和细微虚假特征更难处理
- 某些常规设置上不是单一最优——权衡了最坏组鲁棒性和平均性能
- 理论上生成式评分鲁棒性的严格证明待完成

## 相关工作与启发
- **vs KNN**: KNN 是最强 baseline（80.3%），SPROD 在虚假相关场景超 4.8%——关键是多原型提供了子组感知
- **vs MDS (Mahalanobis)**: 假设类内高斯分布，虚假子组违反这一假设
- **vs 微调方法 (CMA等)**: 微调使虚假依赖更深，后置方法更安全

## 评分
- 新颖性: ⭐⭐⭐⭐ 误分类驱动的子组发现 + 生成式评分是新颖组合
- 实验充分度: ⭐⭐⭐⭐⭐ 5 个虚假基准 + 常规基准 + 19 baseline + 充分消融
- 写作质量: ⭐⭐⭐⭐ 三阶段方法描述清晰
- 价值: ⭐⭐⭐⭐⭐ 解决了 OOD 检测中被忽视的虚假相关问题

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Revisiting Logit Distributions for Reliable Out-of-Distribution Detection](revisiting_logit_distributions_for_reliable_out-of-distribution_detection.md)
- [\[NeurIPS 2025\] Redundancy-Aware Test-Time Graph Out-of-Distribution Detection](redundancy-aware_test-time_graph_out-of-distribution_detection.md)
- [\[NeurIPS 2025\] Double Descent Meets Out-of-Distribution Detection: Theoretical Insights and Empirical Analysis](double_descent_meets_out-of-distribution_detection_theoretical_insights_and_empi.md)
- [\[NeurIPS 2025\] Harnessing Feature Resonance under Arbitrary Target Alignment for Out-of-Distribution Node Detection](harnessing_feature_resonance_under_arbitrary_target_alignment_for_out-of-distrib.md)
- [\[CVPR 2025\] Leveraging Perturbation Robustness to Enhance Out-of-Distribution Detection](../../CVPR2025/llm_safety/leveraging_perturbation_robustness_to_enhance_out-of-distribution_detection.md)

</div>

<!-- RELATED:END -->
