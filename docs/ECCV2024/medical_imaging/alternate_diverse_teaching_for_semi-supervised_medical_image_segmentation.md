---
title: >-
  [论文解读] Alternate Diverse Teaching for Semi-supervised Medical Image Segmentation
description: >-
  [ECCV 2024][医学图像][半监督学习] 提出 AD-MT（Alternate Diverse Mean Teacher），通过随机周期性交替更新两个教师模型 + 基于熵的冲突调和策略，在半监督医学分割中解决 confirmation bias 问题，在 ACDC/LA/Pancreas 上全面超越 SOTA。
tags:
  - "ECCV 2024"
  - "医学图像"
  - "半监督学习"
  - "Mean Teacher"
  - "Confirmation Bias"
  - "Pseudo Label"
  - "Conflict-Combating"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/medical_imaging/alternate_diverse_teaching_for_semi-supervised_medical_image_segmentation/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/medical_imaging/alternate_diverse_teaching_for_semi-supervised_medical_image_segmentation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Alternate Diverse Teaching for Semi-supervised Medical Image Segmentation

**会议**: ECCV 2024  
**arXiv**: [2311.17325](https://arxiv.org/abs/2311.17325)  
**代码**: [https://github.com/zhenzhao/AD-MT](https://github.com/zhenzhao/AD-MT)  
**领域**: 医学图像分割 / 半监督学习  
**关键词**: Semi-supervised Segmentation, Mean Teacher, Confirmation Bias, Pseudo Label, Conflict-Combating  
**网页版**: [https://papernotes.org/ECCV2024/medical_imaging/alternate_diverse_teaching_for_semi-supervised_medical_image_segmentation/](https://papernotes.org/ECCV2024/medical_imaging/alternate_diverse_teaching_for_semi-supervised_medical_image_segmentation/)  

## 一句话总结
提出 AD-MT（Alternate Diverse Mean Teacher），通过随机周期性交替更新两个教师模型 + 基于熵的冲突调和策略，在半监督医学分割中解决 confirmation bias 问题，在 ACDC/LA/Pancreas 上全面超越 SOTA。

## 研究背景与动机
**领域现状**：半监督医学图像分割（SSMIS）的主流方法基于 consistency regularization，通过教师-学生框架为无标签数据生成伪标签。核心挑战是 confirmation bias——单一模型不可避免产生噪声伪标签并自我强化。

**现有痛点**：
   - **单教师（Mean Teacher）**：只有一个视角，伪标签噪声没有纠正机制
   - **多学生共训练（MC-Net+等）**：引入额外训练参数，且仅靠不同初始化/学习率产生的差异不够大
   - **多教师集成（PS-MT等）**：教师更新策略不够精心设计，差异化不足；且简单平均丢弃了教师间的冲突信息

**核心矛盾**：想要多样化的教师监督来缓解 confirmation bias，但让教师足够不同又不引入额外训练成本很难；且教师间的冲突预测通常被丢弃，浪费了信息

**本文目标** (a) 如何让两个教师模型足够不同？(b) 如何利用（而非丢弃）教师间的冲突预测？

**切入角度**：在教师更新维度做文章——互补数据批次 + 不同增强策略 + 随机切换周期三重保障差异化；冲突时比较教师集成和学生熵，选更自信的

**核心 idea**：交替更新两个教师（互补数据+不同增强+随机周期最大化差异），再用基于熵的冲突调和模块从一致/冲突预测中都学习

## 方法详解

### 整体框架
一个可训练的学生模型 + 两个不可训练的教师模型（EMA 更新）。每次迭代只更新一个教师，两教师交替更新。两教师同时为无标签数据生成伪标签，经 Conflict-Combating Module 融合后监督学生在强增强数据上的预测。总损失 $\mathcal{L} = \mathcal{L}_x + \lambda_t \mathcal{L}_u$。

### 关键设计

1. **Random Periodic Alternate (RPA) Updating Module**:

    - 功能：确保两个教师模型尽可能不同
    - 三重差异化策略：
        - *互补数据批次*：每次只更新一个教师，一个训练周期内两教师看到的无标签数据完全互补
        - *不同增强策略*：T1 用 color-jitting 增强，T2 用 copy-paste 增强——强度和性质完全不同
        - *随机切换周期*：不固定交替间隔，每次切换时从 $[0, \mathcal{T}_{max}]$ 随机生成新周期
    - 设计动机：三个维度同时引入差异——数据、增强、更新节奏——确保教师在特征空间中产生真正不同的"视角"

2. **Conflict-Combating Module (CCM)**:

    - 功能：处理两个教师预测不一致的像素——不丢弃，而是利用
    - 核心思路：逐像素处理：
        - 教师一致时：用基于熵的加权集成 $\psi_i = \frac{w_1 q_i^{t_1} + w_2 q_i^{t_2}}{w_1 + w_2}$，其中 $w_k = e^{-H_{t_k}}$（低熵=高权重）
        - 教师冲突时：比较集成预测的熵 $H_{\psi_i}$ 和学生预测的熵 $H_{q_i^s}$，选熵更低（更自信）的作为监督
    - 设计动机：训练后期学生可能在某些区域比教师更准确（因为学生看了所有数据），冲突时选学生可以避免错误教师拖累学生

### 损失函数 / 训练策略
- 监督损失：Dice + CE 的平均
- 无监督损失：同样 Dice + CE，但用 CCM 融合后的伪标签
- 置信度阈值 $\tau$：2D 数据集用 0.95，3D 数据集用 0.75（3D 阈值高会过滤太多信息）
- EMA 参数 0.99，最大周期 $\mathcal{T}_{max} = 0.5$ epoch

## 实验关键数据

### 主实验

| 数据集 | 标注比例 | 指标 (Dice%) | AD-MT | BCP (prev SOTA) | 提升 |
|--------|---------|-------------|-------|-----------------|------|
| LA (3D) | 5% (4例) | Dice | **89.63** | 88.02 | +1.61 |
| LA (3D) | 10% (8例) | Dice | **90.55** | 89.62 | +0.93 |
| ACDC (2D) | 5% (3例) | Dice | **88.75** | 87.59 | +1.16 |
| ACDC (2D) | 10% (7例) | Dice | **89.46** | 88.84 | +0.62 |
| Pancreas (3D) | 10% (6例) | Dice | **80.21** | 73.83 | **+6.38** |
| Pancreas (3D) | 20% (12例) | Dice | 82.61 | **82.91** | -0.30 |

### 消融实验

| 配置 | ACDC Dice | ACDC 95HD | 说明 |
|------|-----------|-----------|------|
| T1 only | 86.83 | 2.65 | 单教师 baseline |
| T2 only | 86.22 | 2.43 | Copy-paste 增强略差 |
| T1+T2+RPA (无CCM) | 87.88 | 2.03 | 交替更新提升 1%+ |
| **T1+T2+RPA+CCM (完整)** | **88.75** | **1.48** | CCM 再提升 0.87% |

### 关键发现
- **Pancreas 10% 数据提升最显著（+6.38%）**：小数据场景下 AD-MT 优势最大，说明两教师的多样化监督在标注极度稀缺时价值最高
- **RPA 模块贡献主要（+1.05%）**：从单教师到 RPA 双教师是最大的提升来源
- **CCM 在训练后期更有价值**：教师间冲突在训练后期增多，此时学生模型已有一定能力，可以提供有价值的替代监督
- **阈值 τ 对 2D/3D 数据集敏感度不同**：2D 用高阈值好（0.95），3D 用低阈值好（0.75）
- **不需预训练即超越 BCP**：BCP 需要额外的预训练阶段，AD-MT 端到端训练更简洁

## 亮点与洞察
- **从教师更新策略角度解决 confirmation bias**：不靠架构差异或额外损失，而是从数据分配、增强策略、更新节奏三个维度制造教师差异——思路简洁但有效
- **不丢弃冲突，而是利用冲突**：传统方法在教师不一致时取平均或丢弃，本文的 CCM 比较熵来选最自信的预测——这个 insight 对所有多模型集成方法都有参考价值
- **随机周期是关键**：固定周期交替可能导致两教师看到的数据分布固定，随机化打破这种固定模式

## 局限与展望
- **只用了 U-Net/V-Net backbone**：没有在更强的 backbone（如 nnU-Net、Swin UNETR）上验证
- **Pancreas 20% 设定略低于 BCP**：标准较高标注比例下优势减弱，说明多样性监督在数据充足时价值递减
- **两教师的增强策略是手工设定的**：color-jitting vs copy-paste 的选择没有自动搜索，更多增强组合可能更好
- **CCM 的学生替代策略有风险**：训练早期学生很弱，冲突时选学生可能引入更多噪声——需要 warm-up 机制

## 相关工作与启发
- **vs PS-MT**: PS-MT 也用多教师但在不同 epoch 更新，本文用同 epoch 内的交替更新 + 互补数据 + 不同增强，差异化更彻底
- **vs MC-Net+**: MC-Net+ 用两个学生共训练，引入额外参数。AD-MT 只训一个学生（教师是 EMA），无额外训练成本
- **vs BCP**: BCP 需要预训练阶段来学好初始化，AD-MT 端到端无预训练——在 Pancreas 10% 上反而高出 6.38%

## 评分
- 新颖性: ⭐⭐⭐⭐ RPA 和 CCM 设计有新意，交替更新策略的三重差异化思路巧妙
- 实验充分度: ⭐⭐⭐⭐⭐ 3个数据集、2D+3D、详细消融、阈值敏感性、类别级分析
- 写作质量: ⭐⭐⭐⭐ 图表清晰，与现有方法的对比框架画得很好
- 价值: ⭐⭐⭐⭐ 方法简洁有效，对半监督医学分割有直接价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Are We Overconfident in Models and Results for Semi-Supervised 3D Medical Image Segmentation?](../../ICML2026/medical_imaging/are_we_overconfident_in_models_and_results_for_semi-supervised_3d_medical_image_.md)
- [\[CVPR 2025\] Semantic Class Distribution Learning for Debiasing Semi-Supervised Medical Image Segmentation](../../CVPR2025/medical_imaging/semantic_class_distribution_learning_for_debiasing_semi-supervised_medical_image.md)
- [\[AAAI 2026\] Bidirectional Channel-selective Semantic Interaction for Semi-Supervised Medical Segmentation](../../AAAI2026/medical_imaging/bidirectional_channel-selective_semantic_interaction_for_semi-supervised_medical.md)
- [\[CVPR 2026\] SemiGDA: Generative Dual-distribution Alignment for Semi-Supervised Medical Image Segmentation](../../CVPR2026/medical_imaging/semigda_generative_dual-distribution_alignment_for_semi-supervised_medical_image.md)
- [\[AAAI 2026\] ProPL: Universal Semi-Supervised Ultrasound Image Segmentation via Prompt-Guided Pseudo-Labeling](../../AAAI2026/medical_imaging/propl_universal_semi-supervised_ultrasound_image_segmentation_via_prompt-guided_.md)

</div>

<!-- RELATED:END -->
