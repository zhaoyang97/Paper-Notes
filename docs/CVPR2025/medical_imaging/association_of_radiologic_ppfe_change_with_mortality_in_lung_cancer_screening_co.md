---
title: >-
  [论文解读] Association of Radiologic PPFE Change with Mortality in Lung Cancer Screening Cohorts
description: >-
  [CVPR2025][医学图像][PPFE] 在两个大规模肺癌筛查队列（NLST 7980 例、SUMMIT 8561 例）中验证了基于深度学习自动量化的 PPFE（胸膜肺实质纤维弹性组织增生）进展与全因死亡率独立相关，提出 PPFE 纵向变化可作为筛查人群中识别高呼吸发病风险个体的影像生物标志物。
tags:
  - "CVPR2025"
  - "医学图像"
  - "PPFE"
  - "Lung Cancer Screening"
  - "CT Imaging Biomarker"
  - "Mortality"
  - "Longitudinal Analysis"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/medical_imaging/association_of_radiologic_ppfe_change_with_mortality_in_lung_cancer_screening_co/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/medical_imaging/association_of_radiologic_ppfe_change_with_mortality_in_lung_cancer_screening_co/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Association of Radiologic PPFE Change with Mortality in Lung Cancer Screening Cohorts

**会议**: CVPR2025  
**arXiv**: [2603.09531](https://arxiv.org/abs/2603.09531)  
**代码**: 未公开  
**领域**: 医学图像  
**关键词**: PPFE, Lung Cancer Screening, CT Imaging Biomarker, Mortality, Longitudinal Analysis  
**网页版**: [https://papernotes.org/CVPR2025/medical_imaging/association_of_radiologic_ppfe_change_with_mortality_in_lung_cancer_screening_co/](https://papernotes.org/CVPR2025/medical_imaging/association_of_radiologic_ppfe_change_with_mortality_in_lung_cancer_screening_co/)  

## 一句话总结

在两个大规模肺癌筛查队列（NLST 7980 例、SUMMIT 8561 例）中验证了基于深度学习自动量化的 PPFE（胸膜肺实质纤维弹性组织增生）进展与全因死亡率独立相关，提出 PPFE 纵向变化可作为筛查人群中识别高呼吸发病风险个体的影像生物标志物。

## 研究背景与动机

**PPFE 的临床意义**：PPFE 是一种以上叶为主的纤维化肺部异常，在间质性肺病患者中与死亡率增加相关，但在肺癌筛查人群中的预后意义不明

**肺癌筛查的大规模推广**：英国 NHS 预计到 2028 年将有 100 万人接受年度 CT 筛查，理解 PPFE 对筛查人群的影响具有重要临床意义

**纵向 PPFE 量化的缺失**：既往研究多为横断面基线分析，纵向 PPFE 进展与死亡率的关系仅在 IPF/HP 患者中报道过

**自动化量化的优势**：视觉评估 PPFE 的敏感性不足，深度学习自动分割可提供连续量化指标

**吸烟者富集人群的研究价值**：NLST 和 SUMMIT 纳入的均为重度/既往吸烟者，为研究 PPFE 这一罕见病变提供了大样本富集队列

**PPFE 可能独立于 ILD 进展**：上叶 PPFE 的进展路径可能不依赖于常见的基底部 UIP 型纤维化

## 方法详解

### 整体框架

回顾性纵向队列研究：使用深度学习算法在基线和随访 LDCT 上自动分割和量化 PPFE 体积，计算年化变化量（ΔPPFE），以分布阈值定义进展性 PPFE，通过 Cox 比例风险模型评估与死亡率的关联。

### 核心设计

- **PPFE 自动量化**：深度学习分割模型自动定量上肺 PPFE 体积（cm³），在基线和随访扫描上分别计算
- **进展定义**：$\Delta\text{PPFE} = (\text{PPFE}_{\text{follow-up}} - \text{PPFE}_{\text{baseline}}) / \text{time interval}$；进展阈值取 NLST 基线 PPFE 标准差的一半（≥0.41 cm³/year）
- **生存分析**：单变量和多变量 Cox PH 模型，校正年龄、性别、吸烟量、身高、基线 PPFE 及交互项
- **SUMMIT 额外校正**：FVC% predicted 和视觉 ILA 评分
- **临床结局分析**：负二项 GLM（呼吸住院次数、抗生素/激素使用），有序 Logistic 回归（mMRC 评分）

### 损失函数

本文为临床流行病学研究，不涉及训练损失函数；PPFE 分割模型训练细节在补充材料中。

## 实验关键数据

### 多变量 Cox 模型结果

| 变量 | NLST HR (95% CI) | SUMMIT HR (95% CI) |
|------|-------------------|---------------------|
| 进展性 PPFE | **1.25 (1.01-1.56), p=0.042** | **3.14 (1.66-5.97), p<0.001** |
| 年龄 | 1.10 (1.09-1.11) | 1.08 (1.07-1.10) |
| 男性 | 1.30 (1.11-1.51) | 1.57 (1.21-2.05) |
| 基线 PPFE | 1.02 (n.s.) | 1.06 (n.s.) |

### SUMMIT 临床结局关联

| 结局 | IRR/OR (95% CI) | p 值 |
|------|-----------------|------|
| 呼吸住院 | IRR=2.79 (1.69-4.60) | <0.001 |
| 抗生素/激素使用 | IRR=1.55 (1.10-2.19) | 0.011 |
| mMRC 评分 | OR=1.40 (0.99-1.97) | 0.055 |

### 队列基本特征

| 特征 | NLST | SUMMIT |
|------|------|--------|
| 总人数 | 7,980 | 8,561 |
| 进展性 PPFE 比例 | 5.4% (431) | 1.5% (124) |
| 随访时长 | 10 年 | 2 年 |

### 关键发现

- 进展性 PPFE 在两个独立队列中均独立预测死亡率，即使校正 ILA 和 FVC 后仍显著（HR=2.55, p=0.004）
- 心血管事件（MACE5）与 PPFE 无显著关联，提示 PPFE 主要影响呼吸系统
- 仅基线 PPFE 能部分捕捉呼吸风险，但纵向变化提供更强的预后信号

## 亮点

1. **双队列外部验证**：在美国 NLST 和英国 SUMMIT 两个独立大规模筛查队列中交叉验证，结论一致性强
2. **临床可转化性**：PPFE 进展可以"搭车"在已有肺癌筛查 LDCT 上自动计算，无需额外检查
3. **多维结局评估**：不仅评估死亡率，还涵盖住院、用药、症状等多个临床终点
4. **自动化量化比视觉评分更灵敏**：定量 PPFE 能检测到视觉评估遗漏的预后相关病变

## 局限性

1. PPFE 分割模型的训练细节和性能指标仅在补充材料中，核心验证不透明
2. SUMMIT 随访仅 2 年，长期预后关联可能被低估
3. 进展阈值（0.41 cm³/year）源自 NLST 的分布特征，直接应用到 SUMMIT 的外部有效性有待验证
4. 两个队列的进展性 PPFE 患病率差异大（5.4% vs 1.5%），可能反映人群或扫描参数差异
5. 研究性质为观察性，无法建立因果关系

## 相关工作

- **PPFE 在 ILD 中的预后价值**：Gudmundsson et al. (2021, 2023) 在 IPF 和 HP 中报道 PPFE 定量与死亡率相关
- **PPFE 自动量化**：定量上叶 PPFE 比视觉评估更敏感（Gudmundsson et al. 2021）
- **肺癌筛查中的影像生物标志物**：LDCT 不仅用于筛癌，还可识别 ILA、肺气肿等合并症
- **深度学习在胸部 CT 中的应用**：自动分割肺部病变已广泛用于 ILD 量化和预后研究

## 评分

- 新颖性: ⭐⭐⭐ （研究假设明确但方法上无重大创新，核心贡献在于大规模临床验证）
- 实验充分度: ⭐⭐⭐⭐⭐ （双队列 16000+ 例，多变量校正完备，多种临床结局）
- 写作质量: ⭐⭐⭐⭐ （临床论文风格，统计方法描述严谨）
- 价值: ⭐⭐⭐⭐ （对肺癌筛查的附加价值有直接临床启示，可影响筛查流程设计）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Glance and Focus Reinforcement for Pan-cancer Screening](../../ICLR2026/medical_imaging/glance_and_focus_reinforcement_for_pan-cancer_screening.md)
- [\[CVPR 2025\] Novel Architecture of RPA In Oral Cancer Lesion Detection](novel_architecture_of_rpa_in_oral_cancer_lesion_detection.md)
- [\[ICML 2026\] Auditing Sybil: Explaining Deep Lung Cancer Risk Prediction Through Generative Interventional Attributions](../../ICML2026/medical_imaging/auditing_sybil_explaining_deep_lung_cancer_risk_prediction_through_generative_in.md)
- [\[CVPR 2025\] Unmasking Biases and Reliability Concerns in Convolutional Neural Networks Analysis of Cancer Pathology Images](unmasking_biases_and_reliability_concerns_in_convolutional_neural_networks_analy.md)
- [\[CVPR 2026\] Temporal Inversion for Learning Interval Change in Chest X-Rays](../../CVPR2026/medical_imaging/temporal_inversion_for_learning_interval_change_in_chest_x-rays.md)

</div>

<!-- RELATED:END -->
