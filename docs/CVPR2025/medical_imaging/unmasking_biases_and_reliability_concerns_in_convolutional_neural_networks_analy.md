---
title: >-
  [论文解读] Unmasking Biases and Reliability Concerns in Convolutional Neural Networks Analysis of Cancer Pathology Images
description: >-
  [CVPR 2025][医学图像][CNN] 通过从 13 个癌症病理基准数据集中裁剪 20×20 像素的背景区域（不含任何临床诊断信息）训练 ResNet50/DenseNet121/InceptionV3/VGG16 四种 CNN，发现分类准确率远高于随机猜测（最高达 93%），系统性揭示了 CNN 在癌症病理分析中可能依赖数据集采集偏差（如染色协议、扫描仪差异）而非真正的病理特征进行判断。
tags:
  - "CVPR 2025"
  - "医学图像"
  - "CNN"
  - "数据集偏差"
  - "癌症病理"
  - "快捷学习"
  - "鲁棒性评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/medical_imaging/unmasking_biases_and_reliability_concerns_in_convolutional_neural_networks_analy/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/medical_imaging/unmasking_biases_and_reliability_concerns_in_convolutional_neural_networks_analy/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Unmasking Biases and Reliability Concerns in Convolutional Neural Networks Analysis of Cancer Pathology Images

**会议**: CVPR 2025  
**arXiv**: [2603.12445](https://arxiv.org/abs/2603.12445)  
**代码**: 待确认  
**领域**: 医学图像  
**关键词**: CNN, 数据集偏差, 癌症病理, 快捷学习, 鲁棒性评估  
**网页版**: [https://papernotes.org/CVPR2025/medical_imaging/unmasking_biases_and_reliability_concerns_in_convolutional_neural_networks_analy/](https://papernotes.org/CVPR2025/medical_imaging/unmasking_biases_and_reliability_concerns_in_convolutional_neural_networks_analy/)  

## 一句话总结

通过从 13 个癌症病理基准数据集中裁剪 20×20 像素的背景区域（不含任何临床诊断信息）训练 ResNet50/DenseNet121/InceptionV3/VGG16 四种 CNN，发现分类准确率远高于随机猜测（最高达 93%），系统性揭示了 CNN 在癌症病理分析中可能依赖数据集采集偏差（如染色协议、扫描仪差异）而非真正的病理特征进行判断。

## 研究背景与动机

**领域现状**：CNN 已成为癌症病理图像自动诊断的主流方法，在黑色素瘤、结直肠癌、肺癌等多种癌症的基准数据集上取得了很高的分类准确率。由于 CNN 的黑箱特性，研究者主要依赖准确率、F1 等经验性指标来评估其效果。

**现有痛点**：CNN 被证明对人眼不可见的微弱信号极为敏感——扫描仪位置差异、CCD 传感器温度、不同技术人员采集习惯等因素都会在图像中留下细微痕迹。这种所谓"快捷学习"（shortcut learning）问题意味着模型可能并未学到与疾病相关的特征，而是利用了数据采集过程中引入的系统性偏差。

**核心矛盾**：当前的 ML 评估范式（train/val/test split + accuracy/F1）无法区分"模型真的学到了病理特征"和"模型只是利用了数据集偏差"。在癌症病理这类高风险应用中，这种评估盲区可能导致严重后果——基于偏差的模型在真实临床场景中可能完全失效。

**本文目标** (1) 系统性验证多种常用基准数据集中是否存在足以被 CNN 利用的非医学偏差；(2) 比较不同 CNN 架构对偏差的敏感程度差异；(3) 为癌症病理 CNN 评估提供更审慎的建议。

**切入角度**：如果从图像中裁剪出不含任何医学信息的 20×20 像素背景区域，CNN 理应只能给出随机猜测水平的准确率（二分类 50%）。如果实际准确率远高于此，则证明数据集中存在非医学偏差。

**核心 idea**：用"背景裁剪测试"作为 litmus test，大规模验证 13 个癌症病理基准数据集中 CNN 的偏差问题。

## 方法详解

### 整体框架

输入为 13 个公开的癌症病理基准数据集（涵盖 MedMNIST+ 的 4 个子集、BreakHis 4 个放大倍数、ISIC 2016-2019 的 4 个版本、以及乳腺 IDC 数据集），输出为每个数据集-架构组合在原始图像和背景裁剪图像上的分类准确率对比。通过对比两者的差距（或缺乏差距），量化偏差的严重程度。

### 关键设计

1. **背景裁剪策略**:

    - 功能：从每张原始图像的五个固定位置（左上、右上、中心、左下、右下）裁剪 20×20 像素的小图
    - 核心思路：20×20 的尺寸太小，无法包含任何有意义的组织结构或病变特征，尤其是来自角落的裁剪几乎全是背景。使用 PIL 库自动裁剪以避免人为偏差
    - 设计动机：构造一个"零信息"基准——如果 CNN 在这些背景图上仍能分类，则偏差的存在无可辩驳

2. **多架构对比分析**:

    - 功能：使用 ResNet50、DenseNet121、InceptionV3、VGG16 四种最常用的 CNN 架构
    - 核心思路：全部使用 ImageNet 预训练权重进行迁移学习，Adam 优化器，学习率 0.0001，batch size 32，5 个 epoch。四种架构使用完全相同的训练配置以保证公平对比
    - 设计动机：不同架构的感受野大小和特征提取方式不同，对偏差信号的敏感度也可能不同，对比有助于揭示哪些设计更容易陷入快捷学习

3. **多数据集覆盖与统一实验协议**:

    - 功能：覆盖 13 个高引用基准数据集，涵盖皮肤镜、超声、CT、显微 H&E 染色等多种模态
    - 核心思路：每个数据集统一转为二分类（癌症存在 vs 癌症不存在），统一使用 80/10/10 划分，对原始图像和 5 个裁剪数据集使用完全相同的训练测试流程
    - 设计动机：跨数据集、跨模态的一致结论比单一数据集的发现更具说服力，能排除特例解释

### 损失函数 / 训练策略

采用标准的交叉熵损失（softmax + 二分类），使用 Adam 优化器（lr=0.0001）和 ImageNet 预训练初始化。训练仅 5 个 epoch 即可收敛（得益于迁移学习）。对每个数据集/裁剪位置组合独立训练一个完整模型。

## 实验关键数据

### 主实验

| 数据集 | 模态 | 原始图像最佳准确率 | 背景裁剪最高准确率 | 随机基线 |
|--------|------|-------------------|-------------------|---------|
| BreastMNIST | 超声 | ~88.46% | ~75.64% | 50% |
| DermaMNIST | 皮肤镜 | ~95.01% | ~93.42% | 50% |
| NoduleMNIST | CT | ~87.10% | ~85.81% | 50% |
| PathMNIST | H&E 组织 | ~98.72% | ~90.07% | 50% |
| BreakHis 40× | H&E 组织 | ~97.69% | ~88% | 50% |
| ISIC-2017 | 皮肤镜 | ~80.67% | ~80.67% | 50% |
| ISIC-2018 | 皮肤镜 | ~88.29% | ~76.57% | 50% |
| ISIC-2019 | 皮肤镜 | ~70.93% | ~63.75% | 50% |

### 消融实验

| 配置 | DermaMNIST 准确率 | 说明 |
|------|------------------|------|
| 原始图像 (DenseNet121) | 95.01% | 最佳原始图像表现 |
| 四角裁剪 (所有架构) | ~93.42% | 一致的偏差信号，几乎无损 |
| 中心裁剪 (各架构不同) | 93.5-94.5% | 略高于角落，可能包含少量病变 |
| 平衡类别后 (PathMNIST) | >80% | 排除类别不平衡因素后偏差依然存在 |
| ISIC-2019 裁剪 | 54-63% | 偏差相对较弱的数据集 |

### 关键发现

- **DermaMNIST 偏差最严重**：四个角落的裁剪图像准确率几乎与原始图像持平（~93.42% vs ~95%），意味着 CNN 几乎完全依赖非医学特征。这可能与该数据集跨越 20 年、来自不同采集设备有关
- **VGG16 对偏差最敏感**：在多个数据集上，VGG16 在裁剪图像上的准确率最接近甚至偶尔超过原始图像（如 ISIC-2017 上裁剪准确率 ~80.5% > 原始 ~79.83%），可能与其较大的感受野和全连接层有关
- **类别平衡不能解决偏差**：即使将正负样本数量固定为相等，CNN 在背景裁剪上的准确率仍远高于 50%，排除了类别不平衡的干扰解释
- **中心 vs 角落**：CT 数据集（NoduleMNIST）中心裁剪准确率最高（可能残留少量结节信息），而皮肤镜数据集角落和中心差异很小（偏差信号均匀分布在整张图像中）

## 亮点与洞察

- **"背景裁剪"实验设计极为简单却极具说服力**：不需要任何可解释性工具（如 GradCAM），仅通过控制输入内容就能定量证明偏差的存在。这种"消除法"的思路可以推广到其他领域
- **规模化系统性研究的价值**：单一数据集上的发现容易被质疑为特例，但 13 个数据集 × 4 个架构 × 6 种输入的全面组合提供了无法回避的证据
- **对迁移学习范式的警示**：即使使用 ImageNet 预训练，CNN 仍然会快速适应数据集特有的偏差特征。这表明预训练权重的"良好初始化"并不能自动避免快捷学习

## 局限与展望

- **仅分析了 CNN 架构**：未涵盖 Vision Transformer (ViT)、基于 SSL 预训练的模型等现代架构，它们对偏差的敏感度可能不同
- **未深入分析偏差来源**：虽然证明了偏差存在，但未具体定位是染色差异、JPEG 压缩伪影、还是扫描仪元信息。如果能结合频域分析或风格迁移实验，可以更精准地定位偏差来源
- **缺少修复方案**：论文只诊断了问题，未提出去除偏差的技术方案。可以考虑数据增强（颜色扰动、随机裁剪）、对抗训练、domain generalization 等策略
- **20×20 裁剪尺寸的合理性**：对于高分辨率全切片图像（WSI），20×20 像素确实不包含信息，但对低分辨率数据集（如 MedMNIST 的 28×28 原始图像），20×20 已经覆盖了大部分图像内容

## 相关工作与启发

- **vs Torralba & Efros (2011) 的经典数据集偏差研究**：那篇开创性工作在自然图像上揭示了数据集偏差，本文将同类分析推广到医学图像领域，且发现问题可能更为严重（因为医学图像的采集流程更标准化，反而更容易产生系统性偏差）
- **vs DeGrave et al. (2021) 的胸部 X 光偏差研究**：DeGrave 等人发现 CNN 依赖 X 光图像中的医院标签和拍摄位置而非肺部病变做判断。本文将类似发现扩展到更多癌症类型和更多数据集，提供了更全面的证据
- **vs 可解释性方法（GradCAM 等）**：可解释性工具需要事后解读，且可能误导。本文的"背景裁剪"方法提供了更直接的证据，两者可以互补使用

## 评分

- 新颖性: ⭐⭐⭐ 方法本身简单，核心思路是已知的背景测试扩展到大规模系统性研究
- 实验充分度: ⭐⭐⭐⭐⭐ 13 个数据集 × 4 架构的全面覆盖，类别平衡消融等实验设计严谨
- 写作质量: ⭐⭐⭐⭐ 清晰系统，图表丰富
- 价值: ⭐⭐⭐⭐ 对医学AI社区具有重要的警示价值，但缺少修复方案降低了实践指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Reanimating Images using Neural Representations of Dynamic Stimuli](reanimating_images_using_neural_representations_of_dynamic_stimuli.md)
- [\[AAAI 2026\] PanFoMa: A Lightweight Foundation Model and Benchmark for Pan-Cancer Pathology Image Analysis](../../AAAI2026/medical_imaging/panfoma_a_lightweight_foundation_model_and_benchmark_for_pan-cancer.md)
- [\[ICCV 2025\] SIC: Similarity-Based Interpretable Image Classification with Neural Networks](../../ICCV2025/medical_imaging/sic_similarity-based_interpretable_image_classification_with_neural_networks.md)
- [\[ICCV 2025\] AcZeroTS: Active Learning for Zero-shot Tissue Segmentation in Pathology Images](../../ICCV2025/medical_imaging/aczerots_active_learning_for_zeroshot_tissue_segmentation_in.md)
- [\[CVPR 2025\] T-FAKE: Synthesizing Thermal Images for Facial Landmarking](t-fake_synthesizing_thermal_images_for_facial_landmarking.md)

</div>

<!-- RELATED:END -->
