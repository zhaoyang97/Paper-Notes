---
title: >-
  [论文解读] SortScrews: A Dataset and Baseline for Real-time Screw Classification
description: >-
  [CVPR 2025][机器人][Screw Classification] 提出SortScrews数据集——一个包含560张512×512 RGB图像、覆盖6类螺丝的工业分类数据集，配套可复用的数据采集流水线，并以迁移学习的EfficientNet-B0和ResNet-18作为基线，ResNet-18在该数据集上达到96.4%验证准确率。
tags:
  - "CVPR 2025"
  - "机器人"
  - "Screw Classification"
  - "Industrial Dataset"
  - "迁移学习"
  - "EfficientNet"
  - "ResNet"
  - "Automated Sorting"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/robotics/sortscrews_a_dataset_and_baseline_for_real-time_screw_classification/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/robotics/sortscrews_a_dataset_and_baseline_for_real-time_screw_classification/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SortScrews: A Dataset and Baseline for Real-time Screw Classification

**会议**: CVPR 2025  
**arXiv**: [2603.13027](https://arxiv.org/abs/2603.13027)  
**代码**: [https://github.com/ATATC/SortScrews](https://github.com/ATATC/SortScrews)  
**领域**: 工业视觉 / 图像分类 / 数据集  
**关键词**: Screw Classification, Industrial Dataset, Transfer Learning, EfficientNet, ResNet, Automated Sorting  
**网页版**: [https://papernotes.org/CVPR2025/robotics/sortscrews_a_dataset_and_baseline_for_real-time_screw_classification/](https://papernotes.org/CVPR2025/robotics/sortscrews_a_dataset_and_baseline_for_real-time_screw_classification/)  

## 一句话总结
提出SortScrews数据集——一个包含560张512×512 RGB图像、覆盖6类螺丝的工业分类数据集，配套可复用的数据采集流水线，并以迁移学习的EfficientNet-B0和ResNet-18作为基线，ResNet-18在该数据集上达到96.4%验证准确率。

## 背景与动机
自动识别螺丝类型对工业自动化、机器人装配和库存管理至关重要。然而，公开可用的螺丝分类数据集极为稀缺，尤其是针对自动分拣系统中常见的单物体受控场景。现有工业视觉数据集（如MVTec AD）主要关注缺陷检测而非零件类型识别。螺丝类型之间通常仅有细微的几何差异（头部形状、长度、螺纹模式），这对视觉分类系统构成挑战。SortScrews旨在填补这一空白，提供一个小而精的标准化数据集及可复用的采集流程。

## 核心问题
如何在数据量有限的条件下，构建一个标准化的螺丝分类数据集，并验证轻量级CNN模型在受控采集条件下能否实现有效的细粒度工业零件分类？

## 方法详解

### 数据采集系统
- **硬件**：iCAN C55N QHD 2K网络摄像头 + 木质支架 + 印刷定位导板（用于视角校准）
- **采集流程**：每张图像包含单个螺丝实例，放置在导板指示的标定区域内。4种采集设置引入轻微的光照和视角变化，模拟工业环境中的小幅环境波动
- **配套脚本**：提供可复用的数据采集脚本，用户可用廉价摄像头快速构建类似数据集

### 数据集规格
- **规模**：560张RGB图像，分辨率512×512
- **类别**：6种螺丝 + 1个背景类，每类80张，数据均衡
- **螺丝类型**：平头1.5cm、圆头2.5cm、平头3.0cm、平头3.5cm、平头6.0cm、圆头7.5cm
- **验证集**：28张图像，各类均匀采样
- **标注格式**：CSV文件，含图像文件名和类别ID

### 基线模型
两种经典CNN架构，均使用ImageNet预训练权重进行迁移学习：

1. **EfficientNet-B0**：基于复合缩放（depth/width/resolution联合缩放）的高效架构，替换最终分类层匹配数据集类别数
2. **ResNet-18**：基于残差连接的轻量级架构，同样替换最终分类层

### 训练设置
- 优化器：AdamW（lr=1e-3，weight decay=1e-4）
- 输入分辨率：224×224（从512×512缩放）
- Batch size：16
- 损失函数：交叉熵
- 训练轮数：100 epochs
- 骨干网络默认冻结以稳定小数据训练，该设置在训练框架中可配置
- 训练框架：MIP Candy (Fu and Chen, 2026) 提供的 Trainer
- 硬件：2023 MacBook Pro (M3, 16GB)，Metal加速，epoch时间约2-3秒
- 评估指标：由于数据集类别均衡，直接使用分类准确率作为主要评估指标

## 实验关键数据

### 分类性能

| 模型 | 验证准确率 | 推理时间 |
|------|-----------|---------|
| EfficientNet-B0 | 86.2% | 10.99 ± 4.86 ms |
| ResNet-18 | **96.4%** | 19.88 ± 4.08 ms |

### GPU推理速度（NVIDIA CUDA）

| 模型 | 均值 | 中位数 | 吞吐量 |
|------|------|--------|--------|
| ResNet-18 | 6.42 ms | 6.15 ms | 155.8 fps |
| EfficientNet-B0 | 17.95 ms | 17.92 ms | 55.7 fps |

### 错误分析
- **ResNet-18**：仅1个样本误分类（类4→类2），表现非常稳定
- **EfficientNet-B0**：错误集中在类2（圆头2.5cm）和类4（平头3.5cm）之间，以及类0（背景）的混淆——表明在区分长度相近但头部形状不同的螺丝时存在困难
- **位置偏差**：模型学习到了螺丝在图像中位置的意外偏差，可能源于稀疏的语义监督。引入边界框等位置监督可缓解此问题
- 这些错误揭示了细粒度工业零件识别的核心难点：细微几何差异在缺乏大量数据或多视角支持时难以可靠区分

## 亮点
- **完整的数据集+采集流水线开源**：不仅提供数据集，还提供可复用的采集脚本，降低其他研究者构建类似工业数据集的门槛
- **受控采集条件下的高效学习**：仅560张图像+轻量级模型即可达到96.4%准确率，验证了标准化采集环境对小数据学习的价值
- **详尽的失败分析**：通过混淆矩阵系统分析了各类别间的误分类模式，发现了位置偏差等有意义的现象
- **实时可部署**：ResNet-18在GPU上达到155.8 fps，满足实时分拣需求

## 局限与展望
- 数据集规模极小（560张），远不及大规模视觉基准，泛化能力未经充分验证
- 仅包含6种螺丝类型，实际工业场景中种类远多于此
- 单一视角采集，缺乏多视角信息，对遮挡和方向变化的鲁棒性存疑
- 缺乏深度或3D信息，仅使用RGB图像
- 验证集仅28张图像，统计可靠性有限
- 未在实际传送带等真实工业环境中测试
- ResNet-18优于EfficientNet-B0这一结果值得更深入分析——现代架构未必在小数据细粒度任务上更优
- 作者提出的未来扩展方向包括：更多螺丝类型、多视角图像、传送带采集环境、深度/3D信息

## 与相关工作的对比
- **MVTec AD**：工业异常检测数据集，关注缺陷而非零件分类，与SortScrews互补但目标不同
- **ImageNet**：SortScrews利用ImageNet预训练权重做迁移学习，但直接评估不适用于工业零件
- **一般细粒度分类**（CUB-200鸟类、Stanford Cars）：同属细粒度识别，但SortScrews的受控采集条件显著降低了背景复杂度，使小数据集也能有效学习

## 启发与关联
- 受控采集 + 迁移学习是工业场景小数据分类的实用范式，可推广到其他小型零件（螺母、垫片、铆钉等）分类
- 位置偏差的发现提示需要在数据采集时引入更多空间随机性，或在训练中增加空间增强
- 开源采集流水线的思路值得借鉴——降低数据集构建成本比提升模型复杂度更具工业价值
- 冻结骨干网络 + 仅微调分类头在极小数据集上的有效性，为资源受限的工业部署提供了参考

## 评分
- 新颖性: ⭐⭐⭐ 方法本身（迁移学习+标准CNN）无创新，贡献主要在数据集
- 实验充分度: ⭐⭐⭐⭐ 有基线对比和错误分析，但验证集过小、缺少更多模型对比
- 写作质量: ⭐⭐⭐⭐ 清晰易懂，结构完整，但技术深度有限
- 价值: ⭐⭐⭐⭐ 填补了螺丝分类数据集的空白，开源采集工具有实用意义，但数据集规模限制了影响力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] TinyNav: End-to-End TinyML for Real-Time Autonomous Navigation on Microcontrollers](tinynav_end-to-end_tinyml_for_real-time_autonomous_navigation_on_microcontroller.md)
- [\[CVPR 2025\] GigaHands: A Massive Annotated Dataset of Bimanual Hand Activities](gigahands_a_massive_annotated_dataset_of_bimanual_hand_activities.md)
- [\[NeurIPS 2025\] LUMIA: A Handheld Vision-to-Music System for Real-Time, Embodied Composition](../../NeurIPS2025/robotics/lumia_a_handheld_vision-to-music_system_for_real-time_embodied_composition.md)
- [\[ICLR 2026\] Real-Time Robot Execution with Masked Action Chunking](../../ICLR2026/robotics/real-time_robot_execution_with_masked_action_chunking.md)
- [\[ACL 2025\] CHEER-Ekman: Fine-grained Embodied Emotion Classification](../../ACL2025/robotics/cheer-ekman_fine-grained_embodied_emotion_classification.md)

</div>

<!-- RELATED:END -->
