---
title: >-
  [论文解读] DSPDet3D: 3D Small Object Detection with Dynamic Spatial Pruning
description: >-
  [ECCV2024][目标检测][3D小目标检测] 提出动态空间剪枝（DSP）策略，在多级 3D 检测器的解码器中逐级移除已检测到大物体区域的体素特征，使检测器能以高空间分辨率处理场景、大幅提升小目标检测精度（ScanNet 小目标 mAP@0.25 从 27.5% 提升到 44.8%），同时通过剪枝将显存降低为同分辨率方法的 1/5。
tags:
  - "ECCV2024"
  - "目标检测"
  - "3D小目标检测"
  - "动态空间剪枝"
  - "稀疏卷积"
  - "多级检测"
  - "点云"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/object_detection/dspdet3d_3d_small_object_detection_with_dynamic_spatial_pruning/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/object_detection/dspdet3d_3d_small_object_detection_with_dynamic_spatial_pruning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DSPDet3D: 3D Small Object Detection with Dynamic Spatial Pruning

**会议**: ECCV2024  
**arXiv**: [2305.03716](https://arxiv.org/abs/2305.03716)  
**代码**: [https://github.com/xuxw98/DSPDet3D](https://github.com/xuxw98/DSPDet3D)  
**领域**: 目标检测  
**关键词**: 3D小目标检测, 动态空间剪枝, 稀疏卷积, 多级检测, 点云  
**网页版**: [https://papernotes.org/ECCV2024/object_detection/dspdet3d_3d_small_object_detection_with_dynamic_spatial_pruning/](https://papernotes.org/ECCV2024/object_detection/dspdet3d_3d_small_object_detection_with_dynamic_spatial_pruning/)  

## 一句话总结
提出动态空间剪枝（DSP）策略，在多级 3D 检测器的解码器中逐级移除已检测到大物体区域的体素特征，使检测器能以高空间分辨率处理场景、大幅提升小目标检测精度（ScanNet 小目标 mAP@0.25 从 27.5% 提升到 44.8%），同时通过剪枝将显存降低为同分辨率方法的 1/5。

## 研究背景与动机

**领域现状**：室内 3D 目标检测已取得显著进展，主流方法（VoteNet、FCAF3D、TR3D）在家具等中大型物体检测上表现良好。但大多只处理桌子、椅子、床等大类，忽略了杯子、键盘、瓶子等小型日常物品。

**现有痛点**：小物体点数稀少（几十到几百个点），传统方法通过下采样提取场景表征会丢失小物体的几何信息。简单提高空间分辨率（更细的体素）虽然有效，但解码器中生成式上采样会导致体素数量爆炸——将 TR3D 分辨率翻倍后显存从 1250MB 暴涨到 4450MB。

**核心矛盾**：高分辨率（对小目标必要）与计算效率（对实际部署必要）之间的矛盾。解码器层占了绝大部分显存和计算开销。

**本文要解决**：如何在不增加显存的前提下利用高分辨率特征检测小目标？

**切入角度**：小物体仅占场景很小比例的空间。一旦在粗级别检测到大物体后，其占用区域的体素对后续细级别检测就是冗余的——可以安全剪掉。

**核心 idea**：在多级检测器的每一级检测完后，动态剪枝已检测区域的体素特征，让高分辨率层只需处理极少量包含小目标的区域。

## 方法详解

### 整体框架
DSPDet3D 基于 TR3D 的多级 FCOS 风格架构，使用稀疏卷积 backbone 提取四级特征。关键改动：(1) 去掉 backbone 中的 max pooling 以保留更高分辨率（最细体素 4cm）；(2) 将解码器替换为四个堆叠的 DSP（Dynamic Spatial Pruning）模块。输入点云体素化后，从粗到细逐级检测：Level 4 检测最大物体 → 剪枝 → 上采样到 Level 3 → 检测中等物体 → 剪枝 → ... → Level 1 检测最小物体。

### 关键设计

1. **理论推导的剪枝策略**:

    - 功能：在第 $i$ 级检测完后，生成二值剪枝掩码 $M_i$，去除冗余体素
    - 核心思路：为确保剪枝不影响后续级别的检测，需要保证每个未检测到的物体中心 $\mathbf{c}_j$ 周围 $P \times P \times P$ 的邻域特征不受干扰。通过分析稀疏卷积的感受野传播，推导出每个物体需要在第 $i$ 级保留的最小立方体半径 $r = \lceil(P + aff - 2)/2\rceil$（$aff$ 由卷积核尺寸决定）
    - 设计动机：保证数学上的无损剪枝——剪掉的体素不会通过后续卷积影响到任何目标的预测

2. **可学习的 DSP 模块**:

    - 功能：用轻量 MLP 预测每个体素的保留概率 $\hat{M}_i$，推理时用阈值 $\tau$ 离散化为 0/1 掩码指导剪枝
    - 核心思路：训练时用理论推导的 $M_i$ 作为监督（FocalLoss），推理时直接用预测的掩码剪枝。训练期间采用"弱剪枝"模式——在上采样后而非之前剪枝，仅限制最大体素数，避免早期训练收敛困难
    - 设计动机：理论策略需要知道 GT 物体位置，实际推理需要学习预测哪些区域还有小目标

3. **部分加法（Partial Addition）**:

    - 功能：融合上采样特征 $f_i^U$ 和 backbone 特征 $f_i^B$ 时，仅在 $f_i^U$ 存在的体素位置做加法
    - 核心思路：剪枝后上采样特征远比 backbone 特征稀疏，取并集会恢复剪掉的体素，违背剪枝目的
    - 与取并集对比：取并集的 mAP/mAPS 分别为 57.9/36.4，部分加法为 65.1/44.1（+7.2/+7.7）

### 损失函数 / 训练策略
总 loss = TR3D 原有的分类 + 回归 loss + 0.01 × FocalLoss（剪枝掩码预测）。正样本分配策略也做了修改：不按 bounding box 内采样，而是在物体中心 $P \times S_i$ 立方体内采样最近的 $N_{pos}=6$ 个体素作为正样本，确保小目标也能有足够正样本。

## 实验关键数据

### 主实验

**ScanNet-md40（22类，含小目标）**:

| 方法 | mAP@0.25 | mAP@0.5 | mAP_S@0.25 | mAP_S@0.5 | 速度(FPS) | 显存(MB) |
|------|----------|---------|------------|-----------|----------|---------|
| TR3D | 61.59 | 49.98 | 27.53 | 12.91 | 10.8 | 1250 |
| TR3D-higher | 65.18 | 54.03 | 41.70 | 29.56 | 5.2 | 4450 |
| DSPDet3D(τ=0) | **65.39** | **54.59** | **44.79** | **31.55** | 4.4 | 4200 |
| DSPDet3D(τ=0.3) | 65.04 | 54.35 | 43.77 | 30.38 | **12.5** | **700** |

**TO-SCENE-down（70类，大量桌面小物体）**:

| 方法 | mAP@0.25 | mAP_S@0.25 | 速度(FPS) | 显存(MB) |
|------|----------|------------|----------|---------|
| TR3D | 55.58 | 52.72 | 9.9 | 1400 |
| TR3D-higher | 63.96 | 62.84 | 4.1 | 4600 |
| DSPDet3D(τ=0.5) | **66.12** | **65.82** | **13.9** | **800** |

### 消融实验

| 配置 | mAP@0.25 | mAP_S@0.25 | 说明 |
|------|----------|------------|------|
| Full DSP module | 65.1 | 44.1 | 完整模型 |
| 去掉 Partial Addition | 55.3 | 35.5 | 掉 9.8/8.6，最关键组件 |
| 用取并集替代 | 57.9 | 36.4 | 剪枝效果被稀释 |
| 球形保留掩码 | 63.0 | 41.1 | -2.1/-3.0，立方体更贴合感受野 |
| 正样本在 bbox 内采样 | 62.4 | 40.7 | -2.7/-3.4，小目标正样本不足 |

### 关键发现
- **剪枝阈值 $\tau$ 提供精度-速度连续调节**：$\tau=0$（不剪枝）获最高精度；$\tau=0.3$ 在 ScanNet 上几乎无精度损失但速度提升 3× 且显存降至 1/6
- **最佳 $r=7$（对应 $P=7$）**：$r<7$ 违反理论约束导致特征被破坏掉点；$r>7$ 剪枝不够激进浪费算力
- **跨场景泛化**：仅在 ScanNet 房间上训练，可直接处理 Matterport3D 整栋建筑（>450万点），<2秒完成推理，而 FCAF3D 无法检出小目标

## 亮点与洞察
- **理论驱动的剪枝设计**：不是拍脑袋设计剪枝启发式，而是从"不影响目标检测"的约束出发，用数学推导给出最优剪枝半径和保留区域。这种"先推导后实现"的范式在 3D 检测领域比较少见，结论也确实验证了理论的正确性
- **阈值即调参旋钮**：训练一次后，推理时仅调 $\tau$ 即可在精度和速度间自由切换，无需重新训练。这对实际部署（嵌入式 vs 服务器）非常友好
- **部分加法的简单有效**：一个看似微小的设计选择（特征融合时限制在剪枝后的稀疏位置）带来了 +10 mAP 的巨大差异，说明在稀疏场景中保持稀疏性至关重要

## 局限与展望
- **仅验证了室内场景**：室外自动驾驶场景（如 nuScenes）的小目标（行人、锥桶）特点不同（更远、更稀疏），方法适用性未知
- **依赖 GT 物体分布做监督**：剪枝掩码的训练需要知道各级别物体中心，对标注质量敏感
- **子图切分独立处理丢失长距上下文**：仅在局部体素邻域做稀疏卷积，无法捕获房间级别的全局语义关系
- **可改进**：(1) 将 DSP 与 Transformer 检测头结合，利用注意力机制在剪枝后恢复全局上下文；(2) 引入自适应 $\tau$ 根据场景复杂度自动选择剪枝强度

## 相关工作与启发
- **vs FCAF3D**: 同为多级检测器，FCAF3D 也有训练时剪枝但仅用分类分数排序，无法保证不破坏小目标特征。DSPDet3D 的理论推导保证了安全剪枝
- **vs TR3D-higher**: 简单提高 TR3D 分辨率能获得类似精度提升，但显存 4450MB vs DSPDet3D 的 700MB（$\tau=0.3$），差 6 倍
- **vs 2D 小目标检测**: 2D 方法多用数据增强/超分辨率，DSPDet3D 利用 3D 点云的天然稀疏性做空间剪枝，是 3D 特有的高效策略

## 评分
- 新颖性: ⭐⭐⭐⭐ 理论推导剪枝策略是亮点，但多级检测+剪枝的大框架并非全新
- 实验充分度: ⭐⭐⭐⭐ 两个数据集、详细消融、跨场景泛化，但缺少室外场景验证
- 写作质量: ⭐⭐⭐⭐ 理论推导清晰，但符号较多读起来有一定门槛
- 价值: ⭐⭐⭐⭐ 为 3D 小目标检测提供了实用高效方案，但应用场景偏窄

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] DAMSDet: Dynamic Adaptive Multispectral Detection Transformer](damsdet_dynamic_adaptive_multispectral_detection_transformer_with_competitive_qu.md)
- [\[CVPR 2025\] Efficient Test-Time Adaptive Object Detection via Sensitivity-Guided Pruning](../../CVPR2025/object_detection/efficient_test-time_adaptive_object_detection_via_sensitivity-guided_pruning.md)
- [\[CVPR 2026\] Towards Persistence: Learning Topological Constraints for Event-based Small Object Detection](../../CVPR2026/object_detection/towards_persistence_learning_topological_constraints_for_event-based_small_objec.md)
- [\[ICCV 2025\] 3D-MOOD: Lifting 2D to 3D for Monocular Open-Set Object Detection](../../ICCV2025/object_detection/3dmood_lifting_2d_to_3d_for_monocular_openset_object_detecti.md)
- [\[ECCV 2024\] ReGround: Improving Textual and Spatial Grounding at No Cost](reground_improving_textual_and_spatial_grounding_at_no_cost.md)

</div>

<!-- RELATED:END -->
