---
title: >-
  [论文解读] Diorama: Unleashing Zero-shot Single-view 3D Indoor Scene Modeling
description: >-
  [ICCV 2025][重建与渲染][zero-shot 3D scene modeling] 提出首个零样本开放世界系统 Diorama，通过模块化地组合 foundation model（GPT-4o、SAM、DinoV2、Metric3D 等），将单张 RGB 图像转化为包含建筑结构和 CAD 物体的完整可组合 3D 室内场景，无需任何端到端训练或人工标注。
tags:
  - "ICCV 2025"
  - "重建与渲染"
  - "zero-shot 3D scene modeling"
  - "CAD retrieval"
  - "scene graph"
  - "位姿估计"
  - "layout optimization"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/3d_reconstruction/diorama_unleashing_zeroshot_singleview_3d_indoor_scene_model/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/3d_reconstruction/diorama_unleashing_zeroshot_singleview_3d_indoor_scene_model/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Diorama: Unleashing Zero-shot Single-view 3D Indoor Scene Modeling

**会议**: ICCV 2025  
**arXiv**: [2411.19492](https://arxiv.org/abs/2411.19492)  
**代码**: [https://3dlg-hcvc.github.io/diorama/](https://3dlg-hcvc.github.io/diorama/)  
**领域**: 重建与渲染  
**关键词**: zero-shot 3D scene modeling, CAD retrieval, scene graph, pose estimation, layout optimization  
**网页版**: [https://papernotes.org/ICCV2025/3d_reconstruction/diorama_unleashing_zeroshot_singleview_3d_indoor_scene_model/](https://papernotes.org/ICCV2025/3d_reconstruction/diorama_unleashing_zeroshot_singleview_3d_indoor_scene_model/)  

## 一句话总结

提出首个零样本开放世界系统 Diorama，通过模块化地组合 foundation model（GPT-4o、SAM、DinoV2、Metric3D 等），将单张 RGB 图像转化为包含建筑结构和 CAD 物体的完整可组合 3D 室内场景，无需任何端到端训练或人工标注。

## 背景与动机

从单张图像进行 3D 场景建模是计算机视觉的核心任务。现有方法主要有两条路线：一是重建方法（如 NeRF、3DGS），产出的是不完美的表面 mesh，无法直接用于仿真和交互；二是 CAD 检索 + 对齐方法（如 Mask2CAD、ROCA、DiffCAD），虽然输出干净紧凑，但依赖大量标注数据训练，且受限于固定类别集合，无法泛化到开放世界。

作者的核心思路是：既然 foundation model 已经展现出了 3D 感知能力，能否完全不训练，仅靠组合多个预训练模型来"拼装"出一个完整的单视角 3D 场景建模系统？

## 核心问题

如何在**不训练任何模型**的前提下，从单张 RGB 图像中重建出**完整**（包含建筑结构 + 物体）的可编辑 3D 场景？关键挑战在于：(1) 需要开放词汇的物体识别和定位；(2) 需要理解复杂的空间支撑关系；(3) 需要从形状数据库中检索并对齐非精确匹配的 CAD 模型；(4) 需要保证物体不穿模、不悬浮的物理合理性。

## 方法详解

### 整体框架

系统分为两大组件，像流水线一样串联运作：

**组件一：开放世界感知**（理解图像里有什么、在哪里、空间关系如何）
1. **场景解析**：用 GPT-4o 识别图中所有物体类别 → OWLv2 检测边界框 → SAM 分割实例 mask → Metric3DV2 估计度量深度和法线 → 反投影得到每个物体的实例点云。
2. **场景图生成**：用 Set-of-Mark 方式给图像标注物体编号，送 GPT-4o 推理支撑关系（"书放在桌子上"、"画挂在墙上"），输出场景图 G=⟨V,E⟩。
3. **PlainRecon 建筑重建**：先用分割+修复把家具"擦掉"得到空房间 → 估计深度和法线 → 用法线聚类（K-means + DBSCAN）将点云分成若干平面区域 → RANSAC 拟合平面方程 → 旋转卡壳算法获取最小面积包围框。最终输出墙壁、地板等建筑元素的 3D 平面网格。

**组件二：CAD 场景建模**（用 CAD 模型拼装 3D 场景）
1. **多模态形状检索**：用 DuoDuoCLIP 编码文本+图像+3D 形状到联合嵌入空间。先用文本查询缩小到正确语义类别，再用图像查询在候选中精排，选最匹配的 CAD 模型。
2. **零样本 9D 位姿估计**：为每个 CAD 模型渲染 180 个灰度多视角图 → 用 DinoV2 特征做 2D 对应（cyclical distance matching）→ 选最相似视角作为粗位姿 → 用深度将 2D 对应提升为 3D 对应 → Umeyama + RANSAC 求解刚体变换 → 用 GigaPose 的网络补充更鲁棒的尺度预测。
3. **语义感知的分阶段场景优化**：四阶段可微优化逐步修正物体位姿。

### 关键设计

**PlainRecon** 是一个巧妙的工程设计：现有平面重建方法（RaC）约 30% 的情况会失败（受限离散优化），而 PlainRecon 直接从法线做聚类自下而上拟合，更简单且 100% 成功率，速度快 20 倍以上（23 秒 vs 543 秒）。

**分层检索策略** 解决了一个实际问题：在 6 万个 CAD 模型中，纯视觉检索可能把书和纸板箱搞混（几何相似但语义不同），先用文本锁定类别再用图像精排非常有效。

**DinoV2 对应做零样本位姿** 是全文最核心的技术贡献之一：不需要任何位姿标注数据，利用 ViT 的语义特征在图像 patch 和 CAD 渲染之间建立对应关系，"cyclical distance"机制确保对应的互一致性。

### 损失函数 / 训练策略

系统**无需训练**，但场景优化阶段有明确的可微目标函数：
- **Stage 1 (Orientation)**：e₁ = 3·e_align + e_sem，对齐接触面法线与支撑面法线，同时保持物体朝向。
- **Stage 2 (Placement)**：e₂ = 5·e_place + e_rel，确保物体放置在支撑面上，保持物体间相对位置关系。
- **Stage 3 (Space)**：e₃ = e_vol，惩罚物体超出支撑体积范围（如书架上的书不能伸出书架外）。
- **Stage 4 (Refinement)**：e₄ = 5·e_place + e_col，再次修正放置并用 SAT 碰撞检测惩罚穿模。

每阶段 SGD 优化 200 步，lr=0.01，momentum=0.9，每 50 步衰减 0.1。

## 实验关键数据

### 系统级对比（SSDB 数据集，vs ACDC）

| 指标 | ACDC | Diorama | 说明 |
|------|------|---------|------|
| Acc ↑ | 0.04 | **0.08** | 场景感知对齐准确率 |
| CD ↓ | 14.0 | **9.5** | 形状检索相似度 |
| 用户偏好 | 14.9% | **85.1%** | 人类评估场景质量 |
| API 成本 | $1.44 | **$0.12** | 12 倍便宜 |
| 时间 | 23.2 min | **3.7 min** | 6 倍加速 |

### 建筑重建（PlainRecon vs RaC/ACDC）

| 方法 | 成功率 | IoU ↑ | PE ↓ | CDb ↓ | 时间 |
|------|--------|-------|------|-------|------|
| RaC | 236/344 | 40.3 | 39.8 | 0.645 | 543s |
| ACDC | 344/344 | 46.8 | 17.0 | 0.563 | 32s |
| **PlainRecon** | **344/344** | **47.8** | **13.3** | **0.503** | **23s** |

### 位姿估计（GT 物体 + GT 深度）

| 方法 | rAcc | Acc | Collision ↓ | Relation ↑ |
|------|------|-----|-------------|------------|
| GigaPose | 0.36 | 0.27 | 7.91 | 0.61 |
| **Ours** | **0.47** | **0.37** | **5.84** | **0.63** |

### 消融实验要点

分阶段优化的贡献（GT 物体 + GT 深度）：
- 无优化 → 碰撞 6.42，支撑关系 0.00
- +Orientation → 碰撞 5.17
- +Placement → 支撑关系从 0.01 跳到 0.93
- +Space → 碰撞降但支撑关系暂下降到 0.54（空间约束与放置约束冲突）
- +Refinement → **碰撞 3.78，支撑 0.95**（最终平衡）

对比 all-in-one 优化：all-in-one 碰撞 12.80、支撑仅 0.16，远劣于 stage-wise 的 3.78 和 0.93，证明分阶段策略至关重要。

多检索数量消融：从 1→4→8 个候选做位姿估计，Acc 从 0.11→0.20→0.23，更多候选提供更好的初始化。

## 亮点 / 我学到了什么

1. **"不训练"不代表"不强大"**：通过精心地将问题分解为子任务、每个子任务选择最合适的 foundation model，可以实现比端到端训练方法更好的泛化性。这是一种非常务实且强大的系统设计哲学。

2. **分阶段优化 >> 一次性优化**：当目标函数中有多个相互矛盾的项（朝向 vs 放置 vs 空间 vs 碰撞），分阶段逐步解耦远比一锅炖高效——all-in-one 碰撞 12.80 vs stage-wise 3.78。这个经验在很多 3D 优化问题中都适用。

3. **"先语义后视觉"的检索策略**：文本先缩小候选集（确保语义正确），再用图像精排（确保几何匹配），这个两级策略值得在其他多模态检索任务中借鉴。

4. **PlainRecon 的极简设计**：不需要离散优化器或复杂的 CNN，只是"修复 → 深度 → 法线聚类 → 平面拟合"四步组合就超越了之前的方法，且更鲁棒。

## 局限与展望

1. **几何和纹理不精确**：CAD 检索天然无法得到与图像完全匹配的几何和材质，对需要精确重建的应用是瓶颈。未来可以在检索后做变形和纹理迁移。
2. **尺度估计不稳定**：RANSAC 求解对噪声点对应敏感，特别是大遮挡情况下尺度估计容易偏离，sAcc 不如 GigaPose。
3. **深度估计误差传播**：整个系统严重依赖单目深度估计质量，不准确的深度会逐级放大。
4. **GPT-4o 的场景图可能出错**：LMM 对复杂空间关系的推理仍有局限，错误的支撑关系会导致优化朝错误方向走。
5. **仅支持室内场景**：建筑平面重建的假设限制了对室外或非平面建筑的适用性。

## 与相关工作的对比

| 方法 | 训练 | 建筑重建 | 开放类别 | 输入 | 核心差异 |
|------|------|----------|----------|------|----------|
| Mask2CAD/ROCA | 全监督 | ✗ | ✗ | RGB | 固定类别、需标注 |
| DiffCAD | 弱监督 | ✗ | ✗ | RGB | 合成数据训练，按类别训练 |
| ACDC | 零样本 | ✓ | ✓ | RGB | 依赖物理引擎，LLM 调用多 |
| SceneComplete | 零样本 | ✗ | ✓ | RGB | 仅桌面操作场景 |
| **Diorama** | **零样本** | **✓** | **✓** | **RGB** | **完整系统，最低成本** |

Diorama 相比 DiffCAD 的最大优势是泛化性——DiffCAD 在 ScanNet 的 bathtub/bin/display 等类别上完全失败（因为训练数据未覆盖），而 Diorama 可以处理任意类别。相比 ACDC，Diorama 的 GPT-4o 调用从"每物体 3 次"降到"全场景 2 次"，成本降 12 倍。

## 与我的研究方向的关联

2. **场景图作为中间表示**：GPT-4o 生成的场景图将隐式空间理解显式化，可以作为桥梁连接 2D 视觉和 3D 布局优化，这种 LMM→结构化表示→几何优化 的范式值得在其他 3D 任务中探索。
3. **合成数据 + 基础模型的互补**：Diorama 证明即使不用合成数据训练，foundation model 也能达到不错的效果。但进一步的问题是：如果结合少量合成数据做微调，能否显著提升瓶颈模块（如尺度估计、遮挡处理）？

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 首个零样本开放世界的完整 3D 场景建模系统，系统层面的创新大于单模块技术创新
- **实验充分度**: ⭐⭐⭐⭐ — 合成+真实数据评估，详细消融，用户研究，多维度指标，补充材料丰富
- **写作质量**: ⭐⭐⭐⭐⭐ — 结构清晰，图表精美，问题分解逻辑严密，读起来像一个工程故事
- **对我的价值**: ⭐⭐⭐⭐ — 模块化零样本的系统设计哲学、分阶段优化策略、多模态检索思路都有借鉴意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Zero-Shot Inexact CAD Model Alignment from a Single Image](../localization_slam/zero-shot_inexact_cad_model_alignment_from_a_single_image.md)
- [\[ICCV 2025\] ZeroStereo: Zero-shot Stereo Matching from Single Images](../depth_stereo/zerostereo_zero-shot_stereo_matching_from_single_images.md)
- [\[ICCV 2025\] MonoMobility: Zero-Shot 3D Mobility Analysis from Monocular Videos](../robotics/monomobility_zero-shot_3d_mobility_analysis_from_monocular_videos.md)
- [\[CVPR 2026\] MSGNav: Unleashing the Power of Multi-modal 3D Scene Graph for Zero-Shot Embodied Navigation](../../CVPR2026/robotics/msgnav_unleashing_the_power_of_multi-modal_3d_scene_graph_for_zero-shot_embodied.md)
- [\[ICCV 2025\] Accelerate 3D Object Detection Models via Zero-Shot Attention Key Pruning](../3d_understanding/accelerate_3d_object_detection_models_via_zero-shot_attention_key_pruning.md)

</div>

<!-- RELATED:END -->
