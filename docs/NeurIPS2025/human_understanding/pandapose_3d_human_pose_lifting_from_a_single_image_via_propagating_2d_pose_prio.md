---
title: >-
  [论文解读] PandaPose: 3D Human Pose Lifting from a Single Image via Propagating 2D Pose Prior to 3D Anchor Space
description: >-
  [NeurIPS 2025][人体理解][3D人体姿态估计] 提出 PandaPose，通过将 2D 姿态先验传播到 3D 锚点空间作为统一中间表示，结合自适应关节级 3D 锚点设置和关节级深度分布估计，实现对遮挡和 2D 姿态误差鲁棒的单帧 3D 人体姿态提升。 领域现状： 单目 3D 人体姿态估计是 3D 视觉核心任务…
tags:
  - "NeurIPS 2025"
  - "人体理解"
  - "3D人体姿态估计"
  - "锚点机制"
  - "深度估计"
  - "自遮挡"
  - "姿态提升"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/human_understanding/pandapose_3d_human_pose_lifting_from_a_single_image_via_propagating_2d_pose_prio/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/human_understanding/pandapose_3d_human_pose_lifting_from_a_single_image_via_propagating_2d_pose_prio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PandaPose: 3D Human Pose Lifting from a Single Image via Propagating 2D Pose Prior to 3D Anchor Space

**会议**: NeurIPS 2025  
**arXiv**: [2602.01095](https://arxiv.org/abs/2602.01095)  
**代码**: 无  
**领域**: 3D人体姿态估计 / 目标检测  
**关键词**: 3D人体姿态估计, 锚点机制, 深度估计, 自遮挡, 姿态提升  
**网页版**: [https://papernotes.org/NeurIPS2025/human_understanding/pandapose_3d_human_pose_lifting_from_a_single_image_via_propagating_2d_pose_prio/](https://papernotes.org/NeurIPS2025/human_understanding/pandapose_3d_human_pose_lifting_from_a_single_image_via_propagating_2d_pose_prio/)  

## 一句话总结

提出 PandaPose，通过将 2D 姿态先验传播到 3D 锚点空间作为统一中间表示，结合自适应关节级 3D 锚点设置和关节级深度分布估计，实现对遮挡和 2D 姿态误差鲁棒的单帧 3D 人体姿态提升。

## 研究背景与动机

**领域现状**: 单目 3D 人体姿态估计是 3D 视觉核心任务，基于图像的单帧方法因实时性优势受到关注，当前 SOTA 方法利用 2D 姿态和图像特征进行姿态提升。

**现有痛点**: 
   - 现有方法建立 2D 到 3D 的直接关节对关节映射，对 2D 姿态精度过度依赖，轻微噪声导致 3D 预测大幅偏差
   - 主要依赖平面内特征，缺乏对深度维度的显式建模，难以处理自遮挡和深度歧义

**核心矛盾**: 需要同时解决 2D 姿态误差传播和自遮挡深度歧义，但现有方案无法兼顾。

**本文目标**: 提出将 2D 姿态先验传播到 3D 锚点空间作为中间表示的方法框架。

**切入角度**: 借鉴锚点机制（hand pose estimation 中已有探索），将其从固定全局锚点升级为自适应关节级局部锚点。

**核心idea**: 用 3D 锚点集合的加权集成预测替代直接关节回归，同时引入关节级深度分布来解决遮挡。

## 方法详解

### 整体框架

两阶段流水线：(1) 预训练 2D 姿态估计器（HRNet）生成 2D 姿态和中间特征图 → (2) 3D 锚点设置 + 深度感知特征提升 + 锚点-特征交互解码器 + 锚点到关节集成预测。

### 关键设计

1. **自适应关节级 3D 锚点设置 (Joint-wise Adaptive 3D Anchor Setting)**:

    - **功能**: 为每个关节动态生成一组 3D 锚点作为粗初始化
    - **为什么**: 固定全局锚点导致锚点-关节偏移量过大（平均 154.6mm），降低精度和鲁棒性
    - **怎么做**: 将归一化 2D 姿态 $P_J^{2D}$ 通过线性层生成每关节 $K$ 个 3D 偏移 $\delta_J = Linear(P_J^{2D})$，加到关节 3D 位置 $(j_x, j_y, 0)$ 上形成局部锚点：
    $A_{local} = \{a \mid P_a = (j_x, j_y, 0) + \delta_{j,k}, j \in J, k \in K\}$
   辅以 256 个均匀分布的全局固定锚点 $A_{global}$，最终 $A = A_{global} \cup A_{local}$
    - **区别**: 自适应锚点将偏移量从 154.6mm 降至 69.7mm，对局部不准确的 2D 关节具有良好适应性

2. **关节级深度分布估计 (Joint-wise Depth Distribution Estimation)**:

    - **功能**: 为每个关节独立预测深度分布图，而非单一全局深度图
    - **为什么**: 单一深度图无法处理投影畸变导致 3D 距离远的关节在 2D 平面上重叠的情况，造成训练歧义
    - **怎么做**: 使用轻量深度网络在 $H/8 \times W/8$ 分辨率特征上，将深度范围 $[-d_{min}, d_{max}]$ 离散为 $K_{bin}$ 个 bin，作为分类任务预测。使用 3D 姿态标注提供稀疏监督：
    $\mathcal{L}_{depth} = \frac{1}{N}\sum_{n=1}^{N}\left(\sum_{k=0}^{l_n-1}logP_{(n,0)}^k + \sum_{k=l_n}^{K_{bin}}logP_{(n,1)}^k\right)$
    - **区别**: 关节级深度分布使遮挡关节拥有独立的深度信息，突破了单一深度图的本质局限

3. **3D 锚点-特征交互解码器 (Anchor-Feature Interaction Decoder)**:

    - **功能**: 将 3D 锚点、深度特征和视觉特征融合为统一的锚点查询
    - **怎么做**: 每层包含深度交叉注意力、锚点间自注意力和 3D 可变形交叉注意力。通过外积 $F_{3D} = Dist_D \otimes F_I$ 将 2D 特征提升到 3D，再用 3D 可变形交叉注意力聚合：
    $DCA(a) = \sum_{n \in N} W_n \phi(F_{3D}, P_a + \Delta S_n)$

4. **锚点到关节集成预测 (Anchor-to-Joint Prediction)**:

    - **功能**: 从锚点查询预测偏移和权重，加权求和得到关节位置
    - **怎么做**: $P_j^{3D} = \sum_{a \in A} \tilde{W}_{a,j}(P_a + O_{a,j})$

### 损失函数 / 训练策略

$$\mathcal{L} = \lambda_1 \mathcal{L}_{pose} + \lambda_2 \mathcal{L}_{depth}$$

$\lambda_1 = 2$, $\lambda_2 = 0.1$，使用 MPJPE 监督 3D 姿态，二元交叉熵监督关节级深度分布。

## 实验关键数据

### 主实验

Human3.6M 数据集对比（单帧方法）：

| 方法 | 会议 | MPJPE↓ | PA-MPJPE↓ |
|------|------|--------|-----------|
| CA-PF | NeurIPS'23 | 41.4 | 33.5 |
| HiPART | CVPR'25 | 42.0 | - |
| **PandaPose (Ours)** | - | **39.8 (1.6↓)** | **32.7 (0.8↓)** |

**困难子集**（遮挡/误差较大）：

| 方法 | MPJPE↓ | PA-MPJPE↓ |
|------|--------|-----------|
| CA-PF | 82.4 | 82.0 |
| **PandaPose** | **73.1 (9.3↓)** | **69.9 (12.1↓)** |

MPI-INF-3DHP 困难子集：PCK 提升 9.8%，AUC 提升 9.3%，MPJPE 降低 14.8mm。

跨数据集 3DPW：MPJPE 降低 2.3mm，PA-MPJPE 降低 1.9mm。

### 消融实验

锚点设置消融（Human3.6M）：

| 配置 | MPJPE (Full) | MPJPE (Challenging) |
|------|-------------|---------------------|
| 无锚点 | 42.1 | 81.9 |
| 仅全局固定锚点 | 40.8 | 76.2 |
| 仅自适应局部锚点 | 40.1 | 74.0 |
| 全局 + 局部 | **39.8** | **73.1** |

深度分布消融：

| 配置 | MPJPE (Full) | MPJPE (Challenging) |
|------|-------------|---------------------|
| 2D 特征（无深度） | 40.9 | 80.8 |
| 3D + 单一深度图 | 40.3 | 75.9 |
| 3D + 关节级深度 | **39.8** | **73.1** |

深度离散化策略：分类方法（64 bins）优于回归方法（39.8 vs 41.6 MPJPE）。

### 关键发现

- 在困难场景（严重遮挡/2D 姿态不准确）下改进最为显著（MPJPE 降低 9.3mm）
- 单帧方法性能追平甚至超过使用 243 帧序列的 SOTA 时序方法
- 自适应锚点对 2D 姿态错误具有天然的鲁棒性——来自不准确 2D 姿态的锚点分布与 GT 分布高度接近
- 2D 姿态先验的特征采样策略在减少 37% GPU 内存的同时保持性能

## 亮点与洞察

- **锚点到关节的集成预测范式**: 从直接回归转向加权集成，本质上提供了一种"软投票"机制，天然具有误差容忍能力
- **关节级深度分布**: 巧妙利用 3D 姿态标注的稀疏深度监督取代难以获取的稠密深度 GT
- **2D 姿态先验的多处复用**: 锚点生成、特征采样、深度估计都利用 2D 姿态先验，设计一致性好
- **困难场景的大幅提升**: 在遮挡严重场景下 PA-MPJPE 降幅 14.7%，实际应用价值高

## 局限与展望

- 依赖预训练 2D 姿态估计器（HRNet），端到端训练可能带来更多提升
- 锚点数量的选择需人工调参，自适应选择锚点数量可作为扩展
- 未在多人场景中验证有效性
- 深度 bin 数量对性能有影响（128 bins 反而下降），敏感性值得进一步分析

## 相关工作与启发

- 锚点机制源自手部姿态估计（A2J-Transformer），本文首次将其完整引入 3D 人体姿态提升并升级为自适应版本
- 深度分布分类策略参考了 BEV 3D 检测领域（如 BEVDet 系列），将稠密深度转为关节级稀疏深度
- 启发：锚点-到-目标集成预测范式可能对其他 3D 任务（如 3D 目标检测、手部姿态）有借鉴价值

## 评分

- 新颖性: ⭐⭐⭐⭐ 自适应锚点 + 关节级深度分布的组合方案新颖，但各子模块有先例
- 实验充分度: ⭐⭐⭐⭐⭐ 三个数据集 + 困难子集 + 丰富消融 + 跨数据集泛化
- 写作质量: ⭐⭐⭐⭐ 结构清晰，图示详尽，方法描述完整
- 价值: ⭐⭐⭐⭐ 困难场景大幅改进，对实际应用有重要意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] VASA-3D: Lifelike Audio-Driven Gaussian Head Avatars from a Single Image](vasa-3d_lifelike_audio-driven_gaussian_head_avatars_from_a_single_image.md)
- [\[NeurIPS 2025\] RAPTR: Radar-Based 3D Pose Estimation Using Transformer](raptr_radar-based_3d_pose_estimation_using_transformer.md)
- [\[ICCV 2025\] PoseSyn: Synthesizing Diverse 3D Pose Data from In-the-Wild 2D Data](../../ICCV2025/human_understanding/posesyn_synthesizing_diverse_3d_pose_data_from_in-the-wild_2d_data.md)
- [\[ECCV 2024\] 3DSA: Multi-view 3D Human Pose Estimation With 3D Space Attention Mechanisms](../../ECCV2024/human_understanding/3dsa_multi-view_3d_human_pose_estimation_with_3d_space_attention_mechanisms.md)
- [\[CVPR 2025\] 3D Prior is All You Need: Cross-Task Few-shot 2D Gaze Estimation](../../CVPR2025/human_understanding/3d_prior_is_all_you_need_cross-task_few-shot_2d_gaze_estimation.md)

</div>

<!-- RELATED:END -->
