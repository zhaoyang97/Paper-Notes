---
title: >-
  [论文解读] RASP: Revisiting 3D Anamorphic Art for Shadow-Guided Packing of Irregular Objects
description: >-
  [CVPR 2025][其他][不规则物体装箱] RASP 从 3D 变形艺术（Anamorphic Art）中获取灵感，利用可微渲染框架，以多视角影子/轮廓图像为引导来优化不规则 3D 物体在容器中的排列，同时提出了基于 SDF 的碰撞与溢出处理方案，实现了高占用率的装箱、零件组装以及多视角艺术创作。
tags:
  - "CVPR 2025"
  - "其他"
  - "不规则物体装箱"
  - "3D变形艺术"
  - "可微渲染"
  - "影子引导优化"
  - "SDF碰撞检测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/others/rasp_revisiting_3d_anamorphic_art_for_shadow-guided_packing_of_irregular_objects/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/others/rasp_revisiting_3d_anamorphic_art_for_shadow-guided_packing_of_irregular_objects/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RASP: Revisiting 3D Anamorphic Art for Shadow-Guided Packing of Irregular Objects

**会议**: CVPR 2025  
**arXiv**: [2504.02465](https://arxiv.org/abs/2504.02465)  
**代码**: 无（有 Project Page）  
**领域**: 其他  
**关键词**: 不规则物体装箱, 3D变形艺术, 可微渲染, 影子引导优化, SDF碰撞检测  
**网页版**: [https://papernotes.org/CVPR2025/others/rasp_revisiting_3d_anamorphic_art_for_shadow-guided_packing_of_irregular_objects/](https://papernotes.org/CVPR2025/others/rasp_revisiting_3d_anamorphic_art_for_shadow-guided_packing_of_irregular_objects/)  

## 一句话总结

RASP 从 3D 变形艺术（Anamorphic Art）中获取灵感，利用可微渲染框架，以多视角影子/轮廓图像为引导来优化不规则 3D 物体在容器中的排列，同时提出了基于 SDF 的碰撞与溢出处理方案，实现了高占用率的装箱、零件组装以及多视角艺术创作。

## 研究背景与动机

**领域现状**：3D 不规则物体装箱（packing）是一个经典的 NP-hard 组合优化问题，在物流、制造、3D 打印、机器人等领域有广泛应用。现有方法主要分为启发式方法（如 DBLF、高度图最小化）、基于学习的方法（如强化学习在线装箱）和基于物理模拟的方法。

**现有痛点**：（1）大量方法仅处理简单几何体（长方体、球、椭球等），或要求凸/凹多面体，无法处理真正任意形状的物体；（2）碰撞检测是核心难点——逐面检测计算量巨大，用包围球/包围盒检测又会导致过度惩罚；（3）基于体素的方法受内存限制且存在离散化误差；（4）Ma et al. 等多阶段优化方法需要物体置换、放大等操作，耗时严重。

**核心矛盾**：如何在不受限于物体形状复杂度的前提下，高效地找到密集排列方案，且避免碰撞？

**本文目标**：（1）设计一个端到端的优化框架，仅通过 2D 影子/轮廓引导即可完成 3D 装箱；（2）提出高效的碰撞检测方案。

**切入角度**：作者观察到 3D 变形艺术的核心——"从特定视角看物体排列可投射出有意义的影子"——与装箱问题有天然联系：一个装满的容器，从各面看的投影应该是一个实心矩形。因此可以把装箱问题转化为"让物体集合的多视角轮廓匹配目标轮廓"的优化问题。

**核心 idea**：用可微渲染将多视角影子匹配问题转化为梯度优化，学习每个物体的刚体变换（旋转+平移），配合基于 SDF 的碰撞与溢出损失，一站式完成不规则物体装箱。

## 方法详解

### 整体框架

输入：一组 $N$ 个任意形状的三角网格物体 $\mathcal{S}$、一个任意形状的容器 $\mathcal{C}$、$K$ 个目标轮廓图像及对应相机参数。输出：每个物体的最优旋转（四元数表示）和平移参数。管线为：初始化物体位置 → 可微渲染生成多视角轮廓 → 计算轮廓匹配损失 + SDF 碰撞损失 + 容器溢出损失 → Adam 优化器迭代 1000 步。整个过程约 15-17 分钟（106 物体，80000 网格点）。

### 关键设计

1. **影子/轮廓引导优化（Shadow-guided Optimization）**:

    - 功能：通过匹配渲染轮廓与目标轮廓图，驱动物体向容器内部聚拢
    - 核心思路：对于装箱场景，目标轮廓就是容器本身在各视角的外观（实心投影）。利用可微渲染器生成当前物体排列的多视角轮廓 $\hat{I}_k$，与目标 $I_k$ 之间计算 MSE 损失 $\mathcal{L}_{sil} = \frac{1}{MNK}\sum_k\sum_i \|I_k(i) - \hat{I}_k(i)\|_2^2$。使用四元数表示旋转以避免万向锁。
    - 设计动机：纯 2D 影子引导可以将复杂的 3D 碰撞和排列问题转化为简单的图像匹配问题，天然支持任意形状容器

2. **基于 SDF 的碰撞损失（SDF-based Intersection Loss）**:

    - 功能：检测并惩罚物体间的重叠
    - 核心思路：预计算每个物体的 SDF，在容器内固定查询点上评估。当物体发生刚体变换时，不重新计算 SDF 而是对查询点做逆变换（线性 warp），找出同时处于多个物体内部（SDF < 0）的点，将它们的 SDF 绝对值求和作为碰撞程度 $D_{is}(\mathbf{p}) = \sum_{\{O_i | \tilde{S}_{O_i}(\mathbf{p}) < 0\}} -\tilde{S}_{O_i}(\mathbf{p})$。总碰撞损失为所有查询点的碰撞程度之和。关键优势是使用 SDF 值而非简单计数，提供更平滑的梯度指引。
    - 设计动机：包围球/包围盒方法对不对称物体会过度惩罚（两个球相交但实际网格不相交），逐面碰撞检测又太慢。SDF 方案在精度和效率之间取得了很好的平衡。

3. **容器溢出损失（Container Extrusion Loss）**:

    - 功能：防止物体突破容器边界
    - 核心思路：利用容器的 SDF $S_\mathcal{C}$，对每个物体的每个顶点 $\mathbf{v}$，当其处于容器外部（$S_\mathcal{C}(\mathbf{v}) > 0$）时进行惩罚：$\mathcal{L}_{ext} = \sum_i\sum_{\mathbf{v}\in V_i} \max(-\epsilon, S_\mathcal{C}(\mathbf{v}))$，其中 $\epsilon = 0.01$ 作为缓冲区。
    - 设计动机：该损失充当正则器，防止物体为了避免碰撞而被推得太远。加入溢出损失后物体排列更紧密，轮廓匹配效果更好。

### 损失函数 / 训练策略

总损失为：$\mathcal{L}_{total} = \mathcal{L}_{sil} + \mathcal{L}_{is} + \lambda \mathcal{L}_{ext}$，其中 $\lambda = 0.001$。优化器为 Adam，学习率从 $1e{-2}$ 到 $1e{-4}$，迭代 1000 步。物体在容器内随机初始化。初始物体数量根据容器体积与平均物体体积的比值估算，然后逐步增加直到到达容器的最大容量 $N_{max}$。

## 实验关键数据

### 主实验

在 IR-BPP 数据集的四个类别上进行装箱实验：

| 数据集类别 | 物体数 | 装箱密度 ρ | 说明 |
|-----------|--------|-----------|------|
| General | 78 | ~45% | 通用不规则物体 |
| Kitchen | 106 | ~45% | 厨具类物体 |
| ABC | 85 | ~45% | CAD 模型 |
| Block Out | 92 | ~45% | 积木类物体 |

与已有方法对比：

| 方法 | 平均装箱密度 | 平均优化时间 |
|------|------------|------------|
| Ma et al. | 34% | 40.55 min |
| Zhao et al. (RL 在线) | 51.9% | - |
| RASP (本文) | 45% | ~15 min |

### 消融实验

| 配置 | 碰撞密度 | 轮廓匹配质量 | 说明 |
|------|---------|-------------|------|
| 仅 $\mathcal{L}_{sil}$ | 有碰撞 | 有间隙 | 轮廓匹配但物体穿模 |
| $\mathcal{L}_{sil} + \mathcal{L}_{is}$ | 零碰撞 | 一般 | 无穿模但物体间距较大 |
| $\mathcal{L}_{sil} + \mathcal{L}_{is} + \mathcal{L}_{ext}$ | 零碰撞 | 最优 | 物体紧密排列，完整模型 |

### 关键发现

- SDF 碰撞损失是核心组件——去掉后出现物体穿模，但轮廓损失本身无法感知 3D 重叠
- 溢出损失虽然权重很小（$\lambda=0.001$），但起到关键正则化作用，使物体更紧凑
- 对于圆环形、松鼠形等任意容器形状同样有效，充分体现了框架的通用性
- 当物体数少于最大容量时，物体会"漂浮"在容器中间而非沉底，可通过调整轮廓宽度缓解

## 亮点与洞察

- **影子即信息**：将 3D 装箱问题巧妙地转化为 2D 图像匹配问题，大幅降低了问题复杂度。这个思路可以迁移到任何需要"从投影反推3D排列"的场景，如 CAD 设计、机器人装配规划等。
- **SDF 的妙用**：不直接在网格层面做碰撞检测，而是通过 SDF 值作为"软"碰撞度量，既保证了精度又提供了光滑梯度——这个技巧可以迁移到其他可微物理模拟场景。
- **一框多用**：同一框架无需修改即可做装箱、零件组装、多视角艺术创作三个任务，展示了从投影/影子角度思考 3D 问题的通用性。

## 局限与展望

- 不考虑物理动力学（如重力），导致装箱结果不一定物理可行
- 对于超过 2-3 个零件的组装任务效果变差，尤其是对称/相同零件
- 作为离线方法，无法处理在线装箱（物体实时到达）场景
- 装箱密度（45%）仍低于基于物理的强化学习方法（51.9%），但优化时间更短
- 可能的改进：引入物理引擎进行后处理使结果物理可行；与 RL 方法结合做混合优化

## 相关工作与启发

- **vs Ma et al.**：他们做多阶段组合优化（置换+放大+替换），RASP 是单阶段端到端，速度快 2.7 倍但装箱密度略低
- **vs Zhao et al.**：他们基于物理模拟 + RL 做在线装箱，一次处理一个物体，装箱密度更高但依赖物体到达顺序；RASP 全局优化所有物体，更适合离线规划
- **vs Shadow Art (Mitra&Pauly)**：Shadow Art 用影子做 3D 重建，RASP 用影子做 3D 排列——体现了影子/投影在 3D 理解中的多面价值

## 评分

- 新颖性: ⭐⭐⭐⭐ 从变形艺术到装箱的跨界思路非常新颖，但核心仍是可微渲染+SDF的标准组合
- 实验充分度: ⭐⭐⭐⭐ 在多个数据集和多个任务上展示了结果，有定量对比和消融，但缺少更多定量指标
- 写作质量: ⭐⭐⭐⭐ 动机叙述引人入胜，从艺术到工程的类比讲得很清楚
- 价值: ⭐⭐⭐⭐ 提供了一个全新的装箱视角，但实际工业应用可能仍需物理约束

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] UnCommon Objects in 3D](../3d_reconstruction/uncommon_objects_in_3d.md)
- [\[CVPR 2025\] BFANet: Revisiting 3D Semantic Segmentation with Boundary Feature Analysis](../3d_understanding/bfanet_revisiting_3d_semantic_segmentation_with_boundary_feature_analysis.md)
- [\[CVPR 2025\] PICO: Reconstructing 3D People In Contact with Objects](../human_understanding/pico_reconstructing_3d_people_in_contact_with_objects.md)
- [\[CVPR 2025\] Gen3DEval: Using vLLMs for Automatic Evaluation of Generated 3D Objects](../3d_generation/gen3deval_using_vllms_for_automatic_evaluation_of_generated_3d_objects.md)
- [\[CVPR 2025\] Instant3dit: Multiview Inpainting for Fast Editing of 3D Objects](../3d_generation/instant3dit_multiview_inpainting_for_fast_editing_of_3d_objects.md)

</div>

<!-- RELATED:END -->
