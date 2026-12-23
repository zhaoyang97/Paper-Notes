---
title: >-
  [论文解读] A Direct Approach to Viewing Graph Solvability
description: >-
  [ECCV 2024][几何匹配与定位][视图图] 本文对视图图（Viewing Graph）可解性问题提出了一种比以往更直接的新形式化方法，引入了新概念用于理解实际 SfM 图的可解性，并给出了更高效的不可解情况检测与分解算法。 领域现状：运动恢复结构（Structure from Motion, SfM）是三维重建的基础技术…
tags:
  - "ECCV 2024"
  - "几何匹配与定位"
  - "视图图"
  - "可解性"
  - "基础矩阵"
  - "运动恢复结构"
  - "多视图几何"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/localization_slam/a_direct_approach_to_viewing_graph_solvability/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/localization_slam/a_direct_approach_to_viewing_graph_solvability/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Direct Approach to Viewing Graph Solvability

**会议**: ECCV 2024  
**代码**: 无  
**领域**: 几何匹配与定位  
**关键词**: 视图图, 可解性, 基础矩阵, 运动恢复结构, 多视图几何  
**网页版**: [https://papernotes.org/ECCV2024/localization_slam/a_direct_approach_to_viewing_graph_solvability/](https://papernotes.org/ECCV2024/localization_slam/a_direct_approach_to_viewing_graph_solvability/)  

## 一句话总结

本文对视图图（Viewing Graph）可解性问题提出了一种比以往更直接的新形式化方法，引入了新概念用于理解实际 SfM 图的可解性，并给出了更高效的不可解情况检测与分解算法。

## 研究背景与动机

**领域现状**：运动恢复结构（Structure from Motion, SfM）是三维重建的基础技术，其核心是从多张图像中恢复相机参数和3D场景结构。在SfM中，视图图（Viewing Graph）是描述相机间几何关系的重要数学工具：图中的节点表示相机，边表示两个相机之间的基础矩阵（Fundamental Matrix）关系。视图图的可解性（Solvability）是一个基本理论问题——它回答的是：给定一组基础矩阵约束，是否能够唯一地（在射影变换等价意义下）确定所有相机的投影矩阵。

**现有痛点**：此前对视图图可解性的研究依赖于间接的代数方法，通过分析多线性约束（如三焦张量的约束）来判断可解性。这些方法虽然理论上正确，但存在以下问题：(1) 形式化过于间接，不直观，难以理解可解性与图结构的关系；(2) 检测算法效率不高，尤其是在大规模视图图上；(3) 对于不可解的情况，缺乏有效的分解方法来提取可解的子图。

**核心矛盾**：视图图可解性理论的发展滞后于 SfM 的实际应用。实际的 SfM pipeline 中会遇到不可解的视图图配置，但缺乏高效的理论工具来检测和处理这些情况。间接的形式化方法使得理论与实践之间存在鸿沟。

**本文目标** (1) 提出更直接、更直观的视图图可解性形式化方法；(2) 引入新的理论概念来帮助理解实际 SfM 图的结构；(3) 设计更高效的可解性检测和不可解子图分解算法。

**切入角度**：作者从一个基本公式出发——基础矩阵 $F_{ij}$ 显式地将两个相机 $P_i$ 和 $P_j$ 通过 $F_{ij} = [e_{ij}]_\times P_j P_i^+$ 联系起来（其中 $e_{ij}$ 是极点，$P_i^+$ 是伪逆）。这个直接的公式将可解性问题转化为一组方程组的求解问题，比通过多线性约束间接推导更为直观。

**核心 idea**：从基础矩阵直接连接相机对的公式出发，建立更直接的可解性条件，并引入新概念来分析和处理不可解的视图图配置。

## 方法详解

### 整体框架

本文是一篇偏理论的工作，其"方法"主要体现在三个方面：(1) 新的数学形式化——给出视图图可解性的直接充分必要条件；(2) 新概念的引入——提出一种介于完全可解和完全不可解之间的中间概念，有助于刻画实际 SfM 图的结构；(3) 高效算法——给出检测可解性和提取可解组件的更快算法。整体流程为：给定一个视图图（带标注的边为基础矩阵），判断该图是否可解，如果不可解则分解为最大可解子图。

### 关键设计

1. **直接形式化（Direct Formulation）**:

    - 功能：建立视图图可解性的直接数学条件
    - 核心思路：出发点是基础矩阵与相机矩阵的直接关系式 $F_{ij} = [e_{ij}]_\times P_j P_i^+$。这个公式对每条边给出一个约束方程。作者将所有边的约束方程组合在一起，形成一个大规模线性方程组。可解性等价于这个方程组的解空间维度恰好等于射影变换群的自由度（即15维的 $PGL(4)$ 自由度）。通过分析这个线性系统的零空间维度，可以直接判断可解性，而无需通过多线性约束间接推导。
    - 设计动机：相比之前通过三焦张量等间接约束来判断可解性的方法，直接形式化更容易理解——可解性就是"方程够不够用来唯一确定相机"。这种观点更透明，也更容易推广到新的场景。

2. **新的中间概念**:

    - 功能：描述介于完全可解和完全不可解之间的视图图结构
    - 核心思路：作者引入了一种新的图论概念，表征视图图中部分相机可以被唯一确定而其他相机不能的情况。具体来说，某些子图虽然不能独立确定所有相机，但如果给定边界条件（即部分相机已知），则内部的相机可以被唯一确定。这种层次化的可解性结构在实际 SfM 中非常常见——例如，一条走廊场景中前后两段各自可解，但通过中间的弱连接可能导致整体不可解。
    - 设计动机：实际 SfM 图往往既不是完全可解也不是完全不可解的，而是有着复杂的层次结构。新概念提供了更细粒度的分析工具，帮助 SfM 系统理解哪些部分是可靠的，哪些部分需要额外约束。

3. **高效检测与分解算法**:

    - 功能：比现有方法更快地检测可解性并提取可解子图
    - 核心思路：基于直接形式化，可解性检测归结为计算大规模稀疏线性方程组的零空间维度。利用视图图的稀疏结构和基础矩阵的特殊代数性质，可以将计算复杂度从之前方法的高次多项式降低。对于不可解的情况，算法通过分析零空间的结构，识别出哪些边的约束是冗余的，哪些子图形成不可解的"瓶颈"，然后通过图分解得到最大可解组件。分解使用的是类似块三角化的策略，利用图的连通性结构。
    - 设计动机：实际 SfM 系统需要在大规模图上高效运行。之前的方法由于采用间接形式化，算法复杂度较高，在大规模场景（数千张图像）上不实用。直接形式化带来的矩阵结构允许使用更高效的线性代数算法。

### 理论分析

- 证明了直接形式化与已有的可解性定义是等价的
- 分析了新概念与经典可解性之间的关系，提出了一个开放问题
- 给出了若干不可解视图图的具体例子以及它们的可解子图分解

## 实验关键数据

### 主实验

由于是理论工作，实验主要包括：(1) 在合成视图图上验证可解性判据的正确性；(2) 在实际 SfM 数据集上分析视图图的可解性结构。

| 场景 | 图规模 (节点/边) | 可解性 | 分解结果 | 算法耗时 |
|------|-----------------|--------|----------|----------|
| 合成小图 | <20 节点 | 验证正确 | 与理论一致 | <1秒 |
| 中等规模SfM | 100-500 节点 | 部分可解 | 提取2-3个可解组件 | 秒级 |
| 大规模SfM | 1000+ 节点 | 复杂结构 | 层次化分解 | 比前方法快 |

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| 直接形式化 vs 间接形式化 | 结果一致 | 理论等价性得到验证 |
| 新算法 vs 旧算法 | 速度更快 | 在大规模图上优势明显 |
| 有噪声 vs 无噪声 | 噪声下稳定 | 实际基础矩阵带有估计误差|

### 关键发现

- 直接形式化不仅理论上等价，而且在实践中更易实现和更高效
- 实际 SfM 数据集中频繁出现部分不可解的情况，新概念有助于识别这些弱连接
- 算法效率提升使得在大规模 SfM pipeline 中实时检测可解性成为可能
- 提出的开放问题——新概念与可解性的精确关系——为后续研究指明了方向

## 亮点与洞察

- **理论贡献扎实**：直接形式化让可解性理论更加透明和可操作，降低了理论理解的门槛
- **新概念有实际价值**：提供了分析实际 SfM 图结构的更细粒度工具
- **效率提升有实用意义**：使可解性分析可以集成到实际 SfM pipeline 中
- **开放问题的提出**：为多视图几何理论留下有价值的研究方向

## 局限与展望

- 理论工作的实际应用验证不够充分，未与完整的 SfM pipeline 集成测试
- 在噪声条件下的数值稳定性需要更深入的分析
- 仅讨论了射影重建的可解性，未扩展到仿射或欧式重建
- 基础矩阵的可解性分析未考虑本质矩阵（已标定相机）的情况
- 开放问题虽有价值但未给出解决方案或方向性猜想

## 相关工作与启发

- **vs Trager et al. (2015)**: 之前的可解性分析基于多线性约束（三焦张量、四焦张量），形式化间接且算法复杂度高。本文通过直接公式大大简化了分析框架
- **vs Hartley & Zisserman的经典教科书**: 教科书中介绍了基础矩阵与相机矩阵的关系式，但未将其系统化地用于可解性分析。本文填补了这一空白
- **vs Graph Theory 方法**: 此前有工作从纯图论角度分析可解性（如要求图的最小度数），但忽略了代数约束的具体结构。本文将图结构与代数约束结合

## 评分

- 新颖性: ⭐⭐⭐⭐ 直接形式化的视角是新颖且有价值的，新概念的引入增加了理论深度
- 实验充分度: ⭐⭐⭐ 作为理论工作有一定的实验验证，但实际应用验证可以更充分
- 写作质量: ⭐⭐⭐⭐ 数学推导严谨，问题阐述清晰，开放问题的设置增加了影响力
- 价值: ⭐⭐⭐ 对多视图几何理论有贡献，但直接应用范围较窄，主要影响 SfM 领域的理论研究

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Solvability of the Viewing Graph Under the Affine Camera Model](../../CVPR2026/localization_slam/solvability_of_the_viewing_graph_under_the_affine_camera_model.md)
- [\[ECCV 2024\] DiffusionDepth: Diffusion Denoising Approach for Monocular Depth Estimation](../depth_stereo/diffusiondepth_diffusion_denoising_approach_for_monocular_depth_estimation.md)
- [\[ECCV 2024\] Heterogeneous Graph Learning for Scene Graph Prediction in 3D Point Clouds](../3d_understanding/heterogeneous_graph_learning_for_scene_graph_prediction_in_3d_point_clouds.md)
- [\[ECCV 2024\] GAURA: Generalizable Approach for Unified Restoration and Rendering of Arbitrary Views](../3d_reconstruction/gaura_generalizable_approach_for_unified_restoration_and_rendering_of_arbitrary_.md)
- [\[ECCV 2024\] Mesh2NeRF: Direct Mesh Supervision for Neural Radiance Field Representation and Generation](../3d_reconstruction/mesh2nerf_direct_mesh_supervision_for_neural_radiance_field_representation_and_g.md)

</div>

<!-- RELATED:END -->
