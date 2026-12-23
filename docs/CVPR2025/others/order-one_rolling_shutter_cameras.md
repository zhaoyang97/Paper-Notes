---
title: >-
  [论文解读] Order-One Rolling Shutter Cameras
description: >-
  [CVPR 2025][卷帘快门] 提出 Order-One Rolling Shutter (RS1) 相机的统一理论，证明了将空间点映射到恰好一个图像点的卷帘快门相机类的数学特征，构建了显式参数化，并完整分类了线性 RS1 相机的 31 个相对位姿最小问题。 领域现状：卷帘快门（RS）相机主导消费级和智能手机市场…
tags:
  - "CVPR 2025"
  - "卷帘快门"
  - "多视图几何"
  - "相机模型"
  - "最小问题"
  - "代数几何"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/others/order-one_rolling_shutter_cameras/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/others/order-one_rolling_shutter_cameras/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Order-One Rolling Shutter Cameras

**会议**: CVPR 2025  
**arXiv**: [2403.11295](https://arxiv.org/abs/2403.11295)  
**代码**: 无  
**领域**: 计算机视觉 / 相机几何  
**关键词**: 卷帘快门, 多视图几何, 相机模型, 最小问题, 代数几何  
**网页版**: [https://papernotes.org/CVPR2025/others/order-one_rolling_shutter_cameras/](https://papernotes.org/CVPR2025/others/order-one_rolling_shutter_cameras/)  

## 一句话总结
提出 Order-One Rolling Shutter (RS1) 相机的统一理论，证明了将空间点映射到恰好一个图像点的卷帘快门相机类的数学特征，构建了显式参数化，并完整分类了线性 RS1 相机的 31 个相对位姿最小问题。

## 研究背景与动机

**领域现状**：卷帘快门（RS）相机主导消费级和智能手机市场，逐行扫描导致图像畸变。过去 20 年出现了多种 RS 相机绝对位姿计算方法，但相对位姿问题尚未完全解决。现有多视图几何理论基于全局快门（GS）相机。

**现有痛点**：(1) 一般 RS 相机将空间中的一个点投影为多个图像点，使标准的透视投影多视图几何不适用；(2) 现有 RS 位姿方法是零散的、针对特定运动模型的，缺乏统一的理论框架；(3) RS 相对位姿的最小问题未被系统性地分类。

**核心矛盾**：RS 相机无处不在（手机、汽车、无人机），但其多视图几何理论远不如 GS 相机成熟——在运动场景中直接套用 GS 理论会产生严重误差。

**本文目标**：为一类重要的 RS 相机（空间点恰好投影为一个图像点的 RS1 相机）建立系统的数学理论。

**切入角度**：利用代数几何工具，将 RS 相机的投影过程形式化为有理映射，从映射的阶数出发定义和研究 RS1 相机。

**核心 idea**：将 RS 相机的后向投影形式化为参数化映射 $\Lambda$，逆映射 $\Phi = \Lambda^{-1}$ 存在且为有理映射当且仅当相机是 RS1 的 → 由此推导出 RS1 相机的所有卷帘平面交于一条空间直线 $K$ 的几何特征，并进一步分类所有最小问题。

## 方法详解

### 整体框架
理论工作，分为四部分：(1) RS 相机的后向投影模型 → (2) RS1 相机的数学特征 → (3) RS1 相机的显式参数化 → (4) 最小问题的完整分类。

### 关键设计

1. **后向投影 RS 相机模型**:

    - 功能：统一描述 RS 相机的射线-图像对应关系
    - 核心思路：定义射线映射 $\Lambda$ 将每个图像点映射到空间中投影到该点的射线，以及卷帘平面映射 $\Sigma$ 将每个扫描行映射到对应的相机平面。$\Lambda$ 和 $\Sigma$ 的联合提供了完整的 RS 相机几何描述
    - 设计动机：现有 RS 模型分散在不同论文中使用不同约定，统一的后向投影框架让理论分析成为可能

2. **RS1 相机特征刻画 (Theorem 4)**:

    - 功能：给出 RS1 相机的充要几何条件
    - 核心思路：证明一个 RS 相机是 RS1 当且仅当其所有卷帘平面交于一条空间直线 $K$。进一步，$\Sigma$ 是双有理的，相机中心在一条曲线 $\mathcal{C}$ 上运动，$\mathcal{C}$ 要么等于 $K$，要么与 $K$ 交于 $\deg(\mathcal{C})-1$ 个点
    - 设计动机：几何特征为构建 RS1 相机的参数化和判断实际场景是否满足 RS1 条件提供了理论基础

3. **最小问题完整分类**:

    - 功能：枚举线性 RS1 相机相对位姿的所有最小问题
    - 核心思路：对 2-5 台线性 RS1 相机，系统枚举点/线对应关系（含关联约束）下的所有最小问题，得到恰好 31 个。计算每个问题的解数（degree）。发现几个实用问题：(a) 两台相机 7/9 个点对应，度数 140/364，可用同伦延续法求解；(b) 3 点+2 线对应，度数仅 28，适合符号-数值最小求解器
    - 设计动机：最小问题是 RANSAC 等鲁棒估计框架的核心——知道所有最小问题及其解数，才能选择最优的问题配置

### 损失函数 / 训练策略
纯理论工作，不涉及训练。

## 实验关键数据

### 主实验

| 相机数 | 最小问题数 | 最低度数 | 实用问题举例 |
|--------|----------|---------|------------|
| 2 | 多个 | 28 | 3点+2线 (度28), 9点 (度364) |
| 3 | 多个 | 160 | 特定点线配置 |
| 4-5 | 多个 | 较大 | 尚待分解简化 |
| 1 / >5 | **0** | - | 不存在最小问题 |

共发现 31 个最小问题，全部为新发现。

### 消融实验

| 特殊情况 | 说明 |
|---------|------|
| 恒定旋转 RS1 | 对应 Straight-Cayley 相机 |
| 纯平移恒速 | 对应线性 RS 相机 (Dai et al.) |
| 一般 RS1 | 涵盖两者 + 更多情况 |

### 关键发现
- RS1 相机的卷帘平面交于一条直线是一个优雅的几何不变量，可用于快速判断实际场景是否符合 RS1 假设
- 空间直线在 RS1 下的图像是有理曲线，度数等于投影映射 $\Phi$ 的度数，且该曲线在无穷远处经过一个特殊点 $\deg(\Phi)-1$ 次——这可用于简化相对位姿求解
- 对单台 RS1 相机不存在最小问题——这意味着单张 RS 图像必须利用其他约束

## 亮点与洞察
- **代数几何在实际视觉问题中的精彩应用**：用射影代数几何的语言和工具系统化了 RS 相机理论，不仅解释了此前工作，还发现了新的最小问题
- RS1 相机涵盖了多个实用场景（匀速直线运动的车载/无人机相机、平板扫描仪、推帚式卫星成像），理论有直接的应用前景
- 31 个最小问题的完整分类为未来的 RS-SLAM 研究提供了"菜单"

## 局限与展望
- RS1 仅覆盖空间点投影为单一图像点的情况，一般 RS 运动（如快速旋转）不满足此条件
- 最小问题的求解器实现尚未完成（论文偏理论）
- 4-5 台相机的最小问题度数很大，是否可分解为更简单的子问题是开放问题
- 实际应用中如何快速判断是否满足 RS1 条件需要进一步工作

## 相关工作与启发
- **vs Dai et al. (2016)**: 定义了线性 RS 相机（纯平移恒速），RS1 是其推广
- **vs Albl et al. (2019)**: 研究了 RS 相机的退化情况，RS1 理论覆盖了这些情况并给出了统一解释
- **vs GS 多视图几何**: RS1 是 GS 透视相机向 RS 的自然推广——透视相机是 RS1 的特例

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 建立了 RS1 相机的系统理论，填补了 RS 多视图几何的重要空白
- 实验充分度: ⭐⭐⭐ 主要是理论贡献，缺少数值验证和实际应用实验
- 写作质量: ⭐⭐⭐⭐ 数学推导严谨，理论结构清晰
- 价值: ⭐⭐⭐⭐ 为 RS 相机的 SLAM/SfM 提供了长期需要的理论基础

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Practical Solutions to the Relative Pose of Three Calibrated Cameras](practical_solutions_to_the_relative_pose_of_three_calibrated_cameras.md)
- [\[CVPR 2025\] Full-DoF Egomotion Estimation for Event Cameras Using Geometric Solvers](full-dof_egomotion_estimation_for_event_cameras_using_geometric_solvers.md)
- [\[AAAI 2026\] Higher-Order Responsibility](../../AAAI2026/others/higher-order_responsibility.md)
- [\[NeurIPS 2025\] InFlux: A Benchmark for Self-Calibration of Dynamic Intrinsics of Video Cameras](../../NeurIPS2025/others/influx_a_benchmark_for_self-calibration_of_dynamic_intrinsics_of_video_cameras.md)
- [\[CVPR 2025\] ZO-SAM: Zero-Order Sharpness-Aware Minimization for Efficient Sparse Training](zo-sam_zero-order_sharpness-aware_minimization_for_efficient_sparse_training.md)

</div>

<!-- RELATED:END -->
