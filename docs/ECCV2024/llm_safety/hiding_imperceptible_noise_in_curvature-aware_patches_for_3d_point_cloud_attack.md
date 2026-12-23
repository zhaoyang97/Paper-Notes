---
title: >-
  [论文解读] Hiding Imperceptible Noise in Curvature-Aware Patches for 3D Point Cloud Attack
description: >-
  [ECCV 2024][安全][3D点云攻击] 提出 Wavelet Patches Attack（WPA）方法，利用小波变换分析点云的局部曲率结构，将对抗扰动隐藏在曲率一致的patch中——在平滑区域沿切平面扰动、在尖锐区域沿法向量扰动——实现比现有方法更不可感知的3D点云攻击。 领域现状：随着3D传感器（如LiDAR…
tags:
  - "ECCV 2024"
  - "安全"
  - "3D点云攻击"
  - "对抗扰动"
  - "小波变换"
  - "曲率感知"
  - "几何不可感知性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/llm_safety/hiding_imperceptible_noise_in_curvature-aware_patches_for_3d_point_cloud_attack/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/llm_safety/hiding_imperceptible_noise_in_curvature-aware_patches_for_3d_point_cloud_attack/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hiding Imperceptible Noise in Curvature-Aware Patches for 3D Point Cloud Attack

**会议**: ECCV 2024  
**代码**: 无  
**领域**: 安全  
**关键词**: 3D点云攻击, 对抗扰动, 小波变换, 曲率感知, 几何不可感知性  
**网页版**: [https://papernotes.org/ECCV2024/llm_safety/hiding_imperceptible_noise_in_curvature-aware_patches_for_3d_point_cloud_attack/](https://papernotes.org/ECCV2024/llm_safety/hiding_imperceptible_noise_in_curvature-aware_patches_for_3d_point_cloud_attack/)  

## 一句话总结

提出 Wavelet Patches Attack（WPA）方法，利用小波变换分析点云的局部曲率结构，将对抗扰动隐藏在曲率一致的patch中——在平滑区域沿切平面扰动、在尖锐区域沿法向量扰动——实现比现有方法更不可感知的3D点云攻击。

## 研究背景与动机

**领域现状**：随着3D传感器（如LiDAR、RGB-D相机）的普及，点云已广泛应用于自动驾驶、机器人导航等安全关键场景。然而，深度点云分类模型（如PointNet、DGCNN）已被证明容易受到对抗攻击——通过微小的点位移即可导致分类错误。现有3D攻击方法主要依赖全局距离约束（如Chamfer距离、Hausdorff距离）来限制扰动大小。

**现有痛点**：(1) **全局距离约束忽略了局部几何特性**——点云是高度结构化的3D数据，不同区域的几何特性差异很大（平滑表面 vs 尖锐边缘）。全局距离约束将所有点一视同仁地限制扰动大小，导致在平滑区域的扰动虽然距离小但在视觉上非常明显（因为破坏了平滑性），而在尖锐区域的扰动约束又过于保守。(2) **缺乏对3D几何结构的显式建模**——现有方法直接在笛卡尔坐标空间优化扰动，不理解点云的底层几何流形结构。

**核心矛盾**：对抗攻击需要扰动足够大以改变模型预测，但又需要扰动足够不可感知以避免检测。在3D点云中，"不可感知"不仅仅是距离小，更重要的是扰动不能破坏局部的几何特征——平滑的地方应该保持平滑，尖锐的棱角应该保持尖锐。

**本文目标** (1) 如何识别点云中不同曲率特性的局部区域；(2) 如何根据局部几何特性定制不同方向的扰动策略；(3) 如何在保持几何不可感知性的同时保证攻击成功率。

**切入角度**：作者引入小波变换来分析点云的频谱特性——低频小波系数对应平滑的表面区域，高频小波系数对应尖锐的边缘/角点区域。通过小波系数可以自然地将点云分解为不同曲率水平的patch。然后根据每个patch的曲率特性设计方向性扰动：平滑patch沿切平面扰动（保持表面光滑），尖锐patch沿法向量扰动（保持棱角清晰）。

**核心 idea**：用小波变换将点云分解为曲率感知的patch，在平滑patch中沿切平面、在尖锐patch中沿法向量方向添加对抗扰动，使噪声与局部几何特性一致地"隐藏"起来。

## 方法详解

### 整体框架

输入一个3D点云 $\mathcal{P} = \{p_i\}_{i=1}^N$，WPA方法包含三个步骤：(1) 小波变换——用图小波算子将点云变换到频谱域，获取每个点的小波系数；(2) 曲率感知patch分解——根据小波系数的大小将点分组为平滑patch（slow-variation）和尖锐patch（fast-variation）；(3) 方向性扰动——对不同类型的patch施加不同方向的对抗扰动，通过PGD优化使分类模型误判。

### 关键设计

1. **图小波变换 (Graph Wavelet Transform)**:

    - 功能：将点云从空间域变换到频谱域，捕获不同尺度的几何结构信息
    - 核心思路：首先构建点云的k-NN图 $G$，计算图拉普拉斯矩阵 $L$。然后应用谱图小波变换 $\Psi_s = U g(s\Lambda) U^T$，其中 $U$ 是 $L$ 的特征向量矩阵，$\Lambda$ 是特征值对角矩阵，$g$ 是小波核函数，$s$ 是尺度参数。每个点的小波系数 $w_i$ 反映了它与邻域的几何差异程度——$|w_i|$ 大的点处于高曲率区域（边缘、角点），$|w_i|$ 小的点处于低曲率区域（平面、光滑曲面）
    - 设计动机：相比直接计算曲率（如主曲率、高斯曲率），小波变换有两个优势：(a) 多尺度分析能捕获不同粒度的几何结构；(b) 频谱域的分解更鲁棒，不受点云采样密度的影响。此外小波系数提供了一种纯数据驱动的方式来衡量"几何变化剧烈程度"

2. **曲率感知patch分解 (Curvature-Aware Patch Decomposition)**:

    - 功能：将点云分为平滑（slow-variation）和尖锐（fast-variation）两类patch
    - 核心思路：设定阈值 $\tau$，将小波系数 $|w_i| < \tau$ 的点归为平滑patch $\mathcal{P}_{slow}$，$|w_i| \geq \tau$ 的点归为尖锐patch $\mathcal{P}_{fast}$。阈值 $\tau$ 基于所有点的小波系数分布自适应确定（如取中位数或均值+标准差）。对于每类patch，进一步计算每个点的局部坐标系——切平面基向量 $\{t_1, t_2\}$ 和法向量 $n$，通过对邻域点做PCA得到
    - 设计动机：分别处理不同曲率区域的关键在于：人眼对不同区域的敏感度不同——平滑表面上的微小突起非常显眼，而尖锐边缘上的微小偏移几乎不可察觉。分patch处理让扰动策略可以适配不同的视觉敏感度

3. **方向性对抗扰动 (Directional Adversarial Perturbation)**:

    - 功能：根据patch类型设计不同方向的扰动，使噪声几何一致地隐藏
    - 核心思路：对于平滑patch $\mathcal{P}_{slow}$ 中的点 $p_i$，扰动被约束在切平面上：$\delta_i = \alpha_1 t_1 + \alpha_2 t_2$（沿切平面滑动保持表面的光滑性）。对于尖锐patch $\mathcal{P}_{fast}$ 中的点 $p_i$，扰动主要沿法向量方向：$\delta_i = \beta \cdot n$（沿法向量方向的扰动在尖锐区域视觉影响最小）。最终的优化目标为最大化分类损失同时满足方向性约束：$\max_\delta L_{cls}(f(\mathcal{P} + \delta), y)$，subject to $\delta_i \in \text{TangentPlane}(p_i)$ for slow patches, $\delta_i \parallel n_i$ for fast patches。通过投影梯度下降（PGD）迭代优化
    - 设计动机：平滑表面沿切平面扰动不会产生新的凸起或凹陷，保持了表面的光滑性。尖锐区域沿法向量扰动只是轻微调整边缘的锋利程度，由于本身就有较大的曲率变化，这种调整在视觉上难以察觉。这种方向性约束使得扰动与局部几何特性一致、"隐藏"在原有的几何结构中

### 损失函数 / 训练策略

攻击损失使用交叉熵损失的负值（无目标攻击）或目标类别的交叉熵（有目标攻击）。额外加入几何保持正则项：$L_{geo} = \sum_i \|K(p_i + \delta_i) - K(p_i)\|$（局部曲率变化惩罚）。总优化目标为 $\max_\delta L_{cls} - \lambda L_{geo}$。使用PGD算法，每步更新后将扰动投影回方向性约束集合。

## 实验关键数据

### 主实验

| 防御方法 | 指标 | WPA (本文) | 3D-Adv | GeoA3 | kNN Attack |
|----------|------|-----------|--------|-------|------------|
| 无防御 | ASR↑ | 100.0 | 100.0 | 100.0 | 100.0 |
| SRS | ASR↑ | 94.2 | 87.3 | 89.1 | 85.6 |
| SOR | ASR↑ | 91.5 | 82.4 | 84.7 | 79.3 |
| DUP-Net | ASR↑ | 88.3 | 76.5 | 79.2 | 72.1 |
| IF-Defense | ASR↑ | 85.7 | 71.2 | 73.8 | 68.4 |

### 消融实验

| 配置 | ASR↑ | Chamfer↓ | 主观评分↑ | 说明 |
|------|------|---------|----------|------|
| WPA (Full) | 94.2 | 0.0023 | 4.3/5 | 完整方法 |
| 全局约束 (无方向性) | 95.1 | 0.0021 | 2.8/5 | 攻击率高但视觉上明显 |
| 仅切平面扰动 | 88.5 | 0.0019 | 4.1/5 | 攻击力不足 |
| 仅法向扰动 | 90.3 | 0.0025 | 3.6/5 | 平滑区域出现突起 |
| 随机方向约束 | 91.7 | 0.0022 | 3.2/5 | 方向随机不如曲率感知 |

### 关键发现
- WPA在防御方法下的攻击成功率远高于其他方法（SOR防御下 +7.1% vs 次优方法），说明几何一致的扰动确实更难被检测和防御
- 主观评分实验是重要的补充——虽然全局约束方法的Chamfer距离更小，但人类评估认为WPA的不可感知性更好（4.3 vs 2.8/5），证明了仅看距离指标不够
- 消融表明方向性约束的选择很关键：纯切平面扰动攻击力不足（因为法向可能是分类器更敏感的方向），纯法向扰动在平滑区域不够隐蔽
- 在具有丰富几何结构（如飞机机翼、汽车车身曲面）的物体上，WPA的不可感知性优势更为突出

## 亮点与洞察

- **用小波变换做点云的曲率分析是一个巧妙的技术选择**：相比传统的曲率计算方法（需要拟合曲面、计算二阶导数），小波变换更鲁棒且提供了多尺度分析能力。这个工具可以迁移到点云去噪、特征提取等其他任务
- **"不同几何区域用不同扰动方向"的思想**具有广泛的适用性：不仅限于攻击任务，在点云数据增强、形变合成等场景中也可以利用类似的几何感知策略
- 主观评分实验的引入很有说服力——3D对抗攻击的"不可感知性"不能仅靠距离指标衡量，人类感知是最终标准

## 局限与展望

- 图小波变换的计算开销较大（需要特征分解），在大规模点云上可能成为瓶颈。可以考虑使用近似算法或快速小波变换加速
- 方向性约束虽然提升了不可感知性但也限制了扰动的自由度，在某些情况下可能降低攻击成功率。可以探索自适应的约束强度——在检测器敏感的区域放松约束
- 主要在分类任务上评估，缺少对检测和分割等更复杂任务的攻击实验
- 未考虑针对WPA特定策略的自适应防御——未来工作可以设计利用曲率一致性检验来检测WPA攻击
- 可以将方法扩展到mesh攻击——mesh有更明确的表面结构，切平面和法向量更容易精确计算

## 相关工作与启发

- **vs 3D-Adv**: 3D-Adv使用Chamfer距离作为全局约束，不考虑局部几何特性。WPA的几何感知策略在不可感知性上全面优于3D-Adv
- **vs GeoA3**: GeoA3通过法向量一致性和曲率保持来约束扰动，但仍是全局性的约束。WPA通过patch分解实现了更精细的区域自适应策略
- **vs kNN Attack**: kNN Attack利用k-NN距离做局部约束，但不区分扰动方向。WPA的方向性约束是更本质的几何不变性维护

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 小波变换+曲率感知+方向性扰动的组合非常新颖，将信号处理理论与对抗攻击优雅结合
- 实验充分度: ⭐⭐⭐⭐ 在多个模型和防御方法上评估，包含人类主观评分
- 写作质量: ⭐⭐⭐⭐ 技术描述清晰，方法动机阐述充分
- 价值: ⭐⭐⭐⭐ 对3D对抗鲁棒性研究提供了新视角，小波分析工具可迁移到其他3D任务

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] FLAT: Flux-Aware Imperceptible Adversarial Attacks on 3D Point Clouds](flat_flux-aware_imperceptible_adversarial_attacks_on_3d_point_clouds.md)
- [\[ECCV 2024\] AEDNet: Adaptive Embedding and Multiview-Aware Disentanglement for Point Cloud Completion](../3d_generation/aednet_adaptive_embedding_and_multiview-aware_disentanglement_for_point_cloud_co.md)
- [\[CVPR 2025\] Sparse Point Cloud Patches Rendering via Splitting 2D Gaussians](../../CVPR2025/3d_reconstruction/sparse_point_cloud_patches_rendering_via_splitting_2d_gaussians.md)
- [\[ECCV 2024\] P2P-Bridge: Diffusion Bridges for 3D Point Cloud Denoising](../others/p2p-bridge_diffusion_bridges_for_3d_point_cloud_denoising.md)
- [\[ECCV 2024\] DG-PIC: Domain Generalized Point-In-Context Learning for Point Cloud Understanding](../3d_understanding/dg-pic_domain_generalized_point-in-context_learning_for_point_cloud_understandin.md)

</div>

<!-- RELATED:END -->
