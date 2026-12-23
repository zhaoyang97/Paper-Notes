---
title: >-
  [论文解读] Unifying Appearance Codes and Bilateral Grids for Driving Scene Gaussian Splatting
description: >-
  [NeurIPS 2025][自动驾驶][Gaussian Splatting] 提出多尺度双边网格金字塔统一全局外观编码和像素级双边网格——3 级层级（粗→中→细）分别捕捉全局/区域/像素级光度变化，通过亮度引导的切片-融合管线和自适应正则化解决驾驶场景 3DGS 的光度不一致问题，Waymo 上 Chamfer Distance 比 OmniRe 改善 28.2%。
tags:
  - "NeurIPS 2025"
  - "自动驾驶"
  - "Gaussian Splatting"
  - "双边网格"
  - "外观建模"
  - "驾驶场景"
  - "光度一致性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/autonomous_driving/unifying_appearance_codes_and_bilateral_grids_for_driving_scene_gaussian_splatti/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/autonomous_driving/unifying_appearance_codes_and_bilateral_grids_for_driving_scene_gaussian_splatti/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Unifying Appearance Codes and Bilateral Grids for Driving Scene Gaussian Splatting

**会议**: NeurIPS 2025  
**arXiv**: [2506.05280](https://arxiv.org/abs/2506.05280)  
**代码**: [https://bigcileng.github.io/bilateral-driving](https://bigcileng.github.io/bilateral-driving)  
**领域**: 自动驾驶 / 神经渲染  
**关键词**: Gaussian Splatting, 双边网格, 外观建模, 驾驶场景, 光度一致性  
**网页版**: [https://papernotes.org/NeurIPS2025/autonomous_driving/unifying_appearance_codes_and_bilateral_grids_for_driving_scene_gaussian_splatti/](https://papernotes.org/NeurIPS2025/autonomous_driving/unifying_appearance_codes_and_bilateral_grids_for_driving_scene_gaussian_splatti/)  

## 一句话总结
提出多尺度双边网格金字塔统一全局外观编码和像素级双边网格——3 级层级（粗→中→细）分别捕捉全局/区域/像素级光度变化，通过亮度引导的切片-融合管线和自适应正则化解决驾驶场景 3DGS 的光度不一致问题，Waymo 上 Chamfer Distance 比 OmniRe 改善 28.2%。

## 研究背景与动机

**领域现状**：驾驶场景的 3D Gaussian Splatting 重建受跨图像光度不一致（自动曝光、白平衡变化）困扰。现有方法用全局外观编码（每图一个向量）或像素级双边网格来补偿。

**现有痛点**：全局外观编码表达力有限（只能建模整体色调变化）；像素级双边网格参数量大（27.8M）且难以优化——在小场景数据下容易过拟合。两者各有优劣但不兼容。

**核心矛盾**：需要同时建模全局色调偏移（外观编码擅长）和局部光影变化（双边网格擅长），但二者的参数化方式不同。

**本文目标** 设计统一框架同时获得全局和局部光度补偿能力，且参数量可控。

**切入角度**：多尺度网格金字塔——粗网格 = 全局外观编码，中网格 = 区域补偿，细网格 = 像素级调整。三级逐步叠加，序列组合变换。

**核心 idea**：3 级双边网格金字塔（2×2×1→4×4×2→8×8×4）统一全局/区域/像素级光度建模 + 亮度引导切片 + 自适应正则化。

## 方法详解

### 整体框架
3DGS 渲染图像 $I^r$ → 亮度引导图提取 → 多尺度双边网格金字塔（3 级）各自切片得到仿射变换 $\mathcal{T}^{(l)}$ → 序列组合 $I^e = \mathcal{T}^{(2)} \circ \mathcal{T}^{(1)} \circ \mathcal{T}^{(0)}(I^r)$ → 重建损失 + 正则化

### 关键设计

1. **多尺度双边网格金字塔**:

    - 功能：在不同空间分辨率上建模光度变化
    - 核心思路：Level 0（2×2×1×12）= 全局外观编码——空间分辨率极低，每级只有 4 个空间位置；Level 1（4×4×2×12）= 区域补偿——捕捉区域性阴影/高光；Level 2（8×8×4×12）= 像素级微调——处理精细光影边界。每级输出 12 通道的仿射变换系数（3×4 矩阵 for RGB）
    - 设计动机：粗网格提供稳定的全局补偿（类似外观编码），细网格提供灵活的局部调整（类似双边网格），但参数量仅 3.97M（vs 单一双边网格 27.8M）

2. **亮度引导切片-融合**:

    - 功能：用渲染图像的亮度信息指导双边网格的查询
    - 核心思路：从渲染图像提取亮度引导图，在双边网格的"引导维度"上查询对应的仿射系数。每级用不同下采样率的引导图
    - 设计动机：亮度是光度变化的主要指标——高亮区域和暗区域需要不同的补偿策略

3. **自适应正则化**:

    - 功能：防止网格过拟合同时保持足够表达力
    - 核心思路：Circle 正则化约束仿射变换接近恒等变换；自适应 TV（Total Variation）正则化约束相邻网格单元的平滑性
    - 设计动机：无正则化时细网格容易产生伪影（不真实的局部颜色变化）

### 损失函数 / 训练策略
- $\mathcal{L} = \mathcal{L}_{recon} + \lambda_{circle}\mathcal{L}_{circle} + \lambda_{TV}\mathcal{L}_{TV}$
- 训练 2.10 小时（vs 单一双边网格方法需更长且参数多 7×）

## 实验关键数据

### 主实验

| 数据集 | 方法 | Chamfer Distance↓ | PSNR↑ | SSIM↑ |
|--------|------|-------------------|-------|-------|
| Waymo | OmniRe | 1.482 | — | — |
| Waymo | OmniRe+外观编码 | 1.378 | — | — |
| Waymo | **Ours** | **0.989** | — | — |
| NuScenes | **Ours** | **1.161** | 27.69 | 0.847 |
| Argoverse | **Ours** | **0.807** | — | — |

Waymo 上 CD 改善 **28.2%**（1.378→0.989）

### 消融实验

| 配置 | NVS PSNR | CD |
|------|----------|-----|
| 仅粗网格 (2,2,1) | 24.33 | 1.231 |
| 仅细网格 (8,8,4) | — | 1.376 （差） |
| **3 级金字塔** | **24.64** | **1.161** |
| 无 Circle 正则化 | 24.60 | — |
| 无 TV 正则化 | 24.56 | — |

### 关键发现
- 单独使用细网格反而更差（CD 1.376 vs 粗 1.231）——缺乏全局约束导致过拟合
- 3 级金字塔的参数量（3.97M）远小于单一双边网格（27.8M），但效果更好
- 困难场景（18 个高光度变化场景）提升更大：+1.29 dB PSNR
- 正则化对稳定训练至关重要但贡献每个 ~0.03-0.04 dB

## 亮点与洞察
- **"粗即全局，细即局部"的统一**非常优雅：通过改变空间分辨率就自然地从全局外观编码过渡到像素级网格
- **参数效率提升 7×**：3.97M vs 27.8M 说明多尺度分解比暴力增大单一网格有效得多
- **序列组合变换的设计**保证了不同尺度间的协作——粗级先做大幅调整，细级做微调

## 局限与展望
- 计算开销高于简单外观编码——需要 3 级网格的前向传播和正则化
- 极速运动/非刚体物体的 LiDAR-相机未对齐仍是挑战
- 未在夜间/极端天气场景下验证——光度变化模式可能与白天不同
- 双边网格的空间分辨率固定（2/4/8），可能不适应所有场景尺度
- 仅验证了 3DGS 框架，未测试 NeRF 或其他神经渲染后端
- 引导维度的设计（亮度）可能遗漏色度方向的光度变化

## 相关工作与启发
- **vs OmniRe+外观编码**: 全局编码只能做色调补偿（CD 1.378），本文多尺度金字塔做到 0.989
- **vs 3DGS-DR（单一双边网格）**: 参数量大且难优化，本文多尺度更高效更稳定
- **vs StreetGS**: StreetGS 用全局外观编码，无法处理局部光影变化
- **可迁移性**：多尺度双边网格可应用于任何有光度不一致问题的神经渲染场景（室内/日夜交替）

## 评分
- 新颖性: ⭐⭐⭐⭐ 多尺度统一的思路清晰优雅
- 实验充分度: ⭐⭐⭐⭐⭐ 4 个驾驶数据集 + 困难场景分析 + 充分消融
- 写作质量: ⭐⭐⭐⭐ 方法描述清晰
- 价值: ⭐⭐⭐⭐ 解决了驾驶场景 3DGS 的关键工程问题

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] UFO: Unifying Feed-Forward and Optimization-based Methods for Large Driving Scene Modeling](../../CVPR2026/autonomous_driving/ufo_unifying_feed-forward_and_optimization-based_methods_for_large_driving_scene.md)
- [\[CVPR 2025\] LR-SGS: Robust LiDAR-Reflectance-Guided Salient Gaussian Splatting for Self-Driving Scene Reconstruction](../../CVPR2025/autonomous_driving/lr-sgs_robust_lidar-reflectance-guided_salient_gaussian_splatting_for_self-drivi.md)
- [\[ICCV 2025\] AD-GS: Object-Aware B-Spline Gaussian Splatting for Self-Supervised Autonomous Driving](../../ICCV2025/autonomous_driving/ad-gs_object-aware_b-spline_gaussian_splatting_for_self-supervised_autonomous_dr.md)
- [\[ICCV 2025\] Splat-LOAM: Gaussian Splatting LiDAR Odometry and Mapping](../../ICCV2025/autonomous_driving/splat-loam_gaussian_splatting_lidar_odometry_and_mapping.md)
- [\[CVPR 2025\] Toward Real-World BEV Perception: Depth Uncertainty Estimation via Gaussian Splatting](../../CVPR2025/autonomous_driving/toward_real-world_bev_perception_depth_uncertainty_estimation_via_gaussian_splat.md)

</div>

<!-- RELATED:END -->
