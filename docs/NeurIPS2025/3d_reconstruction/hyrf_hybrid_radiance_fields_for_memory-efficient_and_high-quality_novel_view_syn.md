---
title: >-
  [论文解读] HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis
description: >-
  [NeurIPS 2025][重建与渲染][3D Gaussian Splatting] 提出混合辐射场（HyRF），将紧凑的显式高斯体（仅存储8个参数）与解耦的网格神经场相结合，在实现 20× 模型压缩的同时达到 SOTA 渲染质量和实时性能。 领域现状：3DGS 凭借显式可优化的 3D 高斯体实现了实时高质量新视角合成…
tags:
  - "NeurIPS 2025"
  - "重建与渲染"
  - "3D Gaussian Splatting"
  - "神经辐射场"
  - "混合表示"
  - "模型压缩"
  - "实时渲染"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/3d_reconstruction/hyrf_hybrid_radiance_fields_for_memory-efficient_and_high-quality_novel_view_syn/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/3d_reconstruction/hyrf_hybrid_radiance_fields_for_memory-efficient_and_high-quality_novel_view_syn/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis

**会议**: NeurIPS 2025  
**arXiv**: [2509.17083](https://arxiv.org/abs/2509.17083)  
**代码**: [项目主页](https://wzpscott.github.io/hyrf/)  
**领域**: 重建与渲染  
**关键词**: 3D Gaussian Splatting, 神经辐射场, 混合表示, 模型压缩, 实时渲染  
**网页版**: [https://papernotes.org/NeurIPS2025/3d_reconstruction/hyrf_hybrid_radiance_fields_for_memory-efficient_and_high-quality_novel_view_syn/](https://papernotes.org/NeurIPS2025/3d_reconstruction/hyrf_hybrid_radiance_fields_for_memory-efficient_and_high-quality_novel_view_syn/)  

## 一句话总结

提出混合辐射场（HyRF），将紧凑的显式高斯体（仅存储8个参数）与解耦的网格神经场相结合，在实现 20× 模型压缩的同时达到 SOTA 渲染质量和实时性能。

## 研究背景与动机

**领域现状**：3DGS 凭借显式可优化的 3D 高斯体实现了实时高质量新视角合成，但每个高斯需 59 个参数（48 个用于球谐函数表示视角相关颜色，7 个编码各向异性形状），存在严重的内存开销。

**现有痛点**：NeRF 方法虽然模型紧凑但渲染慢；3DGS 实时但模型巨大（数百 MB~GB 级）；直接用神经场编码高斯属性会因固定网格分辨率限制而丢失高频细节（物体边界处快速的透明度/尺度变化、高频视角相关效果）。

**核心矛盾**：紧凑性与高频细节保持之间的冲突——神经场擅长平滑变化但丢高频，显式存储保高频但参数爆炸。

**本文目标**：设计一种混合表示，同时享受神经场的紧凑性和显式高斯的高频细节保持能力。

**切入角度**：频率分解——低频用神经场、高频用显式残差高斯；几何与外观用解耦的双神经场分别建模。

**核心 idea**：将场景分解为紧凑显式高斯（仅位置+漫反射色+各向同性尺度+透明度=8参数）+ 网格神经场预测其余属性，配合混合渲染管线处理前景+背景。

## 方法详解

### 整体框架

场景由两部分表示：① 显式高斯集合，每个仅 8 参数（$\mathbf{p}_e \in \mathbb{R}^3$, $\mathbf{c}_e \in \mathbb{R}^3$, $s_e \in \mathbb{R}$, $\alpha_e \in \mathbb{R}$）；② 基于多分辨率哈希编码的双解耦神经场。

### 关键设计

1. **解耦神经场（Decoupled Neural Fields）**：

    - 功能：分别预测几何属性（尺度、透明度、旋转）和外观属性（视角相关颜色）
    - 为什么：几何与外观弱相关，单一网络难以同时学好，实验表明联合学习显著降低质量（PSNR 下降 0.29dB）
    - 怎么做：两个独立的多分辨率哈希编码 $\Theta_{\mathrm{geo}}$ 和 $\Theta_{\mathrm{rad}}$，分别编码位置为高维特征再由 tiny MLP（2层64神经元）解码：
    $\mathbf{f}_{\mathrm{geo}}^i = \mathrm{enc}(\mathbf{p}_i; \Theta_{\mathrm{geo}}), \quad (\alpha_n, s_n, \mathbf{r}_n) = \mathrm{dec}(\mathbf{f}_{\mathrm{geo}}^i, \Phi_{\mathrm{geo}})$
    $\mathbf{c}_n = \mathrm{dec}(\mathbf{f}_{\mathrm{rad}}^i \oplus \mathbf{f}_{\mathrm{dir}}^i, \Phi_c)$
    - 颜色分支额外输入视角方向的位置编码 $\mathrm{PE}((\mathbf{p}_i - \mathbf{p}_{\mathrm{cam}})/\|\mathbf{p}_i - \mathbf{p}_{\mathrm{cam}}\|_2)$
    - 区别：几何和外观的哈希表大小设为 2:1 比例，效率更高

2. **显式高斯聚合（Aggregation with Explicit Gaussians）**：

    - 功能：将神经场预测的原始属性与显式存储的残差聚合
    - 为什么：网格神经场因固定分辨率和哈希碰撞容易丢失高频信号，显式残差补偿关键细节
    - 怎么做：通过加法聚合后再激活：
    $\alpha = \sigma(\alpha_n + \alpha_e), \quad \mathbf{c} = \sigma(\mathbf{c}_n + \mathbf{c}_e), \quad s = \sigma(s_n + s_e)$
    - 旋转仅由神经场预测：$\mathbf{r} = \mathrm{Normalize}(\mathbf{r}_n)$
    - 区别：相比 LocoGS 的类似思路，本文存储完整的显式形状残差并引入解耦神经场

3. **可见性预裁剪（Visibility Pre-culling）**：

    - 功能：在查询神经场前剔除视锥体外的高斯
    - 为什么：查询哈希编码+MLP 解码是主要计算瓶颈，剔除不可见点可大幅加速
    - 怎么做：将点转换到相机坐标系，仅保留投影在图像框内（含容差带 $\mathrm{tol}$）的点，同时丢弃距图像平面过近的点
    - 效果：实现 3.9× 渲染加速，质量不变

4. **混合背景渲染（Background Rendering）**：

    - 功能：用神经场预测背景色，与前景高斯渲染结果 alpha 混合
    - 为什么：3DGS 难以有效致密化和优化极远物体，导致背景模糊
    - 怎么做：构建半径 $r=100$ 的背景球，对每条射线计算与球的交点 $\mathbf{p}_s$，用辐射场预测背景色：
    $C_{\mathrm{bg}} = \prod_{i=1}^{\mathcal{N}}(1-\alpha_i) \cdot \mathbf{c}_s, \quad C = C_{\mathrm{fg}} + C_{\mathrm{bg}}$
    - 仅对累积透射率 $T < \tau_T = 0.2$ 的像素计算背景色，进一步加速

### 损失函数 / 训练策略

- 使用与原始 3DGS 相同的 L1 + SSIM 损失：$\mathcal{L} = (1-\lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{\mathrm{ssim}}$
- 周期性重置显式透明度并修剪低透明度高斯
- 使用场景收缩技术（类 MipNeRF360）将坐标约束到 $(0,1)$
- 哈希编码 16 级，特征维度 2；标准场景哈希大小 $2^{18}$，大规模场景 $2^{21}$

## 实验关键数据

### 主实验

**MipNeRF360 + Tanks&Temples + Deep Blending（13个场景）**

| 方法 | PSNR↑ | SSIM↑ | LPIPS↓ | FPS↑ | Size(MB)↓ |
|------|-------|-------|--------|------|-----------|
| Mip-NeRF360 | 27.69 | 0.792 | 0.237 | 0.06 | 8.6 |
| 3DGS | 27.21 | 0.815 | 0.214 | 117 | 734 |
| Scaffold-GS | 27.39 | 0.806 | 0.252 | 86 | 244 |
| **HyRF (Ours)** | **27.78** | **0.816** | **0.211** | **102** | **49** |

比 3DGS 质量更高，模型小 **15×**，保持 102 FPS 实时性能。

**大规模城市场景（Mill19 + Urbanscene3D）**

| 方法 | PSNR↑ | Size(MB)↓ | FPS↑ |
|------|-------|-----------|------|
| 3DGS | 22.41 / 21.41 | 1566 / 935 | 81 / 84 |
| Scaffold-GS | 22.33 / 20.25 | 560 / 435 | 36 / 34 |
| **HyRF** | **23.52 / 24.68** | **215 / 202** | **75 / 77** |

大规模场景中优势更明显：质量显著领先，模型小 4~7×。

**压缩对比（MipNeRF360）**

| 方法 | PSNR↑ | Size(MB)↓ |
|------|-------|-----------|
| Papantonakis et al. | 27.1 | 25.40 |
| Chen et al. | 27.59 | 22.50 |
| **HyRF + 压缩** | **27.66** | **18.04** |

压缩后仍优于所有 SOTA 压缩方法。

### 消融实验

**Tanks & Temples 数据集**

| 配置 | PSNR↑ | Size(MB)↓ | FPS↑ |
|------|-------|-----------|------|
| Full model | 24.07 | 41 | 106 |
| w/o 解耦 | 23.78 | 37 | 101 |
| w/o 显式高斯 | 23.45 | 27 | 121 |
| w/o 神经场 | 22.22 | 14 | 127 |
| w/o 背景渲染 | 23.43 | 41 | 112 |
| w/o 预裁剪 | 24.06 | 41 | 27 |

- 去掉解耦导致 PSNR 下降 0.29，验证几何/外观分离的必要性
- 去掉显式高斯，PSNR 下降 0.62，证明高频残差补偿关键
- 去掉预裁剪，FPS 从 106 骤降到 27

### 关键发现

- 显式颜色残差最影响光照变化建模；显式尺度残差最影响薄结构重建并关系训练稳定性
- 背景渲染对远景（云、天空）改善显著
- 训练收敛速度明显快于基线方法

## 亮点与洞察

- **频率分解思想优雅**：低频→神经场、高频→显式残差，原理清晰且效果显著
- **解耦设计有理论和实验支撑**：几何与外观的弱相关性使单一网络难以兼顾
- **即插即用的压缩兼容性**：显式高斯参数少（8 vs 59），可直接叠加 VQ/Huffman 等传统压缩
- **全面的实验覆盖**：25 个场景、5 类数据集、6 种压缩方法对比
- 预裁剪带来 3.9× 加速几乎无损，实用性强

## 局限与展望

- 未解决 3DGS 固有的 aliasing 问题
- 神经场组件依赖高端 GPU 才能达到实时性能，Web/集成显卡上效率有待提升
- 表面重建精度有时不够准确
- 可结合 anti-aliasing 技术（如 Mip-Splatting）和更高效的哈希编码进一步提升

## 相关工作与启发

- Scaffold-GS：用锚点+神经特征预测局部高斯属性，但非全局预测
- LocoGS：类似思路存储高斯属性到神经场，但缺少显式残差和解耦设计
- Instant-NGP：多分辨率哈希编码的来源，本文扩展到 3DGS 属性预测
- 启发：混合显式-隐式表示可能是新视角合成的最优权衡点，频率分解是通用设计范式

## 评分

- 新颖性: ⭐⭐⭐⭐ 混合表示+解耦设计，idea清晰但思路在压缩3DGS方向上非首创
- 实验充分度: ⭐⭐⭐⭐⭐ 25场景5数据集，消融详细，含压缩对比和大规模场景
- 写作质量: ⭐⭐⭐⭐⭐ 论文结构清晰，图表丰富，消融逻辑严密
- 价值: ⭐⭐⭐⭐ 实用性强，20×压缩+质量提升+实时性能的三重达标具有重要工程价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Learning Neural Exposure Fields for View Synthesis](learning_neural_exposure_fields_for_view_synthesis.md)
- [\[NeurIPS 2025\] NerfBaselines: Consistent and Reproducible Evaluation of Novel View Synthesis Methods](nerfbaselines_consistent_and_reproducible_evaluation_of_novel_view_synthesis_met.md)
- [\[ICML 2025\] High Dynamic Range Novel View Synthesis with Single Exposure](../../ICML2025/3d_reconstruction/high_dynamic_range_novel_view_synthesis_with_single_exposure.md)
- [\[NeurIPS 2025\] Novel View Synthesis from A Few Glimpses via Test-Time Natural Video Completion](novel_view_synthesis_from_a_few_glimpses_via_test-time_natural_video_completion.md)
- [\[NeurIPS 2025\] Reconstruct, Inpaint, Test-Time Finetune: Dynamic Novel-View Synthesis from Monocular Videos](reconstruct_inpaint_test-time_finetune_dynamic_novel-view_synthesis_from_monocul.md)

</div>

<!-- RELATED:END -->
