---
title: >-
  [论文解读] 3D Gaussian Head Avatars with Expressive Dynamic Appearances by Compact Tensorial Representations
description: >-
  [CVPR 2025][人体理解][Head Avatar] 提出一种紧凑张量表示的3D高斯头部头像方法——用三平面存储中性表情的静态外观，用轻量1D特征线存储每个blendshape的动态纹理（不透明度偏移），仅需**10MB存储**即可实现300FPS实时渲染和准确的动态面部细节捕捉，在Nersemble数据集上PSNR和存储效率全面超越GA、GBS和GHA。
tags:
  - "CVPR 2025"
  - "人体理解"
  - "Head Avatar"
  - "Tensorial"
  - "Tri-plane"
  - "Feature Lines"
  - "Dynamic Texture"
  - "Compact"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/human_understanding/3d_gaussian_head_avatars_with_expressive_dynamic_appearances_by_compact_tensoria/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/human_understanding/3d_gaussian_head_avatars_with_expressive_dynamic_appearances_by_compact_tensoria/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# 3D Gaussian Head Avatars with Expressive Dynamic Appearances by Compact Tensorial Representations

**会议**: CVPR 2025  
**arXiv**: [2504.14967](https://arxiv.org/abs/2504.14967)  
**代码**: 未公开  
**领域**: 人体理解  
**关键词**: Head Avatar, Tensorial, Tri-plane, Feature Lines, Dynamic Texture, Compact  
**网页版**: [https://papernotes.org/CVPR2025/human_understanding/3d_gaussian_head_avatars_with_expressive_dynamic_appearances_by_compact_tensoria/](https://papernotes.org/CVPR2025/human_understanding/3d_gaussian_head_avatars_with_expressive_dynamic_appearances_by_compact_tensoria/)  

## 一句话总结
提出一种紧凑张量表示的3D高斯头部头像方法——用三平面存储中性表情的静态外观，用轻量1D特征线存储每个blendshape的动态纹理（不透明度偏移），仅需**10MB存储**即可实现300FPS实时渲染和准确的动态面部细节捕捉，在Nersemble数据集上PSNR和存储效率全面超越GA、GBS和GHA。

## 背景与动机
高质量可动画头部头像需要同时满足三个需求：(1) 准确捕捉随表情变化的动态纹理（如皱纹）；(2) 实时渲染；(3) 轻量存储以便传输和部署。现有方法只能满足其中一两个：GA不建模动态纹理；GBS为每个blendshape存储完整高斯集合导致存储2GB；GHA用MLP+超分辨率捕捉细节但仅20FPS。还没有方法能三者兼得。

## 核心问题
如何在保持实时渲染和极低存储的前提下，准确建模面部表情驱动的动态纹理变化？

## 方法详解

### 整体框架
三层解耦表示：
1. **几何运动 → FLAME网格**：高斯绑定在FLAME三角形上，随网格运动
2. **中性静态外观 → Canonical三平面**：替代SH系数，存储视角相关颜色
3. **动态纹理 → 1D特征线 Blendshapes**：每个blendshape一组1D特征线，解码为不透明度偏移$\Delta\alpha$

### 关键设计
1. **Canonical三平面颜色表示**：三个正交特征面$T_{xy}, T_{xz}, T_{yz}$（128×128），替代3DGS中48参数的SH系数。对任意canonical位置做双线性插值+拼接后通过微型MLP解码为RGB颜色。前面$T_{xy}$用更大特征维度（32），侧面$T_{xz}, T_{yz}$用较小维度（16），利用面部信息集中在正面的先验。

2. **1D特征线动态纹理**：FLAME有100个PCA blendshapes，如果每个用2D平面存储开销太大。创新地用1D特征线（空间分辨率64，特征维度32）沿x/y/z三轴投影并拼接，大幅压缩存储。表情系数对特征线做线性插值得到当前帧的特征线，MLP解码为不透明度偏移$\Delta\alpha$。存储：每组仅~25KB，80个blendshape+16个下颌基仅需2.41MB。

3. **自适应截断不透明度惩罚**：计算每帧网格三角形相对中性表情的位移$|\bar{t}|$，静态区域（位移<阈值$\tau$）的不透明度偏移被约束趋近0。这解耦了静态外观和动态细节，提升对未见表情的泛化。

4. **类别均衡采样**：训练数据中大表情帧少。基于FLAME网格顶点位移的相似度做谱聚类（16类），训练时均匀采样各类以避免对小动态帧过拟合。眼部顶点权重加倍。

### 损失函数 / 训练策略
$$\mathcal{L} = \mathcal{L}_{image} + \mathcal{L}_{geom} + \mathcal{L}_{op}$$
- $\mathcal{L}_{image} = 0.8\mathcal{L}_1 + 0.2\mathcal{L}_{D-SSIM}$
- $\mathcal{L}_{geom}$：位置损失+缩放损失（约束高斯贴近网格）
- $\mathcal{L}_{op}$：自适应截断不透明度偏移惩罚
- Adam优化器，600K迭代/subject，PyTorch

## 实验关键数据

### Nersemble数据集（9个subject，16视角）

#### Novel View Synthesis

| 方法 | PSNR↑ | SSIM↑ | LPIPS↓ | 存储↓ | FPS↑ |
|------|-------|-------|--------|-------|------|
| GA | 31.47 | 0.949 | 0.051 | 21MB | 330 |
| GHA | 26.99 | 0.935 | 0.049 | 120MB | 20 |
| GBS | 28.90 | 0.950 | 0.063 | **2GB** | 370 |
| **Ours** | **32.97** | **0.951** | 0.059 | **10MB** | 300 |

#### Self-Reenactment（泛化到未见表情）

| 方法 | PSNR↑ | SSIM↑ | LPIPS↓ |
|------|-------|-------|--------|
| GA | 27.27 | 0.923 | 0.067 |
| GBS | 25.98 | 0.927 | 0.081 |
| **Ours** | **28.07** | **0.926** | 0.077 |

### 消融实验（subject #306）
- **三平面**：避免过拟合，提升对未见表情的泛化（PSNR+0.01在NVS，但self-reenactment+0.1+）
- **特征线**：建模动态纹理后NVS PSNR +1.95，self-reenactment +0.1
- **不透明度偏移 vs 位置/旋转/缩放偏移**：仅调整opacity泛化更好（self-reenactment 31.64 vs 30.97），因为更多自由度导致过拟合
- **均衡采样**：self-reenactment PSNR提升~0.2
- **截断惩罚**：防止头发浮点和牙齿区域伪影

## 亮点
- **极致存储效率**：10MB/subject（三平面4.05MB + 特征线2.41MB + 几何3.25MB），比GBS（2GB）小200倍
- **1D特征线建模动态纹理**：巧妙降维——将2D/3D张量压缩为1D，利用面部动态的低秩特性
- **不透明度偏移设计**：仅调整opacity而非位置/旋转/缩放，减少自由度，提升泛化
- **三平面的非对称维度**：利用面部信息集中在正面的先验做存储优化

## 局限与展望
- 依赖FLAME跟踪网格质量，无法处理复杂发型或口腔内部拓扑变化；FLAME本身的表达空间有限（100个PCA基），极端表情可能超出建模范围
- 未解耦材质和光照，无法做头像重光照，限制了在变化光照场景下的应用
- 动态纹理仅建模不透明度变化，颜色的动态变化（如脸红、肤色变化）未显式建模，这限制了对细微表情的捕捉能力
- 主要在Nersemble数据集验证（多视角受控环境），其他数据集（如NeRSemble之外的单目视频）未测试，单目场景的泛化能力未知
- 训练需要600K迭代/subject，逐个训练成本仍然不低；缺乏跨身份泛化的先验，新用户需重新训练
- 三平面分辨率固定为128×128，对精细区域（如眼周皱纹）的分辨率可能不足

## 与相关工作的对比
- **GA（Gaussian Avatars）**：不建模动态纹理，PSNR低1.5。本文在保持实时的同时增加了动态细节
- **GBS（Gaussian Blendshapes）**：每个blendshape存完整高斯，存储2GB是本文的200倍。且线性插值大表情时出现伪影
- **GHA（Gaussian Head Avatar）**：用MLP+超分辨率，PSNR最低（26.99）且仅20FPS。本文300FPS且PSNR高6分
- **INSTA**：基于NeRF的方法，渲染速度远低于3DGS方案（<5FPS），且存储开销大；本文在NVS任务上PSNR也明显更高
- **FlashAvatar**：同样用三平面+3DGS，但未建模动态纹理，且三平面维度对称分配未利用面部正面信息集中的先验
- **PointAvatar / DECA**：基于点云或解耦编码的方法，渲染分辨率和实时性均不如本文的3DGS方案

## 启发与关联
- 1D特征线的压缩思路可推广到其他需要紧凑表示动态场景的任务（如4D场景重建、手势建模、全身avatar）
- "仅调整opacity偏移"的泛化性发现对其他avatar方法有参考价值——限制自由度反而提升泛化，这与正则化理论一致
- 三平面非对称维度的设计启发：根据信息分布的先验调整表示容量，而非均匀分配
- 自适应截断惩罚的思路——用几何信号（网格位移）引导外观学习——可迁移到其他几何-外观联合建模任务

## 评分
- 新颖性: ⭐⭐⭐⭐ 1D特征线替代2D/3D张量的核心创新，opacity-only偏移的设计有洞察力
- 实验充分度: ⭐⭐⭐⭐⭐ 三种任务+丰富消融+极端视角/表情测试+对比INSTA
- 写作质量: ⭐⭐⭐⭐ 方法描述清晰，对比公平
- 价值: ⭐⭐⭐⭐ 10MB+300FPS的头像对移动端应用有直接实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Steepest Descent Density Control for Compact 3D Gaussian Splatting](../3d_reconstruction/steepest_descent_density_control_for_compact_3d_gaussian_splatting.md)
- [\[CVPR 2025\] GASP: Gaussian Avatars with Synthetic Priors](gasp_gaussian_avatars_with_synthetic_priors.md)
- [\[CVPR 2026\] PhysHead: Simulation-Ready Gaussian Head Avatars](../../CVPR2026/human_understanding/physhead_simulation-ready_gaussian_head_avatars.md)
- [\[ICCV 2025\] StrandHead: Text to Hair-Disentangled 3D Head Avatars Using Human-Centric Priors](../../ICCV2025/human_understanding/strandhead_text_to_hair-disentangled_3d_head_avatars_using_human-centric_priors.md)
- [\[ICLR 2026\] FastGHA: Generalized Few-Shot 3D Gaussian Head Avatars with Real-Time Animation](../../ICLR2026/human_understanding/fastgha_generalized_few-shot_3d_gaussian_head_avatars_with_real-time_animation.md)

</div>

<!-- RELATED:END -->
