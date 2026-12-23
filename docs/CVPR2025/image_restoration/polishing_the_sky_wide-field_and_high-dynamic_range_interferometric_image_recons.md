---
title: >-
  [论文解读] POLISH'ing the Sky: Wide-Field and High-Dynamic Range Interferometric Image Reconstruction with Application to Strong Lens Discovery
description: >-
  [CVPR2025][图像恢复][radio interferometry] 在 POLISH 框架基础上提出 POLISH+/++，通过**分块训练+拼接推理**和**arcsinh 非线性变换**两项改进，使深度学习方法首次能处理宽视场（12,960×12,960 像素）、高动态范围（~10⁶）的射电干涉成像，并展示了超分辨率对强引力透镜发现的 10× 提升潜力。
tags:
  - "CVPR2025"
  - "图像恢复"
  - "radio interferometry"
  - "image reconstruction"
  - "超分辨率"
  - "deep learning"
  - "strong gravitational lensing"
  - "high dynamic range"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_restoration/polishing_the_sky_wide-field_and_high-dynamic_range_interferometric_image_recons/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_restoration/polishing_the_sky_wide-field_and_high-dynamic_range_interferometric_image_recons/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# POLISH'ing the Sky: Wide-Field and High-Dynamic Range Interferometric Image Reconstruction with Application to Strong Lens Discovery

**会议**: CVPR2025  
**arXiv**: [2603.09162](https://arxiv.org/abs/2603.09162)  
**代码**: 待确认  
**领域**: 图像复原  
**关键词**: radio interferometry, image reconstruction, super-resolution, deep learning, strong gravitational lensing, high dynamic range  
**网页版**: [https://papernotes.org/CVPR2025/image_restoration/polishing_the_sky_wide-field_and_high-dynamic_range_interferometric_image_recons/](https://papernotes.org/CVPR2025/image_restoration/polishing_the_sky_wide-field_and_high-dynamic_range_interferometric_image_recons/)  

## 一句话总结
在 POLISH 框架基础上提出 POLISH+/++，通过**分块训练+拼接推理**和**arcsinh 非线性变换**两项改进，使深度学习方法首次能处理宽视场（12,960×12,960 像素）、高动态范围（~10⁶）的射电干涉成像，并展示了超分辨率对强引力透镜发现的 10× 提升潜力。

## 研究背景与动机
**射电干涉成像的计算挑战**：即将建设的 DSA（Deep Synoptic Array）将拥有 1650 根天线，原始数据吞吐量超 80 Tb/s，传统方法无法满足实时处理需求

**现有 DL 方法的局限**：表 1 总结显示，现有 DL 方法仅测试在小图像（<1000 像素）、低动态范围（<10³）上，远离实际部署需求

**宽视场的维度瓶颈**：DSA 视场约 10 平方度，图像超过 10,000×10,000 像素，单张 float32 输入约 400MB 显存，特征图存储更大

**高动态范围问题**：宽视场中亮暗源比可达 10⁴-10⁶，直接训练导致网络偏向亮源而忽视暗源

**模型失配**：实际观测中电离层、天线指向误差等导致 PSF 与假设不符，现有工作几乎未考虑此问题

**强引力透镜发现的潜力**：DSA 预计发现 10⁴-10⁵ 个强透镜，但传统 CLEAN 方法受限于 PSF 分辨率，超分辨率可能将发现数量提升一个数量级

## 方法详解

### 整体框架
在 POLISH（端到端 CNN 从 dirty image 映射到 clean image）基础上，提出两项针对宽视场和高动态范围的关键改进：
- **POLISH+**：分块训练 + 拼接推理
- **POLISH++**：分块训练 + arcsinh 变换

### 关键设计

**1. 分块训练与推理（Patch-Wise Processing）**
- 将 12,960×12,960 图像切割为 J 个非重叠小块（324×324 像素）
- 每对 dirty-clean 训练对变为 J 个小块训练对，18 张训练图产生 28,800 个训练小块
- 关键洞察：小块中的 dirty 图像包含来自邻近块亮源的 PSF 旁瓣伪影（跨块污染），与仅对小块卷积 PSF 得到的结果显著不同——这意味着网络需要隐式处理非局部效应
- 推理时将小块预测拼接回全视场图像

**2. Arcsinh 非线性变换**
- 变换函数：$\text{AsinhStretch}(x; a) = \frac{\text{arcsinh}(x/a)}{\text{arcsinh}(1/a)}$
- 将跨越多个数量级的像素值压缩到同一数量级，降低动态范围超过一个数量级
- 优于 gamma 编码：可处理正负值（dirty image 可含负值）
- 训练和推理都在变换空间进行，推理后用逆变换 $\text{AsinhStretch}^{-1}$ 恢复原始尺度
- 超参数 $a_{\text{dirty}}$ 和 $a_{\text{true}}$ 分别控制输入和目标的压缩强度

### 损失函数
- $\ell_1$ 损失在 arcsinh 变换空间中计算：
$$\theta^* = \arg\min_\theta \frac{1}{NJ} \sum_{i,j} \|G_\theta(\text{AsinhStretch}(\mathbf{I}^{[j]}_{\text{dirty}}; a_{\text{dirty}})) - \text{AsinhStretch}(\mathbf{I}^{[j]}_{\text{true}}; a_{\text{true}})\|_1$$

## 实验关键数据

### 主实验：源检测精度

| 方法 | Precision↑ | Recall↑ | F₁↑ |
|------|-----------|---------|-----|
| CLEAN | 0.3612 | 0.2220 | 0.2750 |
| POLISH | 0.5560 | 0.4612 | 0.5042 |
| POLISH+ | **0.8744** | 0.5751 | 0.6938 |
| POLISH++ | 0.8433 | **0.6142** | **0.7107** |

POLISH++ F₁ 相比 CLEAN 提升 **158%**（0.2750→0.7107），相比 POLISH 提升 41%。

### 形状与通量估计精度（RMSE）

| 方法 | 长轴 FWHM (″)↓ | 短轴 FWHM (″)↓ | 通量 (Jy/pix)↓ |
|------|---------------|---------------|---------------|
| CLEAN | 1.0046 | 0.7862 | **3.26×10⁻⁴** |
| POLISH++ | **0.4654** | **0.2056** | 3.17×10⁻³ |

形状估计精度大幅提升，但通量估计 CLEAN 更优（CLEAN 保留绝对通量校准）。

### 强引力透镜发现
- POLISH/++ 超分辨率使 CNN 透镜发现器可恢复 Einstein 半径接近 PSF 尺度的透镜
- 相比传统 CLEAN（需要分离 > 3× PSF），POLISH 可将检测下限降至 ~1× PSF
- DSA 巡天中可发现的透镜数量**提升约 10 倍**

### 模型鲁棒性与适应性
- 在理想 PSF 上训练，PSF 畸变 γ∈[0,30] 测试：视觉重建保持稳定（PSNR 可预测下降）
- 微调到新 PSF 分布仅需 **11 个 epoch**（从头训练需 57 epoch），**5 倍加速**

### 关键发现
- 分块训练不仅突破内存限制，还隐式学习处理跨块 PSF 旁瓣污染
- Arcsinh 变换使 POLISH++ 在低 SNR 源上 recall 提升 4%，F₁ 改善
- 超分辨率突破 PSF 衍射极限：POLISH++ 可精确估计角大小远小于 PSF 宽度 (≈3.3″) 的源

## 亮点与洞察
1. **应用驱动的工程创新**：两个看似简单的改进（分块+非线性变换）使 DL 方法首次适用于真实射电天文规模
2. **跨块污染的有趣现象**：分块 dirty 图像中包含来自邻近块的非局部伪影，而 DL 方法能隐式学习处理这种效应——这在理论上不应该成立（局部前向模型不存在），但实验证明有效
3. **超分辨率对科学发现的影响**：不仅是图像质量改善，直接转化为强引力透镜发现数量的数量级提升
4. **微调的高效适应**：预训练+微调策略使模型可快速适应不同观测条件，对实际部署至关重要

## 局限性
1. **通量估计不准确**：学习方法的非线性性质导致通量估计 RMSE 高于 CLEAN，缺乏显式通量校准机制
2. **简单天体模型假设**：训练用 T-RECS 模拟（高斯/Sérsic 轮廓），对更复杂形态（如射电喷流、延展结构）的泛化性未验证
3. **像素尺度限制**：~1″ 像素尺度在极小分离尺度上构成基本限制
4. **训练数据量小**：仅用 18 张图像训练（虽通过分块产生 28,800 个样本），可能限制泛化能力

## 相关工作与启发
- **vs CLEAN**：CLEAN 受限于 PSF 分辨率且无法超分辨率，但保留通量校准；POLISH++ 超分辨率能力强但通量不准
- **vs R2D2**：R2D2 在 512² 图像上测试，POLISH++ 扩展到 12,960²，规模提升 600+倍
- **vs RML**：优化方法质量高但计算昂贵，不适合 DSA 实时处理需求
- **启发**：简单的数据变换（arcsinh）在高动态范围场景中可能比复杂的网络设计更重要；预训练+微调的范式适用于需要适应不同观测条件的天文应用

## 评分
- 新颖性: ⭐⭐⭐ — 分块训练和非线性变换方法本身较简单，但在射电天文场景的首次规模化应用有意义
- 实验充分度: ⭐⭐⭐⭐⭐ — 源检测+形状估计+透镜发现+鲁棒性+适应性的全面评估，极为充分
- 写作质量: ⭐⭐⭐⭐ — 背景介绍清晰，实验设计科学，天文领域知识分析深入
- 价值: ⭐⭐⭐⭐ — 使 DL 方法首次可部署到下一代射电望远镜的实际规模，对射电天文社区有重要实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] MoE-Gyro: Self-Supervised Over-Range Reconstruction and Denoising for MEMS Gyroscopes](../../NeurIPS2025/image_restoration/moe-gyro_self-supervised_over-range_reconstruction_and_denoising_for_mems_gyrosc.md)
- [\[CVPR 2026\] DreamSR: Towards Ultra-High-Resolution Image Super-Resolution via a Receptive-Field Enhanced Diffusion Transformer](../../CVPR2026/image_restoration/dreamsr_towards_ultra-high-resolution_image_super-resolution_via_a_receptive-fie.md)
- [\[ECCV 2024\] Image Demoiréing in RAW and sRGB Domains](../../ECCV2024/image_restoration/image_demoiréing_in_raw_and_srgb_domains.md)
- [\[CVPR 2026\] DetectSCI: Toward Object-Guided ROI Reconstruction for High-Resolution Video Snapshot Compressive Imaging](../../CVPR2026/image_restoration/detectsci_toward_object-guided_roi_reconstruction_for_high-resolution_video_snap.md)
- [\[ICCV 2025\] IDF: Iterative Dynamic Filtering Networks for Generalizable Image Denoising](../../ICCV2025/image_restoration/idf_iterative_dynamic_filtering_networks_for_generalizable_image_denoising.md)

</div>

<!-- RELATED:END -->
