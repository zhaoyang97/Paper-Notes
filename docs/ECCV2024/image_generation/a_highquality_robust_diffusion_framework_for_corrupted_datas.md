---
title: >-
  [论文解读] A High-Quality Robust Diffusion Framework for Corrupted Dataset
description: >-
  [ECCV 2024][图像生成][扩散模型] 提出 RDUOT 框架，首次将非平衡最优传输(UOT)融入扩散模型(DDGAN)中，通过学习 $q(x_0|x_t)$ 而非 $q(x_{t-1}|x_t)$ 来有效过滤训练数据中的离群值，在污染数据集上实现鲁棒生成的同时，在干净数据集上也超越了 DDGAN 基线。
tags:
  - "ECCV 2024"
  - "图像生成"
  - "扩散模型"
  - "非平衡最优传输(UOT)"
  - "鲁棒生成"
  - "离群值过滤"
  - "GAN"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/image_generation/a_highquality_robust_diffusion_framework_for_corrupted_datas/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/image_generation/a_highquality_robust_diffusion_framework_for_corrupted_datas/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A High-Quality Robust Diffusion Framework for Corrupted Dataset

**会议**: ECCV 2024  
**arXiv**: [2311.17101](https://arxiv.org/abs/2311.17101)  
**代码**: 无  
**领域**: 扩散模型 / 图像生成 / 鲁棒生成  
**关键词**: 扩散模型, 非平衡最优传输(UOT), 鲁棒生成, 离群值过滤, DDGAN  
**网页版**: [https://papernotes.org/ECCV2024/image_generation/a_highquality_robust_diffusion_framework_for_corrupted_datas/](https://papernotes.org/ECCV2024/image_generation/a_highquality_robust_diffusion_framework_for_corrupted_datas/)  

## 一句话总结
提出 RDUOT 框架，首次将非平衡最优传输(UOT)融入扩散模型(DDGAN)中，通过学习 $q(x_0|x_t)$ 而非 $q(x_{t-1}|x_t)$ 来有效过滤训练数据中的离群值，在污染数据集上实现鲁棒生成的同时，在干净数据集上也超越了 DDGAN 基线。

## 背景与动机
现实场景中训练数据常因人为错误或采集偏差混入离群样本（如人脸数据集混入翻转人脸、手写数字等），这会导致生成模型产出不期望的样本。此前的鲁棒生成主要依赖 GAN 框架——RobustGAN 通过额外的权重网络实现 UOT，但需要三个网络同时优化导致收敛困难；UOTM 虽然用 OT-based 生成模型替代了 GAN 使 UOT 更自然集成，但仅在低分辨率小数据上验证了鲁棒性。与此同时，扩散模型已经在图像质量上全面超越 GAN，但目前没有任何扩散模型具备对污染数据的鲁棒性。因此亟需一个既能利用扩散模型的高质量生成能力、又能抵抗离群值影响的框架。

## 核心问题
如何将 UOT 的离群值过滤能力引入扩散模型框架？关键难点在于：(1) GAN 用 OT 最小化真假分布距离，而 UOT 优化的是源到目标的映射代价，两者目标不同，不能简单组合；(2) 扩散过程中随着时间步 $t$ 增大，干净样本和离群样本的噪声版本 $x_t$ 趋于接近（Wasserstein 距离递减），UOT 越来越难区分它们。

## 方法详解

### 整体框架
RDUOT 以 DDGAN 为骨架，但将其中的 GAN 对抗过程替换为 OT-based 生成模型。输入噪声图像 $x_t$，生成器 $G_\theta(x_t, t, z)$ 预测干净图像 $\hat{x}_0$，再通过 $q(x_{t-1}|x_t, \hat{x}_0)$ 采样得到 $x_{t-1}$。训练时通过 semi-dual UOT 损失优化生成器和势函数网络 $D_\phi$。推理时仅需 2-4 步去噪即可生成高质量图像。

### 关键设计
1. **用 OT-based 生成模型替代 GAN**：DDGAN 原本用 GAN 判别器匹配 $q(x_{t-1}|x_t)$ 和 $p_\theta(x_{t-1}|x_t)$，UOT 无法直接嵌入这一对抗框架（因为需要额外的权重网络）。RDUOT 借鉴 OTM/UOTM 的思路，让最优传输映射本身充当生成模型，使 UOT 的 semi-dual 形式可以自然替换 OT 目标函数，无需第三个网络。

2. **学习 $q(x_0|x_t)$ 而非 $q(x_{t-1}|x_t)$**：这是本文最核心的洞察。作者通过 Proposition 1 证明了干净分布与离群分布在 $t$ 步加噪后的 Wasserstein 距离会随 $t$ 递减——即加噪越多，离群样本和干净样本越难区分。因此直接对 $x_{t-1}$ 层面做 UOT 过滤效果很差。解决方案是让 UOT 在零噪声的 $x_0$ 空间上操作，此时离群值与干净样本差异最大，UOT 可以高效地将质量从离群样本上移除。

3. **Softplus 作为 $\Psi^*$ 函数（Lipschitz $\Psi$）**：传统选择如 KL 散度的共轭函数是指数函数（非 Lipschitz，训练中易爆炸），$\chi^2$ 的共轭是二次多项式（也非 Lipschitz）。作者发现使用 Softplus $\Psi^*(x) = \ln(1+e^x)$ 作为共轭函数，因其具有 Lipschitz 连续性（Lip 常数为 2），能显著稳定训练过程，避免损失发散。

4. **势函数网络使用 $x_{t-1}$ 而非 $x_0$**：虽然 UOT 在 $x_0$ 空间过滤离群值，但实验发现势函数 $D_\phi$ 的输入使用 $(\hat{x}_{t-1}, x_t, t)$ 比 $(\hat{x}_0, x_t, t)$ 效果更好。因为采样过程依赖于 $x_{t-1} \sim q(x_{t-1}|x_t, \hat{x}_0)$，使用 $x_{t-1}$ 能让势函数直接与采样过程对齐。

### 损失函数 / 训练策略
- 训练目标为 semi-dual UOT 损失（Eq. 16），生成器最小化传输代价 $\tau c(x_t, \hat{x}_0) - D_\phi(\hat{x}_{t-1}, x_t, t)$，势函数 $D_\phi$ 最大化该目标
- 代价函数使用 L2 范数：$c(x, y) = \tau \|x - y\|_2^2$
- 沿用 DDGAN 的 StyleGAN 风格架构（AdaIN 注入潜变量 $z$）和 UNet-like 生成器
- 使用 R1 正则化、EMA、Adam 优化器
- 时间步数仅需 2-4 步（与 DDGAN 一致）
- $\tau$ 是关键超参数，控制离群过滤强度：太小退化为 OT（不过滤），太大误删干净样本

## 实验关键数据

### 鲁棒性实验（污染数据集）

| 数据集 | 指标 | RDUOT | DDGAN | 提升 |
|--------|------|-------|-------|------|
| CI+3%MT (32×32) | FID↓ | 3.43 | 4.76 | -1.33 |
| CI+5%MT | FID↓ | 4.37 | 8.81 | -4.44 |
| CI+10%MT | FID↓ | 6.98 | 14.77 | -7.79 |
| CE+FT (64×64) | FID↓ | 7.89 | 10.68 | -2.79 |
| CE+MT | FID↓ | 9.29 | 12.95 | -3.66 |
| CE+CH | FID↓ | 7.86 | 9.83 | -1.97 |
| CE+FCE | FID↓ | 5.99 | 6.48 | -0.49 |

*CI=CIFAR10, MT=MNIST, CE=CelebA-HQ, FT=FashionMNIST, CH=LSUN Church, FCE=垂直翻转CelebA-HQ*

与其他鲁棒方法比较（5%离群值）：RDUOT(CI+5%MT)=4.37 vs UOTM=7.89 vs RobustGAN=10.68

合成离群率：10%离群数据下 RDUOT 仅 3.8% 合成离群率 vs DDGAN 9.8%

### 干净数据集

| 数据集 | 指标 | RDUOT | DDGAN | 提升 |
|--------|------|-------|-------|------|
| CIFAR-10 | FID↓ | 2.95 | 3.75 | -0.80 |
| CIFAR-10 | Recall↑ | 0.58 | 0.57 | +0.01 |
| CelebA-HQ 256 | FID↓ | 5.60 | 7.64 | -2.04 |
| STL-10 | FID↓ | 11.50 | 21.79 | -10.29 |
| STL-10 | Recall↑ | 0.49 | 0.40 | +0.09 |

### 消融实验要点
- **$\Psi$ 选择**：Softplus 在干净集 FID=2.95、污染集 FID=4.37，优于 $\chi^2$（3.93/5.04）；KL 训练不稳定，FID 最佳仅 10.11 后发散
- **框架设计验证**：直接用 $q(x_{t-1}|x_t)$ 做 UOT（Eq.13） → FID=6.94（因高噪声下难区分离群值）；用 $q(x_0|x_t)$ 但势函数不含 $x_{t-1}$ 信息（Eq.15） → FID=5.93；完整设计（Eq.16） → FID=4.37
- **时间步数**：2步 FID=3.84，4步 FID=2.95，8步 FID=2.65（RDUOT 持续提升，DDGAN 在8步反而下降到4.36）
- **$\tau$ 敏感性**：太小（1e-4）不过滤 → FID=6.74；适中（1e-2）最佳 → FID=4.37；太大（1e-1）误删 → FID=5.98
- 收敛速度显著优于 DDGAN：epoch 400 时 RDUOT FID<20 而 DDGAN FID>100（STL-10）

## 亮点
- **首个鲁棒扩散模型**：填补了扩散模型在鲁棒生成方向的空白，且方案优雅——不是简单拼凑 UOT+DDGAN，而是通过深入分析两者目标差异找到正确的集成方式
- **$x_0$ 空间过滤的洞察**：通过理论证明（Wasserstein 距离随 $t$ 递减）和实验验证，揭示了在零噪声空间过滤离群值的必要性，这一洞察对其他需要在扩散过程中做筛选/引导的任务也有参考价值
- **Lipschitz $\Psi^*$ 稳定训练**：Softplus 的 Lipschitz 性质是训练稳定的关键，这个发现对所有使用 UOT 的生成模型都适用
- **干净数据上也更好**：RDUOT 不仅鲁棒，在干净数据上也全面超越 DDGAN，作者推测是因为 UOT 能过滤大步长扩散导致的"意外离群"样本

## 局限与展望
- 实验规模有限：最高分辨率仅 256×256（CelebA-HQ），缺少在更大规模数据（ImageNet）和更高分辨率上的验证
- 离群值类型较简单：主要是混入不同数据集的图像，未测试更subtle的离群值（如同domain但有微小伪影的图像）
- 框架依赖 DDGAN 架构：DDGAN 本身不是当前最强的扩散模型，若能将 UOT 集成到 latent diffusion 或 DiT 等现代架构中，影响力会更大
- $\tau$ 需要手动调节且对不同数据集敏感（从 1e-7 到 1e-3 不等），缺乏自适应机制
- 没有探索 UOT 在条件生成（text-to-image）中的应用潜力

## 与相关工作的对比
- **vs RobustGAN**：RobustGAN 需要三个网络（生成器+判别器+权重网络），训练不稳定且 FID 远高于 RDUOT。RDUOT 仅需两个网络，更简洁高效
- **vs UOTM**：UOTM 直接用 UOT-based 生成模型但没有扩散过程，在高分辨率/复杂数据上效果不如结合了扩散框架的 RDUOT。UOTM 在 CE+FCE 上甚至不如 DDGAN
- **vs DDGAN**：RDUOT 保持了 DDGAN 的少步采样优势，但通过 OT-based 生成模型替换 GAN 判别器并引入 UOT，不仅获得了鲁棒性，连干净数据的 FID 也大幅降低，且收敛更快

## 启发与关联
- 此论文的核心思想——在扩散模型中利用 UOT 过滤不良样本——可以推广到数据清洗、条件生成中的安全过滤等场景
- OT-based 生成模型替代 GAN 判别器的范式转换，为扩散模型的训练目标设计提供了新思路，值得关注 OTM/UOTM 后续发展
- **Potential idea**：将 RDUOT 的 UOT 过滤机制引入 latent diffusion 或 flow matching 框架，处理大规模网络爬取数据中的噪声样本

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个鲁棒扩散模型，$x_0$ 空间过滤和 Lipschitz $\Psi$ 的洞察有价值，但核心组件（UOT, DDGAN, OTM）均非原创
- 实验充分度: ⭐⭐⭐⭐ 鲁棒性和干净数据实验全面，消融充分，但缺少大规模高分辨率验证
- 写作质量: ⭐⭐⭐⭐ 理论分析清晰，动机阐述到位，整体逻辑通顺
- 价值: ⭐⭐⭐⭐ 填补了重要空白，在干净数据上也有提升是加分点，但实验规模限制了实际影响力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] EMDM: Efficient Motion Diffusion Model for Fast and High-Quality Motion Generation](emdm_efficient_motion_diffusion_model_for_fast_and_high-quality_motion_generatio.md)
- [\[ECCV 2024\] UDiffText: A Unified Framework for High-quality Text Synthesis in Arbitrary Images via Character-aware Diffusion Models](udifftext_a_unified_framework_for_high-quality_text_synthesis_in_arbitrary_image.md)
- [\[ECCV 2024\] Toward Tiny and High-quality Facial Makeup with Data Amplify Learning](toward_tiny_and_high-quality_facial_makeup_with_data_amplify_learning.md)
- [\[ECCV 2024\] DreamDiffusion: High-Quality EEG-to-Image Generation with Temporal Masked Signal Modeling and CLIP Alignment](dreamdiffusion_high-quality_eeg-to-image_generation_with_temporal_masked_signal_.md)
- [\[ECCV 2024\] Robust-Wide: Robust Watermarking against Instruction-driven Image Editing](robust-wide_robust_watermarking_against_instruction-driven_image_editing.md)

</div>

<!-- RELATED:END -->
