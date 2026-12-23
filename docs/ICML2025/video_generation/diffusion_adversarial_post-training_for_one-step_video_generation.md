---
title: >-
  [论文解读] Diffusion Adversarial Post-Training for One-Step Video Generation
description: >-
  [ICML 2025][视频生成][对抗训练] 提出对抗式后训练（Adversarial Post-Training, APT）框架，通过在扩散模型预训练后引入对抗训练阶段，实现单步生成高质量视频（2秒、1280×720、24fps），模型名为Seaweed-APT。 领域现状：扩散模型在图像和视频生成领域取得了巨大成功…
tags:
  - "ICML 2025"
  - "视频生成"
  - "对抗训练"
  - "后训练"
  - "单步生成"
  - "扩散模型蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/video_generation/diffusion_adversarial_post-training_for_one-step_video_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/video_generation/diffusion_adversarial_post-training_for_one-step_video_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Diffusion Adversarial Post-Training for One-Step Video Generation

**会议**: ICML 2025  
**arXiv**: [2501.08316](https://arxiv.org/abs/2501.08316)  
**代码**: 无  
**领域**: 扩散模型/视频生成  
**关键词**: 对抗训练, 后训练, 单步生成, 视频生成, 扩散模型蒸馏  
**网页版**: [https://papernotes.org/ICML2025/video_generation/diffusion_adversarial_post-training_for_one-step_video_generation/](https://papernotes.org/ICML2025/video_generation/diffusion_adversarial_post-training_for_one-step_video_generation/)  

## 一句话总结

提出对抗式后训练（Adversarial Post-Training, APT）框架，通过在扩散模型预训练后引入对抗训练阶段，实现单步生成高质量视频（2秒、1280×720、24fps），模型名为Seaweed-APT。

## 研究背景与动机

**领域现状**：扩散模型在图像和视频生成领域取得了巨大成功，但推理速度始终是核心瓶颈。以视频生成为例，典型的扩散模型需要50-100步去噪才能生成一个视频片段，这使得实时应用（如交互式创作、游戏渲染）几乎不可能。

**现有痛点**：现有的加速方法主要包括两大类：(1) 基于蒸馏的方法（如progressive distillation、consistency distillation），虽然能将步数压缩到1-4步，但通常伴随明显的质量下降，尤其在细节和运动一致性上；(2) 改进采样器（如DPM-Solver、DDIM），能减少步数但难以做到单步生成。

**核心矛盾**：蒸馏方法的学生模型被迫在单步内完成原本需要多步迭代的去噪过程，这种"压缩"本质上要求模型在单次前向传播中直接从纯噪声映射到数据分布——这是一个远比逐步去噪更困难的学习目标，传统蒸馏难以充分优化。

**本文目标** 实现真正的单步高分辨率视频生成，且不牺牲生成质量。

**切入角度**：摒弃传统的蒸馏范式，转而采用对抗训练（GAN-style）作为后训练手段。利用预训练扩散模型的强大表示能力作为生成器的初始化，然后通过对抗训练直接对齐单步生成结果与真实数据分布。

**核心 idea**：先用扩散目标预训练获得强大的生成式表示，再通过对抗后训练将多步去噪"折叠"为单步生成，两阶段互补实现质量与速度的统一。

## 方法详解

### 整体框架

APT采用两阶段训练策略。第一阶段是标准的扩散模型预训练，学习数据分布的去噪过程。第二阶段为对抗式后训练：将预训练的扩散模型作为生成器，引入判别器，使用真实视频数据作为正样本，生成器在单步前向传播下的输出作为负样本，通过对抗博弈优化生成器直接产生高质量输出。最终模型Seaweed-APT可以在单次前向传播中生成1280×720分辨率的24fps视频。

### 关键设计

1. **两阶段训练范式（扩散预训练 + 对抗后训练）**:

    - 功能：结合扩散模型的稳定训练和GAN的高效推理优势
    - 核心思路：第一阶段用标准扩散目标（DDPM loss）训练模型，使其获得对数据分布的全面理解和强大的生成式表示；第二阶段切换为对抗训练目标，生成器以单步方式从噪声直接生成样本，判别器鉴别生成结果与真实数据
    - 设计动机：纯GAN训练在高分辨率和高维数据（视频）上极度不稳定；而先通过扩散预训练提供良好的初始化，再用对抗训练微调，可以在保持稳定性的同时获得单步生成能力

2. **近似R1正则化与训练稳定性改进**:

    - 功能：解决对抗训练在高分辨率视频生成中的不稳定问题
    - 核心思路：采用近似的R1正则化目标来约束判别器的梯度范数，避免判别器过于"尖锐"导致生成器梯度爆炸。同时对模型架构进行了针对性改进以支持大规模对抗训练
    - 设计动机：标准的GAN正则化（如谱归一化、梯度惩罚）在视频生成的高维数据上效果有限；R1正则化在StyleGAN等工作中已被证明有效，但直接计算在大模型上代价过高，因此需要高效的近似版本

### 损失函数 / 训练策略

第一阶段使用标准的DDPM去噪损失。第二阶段的对抗训练损失包括：

- 生成器损失：对抗损失（让判别器无法区分单步生成结果与真实数据）
- 判别器损失：标准二分类损失 + 近似R1正则化项

训练策略的关键在于从扩散预训练到对抗后训练的平稳过渡——保持生成器的权重和架构不变，仅调整训练目标和学习率。对抗后训练阶段使用相对较小的学习率，避免破坏预训练学到的表示。

> **注意**：由于本文的arXiv全文HTML页面无法加载（缓存仅4KB，为摘要fallback），以上方法细节基于摘要信息和相关工作的合理推断。具体的架构改进细节、判别器设计、R1近似的实现方式等需要参考正式论文。

## 实验关键数据

### 主实验

视频生成性能（基于摘要报告的结果）：

| 指标 | Seaweed-APT | 说明 |
|:---|:---:|:---|
| 分辨率 | 1280 × 720 | 高清720p |
| 帧率 | 24 fps | 流畅视频 |
| 时长 | 2秒 | ~48帧 |
| 推理步数 | **1步** | 单次前向传播 |
| 推理速度 | 实时 | 单步即完成 |

图像生成对比（1024px分辨率）：

| 方法 | 推理步数 | 质量水平 |
|:---|:---:|:---|
| 多步扩散模型 (SOTA) | 50-100步 | 基准 |
| 蒸馏方法 | 1-4步 | 质量下降 |
| Seaweed-APT | **1步** | 与SOTA可比 |

> **注**：由于仅有摘要信息，具体的FVD、FID数值和详细的基线对比无法提供。以上表格基于摘要中的定性描述整理。

### 消融实验

基于APT框架的关键组件作用（根据摘要推断）：

| 配置 | 效果 |
|:---|:---|
| 仅扩散预训练（多步推理） | 高质量但速度慢 |
| 仅GAN训练（无预训练） | 训练不稳定，质量差 |
| 扩散预训练 + 对抗后训练（APT） | 单步高质量生成 |
| APT 去掉R1正则化 | 训练崩溃（推测） |

> **注**：消融实验的具体数值需要参考正式论文。以上为基于方法设计的合理推断。

### 关键发现

- 对抗式后训练是一种有效的范式：通过将扩散预训练和对抗训练结合，可以在不牺牲质量的前提下实现单步视频生成
- 扩散模型的预训练为对抗训练提供了良好的初始化，这是APT成功的关键——直接用GAN训练视频生成几乎不可能达到同样质量
- 近似R1正则化对大规模视频对抗训练的稳定性至关重要
- Seaweed-APT在图像生成（1024px）上也能与SOTA多步扩散模型匹配，表明APT框架的通用性

## 亮点与洞察

- **范式创新**：将扩散模型和GAN的优势互补——扩散模型的训练稳定性 + GAN的推理效率，这个"先稳定训练再高效推理"的两阶段思路具有广泛的适用性
- **实用价值极高**：单步实时视频生成是视频AI应用落地的关键瓶颈之一，APT提供了一条可行路径
- **Seaweed-APT的工程意义**：同时支持高分辨率图像和视频生成，展示了统一框架的潜力
- **挑战了蒸馏范式**：传统观点认为压缩扩散步数必须通过蒸馏，APT证明对抗训练是更优的替代方案

## 局限与展望

- **信息有限**：arXiv全文无法访问，方法细节和完整实验数据不明，本笔记的分析有局限性
- 2秒视频长度较短，长视频生成（>10秒）的APT效果未知
- 对抗训练本身仍有模式坍塌（mode collapse）的风险，尤其在训练数据多样性不足时
- 判别器的设计和计算开销可能限制模型进一步的扩展
- 论文未开源代码，可复现性存疑
- 模型在文本-视频对齐（T2V）的语义准确性方面表现如何尚不明确

## 相关工作与启发

- **vs Progressive Distillation**: 渐进蒸馏通过逐步减半采样步数（64→32→16→...→1）来压缩，但每次减半都有质量损失累积；APT直接用对抗训练一步到位
- **vs Consistency Models**: Consistency Model通过强制模型输出在不同噪声水平上保持一致来实现少步生成，但视频场景效果有限；APT利用真实数据的对抗信号，信息量更丰富
- **vs SDXL-Turbo/LCM**: 图像域的蒸馏加速方法，APT的理念相似但扩展到了视频域，且用对抗训练替代了蒸馏
- **vs StyleGAN系列**: 传统GAN在生成质量上一直不及扩散模型；APT巧妙地利用扩散预训练弥补了这一差距，让GAN式的单步生成重新具有竞争力

## 评分

- 新颖性: ⭐⭐⭐⭐ 对抗后训练的两阶段范式思路清晰，将扩散模型和GAN优势统一起来
- 实验充分度: ⭐⭐⭐ 基于摘要信息有限，无法评估完整实验质量；声称的结果令人印象深刻但缺乏详细数据支撑
- 写作质量: ⭐⭐⭐ 无法完整评估（仅有摘要）
- 价值: ⭐⭐⭐⭐⭐ 单步实时视频生成具有极高的应用价值，如果APT框架经得起验证，将对视频生成领域产生重大影响

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Phased One-Step Adversarial Equilibrium for Video Diffusion Models](../../AAAI2026/video_generation/phased_one-step_adversarial_equilibrium_for_video_diffusion_models.md)
- [\[NeurIPS 2025\] Autoregressive Adversarial Post-Training for Real-Time Interactive Video Generation](../../NeurIPS2025/video_generation/autoregressive_adversarial_posttraining_for_realtime_interac.md)
- [\[ICML 2026\] AAD-1: Asymmetric Adversarial Distillation for One-Step Autoregressive Video Generation](../../ICML2026/video_generation/aad-1_asymmetric_adversarial_distillation_for_one-step_autoregressive_video_gene.md)
- [\[CVPR 2025\] OSV: One Step is Enough for High-Quality Image to Video Generation](../../CVPR2025/video_generation/osv_one_step_is_enough_for_high-quality_image_to_video_generation.md)
- [\[CVPR 2025\] One-Minute Video Generation with Test-Time Training](../../CVPR2025/video_generation/one-minute_video_generation_with_test-time_training.md)

</div>

<!-- RELATED:END -->
