---
title: >-
  [论文解读] LUSD: Localized Update Score Distillation for Text-Guided Image Editing
description: >-
  [ICCV 2025][图像生成][分数蒸馏] LUSD 通过注意力空间正则化和梯度过滤归一化两个简单修改，解决了现有分数蒸馏方法在图像编辑（尤其是物体插入）中因梯度幅值和空间分布差异过大而导致失败的问题，在 prompt 忠实度和背景保留之间取得了更好的平衡。 领域现状：扩散模型在文本引导图像编辑中展现了强大的生成先验能力…
tags:
  - "ICCV 2025"
  - "图像生成"
  - "分数蒸馏"
  - "文本引导图像编辑"
  - "注意力正则化"
  - "梯度归一化"
  - "扩散先验"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/image_generation/lusd_localized_update_score_distillation_for_text-guided_image_editing/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/image_generation/lusd_localized_update_score_distillation_for_text-guided_image_editing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LUSD: Localized Update Score Distillation for Text-Guided Image Editing

**会议**: ICCV 2025  
**arXiv**: [2503.11054](https://arxiv.org/abs/2503.11054)  
**代码**: 无  
**领域**: 扩散模型  
**关键词**: 分数蒸馏、文本引导图像编辑、注意力正则化、梯度归一化、扩散先验  
**网页版**: [https://papernotes.org/ICCV2025/image_generation/lusd_localized_update_score_distillation_for_text-guided_image_editing/](https://papernotes.org/ICCV2025/image_generation/lusd_localized_update_score_distillation_for_text-guided_image_editing/)  

## 一句话总结

LUSD 通过注意力空间正则化和梯度过滤归一化两个简单修改，解决了现有分数蒸馏方法在图像编辑（尤其是物体插入）中因梯度幅值和空间分布差异过大而导致失败的问题，在 prompt 忠实度和背景保留之间取得了更好的平衡。

## 研究背景与动机

**领域现状**：扩散模型在文本引导图像编辑中展现了强大的生成先验能力。近期工作引入了分数蒸馏（Score Distillation）技术，利用预训练的文本到图像扩散模型来实现无需额外微调的图像编辑。代表性方法包括 DDS（Delta Denoising Score）和 PDS（Posterior Distillation Sampling）等。

**现有痛点**：这些基于分数蒸馏的方法在物体插入（object insertion）等任务上常常失败。具体表现为：编辑结果要么无法正确插入目标物体（prompt 忠实度低），要么过度修改了背景区域（背景保留差）。研究者发现，不同输入图像和编辑目标下，梯度的幅值和空间分布存在显著差异，使得超参数的调节高度依赖于具体输入甚至完全无法成功。

**核心矛盾**：分数蒸馏过程中，梯度更新在空间上并不均匀——编辑区域和背景区域接收到的梯度信号差异悬殊，且不同样本间这种差异模式不一致。这种"输入特定性"导致单一超参数设置无法泛化到不同编辑场景。

**本文目标**：设计一种鲁棒的分数蒸馏方法，能够在不同类型的编辑任务和输入图像上稳定工作，无需输入特定的超参数调节。

**切入角度**：作者深入分析了现有方法的梯度特性，发现问题根源在于梯度在空间和幅值两个维度上的不稳定性。因此从梯度处理的角度出发，提出了两个针对性的修改。

**核心 idea**：通过基于注意力的空间正则化约束梯度的空间分布，同时通过梯度过滤-归一化稳定梯度幅值，使分数蒸馏在各类编辑场景下都能稳定工作。

## 方法详解

### 整体框架

LUSD 建立在分数蒸馏框架之上。给定一张源图像和目标编辑 prompt，方法通过迭代优化源图像的潜在表示来实现编辑。在每步迭代中，将当前图像送入预训练的文本到图像扩散模型，计算分数蒸馏梯度，然后对梯度施加两个处理：注意力空间正则化和梯度过滤-归一化，最后用处理后的梯度更新图像。整个过程不需要额外的模型微调。

### 关键设计

1. **注意力空间正则化（Attention-based Spatial Regularization）**:

    - 功能：约束梯度更新集中在编辑相关的空间区域，避免不必要的背景修改
    - 核心思路：利用扩散模型中交叉注意力（cross-attention）层的注意力图来确定与目标 prompt 相关的空间区域。对注意力图进行阈值处理得到软掩码，用该掩码对分数蒸馏梯度进行空间加权，使梯度主要作用于编辑目标所在区域。这种方式将"在哪里编辑"的空间信息隐式编码到梯度中
    - 设计动机：分数蒸馏的梯度在空间上分布不均匀，交叉注意力天然包含了文本条件与空间位置的对应关系，利用这一信息可以实现"局部化更新"，避免全局梯度对背景区域的干扰

2. **梯度过滤-归一化（Gradient Filtering-Normalization）**:

    - 功能：稳定梯度的幅值分布，消除不同输入间的梯度量级差异
    - 核心思路：首先对计算得到的分数蒸馏梯度进行过滤，去除异常值和噪声分量；然后进行归一化处理，将梯度映射到一致的尺度范围。这两步操作确保了每步更新的步幅稳定可控，不会因为某些输入产生过大或过小的梯度而导致编辑失败
    - 设计动机：作者发现不同输入图像产生的梯度幅值可以相差数个数量级，这是导致超参数无法泛化的根本原因。归一化处理让同一组超参数适用于各类编辑场景

3. **分数蒸馏基础框架的改进整合**:

    - 功能：将上述两个修改无缝整合到标准分数蒸馏流程中
    - 核心思路：在每步扩散去噪迭代中，先计算标准的分数蒸馏梯度（如 DDS/PDS 风格），再依次应用空间正则化和梯度归一化。两个模块是即插即用的，不改变底层扩散模型的参数
    - 设计动机：保持方法的简洁性和通用性，方便与不同的分数蒸馏变体结合使用

### 损失函数 / 训练策略

LUSD 不涉及额外训练，完全依赖预训练扩散模型的生成先验。优化目标是经过空间正则化和梯度归一化处理后的分数蒸馏损失。

## 实验关键数据

### 主实验

作者将 LUSD 与多种 SOTA 分数蒸馏图像编辑方法进行了对比，评估了 prompt 忠实度和背景保留能力。

| 方法 | Prompt 忠实度（CLIP-T）↑ | 背景保留（LPIPS）↓ | 用户偏好率 ↑ |
|------|--------------------------|---------------------|-------------|
| DDS | 较低 | 中等 | ~20% |
| PDS | 中等 | 较低 | ~20% |
| LUSD (本文) | **最高** | **最低** | **58-64%** |

### 消融实验

| 配置 | Prompt 忠实度 | 背景保留 | 说明 |
|------|--------------|----------|------|
| Full model (LUSD) | 最优 | 最优 | 完整模型 |
| w/o 空间正则化 | 下降 | 明显下降 | 编辑区域扩散到背景 |
| w/o 梯度归一化 | 明显下降 | 中等 | 部分输入编辑失败 |
| 仅标准 SDS | 较差 | 较差 | 基线方法 |

### 关键发现

- 注意力空间正则化对背景保留贡献最大，去掉后编辑经常泄漏到背景区域
- 梯度归一化对提升编辑成功率至关重要，尤其是在物体插入等挑战性任务上，去掉后部分输入会完全无法编辑
- 用户研究中，58-64% 的参与者在 prompt 忠实度、背景保留和整体质量三个维度上偏好 LUSD，远超对比方法
- 方法在不同类型的编辑任务（物体插入、属性修改、风格迁移等）上都表现稳定

## 亮点与洞察

- **梯度分析驱动的方法设计**：与其盲目修改损失函数或网络结构，作者通过细致分析失败案例的梯度特性找到了问题根源，然后用两个极其简洁的操作解决了问题。这种"诊断→修复"的研究范式值得学习
- **即插即用的改进**：两个修改模块可以直接应用于任何基于分数蒸馏的方法，不需要重新训练，通用性强
- **注意力图作为空间引导信号**：利用扩散模型自身的交叉注意力图来定位编辑区域，这个思路可以迁移到其他需要空间控制的扩散模型应用中

## 局限与展望

- 依赖交叉注意力图的质量，当 prompt 较复杂或注意力分散时，空间正则化的效果可能不理想
- 主要在分数蒸馏框架下验证，未探索与其他编辑范式（如 DDIM 反转+引导采样）的结合
- 编辑速度受限于分数蒸馏的迭代优化过程，实时应用仍有挑战
- 对多物体同时编辑的处理能力有待进一步验证

## 相关工作与启发

- **vs DDS（Delta Denoising Score）**: DDS 直接使用原始分数差作为梯度，没有空间约束和幅值归一化，导致在复杂编辑中不稳定。LUSD 的两个修改直接解决了 DDS 的核心缺陷
- **vs PDS（Posterior Distillation Sampling）**: PDS 通过后验估计来改善分数蒸馏质量，但仍受梯度空间分布不均影响。LUSD 的空间正则化与 PDS 可以互补
- **vs Prompt-to-Prompt / Null-text Inversion**: 这些方法通过修改注意力图或优化 null-text embedding 来控制编辑，与 LUSD 的思路不同但出发点相似——都在利用注意力机制进行编辑控制

## 评分

- 新颖性: ⭐⭐⭐ 核心贡献是两个简单的梯度处理技巧，idea 虽有效但创新程度有限
- 实验充分度: ⭐⭐⭐⭐ 包含自动指标和用户研究，对比方法全面，消融完整
- 写作质量: ⭐⭐⭐⭐ 问题分析清晰，动机推导逻辑严密
- 价值: ⭐⭐⭐⭐ 对分数蒸馏编辑方法的即插即用改进，实用价值较高

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] ALE: Attribute-Leakage-free Editing for Text-based Image Editing](ale_attribute_leakage_free_editing.md)
- [\[ICCV 2025\] InfiniDreamer: Arbitrarily Long Human Motion Generation via Segment Score Distillation](infinidreamer_arbitrarily_long_human_motion_generation_via_segment_score_distill.md)
- [\[ECCV 2024\] ScaleDreamer: Scalable Text-to-3D Synthesis with Asynchronous Score Distillation](../../ECCV2024/image_generation/scaledreamer_scalable_text-to-3d_synthesis_with_asynchronous_score_distillation.md)
- [\[NeurIPS 2025\] Distilled Decoding 2: One-step Sampling of Image Auto-regressive Models with Conditional Score Distillation](../../NeurIPS2025/image_generation/distilled_decoding_2_onestep_sampling_of_image_autoregressiv.md)
- [\[ICCV 2025\] ScoreHOI: Physically Plausible Reconstruction of Human-Object Interaction via Score-Guided Diffusion](scorehoi_physically_plausible_reconstruction_of_human-object_interaction_via_sco.md)

</div>

<!-- RELATED:END -->
