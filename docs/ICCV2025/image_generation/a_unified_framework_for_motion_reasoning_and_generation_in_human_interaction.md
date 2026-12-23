---
title: >-
  [论文解读] A Unified Framework for Motion Reasoning and Generation in Human Interaction
description: >-
  [ICCV 2025][图像生成][人体交互动作] 提出 MoLaM，一个统一的交互式动作-语言模型，通过三阶段训练和新构建的 Inter-MT² 数据集（82.7K 多轮指令），首次在单一框架内同时实现双人交互动作的理解、生成、编辑和推理。 现有的动作-语言模型存在三个核心局限性，这驱动了本文的研究： 为什么需要统一框架？…
tags:
  - "ICCV 2025"
  - "图像生成"
  - "人体交互动作"
  - "动作-语言模型"
  - "多轮对话"
  - "指令微调"
  - "动作推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/image_generation/a_unified_framework_for_motion_reasoning_and_generation_in_human_interaction/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/image_generation/a_unified_framework_for_motion_reasoning_and_generation_in_human_interaction/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Unified Framework for Motion Reasoning and Generation in Human Interaction

**会议**: ICCV 2025  
**代码**: [https://molam-motion-language.github.io/](https://molam-motion-language.github.io/)  
**领域**: 图像生成  
**关键词**: 人体交互动作, 动作-语言模型, 多轮对话, 指令微调, 动作推理  
**网页版**: [https://papernotes.org/ICCV2025/image_generation/a_unified_framework_for_motion_reasoning_and_generation_in_human_interaction/](https://papernotes.org/ICCV2025/image_generation/a_unified_framework_for_motion_reasoning_and_generation_in_human_interaction/)  

## 一句话总结

提出 MoLaM，一个统一的交互式动作-语言模型，通过三阶段训练和新构建的 Inter-MT² 数据集（82.7K 多轮指令），首次在单一框架内同时实现双人交互动作的理解、生成、编辑和推理。

## 研究背景与动机

现有的动作-语言模型存在三个核心局限性，这驱动了本文的研究：

**为什么需要统一框架？** 现有方法（如 MotionGPT、TM2T）大多聚焦于单向任务（text-to-motion 或 motion-to-text），并且只处理**单人**动作。在实际应用中（如 VR 社交、机器人交互），双人甚至多人之间的协调运动才是核心需求。两阶段方法（先将动作转文本，再用 LLM 推理）会导致**误差累积**和**解释歧义**——一段动作可能有多种合理解读，单一的文本描述无法完整捕捉。

**为什么需要新数据集？** 现有双人交互动作数据集（InterHuman、Inter-X）虽然提供了文本描述，但缺乏多轮对话格式的指令数据。没有这种数据，模型就无法学习在对话上下文中动态调整动作生成和理解行为。

**为什么现有 tokenizer 不够？** 双人交互动作本质上是两个耦合的运动序列，需要同时编码两人的关节位置、速度和旋转信息。现有的 VQ-based tokenizer 难以精确捕捉双人之间的相对关节位置关系。

## 方法详解

### 整体框架

MoLaM 由三个核心组件构成：

1. **动作分词器（Motion Tokenizer）**：基于 RQ-VAE，将双人交互动作序列编码为离散的动作 token
2. **大语言模型（LLM）**：以 LLaMA-3.1-8B 为基座，统一处理文本和动作两种模态
3. **动作解码器（Motion Decoder）**：将生成的动作 token 还原为连续的动作序列

关键设计理念是**统一词表**：动作 token 和文本 token 共享同一个词表，使 LLM 能够以自回归方式同时生成文本和动作。

### 关键设计

#### 交互动作表示

每个时间步 i 的动作表示为 $m_i = [j^p_g, j^v_g, j^r, c_f]$，包含：
- 全局关节位置 $j^p_g \in \mathbb{R}^{3N_j}$
- 全局关节速度 $j^v_g \in \mathbb{R}^{3N_j}$
- 局部旋转的 6D 表示 $j^r \in \mathbb{R}^{6N_j}$
- 二元地面接触特征 $c_f \in \mathbb{R}^4$

**为什么用 RQ-VAE 而非标准 VQ-VAE？** RQ-VAE（Residual Quantization VAE）通过多层残差量化来减少量化信息损失。编码器通过 2D 卷积沿时间轴处理动作对 $\{m_a, m_b\}$，输出潜在向量 $\{z^{1:L}_a, z^{1:L}_b\}$（$L = M/l$），每个向量量化为 D 个有序离散编码 $RQ(z_i; C, D) = (k^i_1, \cdots, k^i_D) \in [K]^D$。

#### Inter-MT² 数据集构建

数据集包含 82.7K 多轮会话和 153K 交互动作样本，覆盖三类指令场景：
- **动作编辑**（41.7%）：修改动作的情感或关系动态
- **动作推理**（16.7%）：推断动作前因后果
- **故事生成**（41.7%）：围绕动作创建叙事

数据生成流程：
1. 以 Inter-X 和 InterHuman 的动作-文本对为基础
2. 使用 GPT-4o 根据动作标签生成多轮指令
3. 使用 InterGEN 合成与新指令匹配的交互动作
4. 混合真实动作（56K）和合成动作（96K）

### 损失函数 / 训练策略

三阶段训练策略是 MoLaM 成功的核心：

**阶段一：动作分词器训练。** 训练 RQ-VAE 的编码器、解码器和量化器，最小化重建损失、codebook 对齐损失和 commitment loss。训练完成后冻结参数。

**阶段二：跨模态预训练。** 在 Inter-X、InterHuman 及部分单人数据集（Motion-X）上持续预训练 LLM，使用 LoRA 适配器，训练目标为 next-token prediction：$L = -\log \sum_T p_\theta(y_i | y_{<i})$。单人数据提供语言描述动作的先验知识。

**阶段三：Inter-MT² 指令微调。** 在多轮交互格式的 Inter-MT² 数据上进行指令微调，使模型能处理复杂、多轮的交互场景。

## 实验关键数据

### 主实验

**动作推理任务（Table 2）：**

| 方法 | 逻辑一致性↑ | 内容对齐↑ | 自然度↑ | METEOR | MAUVE |
|------|------------|----------|--------|--------|-------|
| TM2T + LLaMA-3.1 | 3.852 | 3.050 | 6.348 | 0.226 | 0.009 |
| TM2T + GPT-4o | 4.266 | 3.455 | 6.790 | 0.227 | 0.019 |
| MotionGPT* | 1.855 | 1.303 | 3.574 | 0.096 | 0.005 |
| MotionGPT*_I | 3.690 | 3.160 | 5.291 | 0.218 | 0.417 |
| MoLaM w/o Inter-MT² | 2.770 | 2.141 | 4.968 | 0.145 | 0.004 |
| **MoLaM (Ours)** | **5.252** | **4.511** | **6.981** | **0.260** | **0.794** |

MoLaM 在逻辑一致性上超过最佳两阶段方法 1.9+ 分，MAUVE 更是从 0.019 飙升到 0.794。

**传统动作任务（Table 4）：**

| 方法 | M2T R-Top3↑ | T2M R-Top3↑ | T2M FID↓ | Reaction MPJPE↓ | Reaction FID↓ |
|------|-------------|-------------|----------|----------------|---------------|
| InterGEN | - | 0.645 | 0.078 | - | - |
| MoMask* | - | 0.612 | 0.066 | 1.602 | 0.112 |
| MotionGPT*_I | 0.503 | 0.331 | 0.118 | 1.436 | 0.380 |
| MoLaM w/o Inter-MT² | 0.894 | 0.561 | 0.082 | 0.984 | 0.031 |
| **MoLaM** | **0.901** | **0.568** | **0.059** | **0.691** | **0.019** |

### 消融实验

**动作编辑任务消融（Table 3）：**

| 方法 | FID↓ | MPJPE↓ |
|------|------|--------|
| TM2T + InterGEN | 0.110 | 0.811 |
| MotionGPT* | 0.251 | 4.002 |
| MotionGPT*_I | 0.161 | 3.982 |
| MoLaM w/o Inter-MT² | 0.080 | 0.908 |
| **MoLaM** | **0.064** | **0.758** |

用户研究（30 名参与者）通过 MANOVA 分析证实：MoLaM 在内容相似度（p=0.010）、指令对齐（p=0.001）上显著优于无 Inter-MT² 版本。

### 关键发现

1. **统一架构 > 两阶段方法**：避免了误差累积和解释歧义
2. **Inter-MT² 数据集至关重要**：移除后所有指标显著下降
3. **RQ-VAE > VQ tokenizer**：MotionGPT 的 VQ tokenizer 难以捕捉双人精确相对位置
4. **可扩展至多人**：通过增量生成，MoLaM 可扩展到三人以上的交互动作

## 亮点与洞察

- **数据飞轮思维**：利用 GPT-4o + InterGEN 构建大规模合成数据集，解决了多轮交互动作数据稀缺的问题
- **统一词表的优雅设计**：动作和文本共享词表，避免了跨模态桥接的复杂性
- **三阶段训练的递进逻辑**：tokenizer → 模态对齐 → 指令微调，每一步都有明确目标
- **多人扩展的可能性**：框架对人数不敏感，理论上可扩展到群体场景

## 局限与展望

- 合成动作质量受限于 InterGEN 的生成能力，存在 top-3 检索精度差距（0.701 vs 真实数据 0.870）
- 仅支持 SMPL-X 关节表示，不包含面部表情和手部细节
- 用户研究规模较小（30 人），可能不足以充分验证主观评价的稳健性
- 多人扩展需要增量生成，缺乏真正的多人联合建模

## 相关工作与启发

与 MotionChain（多轮单人动作对话）相比，MoLaM 扩展到了双人交互场景。区别于 Wu et al. 的交互动作工作，MoLaM 增加了多轮对话和复杂推理能力。这一工作启发我们：**大规模合成指令数据 + 统一多模态架构** 可能是解决数据稀缺领域的通用范式。

## 评分
- 新颖性: ⭐⭐⭐⭐
- 实验充分度: ⭐⭐⭐⭐
- 写作质量: ⭐⭐⭐⭐
- 价值: ⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] InfiniDreamer: Arbitrarily Long Human Motion Generation via Segment Score Distillation](infinidreamer_arbitrarily_long_human_motion_generation_via_segment_score_distill.md)
- [\[ICCV 2025\] PINO: Person-Interaction Noise Optimization for Long-Duration and Customizable Motion Generation of Arbitrary-Sized Groups](pino_person-interaction_noise_optimization_for_long-duration_and_customizable_mo.md)
- [\[ICCV 2025\] ScoreHOI: Physically Plausible Reconstruction of Human-Object Interaction via Score-Guided Diffusion](scorehoi_physically_plausible_reconstruction_of_human-object_interaction_via_sco.md)
- [\[ACL 2025\] A Unified Agentic Framework for Evaluating Conditional Image Generation](../../ACL2025/image_generation/a_unified_agentic_framework_for_evaluating_conditional_image_generation.md)
- [\[CVPR 2025\] Move-in-2D: 2D-Conditioned Human Motion Generation](../../CVPR2025/image_generation/move-in-2d_2d-conditioned_human_motion_generation.md)

</div>

<!-- RELATED:END -->
