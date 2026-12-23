---
title: >-
  [论文解读] A Practical Guide for Incorporating Symmetry in Diffusion Policy
description: >-
  [NeurIPS 2025][预训练][扩散模型] 本文提出了一套将对称性融入扩散策略的实用指南——通过不变性表征（相对轨迹动作 + 手眼感知）、等变视觉编码器和 Frame Averaging 三种简单方法，在 MimicGen 12 个任务上达到了接近甚至超越完全等变扩散策略的性能，同时实现复杂度大幅降低。
tags:
  - "NeurIPS 2025"
  - "预训练"
  - "扩散模型"
  - "等变性"
  - "SE(3)不变性"
  - "Frame Averaging"
  - "机器人操作"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_pretraining/a_practical_guide_for_incorporating_symmetry_in_diffusion_policy/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_pretraining/a_practical_guide_for_incorporating_symmetry_in_diffusion_policy/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Practical Guide for Incorporating Symmetry in Diffusion Policy

**会议**: NeurIPS 2025  
**arXiv**: [2505.13431](https://arxiv.org/abs/2505.13431)  
**代码**: [https://sym-in-dp.github.io](https://sym-in-dp.github.io) (项目页)  
**领域**: 扩散模型 / 机器人策略学习  
**关键词**: Diffusion Policy, 等变性, SE(3)不变性, Frame Averaging, 机器人操作  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_pretraining/a_practical_guide_for_incorporating_symmetry_in_diffusion_policy/](https://papernotes.org/NeurIPS2025/llm_pretraining/a_practical_guide_for_incorporating_symmetry_in_diffusion_policy/)  

## 一句话总结
本文提出了一套将对称性融入扩散策略的实用指南——通过不变性表征（相对轨迹动作 + 手眼感知）、等变视觉编码器和 Frame Averaging 三种简单方法，在 MimicGen 12 个任务上达到了接近甚至超越完全等变扩散策略的性能，同时实现复杂度大幅降低。

## 研究背景与动机

**领域现状**：等变神经网络在机器人策略学习中展示了样本效率和泛化能力的优势，但实际应用受限于实现复杂度。每种策略框架（Q-learning、actor-critic、diffusion）都需要定制的等变设计。

**现有痛点**：完全等变扩散策略（如 EquiDiff）需要专用等变层和复杂数学推导，且不兼容预训练编码器。这导致研究者在"利用对称性"和"保持实现简单"之间难以抉择。

**核心矛盾**：对称性带来的性能提升 vs 等变架构设计的高门槛，两者看似不可兼得。

**本文目标** 能否用简单、模块化的方式将对称性引入标准 Diffusion Policy，避免端到端等变设计？

**切入角度**：作者观察到对称性可以在表征层面（动作表示 + 感知）而非网络架构层面引入，从而大幅简化实现。

**核心 idea**：将对称性分解为不变表征 + 等变编码器两个独立模块，免去端到端等变设计的复杂性。

## 方法详解

### 整体框架
输入为手眼相机（eye-in-hand）的单张 RGB 图像和机器人状态，输出为未来 16 步的相对轨迹动作。框架包含三个可组合的模块：(1) 不变表征——使用相对轨迹动作替代绝对轨迹；(2) 等变视觉编码器——替换标准 CNN 为等变 CNN 或使用 Frame Averaging；(3) 标准 Diffusion Policy 扩散头——无需修改。

### 关键设计

1. **动作表征的对称性分析**:

    - 功能：系统分析三种动作表征（绝对/相对/增量轨迹）的对称性质
    - 核心思路：绝对轨迹 $a = \{A_t, A_{t+1}, ...\}$ 在全局 SE(3) 变换下是等变的（$g \cdot a = \{gA_t, ...\}$），而相对轨迹 $a^r = \{A_t^r, ...\}$（各步相对于当前 gripper 坐标系）是不变的（$g \cdot a^r = a^r$），因为相对位姿作为右乘因子不受全局变换影响
    - 设计动机：不变的动作表征使得学习函数空间更小，训练更容易。简单地将动作从绝对改为相对就能获得 5-7% 的性能提升

2. **SE(3) 不变策略学习（手眼感知 + 相对轨迹）**:

    - 功能：证明手眼相机 + 相对轨迹动作组合天然具有 SE(3) 不变性
    - 核心思路：手眼相机图像在全局 SE(3) 变换下不变（$g \cdot I_t = I_t$），相对轨迹也不变，因此学习函数 $\bar{\pi}: o \mapsto a^r$ 是不变的。重建绝对轨迹时 $A_{t+i} = T_t A_{t+i}^r$，整个策略 $\pi(g \cdot o) = g \cdot \pi(o)$ 自动等变
    - 设计动机：无需任何等变网络层就获得了 SE(3) 等变性，极大简化实现。实验中比原始 Diffusion Policy 提升 4.7%

3. **等变视觉编码器 + Frame Averaging**:

    - 功能：在标准扩散策略中替换 CNN 编码器为等变编码器，或用 Frame Averaging 将预训练编码器等变化
    - 核心思路：Frame Averaging 将任意函数 $\Phi$ 通过群平均转化为等变函数：$\Psi(x) = \frac{1}{|G|} \sum_{g \in G} \rho_y(g) \Phi(\rho_x(g)^{-1} x)$。使用 $C_8$ 群（8 个离散旋转），对 8 个旋转版本的输入分别过预训练 ResNet-18，再按正则表示加权平均
    - 设计动机：等变编码器提取旋转感知特征（提升 9.1%），但从头训练；Frame Averaging 则兼得预训练权重的强大表征和等变性，是最佳实践方案

### 损失函数 / 训练策略
- 标准 DDPM 训练损失 $\mathcal{L} = \|\varepsilon_\theta(o, a + \varepsilon^k, k) - \varepsilon^k\|^2$
- 使用 AdamW 优化器（lr=$10^{-4}$, wd=$10^{-6}$），余弦学习率调度 + 500 步 warmup
- 训练 600 epochs，每 10 个周期评估一次（60 次评估），报告最佳平均成功率
- 增量轨迹虽理论上也不变，但实验表现差——假设因为增量表征的信息量对扩散去噪过程不充分

## 实验关键数据

### 主实验
MimicGen 12 个机器人操作任务，100 个专家演示训练，50 次 rollout 评估。

| 方法 | 平均成功率 | 输入 | 架构复杂度 |
|------|-----------|------|-----------|
| Pretrain + FA (本文最佳) | 61.4% | 单 RGB 手眼 | 低 |
| EquiDiff (Vo) | 63.9% | 4×RGBD | 高 |
| EquiDiff (Im) | 53.7% | In-Hand+Ext | 高 |
| Equi Enc (本文) | 55.8% | 单 RGB 手眼 | 中 |
| CNN Enc (基线) | 46.7% | 单 RGB 手眼 | 低 |
| 原始 Diffusion Policy | 42.0% | In-Hand+Ext | 低 |

### 消融实验

| 配置 | 平均成功率 | 说明 |
|------|-----------|------|
| 相对轨迹 + 手眼 | 46.7% | 仅不变表征，CNN 编码器 |
| 绝对轨迹 + 手眼 | 40.8% | 无不变性 |
| 增量轨迹 + 手眼 | 37.9% | 理论不变但信息量差 |
| Equi Enc vs CNN Enc | +9.1% | 等变编码器的贡献 |
| Pretrain+FA vs Pretrain | +4.1% | Frame Averaging 的贡献 |

### 关键发现
- **相对轨迹稳定优于绝对轨迹**：12 个任务中 10 个提升，平均 +5.9%（手眼）/ +7.4%（手眼+外部），仅需改变坐标系即可
- **等变编码器贡献最大**：从 CNN 切换到等变编码器带来 9.1% 提升，说明对称感知特征比不变表征更关键
- **增量轨迹不如预期**：虽然理论上和相对轨迹一样不变，但性能差 8.8%，因为速度式表征缺乏时序结构信息
- **仅用单目 RGB 手眼即逼近 4×RGBD 的 EquiDiff**：Pretrain+FA 仅差 2.5%，实用性远超后者
- **手眼的失败模式是遮挡和视野不足**：Coffee Preparation 等长时序任务中手眼视角信息不足导致性能下降

## 亮点与洞察
- **坐标系选择即是对称性**：简单地将动作从世界坐标系改为 gripper 坐标系就能获 5-7% 提升，这个 insight 通用于所有策略学习方法，几乎零成本
- **Frame Averaging 桥接预训练与等变性**：这是首次将 FA 用于机器人扩散策略，让预训练 ResNet 在推理时自动等变，可直接迁移到任何使用预训练编码器的策略框架
- **模块化 > 端到端等变**：分别在表征层和编码器层引入对称性，避免了等变扩散去噪网络的复杂设计。这种"分而治之"的思路可迁移到 ACT、VLA 等其他策略框架

## 局限与展望
- **手眼视野限制**：单目 RGB 在遮挡和长时序任务中信息不足，作者建议用鱼眼相机或时序记忆机制
- **仅在仿真验证**：未在真实机器人上测试，UMI 系统是潜在的部署平台
- **计算开销**：Frame Averaging 需对 8 个旋转分别前传，GPU 时间约为原始 DP 的 2 倍（但快于 EquiDiff）
- **增量轨迹未被完全利用**：理论上不变但性能差，可能需要更好的序列结构设计
- **未探索连续群**：仅用离散 $C_8$，连续 SO(2) 等变是否更好？

## 相关工作与启发
- **vs EquiDiff [wang2024equivariant]**: EquiDiff 端到端等变设计复杂度高，需 4×RGBD + 体素化，本文仅用单 RGB 手眼 + 模块化对称性即达到接近性能，实用性显著更强
- **vs Diffusion Policy [chi2023diffusion]**: 原始 DP 无对称性考虑，本文在其基础上仅改动作表征 + 编码器即获 19.4% 平均提升
- **vs EquiBot [yang2024equibot]**: 同为等变扩散策略，但 EquiBot 需要端到端 SE(3) 等变设计，本文方法更模块化

## 评分
- 新颖性: ⭐⭐⭐⭐ 不是全新的技术，但系统表征分析 + Frame Averaging 用于 DP 是新组合
- 实验充分度: ⭐⭐⭐⭐⭐ 12 个任务、多种消融、3 种方法对比、3 种动作表征 × 2 种观测，非常彻底
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰，实验组织系统，图表直观
- 价值: ⭐⭐⭐⭐ 对机器人策略学习领域非常实用，提供了低成本引入对称性的最佳实践指南

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Composition and Alignment of Diffusion Models using Constrained Learning](composition_and_alignment_of_diffusion_models_using_constrai.md)
- [\[ACL 2025\] Incorporating Domain Knowledge into Materials Tokenization](../../ACL2025/llm_pretraining/incorporating_domain_knowledge_into_materials_tokenization.md)
- [\[NeurIPS 2025\] Next Semantic Scale Prediction via Hierarchical Diffusion Language Models](next_semantic_scale_prediction_via_hierarchical_diffusion_language_models.md)
- [\[NeurIPS 2025\] Deep Compositional Phase Diffusion for Long Motion Sequence Generation](deep_compositional_phase_diffusion_for_long_motion_sequence_generation.md)
- [\[ACL 2025\] An Effective Incorporating Heterogeneous Knowledge Curriculum Learning for Sequence Labeling](../../ACL2025/llm_pretraining/dual_stage_curriculum_learning_sequence_labeling.md)

</div>

<!-- RELATED:END -->
