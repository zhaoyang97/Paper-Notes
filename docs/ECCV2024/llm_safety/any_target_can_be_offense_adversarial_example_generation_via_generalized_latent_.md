---
title: >-
  [论文解读] Any Target Can Be Offense: Adversarial Example Generation via Generalized Latent Infection
description: >-
  [ECCV 2024][安全][adversarial attack] 提出 GAKer，首个可泛化到未知目标类别的定向对抗攻击生成器，通过在 UNet 中间层注入目标特征（latent infection）+ 余弦距离损失替代交叉熵实现类别无关训练，在未知类上的攻击成功率比 HGN 高 14.13%。
tags:
  - "ECCV 2024"
  - "安全"
  - "adversarial attack"
  - "Targeted Attack"
  - "Generalization"
  - "Unknown Classes"
  - "Feature Infection"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/llm_safety/any_target_can_be_offense_adversarial_example_generation_via_generalized_latent_/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/llm_safety/any_target_can_be_offense_adversarial_example_generation_via_generalized_latent_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Any Target Can Be Offense: Adversarial Example Generation via Generalized Latent Infection

**会议**: ECCV 2024  
**arXiv**: [2407.12292](https://arxiv.org/abs/2407.12292)  
**代码**: [https://github.com/VL-Group/GAKer](https://github.com/VL-Group/GAKer)  
**领域**: 安全  
**关键词**: adversarial attack, Targeted Attack, Generalization, Unknown Classes, Feature Infection  
**网页版**: [https://papernotes.org/ECCV2024/llm_safety/any_target_can_be_offense_adversarial_example_generation_via_generalized_latent_/](https://papernotes.org/ECCV2024/llm_safety/any_target_can_be_offense_adversarial_example_generation_via_generalized_latent_/)  

## 一句话总结
提出 GAKer，首个可泛化到未知目标类别的定向对抗攻击生成器，通过在 UNet 中间层注入目标特征（latent infection）+ 余弦距离损失替代交叉熵实现类别无关训练，在未知类上的攻击成功率比 HGN 高 14.13%。

## 研究背景与动机
**领域现状**：定向对抗攻击（targeted adversarial attack）目的是让分类器将输入误分类为指定目标类别。现有生成器方法（MAN、HGN、ESMA）能高效生成对抗样本，但只能攻击训练时见过的类别。

**现有痛点**：
   - 生成器方法记忆了特定类别的特征，而非学到可迁移的攻击原理
   - 训练类别数增多时攻击成功率下降
   - 面对新出现的类别需要重新训练，实际应用受限

**核心矛盾**：想要一个"一次训练、攻击任意类别"的生成器，但现有方法将攻击绑定在固定的类别标签空间上

**本文目标** 如何训练一个类别无关的对抗攻击生成器，使其能泛化到从未见过的目标类别？

**切入角度**：将目标从"类别标签"替换为"视觉特征"——用目标图像的特征而非类别 ID 引导攻击，用余弦距离替代交叉熵损失

**核心 idea**：训练时用余弦距离拉近对抗样本和目标图像的特征（类别无关），在 UNet 生成器中通过 Feature Transform Module 将目标特征注入中间层

## 方法详解

### 整体框架
GAKer 包含冻结的特征提取器 $\mathcal{F}_\psi$ 和 UNet 生成器 $\mathcal{G}_\theta$。输入源图像和目标图像，生成器在每个 ResBlock 中接收目标特征注入，输出扰动 $\delta$（$\ell_\infty \leq 16$）。

### 关键设计

1. **Latent Infection 机制**:

    - 功能：将目标图像的特征注入到 UNet 生成器的中间表示中
    - 核心思路：Feature Transform Module (FTM, Linear-GELU-Linear) 增强目标特征 → Dimension Matching Module (DMM, Linear-GELU) 对齐维度 → 注入每个 ResBlock
    - 设计动机：中间层特征融合比简单拼接输入能更好地引导攻击方向，让生成器学到"如何向目标特征空间移动"而非"如何生成特定类别"

2. **类别无关的损失函数**:

    - 功能：用余弦距离替代交叉熵损失
    - 核心思路：$\mathcal{L} = D_{cos}(\mathcal{F}(\mathcal{G}(x_s, x_t)), \mathcal{F}(x_t)) + 0.5 \cdot D_{cos}(\mathcal{F}(\delta), \mathcal{F}(x_t))$
    - 设计动机：交叉熵需要类别标签（限于已知类），余弦距离只比较特征方向（类别无关）。第二项鼓励扰动本身也携带目标特征

3. **Known Class Selection Strategy**:

    - 功能：智能选择训练用的 200 个已知类
    - 核心思路：贪心算法选择特征空间中差异最大的类，确保覆盖特征空间
    - 设计动机：类别选择对未知类攻击泛化有显著影响——随机选 vs 贪心选差 16.52%

### 损失函数 / 训练策略
- 只用 200 个 ImageNet 类训练（每类 325 张高质量图片）
- 扰动约束 $\ell_\infty \leq 16/255$
- $\alpha = 0.5$ 平衡两个余弦距离项

## 实验关键数据

### 未知类攻击成功率（Res-50 代理模型）

| 方法 | Res-50* | Res-152 | VGG-19 | Dense-121 | Inc-v3 | ViT | Avg |
|------|---------|---------|--------|-----------|--------|-----|-----|
| HGN | 0.05 | 0.14 | 0.15 | 0.06 | 0.04 | 0.05 | 0.08 |
| **GAKer** | **41.69** | **23.05** | **26.02** | **23.80** | **5.85** | **1.44** | **16.40** |

### 已知类攻击成功率

| 方法 | Res-50* | Res-152 | VGG-19 | Dense-121 | Avg |
|------|---------|---------|--------|-----------|-----|
| ESMA | 95.60 | 83.22 | 81.98 | 82.54 | 61.37 |
| **GAKer** | **96.61** | **83.36** | **82.20** | **81.95** | **58.71** |

### 攻击大模型（VLM，未知类）

| 方法 | Qwen-VL | LLaVA |
|------|---------|-------|
| HGN | 12.50% | 13.85% |
| **GAKer** | **52.60%** | **56.45%** |

### 消融实验

| 消融维度 | 最优设置 | 关键发现 |
|---------|---------|---------|
| 训练类数 N | 200 | N=200 和 N=500 效果相近，N=200 训练更快 |
| 类别选择 | 贪心 vs 随机 | 贪心选择比随机 +16.52% |
| 样本数 M | 325/类 | M=325 最优，M=650 掉点 |
| α | 0.5 | 平衡最优 |

### 关键发现
- **未知类泛化的核心贡献**：HGN 在未知类上几乎完全失效（0.08%），GAKer 达到 16.40%——百倍提升
- **已知类不掉点**：在已知类上与 ESMA 持平（58.71% vs 61.37%），说明泛化不以牺牲已知类为代价
- **对 VLM 也有效**：Qwen-VL/LLaVA 上未知类攻击成功率 >50%，说明对多模态模型也有威胁
- **类别选择非常关键**：贪心选择覆盖特征空间 vs 随机选择相差 16.52%

## 亮点与洞察
- **从"标签空间"到"特征空间"的范式转换**：将定向攻击的目标从离散类别标签转向连续特征空间，是实现泛化的关键。这个思路对其他需要泛化的生成任务也有启发
- **Latent infection 机制**：在 UNet 每个 ResBlock 注入目标特征，类似 ControlNet 的条件注入但用于对抗攻击——简洁有效
- **只需 200 类训练即可攻击任意类**：极大降低了对抗攻击的部署成本和威胁评估的难度

## 局限与展望
- **已知/未知类差距仍大**：未知类 16.40% vs 已知类 58.71%，差距约 42%——说明特征空间的泛化仍不完美
- **跨架构迁移性有限**：对 ViT 的攻击成功率仅 1.44%（从 CNN 代理），说明 CNN→Transformer 的迁移仍是挑战
- **未知类内差异大**：不同未知类的攻击难度差异很大，缺乏对"什么类容易/难攻击"的分析
- **安全伦理考量**：论文讨论了这是用于安全评估，但工具的双刃剑性质需要关注

## 相关工作与启发
- **vs HGN**: HGN 用类别标签做监督，完全无法泛化到未知类。GAKer 用特征距离监督，实现了泛化
- **vs ESMA**: ESMA 在已知类上更强（61.37% vs 58.71%），但同样无法泛化到未知类
- **vs TTP**: TTP 需要为每个新类别重新训练，训练成本是 GAKer 的 100 倍

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个未知类定向攻击生成器，feature infection 思路新颖
- 实验充分度: ⭐⭐⭐⭐⭐ CNN/ViT/VLM/防御模型全面评估，详细消融
- 写作质量: ⭐⭐⭐⭐ 结构清晰，消融详细，但符号有些冗余
- 价值: ⭐⭐⭐⭐ 对 AI 安全评估有重要意义，揭示了模型的广泛脆弱性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Your Classifier Can Do More: Towards Balancing the Gaps in Classification, Robustness, and Generation](../../CVPR2026/llm_safety/your_classifier_can_do_more_towards_balancing_the.md)
- [\[AAAI 2026\] Rethinking Target Label Conditioning in Adversarial Attacks: A 2D Tensor-Guided Generative Approach](../../AAAI2026/llm_safety/rethinking_target_label_conditioning_in_adversarial_attacks_a_2d_tensor-guided_g.md)
- [\[ECCV 2024\] CLIP-Guided Generative Networks for Transferable Targeted Adversarial Attacks](clip-guided_generative_networks_for_transferable_targeted_adversarial_attacks.md)
- [\[ICML 2026\] One Model to Translate Them All: Universal Any-to-Any Translation for Heterogeneous Collaborative Perception](../../ICML2026/llm_safety/one_model_to_translate_them_all_universal_any-to-any_translation_for_heterogeneo.md)
- [\[ICML 2026\] Exposing Vulnerabilities in Explanation for Time Series Classifiers via Dual-Target Adversarial Attack](../../ICML2026/llm_safety/exposing_vulnerabilities_in_explanation_for_time_series_classifiers_via_dual-tar.md)

</div>

<!-- RELATED:END -->
