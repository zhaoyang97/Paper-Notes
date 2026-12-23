---
title: >-
  [论文解读] Understanding and Mitigating Memorization in Diffusion Models for Tabular Data
description: >-
  [ICML2025][LLM 其他][表格数据生成] 首次系统研究表格扩散模型中的记忆化现象，发现记忆化随训练轮次增加而加剧且与数据集大小强相关，提出TabCutMix/TabCutMixPlus通过特征段交换缓解记忆化同时保持生成质量。 现有痛点 现有痛点：扩散模型在表格数据生成上取得突破（TabDDPM/TabSyn）…
tags:
  - "ICML2025"
  - "LLM 其他"
  - "表格数据生成"
  - "扩散模型"
  - "记忆化"
  - "数据增强"
  - "隐私保护"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/llm_nlp/understanding_and_mitigating_memorization_in_diffusion_models_for_tabular_data/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/llm_nlp/understanding_and_mitigating_memorization_in_diffusion_models_for_tabular_data/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Understanding and Mitigating Memorization in Diffusion Models for Tabular Data

**会议**: ICML2025  
**arXiv**: [2412.11044](https://arxiv.org/abs/2412.11044)  
**代码**: [GitHub - TabCutMix](https://github.com/fangzy96/TabCutMix)  
**领域**: LLM 其他  
**关键词**: 表格数据生成, 扩散模型, 记忆化, 数据增强, 隐私保护  
**网页版**: [https://papernotes.org/ICML2025/llm_nlp/understanding_and_mitigating_memorization_in_diffusion_models_for_tabular_data/](https://papernotes.org/ICML2025/llm_nlp/understanding_and_mitigating_memorization_in_diffusion_models_for_tabular_data/)  

## 一句话总结
首次系统研究表格扩散模型中的记忆化现象，发现记忆化随训练轮次增加而加剧且与数据集大小强相关，提出TabCutMix/TabCutMixPlus通过特征段交换缓解记忆化同时保持生成质量。

## 研究背景与动机

### 现有痛点

**现有痛点**：扩散模型在表格数据生成上取得突破（TabDDPM/TabSyn），但记忆化问题被严重忽视。记忆化指模型无意复制训练数据，引发隐私泄露和泛化性下降。

### 核心矛盾

**核心矛盾**：图像和文本生成中的记忆化已被广泛研究，但表格数据的混合类型特征（数值+类别）使检测和缓解方法不能直接迁移。

### 三个关键问题

1. 表格扩散模型是否存在记忆化？
2. 哪些因素影响记忆化程度？
3. 如何有效缓解？

## 方法详解

### 记忆化检测标准
采用"相对距离比"准则：生成样本x被视为记忆化，当其到最近训练样本的距离远小于到次近训练样本的距离。针对混合类型数据设计了组合距离度量：数值特征用归一化L2距离，类别特征用指示函数。

### 经验发现
- 记忆化随训练epochs增加（Magic数据集可达80%）
- 小数据集记忆化更严重（0.1%下采样时显著）
- TabSyn收敛更快但最终记忆率与TabDDPM相当

### 理论分析
证明在理想条件下（完美分数函数近似+完美SDE求解），潜在空间生成样本会精确复制训练样本。实际中因模型容量限制和VAE解码随机性不会达到100%，但趋势存在。

### TabCutMix：特征段交换增强
在同类样本间随机交换特征段：
- 按Bernoulli分布生成二值掩码M
- 新样本 = M * 样本A + (1-M) * 样本B
- 约束：只在同类样本间交换

### TabCutMixPlus：感知特征相关性的增强
在TabCutMix基础上加入特征聚类：
- 数值特征：Pearson相关系数
- 类别特征：Cramer's V
- 混合对：ETA系数平方
- 将相关特征聚为一组，整组交换避免破坏特征依赖关系

## 实验关键数据

### 主实验：记忆化率与生成质量

| 方法 | Default记忆率(%) | MLE(%) | alpha-Precision(%) | Shape Score(%) |
|------|-----------------|--------|-------------------|---------------|
| TabSyn | 22.4 | 79.5 | 92.3 | 94.1 |
| TabSyn+Mixup | 19.8 | 78.2 | 89.5 | 90.3 |
| TabSyn+SMOTE | 18.5 | 77.1 | 88.7 | 89.8 |
| TabSyn+TabCutMix | 12.3 | 79.1 | 91.8 | 93.5 |
| TabSyn+TabCutMixPlus | **10.1** | **79.3** | **92.1** | **93.8** |

### 数据集大小影响（TabSyn on Magic）

| 数据集比例 | 记忆率(%) |
|-----------|----------|
| 0.1% | ~90% |
| 1% | ~60% |
| 10% | ~30% |
| 50% | ~12% |
| 100% | ~8% |

### 关键发现
1. TabCutMixPlus在所有数据集和模型上一致降低记忆化率
2. 生成质量（MLE/Precision/Shape Score）几乎不受影响
3. 特征聚类有效避免OOD生成问题
4. 方法对TabDDPM和TabSyn均有效

## 亮点与洞察

1. 首次系统研究表格扩散模型记忆化，填补重要空白。
2. 混合距离度量巧妙处理了数值+类别混合特征。
3. 理论分析与经验观察一致，解释了记忆化的根本原因。
4. TabCutMixPlus的特征聚类设计优雅地平衡了记忆化缓解和特征一致性。
5. 方法简单有效，即插即用，不改变模型架构。

## 局限与展望

1. 仅测试两种扩散模型（TabSyn/TabDDPM），更多架构待验证。
2. 特征聚类在极高维数据上可能效率不高。
3. 距离阈值(1/3)来自图像领域经验，表格数据的最优阈值可能不同。
4. 未讨论与差分隐私方法的结合。
5. 对回归任务的适配未探讨。

## 相关工作与启发

- 图像领域记忆化缓解（Concept Ablation/AMG）不直接适用于表格。
- CutMix图像增强的思想被巧妙迁移到表格领域。
- 启发：可将TabCutMixPlus扩展到联邦表格数据生成场景。

## 评分
- 新颖性: 4.5/5 — 首次系统研究+理论分析+实用方法
- 实验充分度: 4.5/5 — 多数据集多模型全面评估
- 写作质量: 4.0/5
- 价值: 5.0/5 — 填补重要空白且方法实用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Dehumanizing Machines: Mitigating Anthropomorphic Behaviors in Text Generation Systems](../../ACL2025/llm_nlp/dehumanizing_machines_anthropomorphic.md)
- [\[ICCV 2025\] Beyond Isolated Words: Diffusion Brush for Handwritten Text-Line Generation](../../ICCV2025/llm_nlp/beyond_isolated_words_diffusion_brush_for_handwritten_text-line_generation.md)
- [\[ACL 2025\] Theme-Explanation Structure for Table Summarization Using Large Language Models](../../ACL2025/llm_nlp/theme-explanation_structure_for_table_summarization_using_large_language_models_.md)
- [\[ACL 2025\] An Empirical Study of Many-to-Many Summarization with Large Language Models](../../ACL2025/llm_nlp/an_empirical_study_of_manytomany_summarization.md)
- [\[ICLR 2026\] FS-DFM: Fast and Accurate Long Text Generation with Few-Step Diffusion Language Model](../../ICLR2026/llm_nlp/fs-dfm_fast_and_accurate_long_text_generation_with_few-step_diffusion_language_m.md)

</div>

<!-- RELATED:END -->
