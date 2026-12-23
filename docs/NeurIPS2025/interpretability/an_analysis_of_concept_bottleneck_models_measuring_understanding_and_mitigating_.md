---
title: >-
  [论文解读] An Analysis of Concept Bottleneck Models: Measuring, Understanding, and Mitigating the Impact of Noisy Annotations
description: >-
  [NeurIPS 2025][可解释性][概念瓶颈模型] 本文首次系统研究了标注噪声对概念瓶颈模型(CBM)的影响，发现约23%的"易感概念"驱动了大部分性能退化，并提出训练阶段使用SAM + 推理阶段基于不确定性干预的两阶段缓解策略来恢复模型鲁棒性。 领域现状：概念瓶颈模型(CBM)通过将预测分解为人类可理解的概念中间层实…
tags:
  - "NeurIPS 2025"
  - "可解释性"
  - "概念瓶颈模型"
  - "噪声标注"
  - "锐度感知最小化"
  - "不确定性干预"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/interpretability/an_analysis_of_concept_bottleneck_models_measuring_understanding_and_mitigating_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/interpretability/an_analysis_of_concept_bottleneck_models_measuring_understanding_and_mitigating_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# An Analysis of Concept Bottleneck Models: Measuring, Understanding, and Mitigating the Impact of Noisy Annotations

**会议**: NeurIPS 2025  
**arXiv**: [2505.16705](https://arxiv.org/abs/2505.16705)  
**代码**: 无  
**领域**: 可解释性  
**关键词**: 概念瓶颈模型, 噪声标注, 可解释性, 锐度感知最小化, 不确定性干预  
**网页版**: [https://papernotes.org/NeurIPS2025/interpretability/an_analysis_of_concept_bottleneck_models_measuring_understanding_and_mitigating_/](https://papernotes.org/NeurIPS2025/interpretability/an_analysis_of_concept_bottleneck_models_measuring_understanding_and_mitigating_/)  

## 一句话总结

本文首次系统研究了标注噪声对概念瓶颈模型(CBM)的影响，发现约23%的"易感概念"驱动了大部分性能退化，并提出训练阶段使用SAM + 推理阶段基于不确定性干预的两阶段缓解策略来恢复模型鲁棒性。

## 研究背景与动机

**领域现状**：概念瓶颈模型(CBM)通过将预测分解为人类可理解的概念中间层实现可解释性。模型先预测"尾巴形状""身体颜色"等属性概念，再基于这些概念进行最终分类，使得决策过程透明可追溯，且支持专家在推理时手动修改概念来纠正输出。

**现有痛点**：CBM高度依赖概念标注质量，但大规模标注不可避免地引入噪声——标注者的主观分歧、专业水平差异、粗心错误都会导致概念标签不正确。与端到端模型不同，噪声直接破坏了CBM赖以运作的概念瓶颈层，可能导致更严重的性能退化。然而这一问题此前几乎被完全忽视。

**核心矛盾**：CBM的核心优势（可解释性 + 人工干预）建立在概念标注准确的假设之上，而实际标注又不可避免地含噪。一旦标注有噪声，不仅预测准确率下降，可解释性和干预有效性也会同时受损——形成"越依赖透明性越脆弱"的悖论。

**本文目标** (1) 系统度量噪声对CBM三大核心能力的影响程度；(2) 理解噪声破坏的内在机制——为什么某些概念特别容易被影响；(3) 在训练和推理两个阶段提出有效的缓解策略。

**切入角度**：作者观察到噪声对不同概念的影响极不均匀——少数"易感概念"的精度下降远超平均水平，而这些概念恰好是对最终任务贡献最大的特征维度。这种非均匀性暗示了定向缓解的可能性。

**核心 idea**：找到噪声最敏感的概念子集，在训练时用SAM稳定它们，在推理时用熵排序靶向修正它们。

## 方法详解

### 整体框架

采用"度量-理解-缓解"的三步递进框架。输入是含噪概念标注的CBM训练数据；先通过控制实验全面测量噪声影响，然后分析概念级别的非均匀退化机制识别易感概念集，最后在训练和推理两个阶段分别施加缓解策略输出更鲁棒的CBM。

### 关键设计

1. **噪声影响的系统测量**:

    - 功能：从预测性能、可解释性、干预有效性三个维度量化噪声对CBM的破坏
    - 核心思路：对CUB和AwA2数据集，以概率γ独立翻转二值概念标签模拟噪声。分别测量任务准确率、概念对齐分数(CAS)、干预恢复曲线。CUB上10%噪声就导致16.6%的准确率下降，40%噪声使准确率从74.3%暴跌至4.0%
    - 设计动机：通过对比概念噪声vs目标噪声发现，概念噪声是性能下降的主因——线性目标预测器容量有限难以拟合目标噪声，而概念噪声直接破坏中间表示的语义结构

2. **易感概念集的发现与分析**:

    - 功能：识别出对噪声特别脆弱的少数关键概念
    - 核心思路：定义易感集为精度下降超过所有概念平均下降值的概念子集。实验发现约23%的概念属于易感集；在200个鸟类中189个的前5个最重要预测维度与易感概念完全重合。噪声使概念频率分布从不平衡趋于均匀，低频但信息量大的概念信噪比严重恶化
    - 设计动机："最重要也最脆弱"的交叉是CBM噪声崩溃的根本原因

3. **训练阶段缓解：锐度感知最小化(SAM)**:

    - 功能：使模型参数收敛到损失景观的平坦区域，提升噪声鲁棒性
    - 核心思路：SAM通过在扰动方向上的梯度更新确保参数处于平坦谷底。收益选择性地集中在易感概念（20%噪声下+3.85%，40%噪声下+4.07%），而非易感概念几乎不变。即使概念准确率仅提升0.6%（AwA2/40%），任务准确率却提升4.68%，说明修复关键概念有杠杆效应
    - 设计动机：平坦最小值对噪声扰动更鲁棒，SAM的正则化效应自然集中在最敏感的概念上

### 推理阶段缓解：不确定性引导干预

在推理时，用预测熵替代不可获取的真实易感性来排序概念，优先修正熵最高的概念。实验验证了熵与易感性在易感集内显著正相关。作者从理论上证明在合理假设下，基于不确定性的选择渐近等价于基于易感性的最优选择。这使得策略在没有干净标签的实际场景中完全可行。

## 实验关键数据

### 主实验

| 方法 | 指标 | γ=0.0 | γ=0.2 | γ=0.4 |
|------|------|-------|-------|-------|
| Base | 概念准确率(CUB) | 96.52 | 91.63 | 85.42 |
| SAM | 概念准确率(CUB) | 97.19(+0.67) | 92.54(+0.91) | 86.31(+0.89) |
| Base | 任务准确率(CUB) | 74.31 | 50.35 | 3.99 |
| SAM | 任务准确率(CUB) | 78.96(+4.65) | 54.21(+3.86) | 4.95(+0.96) |

### 消融实验：组合策略对比（CUB, γ=0.2）

| 方法 | n=0 | n=5 | n=10 |
|------|-----|-----|------|
| Base + Random | 50.3 | 56.2 | 62.1 |
| Base + Uncertainty | 50.3 | 71.2 | 82.0 |
| SAM + Random | 54.2 | 59.9 | 65.6 |
| SAM + Uncertainty | 54.2 | 75.2 | 85.1 |

### 关键发现

- 概念噪声是CBM性能崩溃的主因：单独概念噪声导致的退化与综合噪声几乎相同
- 仅修正1个最不确定概念在高噪声下就能恢复约10%准确率——退化高度集中
- SAM + 不确定性干预仅需5次干预即可在20%噪声下近乎恢复clean性能（75.2% vs 74.3%）
- 耗尽干预在40%噪声下仍无法完全恢复——训练阶段的结构性损伤无法仅靠推理修补

## 亮点与洞察

- 易感概念集的发现极具洞察力：23%概念承担了大部分性能损失，且与模型最依赖的预测维度重合（189/200类完全重合），表明CBM鲁棒化只需保护关键少数而非全面防御
- 不确定性作为易感性的免费代理非常巧妙：无需干净标签即可在推理时定向修复，实现"不知道哪里错也能精准修复"
- SAM的选择性保护效应值得关注：平坦解对噪声最敏感概念有天然保护偏好，暗示损失景观形状与噪声敏感性存在深层关联

## 局限与展望

- 概念噪声与目标噪声的独立性假设较简，虽附录验证了相关噪声下结论成立，但更复杂的相关结构未探索
- 仅研究二值概念标签，层次化、多类别或连续概念的噪声影响是重要的未来方向
- SAM在不同CBM变体上效果不一致：对SCBM效果好（+3.7%），但对AR-CBM和CEM几乎无效
- 目标预测器限制为线性模型，更复杂决策边界的场景下泛化能力受限

## 相关工作与启发

- **vs Sinha et al.**：研究对抗性概念扰动防御（恶意攻击场景），本文关注自然标注噪声，问题设定和解决路径不同
- **vs Penaloza et al.**：用偏好优化降低噪声敏感性，但缺少对噪声机制的系统理解；本文"度量-理解-缓解"框架更完整
- **vs Sheth & Ebrahimi Kahou**：通过辅助损失学习解耦表示对抗分布偏移；本文方法更轻量且专门针对标注噪声

## 评分

- 新颖性: ⭐⭐⭐⭐ 首次系统研究CBM噪声鲁棒性，易感概念集的发现有深度，但SAM和熵干预并非全新工具
- 实验充分度: ⭐⭐⭐⭐⭐ 两个数据集、多噪声级别、多CBM变体、消融全面
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，图表丰富直观，逻辑链流畅
- 价值: ⭐⭐⭐⭐ 对CBM实际部署的可靠性有重要指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] There Was Never a Bottleneck in Concept Bottleneck Models](../../ICLR2026/interpretability/there_was_never_a_bottleneck_in_concept_bottleneck_models.md)
- [\[AAAI 2026\] Partially Shared Concept Bottleneck Models](../../AAAI2026/interpretability/partially_shared_concept_bottleneck_models.md)
- [\[CVPR 2025\] Language Guided Concept Bottleneck Models for Interpretable Continual Learning](../../CVPR2025/interpretability/language_guided_concept_bottleneck_models_for_interpretable_continual_learning.md)
- [\[CVPR 2026\] Rethinking Concept Bottleneck Models: From Pitfalls to Solutions](../../CVPR2026/interpretability/rethinking_concept_bottleneck_models_from_pitfalls_to_solutions.md)
- [\[AAAI 2026\] Flexible Concept Bottleneck Model](../../AAAI2026/interpretability/flexible_concept_bottleneck_model.md)

</div>

<!-- RELATED:END -->
