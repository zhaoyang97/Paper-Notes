---
title: >-
  [论文解读] Unveiling the Lack of LVLM Robustness to Fundamental Visual Variations: Why and Path Forward
description: >-
  [ACL 2025][多模态VLM][LVLM鲁棒性] 提出 V2R-Bench 基准框架系统评估 21 个 LVLM 对位置/尺度/方向/上下文四种基本视觉变化的鲁棒性，揭示了即使先进模型在简单视觉任务上也存在显著脆弱性，并通过组件级分析证明这些漏洞根源在于多模态对齐不足和流水线架构的误差累积，而非数据不足。
tags:
  - "ACL 2025"
  - "多模态VLM"
  - "LVLM鲁棒性"
  - "视觉变化"
  - "V2R-Bench"
  - "多模态对齐"
  - "位置偏差"
  - "视觉敏锐度阈值"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/unveiling_the_lack_of_lvlm_robustness_to_fundamental_visual_variations_why_and_p/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/unveiling_the_lack_of_lvlm_robustness_to_fundamental_visual_variations_why_and_p/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Unveiling the Lack of LVLM Robustness to Fundamental Visual Variations: Why and Path Forward

**会议**: ACL 2025  
**arXiv**: [2504.16727](https://arxiv.org/abs/2504.16727)  
**代码**: [GitHub](https://github.com/toward-agi/Visual-Variations-Robustness)  
**领域**: 多模态VLM  
**关键词**: LVLM鲁棒性, 视觉变化, V2R-Bench, 多模态对齐, 位置偏差, 视觉敏锐度阈值  
**作者**: Zhiyuan Fan, Yumeng Wang, Sandeep Polisetty, Yi R. (May) Fung (香港科技大学)  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/unveiling_the_lack_of_lvlm_robustness_to_fundamental_visual_variations_why_and_p/](https://papernotes.org/ACL2025/multimodal_vlm/unveiling_the_lack_of_lvlm_robustness_to_fundamental_visual_variations_why_and_p/)  

## 一句话总结

提出 V2R-Bench 基准框架系统评估 21 个 LVLM 对位置/尺度/方向/上下文四种基本视觉变化的鲁棒性，揭示了即使先进模型在简单视觉任务上也存在显著脆弱性，并通过组件级分析证明这些漏洞根源在于多模态对齐不足和流水线架构的误差累积，而非数据不足。

## 研究背景与动机

现有 LVLM（如 GPT-4o、LLaVA 等）在复杂视觉-语言任务上表现优异，但一个基本问题被忽视：**模型对自然场景中不可避免的视觉变化是否鲁棒？** 现实中，物体因相机角度、距离、环境变化必然呈现位置偏移、尺度变化、方向旋转和上下文改变。

现有鲁棒性研究主要关注社会文化偏差、对抗性攻击或图像损坏，对**自然视觉变化**的影响研究严重不足。这一空白意味着 LVLM 在实际部署中的可靠性缺乏保障。

## 方法详解

### 1. V2R-Bench 评估框架

框架包含自动化数据生成流水线和专门设计的评估指标：

**四种视觉变化维度**：
- **位置变化 (Position)**：物体在图像中的空间位置偏移，检测模型是否存在视觉盲区
- **尺度变化 (Scale)**：物体大小从大到小变化，测试模型的感知边界
- **方向变化 (Orientation)**：物体旋转角度变化，评估非标准姿态的处理能力
- **上下文变化 (Context)**：改变物体周围环境，验证模型是否进行真正的视觉感知而非上下文推断

给定图像 $I$，生成变换图像集：$\mathcal{D} = \{T(I,v) | v \in P \times S \times R \times C\}$

**评估指标**：
- **性能一致性** $C_m$：衡量模型在视觉变化下是否保持稳定的任务性能
- **语义稳定性** $S_s$：基于余弦相似度的输出嵌入一致性
- **Token 稳定性** $S_t$：基于 Jaccard 相似度的输出 token 一致性
- **LLM-as-Judge**：LLM 充当评判者进行定性评估

**数据规模**：共 428K 图像，涵盖两类任务——基础视觉任务（90 类物体识别 + 8 类方向检测）和扩展的多模态基准任务。

### 2. 跨模态诊断框架

对 LVLM 各组件进行系统分析：

- **视觉编码器**：评估特征质量，对比学习编码器用文本编码器做零样本分析，自监督编码器用线性探测
- **多模态投影器**：比较投影前后特征的视觉任务性能，量化信息损失；测量投影特征与语言嵌入的对齐质量
- **语言模型**：绕过上游模块，直接提供文本化的视觉信息测试 LLM 本身的鲁棒性

### 3. 视觉-语言特征可视化（创新点）

将对齐后的视觉特征解码为语言 token：$t = \text{topk}(\text{softmax}(hE^\top))$，直观理解模型如何处理跨模态信息传递。

## 实验关键数据

### 表1：基础视觉任务准确率（部分代表模型）

| 模型 | 位置-物体 | 位置-方向 | 尺度-物体 | 尺度-方向 | 上下文-物体 | 上下文-方向 |
|------|----------|----------|----------|----------|-----------|-----------|
| GPT-4o | 31.5 | 78.2 | 31.9 | 69.5 | 26.7 | 79.9 |
| Qwen2-VL-7B | 5.9 | 40.2 | 17.5 | 50.9 | 6.7 | 42.7 |
| LLaVA-Onevision | 16.0 | 44.6 | 24.5 | 47.4 | 17.3 | 45.9 |
| Molmo-7B-D | 26.0 | 62.6 | 27.8 | 63.2 | 26.2 | 64.6 |
| LLaMA3.2-90B-V | 6.3 | 41.2 | 18.2 | 51.7 | 7.1 | 43.7 |
| Phi3.5-Vision | 6.2 | 40.8 | 7.9 | 43.0 | 6.7 | 41.7 |

**关键发现**：即使 GPT-4o 在物体识别上准确率仅 ~31%，远低于复杂 VQA 基准的表现。

### 表2：多模态投影器导致的信息损失

| 模型 | ViT 物体识别 | 投影后物体识别 | 下降幅度 | ViT 方向检测 | 投影后方向检测 | 下降幅度 |
|------|------------|-------------|---------|------------|-------------|---------|
| LLaVA1.5 | 44.2% | 3.2% | -41.0 | 82.6% | 11.7% | -70.9 |
| LLaVA1.6 | 40.6% | 14.1% | -26.5 | 91.2% | 20.7% | -70.5 |
| Qwen2-VL | 44.6% | 65.9% | +21.3 | 100% | 100% | 0 |
| InternVL | 22.1% | 13.2% | -8.9 | 96.4% | 33.9% | -62.5 |

**关键发现**：Qwen2-VL 采用原生视觉编码器（直接与语言模型联合训练），投影后性能不降反升，表明统一架构的潜力。

### 表3：位置偏差量化分析

| 模型 | 中心-物体 | 周边-物体 | 差值 | 中心-方向 | 周边-方向 | 差值 |
|------|----------|----------|------|----------|----------|------|
| LLaVA1.6 | 1.94 | 1.95 | +0.01 | 17.94 | 19.99 | +2.05 |
| InternVL | 2.01 | 2.79 | +0.78 | 21.58 | 30.26 | +8.68 |
| Qwen2-VL | 5.78 | 7.02 | +1.24 | 39.36 | 44.08 | +4.72 |
| LLaMA3.2-11B-V | 3.72 | 6.58 | +2.86 | 27.19 | 35.88 | +8.69 |

**关键发现**：所有模型在图像周边区域的表现一致优于中心区域，与有效感受野理论矛盾。

## 核心发现

1. **反直觉的位置偏差**：模型在图像边缘区域的准确率高于中心区域，与有效感受野理论（中心区域应更好）矛盾
2. **类人视觉敏锐度阈值**：物体尺度缩小至图像面积的 1/100（即宽高各 1/10）时性能趋于最低并稳定，存在明确的感知下限
3. **方向选择性脆弱**：模型对某些方向鲁棒但对其他方向显著失败，存在方向偏差
4. **上下文依赖推断**：模型倾向于基于上下文推断而非直接视觉感知，OCR 实验进一步证实
5. **缩放定律对鲁棒性仍然成立**：同架构下更大模型鲁棒性更好
6. **脆弱性根源是架构而非数据**：合成数据增强对改善鲁棒性效果有限，直接训练空间任务提升性能但不改善鲁棒性

## 亮点

- **系统性首次**研究 LVLM 对基本视觉变化的鲁棒性，填补了重要空白
- **大规模评估**：428K 图像、21 个模型的全面评估
- **创新的可视化方法**：将对齐视觉特征解码为语言 token，首次直观展示跨模态对齐过程
- **组件级归因**：精确定位脆弱性来源于多模态投影器的信息损失和流水线架构误差累积
- **架构 vs 数据**的明确结论：通过合成数据实验证明问题是架构级而非数据级缺陷
- Qwen2-VL 的统一架构设计展现出显著优势，为未来方向提供了实证支持

## 局限与展望

- 仅探索了数据增强作为缓解策略，未尝试架构修改、预训练策略改进或测试时自校正方法
- 四种视觉变化未能穷尽所有可能的视觉变换，长尾情况未被覆盖
- 缓解实验规模有限，数据增强效果受限可能与数据量不足有关
- 安全隐患：视觉变化可作为新型攻击向量，无需训练即可生成自然图像进行攻击
- 未深入分析更新的统一多模态架构（如 Janus-Pro）的鲁棒性表现

## 相关工作

- **LVLM 评估基准**：MMBench、SEED-Bench、MME 等关注能力评估，本文关注鲁棒性评估
- **鲁棒性研究**：现有工作关注社会文化偏差(Ananthram et al., 2024)和对抗攻击(Liu et al., 2024)，本文首次关注自然视觉变化
- **多模态对齐**：LLaVA、Flamingo、Qwen-VL 等的对齐模块设计，本文揭示其关键瓶颈
- **统一架构**：Janus-Pro 等尝试统一视觉与语言模态，本文实证支持其方向正确性

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 首次系统研究 LVLM 对基本视觉变化的鲁棒性，问题定义有价值
- **实验充分度**: ⭐⭐⭐⭐⭐ — 21 个模型、428K 图像、组件级分析、消融实验非常全面
- **写作质量**: ⭐⭐⭐⭐ — 结构清晰，分析深入，可视化直观
- **价值**: ⭐⭐⭐⭐ — 揭示了 LVLM 的根本性缺陷，对社区的架构改进方向有重要指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] VLSBench: Unveiling Visual Leakage in Multimodal Safety](vlsbench_unveiling_visual_leakage_in_multimodal_safety.md)
- [\[ACL 2025\] Unveiling Cultural Blind Spots: Analyzing the Limitations of mLLMs in Procedural Text Comprehension](unveiling_cultural_blind_spots_analyzing_the_limitations_of_mllms_in_procedural_.md)
- [\[ACL 2025\] SPHERE: Unveiling Spatial Blind Spots in Vision-Language Models Through Hierarchical Evaluation](sphere_unveiling_spatial_blind_spots_in.md)
- [\[ACL 2025\] VLMInferSlow: Evaluating the Efficiency Robustness of Large Vision-Language Models as a Service](vlminferslow_evaluating_the_efficiency_robustness_of.md)
- [\[CVPR 2025\] Evaluating Vision-Language Models as Evaluators in Path Planning](../../CVPR2025/multimodal_vlm/evaluating_vision-language_models_as_evaluators_in_path_planning.md)

</div>

<!-- RELATED:END -->
