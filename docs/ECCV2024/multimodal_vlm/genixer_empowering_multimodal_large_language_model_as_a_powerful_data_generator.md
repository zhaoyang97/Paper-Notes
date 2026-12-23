---
title: >-
  [论文解读] Genixer: Empowering Multimodal Large Language Model as a Powerful Data Generator
description: >-
  [ECCV2024][多模态VLM][多模态大语言模型] 提出 Genixer 数据生成流水线，训练 MLLM 自身作为数据生成器，无需依赖 GPT-4V 即可自动生成高质量视觉指令微调数据，生成的 915K VQA 数据和 350K REC 数据分别提升 LLaVA1.5 和 Shikra 在多个基准上的表现。
tags:
  - "ECCV2024"
  - "多模态VLM"
  - "多模态大语言模型"
  - "视觉指令微调"
  - "数据生成"
  - "数据过滤"
  - "VQA"
  - "视觉定位"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/multimodal_vlm/genixer_empowering_multimodal_large_language_model_as_a_powerful_data_generator/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/multimodal_vlm/genixer_empowering_multimodal_large_language_model_as_a_powerful_data_generator/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Genixer: Empowering Multimodal Large Language Model as a Powerful Data Generator

**会议**: ECCV2024  
**arXiv**: [2312.06731](https://arxiv.org/abs/2312.06731)  
**代码**: [zhaohengyuan1/Genixer](https://github.com/zhaohengyuan1/Genixer)  
**领域**: 多模态VLM  
**关键词**: 多模态大语言模型, 视觉指令微调, 数据生成, 数据过滤, VQA, 视觉定位  
**网页版**: [https://papernotes.org/ECCV2024/multimodal_vlm/genixer_empowering_multimodal_large_language_model_as_a_powerful_data_generator/](https://papernotes.org/ECCV2024/multimodal_vlm/genixer_empowering_multimodal_large_language_model_as_a_powerful_data_generator/)  

## 一句话总结

提出 Genixer 数据生成流水线，训练 MLLM 自身作为数据生成器，无需依赖 GPT-4V 即可自动生成高质量视觉指令微调数据，生成的 915K VQA 数据和 350K REC 数据分别提升 LLaVA1.5 和 Shikra 在多个基准上的表现。

## 研究背景与动机

当前多模态大语言模型（MLLM）的训练高度依赖视觉指令微调数据，而数据来源主要有两条路径：

**现有 VL 数据集转换**：如 InstructBLIP 将传统 VQA/Caption 数据集转为指令格式，但图像多源自 COCO，多样性受限，泛化能力不足。

**调用 GPT-4 生成**：如 LLaVA、Shikra、ShareGPT4V 依赖 GPT-4 生成指令数据。存在两大问题：(a) 大规模生成的经济成本高昂；(b) GPT-4V 在复杂任务（如 REC 视觉定位）上生成质量不佳，无法输出正确的 bounding box。

**核心动机**：既然现有 MLLM 已具备强大的多模态理解能力，能否训练 MLLM 自身成为数据生成器，摆脱对 GPT-4V 的依赖？这样既零额外成本，又能灵活为任意无标注图像生成高质量指令数据。

## 方法详解

### 整体框架

Genixer 流水线包含四个关键步骤：

1. **指令数据收集**：选取 9 类代表性 VL 任务，分为通用任务（Common VQA、Adv VQA、MC VQA、Multi-turn Dialogue）和定位任务（REC、REG、PointQA、Q→CBoxA、Referential Dialogue）。
2. **指令模板设计**：提出两级指令模板，支持 Task-agnostic（模型自由生成任意类型数据）和 Task-specific（通过特定指令控制生成任务类型）两种模式。
3. **赋能 MLLM**：以 LLaVA1.5 为骨干训练 GenixerL（通用任务生成器），以 Shikra 为骨干训练 GenixerS（定位任务生成器）。
4. **数据生成与过滤**：用 1.4M 无标注图像喂入生成器，再通过自动过滤框架筛选高质量样本。

### 关键设计

**两级指令模板**：

- **通用指令（Generic Instruction）**：从 58 条手写指令中随机采样，如"Please provide a clear and direct question and answer after examining the image"，让模型自由决定生成何种任务类型。
- **特定指令（Specific Instruction）**：如"This is a Common VQA task"，精确控制输出任务类型。
- **控制常数 τ**：训练时控制仅使用通用指令的样本比例（Common VQA τ=0.2, MC VQA τ=0.5 等），平衡不同数据规模的任务。

**两阶段训练（GenixerS）**：由于 Referential Dialogue 等任务数据量极小（仅 1.8K），GenixerS 采用两阶段训练——第一阶段专注 REC/REG 数据生成；第二阶段加入 PointQA、Q→CBoxA、RD，同时削减 REC/REG 数据体量以实现平衡。

**数据过滤框架**：

- **Fuyu-driven 过滤（通用任务）**：将生成的 QA 对喂入 Fuyu-8B，计算模型预测"Yes"的概率 P(Yr)，设定阈值 λ=0.7 过滤低质量样本。1.4M → 915K。
- **CLIP-driven 过滤（定位任务）**：三步粗到细过滤——(1) 正则表达式检查格式；(2) 移除宽/高 < 50 的 box；(3) 用 OpenCLIP-L 计算文本表达与图像区域的相似度，阈值 0.6。1.4M → 350K。

### 损失函数

标准自回归语言建模损失，训练目标为给定图像和指令，生成问题-答案对：

$$\max \sum_{i=1}^{L} \log p_\theta(x_i | X_G, X_S, X_I, X_{o,<i})$$

其中 $X_G$, $X_S$ 分别为通用/特定指令，$X_I$ 为图像，$X_o$ 为完整输出序列（问题+答案），$\theta$ 为可训练参数。GenixerL 使用 AdamW, lr=1e-5, batch=128, 训练 1 epoch（约 14 小时）。GenixerS 两阶段分别 lr=3e-5/1e-5, batch=128/64。

## 实验关键数据

### 主实验：通用任务（LLaVA1.5 + Genixer-915K）

| 方法 | VQAv2 | GQA | VizWiz | SQA-I | TextVQA | POPE | MME | MMB | MMB-CN | SEED-I | LLaVA-W | MM-Vet |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaVA-1.5 (7B) | 78.5 | 62.0 | 50.0 | 66.8 | 58.2 | 85.9 | 1465.0 | 64.3 | 58.3 | 66.2 | 65.4 | 31.1 |
| **+Genixer-915K** | **79.1** | **63.1** | **53.8** | **69.7** | **59.0** | **87.3** | **1502.7** | **65.3** | **59.4** | **66.6** | 64.0 | 30.1 |
| Δ | +0.6 | +1.1 | **+3.8** | **+2.9** | +0.8 | +1.4 | **+37.7** | +1.0 | +1.1 | +0.4 | -1.4 | -1.0 |

**12 个基准中 10 个获得提升**，VizWiz +3.8%、ScienceQA +2.9%、MME +37.7 分表现突出。

### 主实验：定位任务（Shikra + Genixer-350K）

| 方法 | RefCOCO val | RefCOCO test-A | RefCOCO test-B | RefCOCO+ val | RefCOCO+ test-A | RefCOCO+ test-B | RefCOCOg val | RefCOCOg test | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Shikra | 87.01 | 90.61 | 80.24 | 81.60 | 87.36 | 72.12 | 82.27 | 82.19 | 82.92 |
| **+Genixer-350K** | **87.48** | **91.05** | **81.77** | **81.89** | **87.43** | **73.14** | 81.99 | **83.15** | **83.49** |

**8 个 REC 测试集中 7 个获得提升**，平均提升 +0.57%。

### 消融实验：数据规模效应

| 数据集 | VQAv2 | GQA | VizWiz | SQA-I | POPE | SEED-I |
|---|---|---|---|---|---|---|
| Baseline | 78.5 | 62.0 | 50.0 | 66.8 | 85.9 | 66.2 |
| Genixer-300K | 79.0 | 62.9 | 52.7 | 68.5 | 87.1 | 65.8 |
| Genixer-610K | 79.0 | 63.1 | 53.7 | 69.2 | 87.2 | 66.2 |
| Genixer-915K | 79.1 | 63.1 | 53.8 | 69.7 | 87.3 | 66.6 |

数据越多效果越好，稳步提升，证明合成数据质量可靠。

### 消融实验：过滤阈值 λ 的影响

| 阈值 λ | 数据量 | VQAv2 | GQA | VizWiz | SQA-I | POPE | SEED-I |
|---|---|---|---|---|---|---|---|
| 0（不过滤） | 1.4M | 79.0 | 62.9 | 53.5 | 69.6 | 87.1 | 66.2 |
| 0.5 | 1.1M | 79.1 | 63.1 | 53.2 | 69.1 | 86.9 | 66.4 |
| **0.7** | **0.9M** | **79.1** | **63.1** | **53.8** | **69.7** | **87.3** | **66.6** |

更高阈值 → 更少但更高质量的数据 → 更好性能。**数据质量比数量更重要**。

### 关键发现

1. **GenixerL 生成数据质量高**：经 Fuyu-8B 评估，Common VQA 准确率 82.4%，MC VQA 87.8%，MD 82.5%，平均概率均 > 0.8。
2. **GenixerS 超越 GPT-4V**：在 REC 数据生成上，GPT-4V 无法正确输出 bounding box，而 GenixerS 可以。用户偏好研究中，REC 任务上用户更偏好 Genixer。
3. **合成数据缓解幻觉**：POPE 基准从 85.9 提升至 87.3，说明合成数据有助于抑制模型幻觉。
4. **GenixerL 混合训练后全面提升**：与 LLaVA1.5 微调数据混合训练后，6 个基准全面大幅提升（VizWiz +4.1%, POPE +1.6%）。

## 亮点与洞察

1. **首次证明 MLLM 可自举生成数据**：不依赖 GPT-4 等商业模型，当前开源 MLLM 经过适当训练即可成为有效的数据生成器，打开了"自我进化"的可能性。
2. **两级指令模板设计巧妙**：通过控制常数 τ 和两级指令，优雅地实现了 task-agnostic 和 task-specific 两种生成模式的切换。
3. **两种互补的数据过滤框架**：Fuyu-driven（基于概率阈值）和 CLIP-driven（基于视觉-文本相似度）分别适配通用和定位任务，自动化且有效。
4. **实验设计严谨**：同时涵盖统计分析、人工评估、训练评估、消融、可视化、用户研究六个维度，说服力强。
5. **在 GPT-4V 失败的地方成功**：REC 任务上 GenixerS 生成质量明显优于 GPT-4V，展示了任务特化训练的优势。

## 局限性

1. **LLM 规模受限**：仅在 7B 模型上验证，未测试 13B/34B 等更大规模模型，更大模型可能获益更多。
2. **图像规模受限**：仅使用 1.4M 图像语料，未扩展到 LAION-2B 等更大图像库，而消融实验已显示数据越多提升越大。
3. **开放式任务过滤困难**：对 Referential Dialogue 等复杂开放式任务，自动过滤质量评估仍具挑战。
4. **部分指标微降**：LLaVA-Bench 和 MM-Vet 略有下降（约 1 分），可能与 GPT-4 作为评估指标引入偏差有关。
5. **Genixer-350K 数据集均来自 REC 任务**，未覆盖全部 5 类定位任务的大规模生成。

## 相关工作与启发

- **与 LLaVA 系列的关系**：Genixer 基于 LLaVA1.5 架构，但训练目标从"理解"转为"生成数据"。生成的数据又反哺 LLaVA1.5 提升性能，形成自我增强闭环。
- **与 Self-Instruct 的异同**：LLM 领域的 Self-Instruct 用模型生成文本指令数据，Genixer 将此思路首次扩展到多模态领域，但额外引入了图像条件生成和自动过滤。
- **与 ShareGPT4V 的对比**：ShareGPT4V 仍依赖 GPT-4V 生成 caption 数据，Genixer 完全不依赖商业模型。
- **数据过滤启发**：Fuyu-driven 概率阈值方法是一种通用范式——用更强/不同模型验证生成模型的输出质量，可扩展到更多场景。
- **对定位任务数据生成的启发**：GPT-4V 无法可靠生成 bounding box 坐标，而任务特化微调可以解决，说明通用大模型不一定在所有下游任务上最优。

## 评分

- 新颖性: ⭐⭐⭐⭐ (首次系统性探索 MLLM 作为多模态数据生成器，两级指令模板设计新颖)
- 实验充分度: ⭐⭐⭐⭐⭐ (12+8 个基准、统计/人工/消融/用户研究六维度评估非常全面)
- 写作质量: ⭐⭐⭐⭐ (结构清晰，图表丰富，流水线描述完整，部分符号稍冗余)
- 价值: ⭐⭐⭐⭐ (为数据生成提供了不依赖商业模型的可行路径，对资源受限团队实用价值高)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Merlin: Empowering Multimodal LLMs with Foresight Minds](merlin_empowering_multimodal_llms_with_foresight_minds.md)
- [\[ECCV 2024\] CAT: Enhancing Multimodal Large Language Model to Answer Questions in Dynamic Audio-Visual Scenarios](cat_enhancing_multimodal_large_language_model_to_answer_questions_in_dynamic_aud.md)
- [\[ACL 2025\] Error-driven Data-efficient Large Multimodal Model Tuning](../../ACL2025/multimodal_vlm/error-driven_data-efficient_large_multimodal_model_tuning.md)
- [\[ECCV 2024\] FreeMotion: MoCap-Free Human Motion Synthesis with Multimodal Large Language Models](freemotion_mocap-free_human_motion_synthesis_with_multimodal_large_language_mode.md)
- [\[CVPR 2025\] Img-Diff: Contrastive Data Synthesis for Multimodal Large Language Models](../../CVPR2025/multimodal_vlm/img-diff_contrastive_data_synthesis_for_multimodal_large_language_models.md)

</div>

<!-- RELATED:END -->
