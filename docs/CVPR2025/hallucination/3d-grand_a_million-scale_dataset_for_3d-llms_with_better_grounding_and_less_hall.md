---
title: >-
  [论文解读] 3D-GRAND: A Million-Scale Dataset for 3D-LLMs with Better Grounding and Less Hallucination
description: >-
  [CVPR 2025][幻觉检测][3D-LLM] 构建了3D-GRAND——首个百万级密集接地：的3D场景-语言数据集（40K场景、6.2M指令），并提出3D-POPE幻觉评估基准，证明密集接地的指令微调能显著提升3D-LLM的接地能力并减少幻觉，还展示了合成数据到真实场景的迁移效果。 2D-LLM的成功很大程度上得益于大…
tags:
  - "CVPR 2025"
  - "幻觉检测"
  - "3D-LLM"
  - "Dense Grounding"
  - "Hallucination"
  - "3D-POPE"
  - "sim-to-real"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/hallucination/3d-grand_a_million-scale_dataset_for_3d-llms_with_better_grounding_and_less_hall/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/hallucination/3d-grand_a_million-scale_dataset_for_3d-llms_with_better_grounding_and_less_hall/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# 3D-GRAND: A Million-Scale Dataset for 3D-LLMs with Better Grounding and Less Hallucination

**会议**: CVPR 2025  
**arXiv**: [2406.05132](https://arxiv.org/abs/2406.05132)  
**代码**: [https://3d-grand.github.io/](https://3d-grand.github.io/)  
**领域**: 幻觉检测  
**关键词**: 3D-LLM, Dense Grounding, Hallucination, 3D-POPE, sim-to-real  
**网页版**: [https://papernotes.org/CVPR2025/hallucination/3d-grand_a_million-scale_dataset_for_3d-llms_with_better_grounding_and_less_hall/](https://papernotes.org/CVPR2025/hallucination/3d-grand_a_million-scale_dataset_for_3d-llms_with_better_grounding_and_less_hall/)  

## 一句话总结
构建了3D-GRAND——首个百万级**密集接地**的3D场景-语言数据集（40K场景、6.2M指令），并提出3D-POPE幻觉评估基准，证明密集接地的指令微调能显著提升3D-LLM的接地能力并减少幻觉，还展示了合成数据到真实场景的迁移效果。

## 背景与动机
2D-LLM的成功很大程度上得益于大规模视觉-语言数据集（如LAION-5B）的训练。但3D-LLM领域严重缺乏大规模的3D场景-语言配对数据。现有数据集（如ScanRefer、ScanQA）都基于ScanNet的~700个场景，规模太小。SceneVerse虽然扩展到62K场景，但其语言标注只有**稀疏接地**（只关联到单个对象），而非**密集接地**（每个名词短语都链接到3D对象）。2D领域的研究已证明密集接地能减少VLM幻觉，但3D领域尚未有人系统研究3D-LLM的幻觉问题。

## 核心问题
1. 3D-LLM是否存在幻觉？如果有，有多严重？
2. 大规模密集接地数据能否缓解3D-LLM的幻觉？
3. 合成3D数据训练的模型能否迁移到真实3D扫描？

## 方法详解

### 整体框架
两大贡献：**3D-GRAND数据集** + **3D-POPE评估基准**。
- 数据集：从3D-FRONT和Structured3D收集40K合成室内场景 → GPT-4V标注对象属性 → 构建场景图 → GPT-4生成密集接地的语言标注 → 幻觉过滤 + 人工质检
- 模型：基于Llama-2的LoRA微调，以对象中心的场景图（类别、质心、范围）+ 文本指令为输入，输出密集接地的回答

### 关键设计
1. **密集接地标注流水线**：核心创新在于实现**名词级一对一接地**——句子中每个提及对象的名词短语都显式链接到3D场景中的对应物体。相比SceneVerse的段落级集合接地或会话级多对一接地，粒度大幅提升。流程：3D模型→2D图像→GPT-4V标注属性→场景图→GPT-4生成接地文本→幻觉过滤。LLM标注的错误率（5.6-8.2%）与专业人工标注（5%）相当，但成本降低178倍（$3030 vs $539000），时间减少1051倍

2. **3D-POPE评估基准**：借鉴2D POPE的思路，为3D-LLM设计幻觉评估。向模型提问"场景中是否有XX？"，构造三种难度的负样本：随机采样、热门采样（选高频缺席物体）、对抗采样（选与场景内物体频繁共现的缺席物体）。评估指标包括精确率、召回率、F1、准确率和Yes率

3. **幻觉过滤器**：在数据生成后自动检查是否有GPT-4产生的幻觉物体ID——由于使用结构化场景图输入，可以验证每个生成的对象ID是否真实存在于场景中，过滤掉包含虚假ID的标注

4. **多任务设计**：数据集覆盖8种3D-text任务——接地对象描述、接地场景描述、接地问答等

### 损失函数 / 训练策略
- LoRA微调Llama-2，AdamW (lr=2e-4, wd=0.01)，cosine调度
- BF16精度，12×A40 GPU，batch size 96，训练10K步（~48小时）
- DeepSpeed ZeRO-2 + FlashAttention
- 接地token采用特殊格式 `<obj>ID</obj>`，在生成损失中与普通token同等权重
- 训练时随机采样场景中50%的对象作为输入上下文，防止过拟合完整场景图
- 数据集按场景来源分层（3D-FRONT占60%、Structured3D占40%），训练时混合采样

## 实验关键数据

### 3D-POPE幻觉评估（ScanNet验证集）

| 模型 | Random F1 | Popular F1 | Adversarial F1 |
|------|-----------|------------|----------------|
| 3D-LLM | 66.67 | 66.61 | 66.61 |
| 3D-VisTA | 51.79 | 49.54 | 51.15 |
| LEO | 62.25 | 59.55 | 59.78 |
| **3D-GRAND (zero-shot)** | **88.56** | **78.26** | **76.37** |

3D-LLM几乎对所有问题回答"yes"（Yes率99.8%），说明严重幻觉。3D-GRAND的精确率（Random: 93.3%）远超其他方法。

### ScanRefer接地（零样本，从未见过ScanNet）

| 方法 | Acc@0.25 | Acc@0.5 |
|------|----------|---------|
| 3D-LLM | 30.3 | - |
| 3D-GRAND (零样本) | **38.0** | 27.4 |

3D-GRAND超越3D-LLM 7.7%（@0.25 IoU），且从未在ScanNet上训练——展示了sim-to-real迁移能力。

### 消融实验要点
- **去掉接地token**：3D-POPE精确率下降1.4-2.7%，证明密集接地training减少幻觉
- **Ground First vs Ground Later**：先接地再回答（类似CoT推理）比先回答再接地效果更好
- **数据缩放**：接地准确率和幻觉率随数据量增加一致性改善，有接地的数据比无接地的缩放效果更好
- **人工质检**：文本准确率85-88%，接地准确率92-96%

## 亮点
- **首个百万级密集接地3D数据集**：40K场景+6.2M标注，每个名词都接地到3D对象
- **GPT-4标注的成本效率**：178倍成本降低、1051倍时间节省，质量与专业标注相当
- **首个3D-LLM幻觉基准**：3D-POPE系统性地揭示了现有3D-LLM的严重幻觉问题
- **合成到真实迁移**：仅在合成数据上训练，零样本超越在真实数据上训练的模型

## 局限与展望
- 模型输入是结构化场景图（类别+坐标）而非原始点云特征，视觉表示能力有限
- 合成场景（3D-FRONT/Structured3D）的多样性不如真实扫描，可能限制泛化
- 推理时依赖Mask3D的检测质量，检测不到的物体无法接地
- 仅在室内场景验证，户外/驾驶等场景尚未覆盖
- Popular和Adversarial设定下性能仍有较大下降空间
- 语言标注仅覆盖英文，多语言接地能力未探索

## 与相关工作的对比
- **SceneVerse**：最相似的工作，也是百万级但只有稀疏接地。3D-GRAND在接地粒度上全面超越（名词级 vs 段落/会话级），且有幻觉过滤和人工质检
- **3D-LLM**：在3D-POPE上几乎全部回答"yes"，暴露严重幻觉。3D-GRAND在ScanRefer上零样本超过3D-LLM 7.7%
- **LEO**：虽然在3D-POPE上优于3D-LLM和3D-VisTA，但F1仍远低于3D-GRAND（62 vs 89）

## 启发与关联
- 密集接地减少幻觉的思路可推广到其他模态（视频-语言、音频-语言）
- 使用LLM大规模生成高质量标注+自动质控是解决3D数据稀缺的有效途径
- Sim-to-real的成功为利用合成数据训练embodied AI提供了证据支持
- 3D-POPE的三级难度设计可借鉴到其他LLM幻觉评估中（如视频-LLM、医疗图像-LLM）
- Ground-First策略与CoT的思想一致：先显式定位再推理，对3D空间推理任务尤为重要

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个百万级密集接地3D数据集+首个3D幻觉基准，任务定义有开创性
- 实验充分度: ⭐⭐⭐⭐ 数据缩放分析、消融、人工质检齐全，但下游任务评估偏少
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、问题定义明确、对比充分
- 价值: ⭐⭐⭐⭐⭐ 数据集和基准对3D-LLM社区有重大推动价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] PhD: A ChatGPT-Prompted Visual Hallucination Evaluation Dataset](phd_a_chatgpt-prompted_visual_hallucination_evaluation_dataset.md)
- [\[AAAI 2026\] Does Less Hallucination Mean Less Creativity? An Empirical Investigation in LLMs](../../AAAI2026/hallucination/does_less_hallucination_mean_less_creativity_an_empirical_investigation_in_llms.md)
- [\[ACL 2025\] TreeCut: A Synthetic Unanswerable Math Word Problem Dataset for LLM Hallucination Evaluation](../../ACL2025/hallucination/treecut_a_synthetic_unanswerable_math_word_problem_dataset_for_llm_hallucination.md)
- [\[ACL 2025\] Mixture of Decoding: An Attention-Inspired Adaptive Decoding Strategy to Mitigate Hallucination in Multimodal LLMs](../../ACL2025/hallucination/mixture_of_decoding_an_attention-inspired_adaptive_decoding_strategy_to_mitigate.md)
- [\[ACL 2025\] Stochastic Chameleons: Irrelevant Context Hallucinations Reveal Class-Based (Mis)Generalization in LLMs](../../ACL2025/hallucination/stochastic_chameleons_irrelevant_context_hallucinations_reveal_class-based_misge.md)

</div>

<!-- RELATED:END -->
