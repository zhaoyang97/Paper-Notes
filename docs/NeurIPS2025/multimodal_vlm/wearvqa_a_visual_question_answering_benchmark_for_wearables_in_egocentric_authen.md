---
title: >-
  [论文解读] WearVQA: A Visual Question Answering Benchmark for Wearables in Egocentric Authentic Real-world scenarios
description: >-
  [NeurIPS 2025][多模态VLM][VQA] 提出 WearVQA，首个专为可穿戴设备（智能眼镜）场景设计的 VQA 基准，包含 2520 个第一人称视角图像-问答三元组，系统覆盖 7 个视觉领域、10 种认知任务类型和 6 类可穿戴特有的图像质量问题，配套 96% 准确率的 LLM-as-a-judge 评估框架，揭示当前 SOTA 多模态模型在此场景下仅达 24-52% 准确率。
tags:
  - "NeurIPS 2025"
  - "多模态VLM"
  - "VQA"
  - "可穿戴设备"
  - "第一人称视角"
  - "图像质量退化"
  - "智能眼镜"
  - "benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/multimodal_vlm/wearvqa_a_visual_question_answering_benchmark_for_wearables_in_egocentric_authen/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/multimodal_vlm/wearvqa_a_visual_question_answering_benchmark_for_wearables_in_egocentric_authen/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WearVQA: A Visual Question Answering Benchmark for Wearables in Egocentric Authentic Real-world scenarios

**会议**: NeurIPS 2025  
**arXiv**: [2511.22154](https://arxiv.org/abs/2511.22154)  
**代码**: [HuggingFace Dataset](https://huggingface.co/datasets/tonyliao-meta/WearVQA)  
**领域**: 多模态VLM / 可穿戴设备  
**关键词**: VQA, 可穿戴设备, 第一人称视角, 图像质量退化, 智能眼镜, benchmark  
**作者**: Eun Chang, Zhuangqun Huang, Yiwei Liao 等 (Meta Reality Labs)  
**网页版**: [https://papernotes.org/NeurIPS2025/multimodal_vlm/wearvqa_a_visual_question_answering_benchmark_for_wearables_in_egocentric_authen/](https://papernotes.org/NeurIPS2025/multimodal_vlm/wearvqa_a_visual_question_answering_benchmark_for_wearables_in_egocentric_authen/)  

## 一句话总结

提出 WearVQA，首个专为可穿戴设备（智能眼镜）场景设计的 VQA 基准，包含 2520 个第一人称视角图像-问答三元组，系统覆盖 7 个视觉领域、10 种认知任务类型和 6 类可穿戴特有的图像质量问题，配套 96% 准确率的 LLM-as-a-judge 评估框架，揭示当前 SOTA 多模态模型在此场景下仅达 24-52% 准确率。

## 研究背景与动机

**领域现状**: 多模态大模型（MM-LLM）在 VQA 任务上取得了快速进展，但现有基准（VQAv2、OK-VQA、MMMU 等）主要基于高质量的第三人称图像，评估条件远离可穿戴设备的真实使用环境。可穿戴 AI 助手（如 Meta Ray-Ban 智能眼镜）正走向主流，但缺乏专用评估体系来度量模型在此场景下的实际能力。

**现有痛点**: 可穿戴设备采集的第一人称图像天然伴随多种质量退化——遮挡、低光照、运动模糊、广角未缩放、画面截断、旋转等，且 54% 的图像至少存在一种质量问题。现有基准使用高质量图像进行评估，无法反映这些挑战；EgoVQA 和 VizWiz 虽涉及第一人称或低质量图像，但前者聚焦视频、后者问题类型单一，均缺乏系统性的多维度覆盖。

**核心矛盾**: 可穿戴 AI 助手需要在低质量第一人称图像上完成涵盖识别、推理、计数、空间理解等多种认知任务的 VQA，但目前没有一个基准能同时覆盖第一人称视角、多种质量退化和复杂推理需求，导致模型开发缺乏针对性指导。

**本文目标**: 构建一个面向可穿戴设备场景的综合性 VQA 基准，系统评估 SOTA 多模态模型在第一人称低质量图像 + 复杂认知任务上的表现，识别关键性能瓶颈。

**切入角度**: 从 Meta Reality Labs 的智能眼镜产品出发，采用 RayBan Meta 智能眼镜实采图像，以"领域 × 任务类型 × 图像质量"三维度设计基准数据集，确保统计显著性，并构建可信的自动评估框架。

**核心 idea**: 通过构建第一个同时覆盖第一人称低质量图像、多领域多任务类型的 VQA 基准，暴露当前多模态模型在可穿戴场景下的系统性短板。

## 方法详解

### 整体框架

WearVQA 由三部分组成：(1) **数据集**——2520 个图像-问题-答案三元组，图像由 RayBan Meta 智能眼镜实拍；(2) **评估框架**——基于 GPT-4o 的 LLM-as-a-judge 系统，从事实正确性、相关性、完整性、第一人称视角、简洁性五个维度评判；(3) **多维度分析体系**——沿领域、任务类型、图像质量、图像分辨率四个维度系统分析模型表现。数据集随机划分为 1500 个公开测试集和 1000 个私有测试集。

### 关键设计

1. **三维度系统化数据构建（领域 × 任务 × 质量）**

    - **功能**: 确保基准对可穿戴 VQA 挑战的全面覆盖，每个切片 ≥220 样本以保证统计显著性（90% 置信度下误差 <5.7%）
    - **核心思路**: 7 个领域（动物/宠物、美食/饮料、园艺/植物、爱好/活动、地标/旅行、购物/商品、文本/文档）× 10 种认知任务（识别、活动识别、How-to/用途、计数、空间推理、推理、下一状态预测、数学等）× 6 类质量退化（模糊、截断、低光照、未放大、遮挡、旋转），其中 60% 问题为推理类、54% 图像有质量问题、42% 包含手持/指向
    - **设计动机**: 不同于现有基准仅关注单一维度，三维度交叉设计能精确定位模型在"哪种场景 + 哪种任务 + 哪种质量问题"下失败，为模型改进提供可操作的方向

2. **前瞻性难度校准（Forward-looking Filtering）**

    - **功能**: 过滤掉所有当前 SOTA 模型都能正确回答的简单问题，确保基准具有长期挑战性
    - **核心思路**: 先用多个 SOTA 模型预评估全部候选问题，移除所有模型一致正确的样本，保留具有区分度的困难问题；同时要求所有问题满足四个约束——基于图像、无需外部知识、短答案、无歧义
    - **设计动机**: 传统基准随模型进步迅速饱和，前瞻性过滤使 WearVQA 在模型快速迭代的环境下保持有效评估能力

3. **五维度 LLM-as-a-Judge 评估框架**

    - **功能**: 提供可扩展且可信的自动评估能力，支持开放式答案评判
    - **核心思路**: 以 GPT-4o 作为 judge，从事实正确性（无幻觉）、相关性、完整性、第一人称视角（回答是否符合佩戴者视角）、简洁性五个维度综合评分；人工标注验证显示准确率 96%、错误识别精确率 98.2%、召回率 95.5%、F1 96.8%
    - **设计动机**: 可穿戴 VQA 的开放式答案难以用简单字符串匹配评估，需要语义级判别；引入"第一人称视角"作为独特评估维度，确保回答符合可穿戴交互的自然性

### 损失函数 / 训练策略

WearVQA 为纯评估基准，不涉及模型训练。评估指标为 QA 准确率（Accuracy），可按领域、任务类型、图像质量维度进行细粒度拆解分析。

## 实验关键数据

### 主实验

10 个 SOTA MM-LLM 在 WearVQA 上的整体表现：

| 模型 | 参数量 | 类型 | 总体 Acc (%) | 高质量图像 (%) | 低质量图像 (%) | 质量下降 |
|------|--------|------|-------------|--------------|--------------|---------|
| GPT-4o | ~200B | 闭源 | **51.5** | 58.5 | 45.5 | -13.0 |
| Gemini-1.5-Pro | ~200B | 闭源 | 45.4 | 50.4 | 41.0 | -9.4 |
| Qwen2.5-VL-72B | 72B | 开源 | 45.1 | 51.1 | 39.9 | -11.2 |
| Llama-4-Maverick | 17B×128E | 开源 | 42.4 | 45.9 | 39.3 | -6.6 |
| Llama-4-Scout | 17B×16E | 开源 | 41.5 | 45.6 | 38.0 | -7.6 |
| Llama-3.2v-90B | 90B | 开源 | 37.7 | 41.6 | 33.8 | -7.8 |
| Claude-3.7-sonnet | ~175B | 闭源 | 33.9 | 42.6 | 26.4 | **-16.2** |
| Pixtral-12B | 12B | 开源 | 25.8 | 29.5 | 22.7 | -6.8 |
| Molmo-72B | 72B | 开源 | 25.7 | 29.7 | 22.2 | -7.5 |
| Phi-4-mini | 3.8B | 开源 | 23.9 | 26.9 | 21.3 | -5.6 |

### 消融实验

Top-4 模型在不同图像质量问题下的表现：

| 质量问题 | GPT-4o (%) | Gemini-1.5 (%) | Llama-4-Mav (%) | Qwen2.5-VL (%) |
|---------|-----------|--------------|----------------|---------------|
| 低光照 | **58.5** | 49.5 | 43.9 | 47.2 |
| 截断 | 50.2 | 43.0 | 46.0 | 44.2 |
| 模糊 | 46.3 | 39.0 | 39.0 | 41.6 |
| 旋转 | 43.1 | 43.4 | 38.8 | 39.4 |
| 遮挡 | 41.8 | 35.2 | 36.6 | 34.1 |
| **未放大** | **30.9** | **34.7** | **29.6** | **33.9** |

Top-4 模型在不同认知任务类型上的表现：

| 任务类型 | GPT-4o (%) | Gemini-1.5 (%) | Llama-4-Mav (%) | Qwen2.5-VL (%) |
|---------|-----------|--------------|----------------|---------------|
| How-to/用途 | **69.4** | 61.9 | 51.7 | 55.8 |
| 推理(图像) | 59.0 | 48.4 | 44.6 | 49.8 |
| 识别(图像) | 57.2 | 51.4 | 44.8 | 49.5 |
| 推理(文本) | 57.7 | 51.4 | 43.6 | 51.4 |
| 活动识别 | 53.1 | 48.1 | 36.9 | 40.4 |
| 识别(文本) | 51.3 | 47.4 | 43.5 | 51.7 |
| 数学 | 30.5 | 28.0 | **40.0** | 34.5 |
| 计数 | 38.5 | 35.2 | 37.5 | 33.9 |
| 空间推理 | 41.4 | 32.1 | 38.6 | 36.4 |

### 关键发现

1. **整体准确率极低**: 最优模型 GPT-4o 仅 51.5%，表明可穿戴 VQA 远未解决，基准具有长期价值
2. **"未放大"是最致命的质量问题**: 所有模型在 unzoomed 图像上表现最差（GPT-4o 仅 30.9%），因为小目标尤其是小字文本难以辨认
3. **低光照反而影响较小**: 低光场景下模型表现意外较好（GPT-4o 达 58.5%），假说是集中照明使主体更突出、干扰物被暗部隐藏
4. **计数、数学、空间推理是最难的任务类型**: 计数（38.5%）、数学（30.5%）、空间推理（41.4%）的准确率远低于识别和 How-to 类任务
5. **Claude-3.7 对图像质量最敏感**: 质量下降达 16.2%，而 Llama-4-Maverick 和 Phi-4 最鲁棒（下降 5-7%）
6. **分辨率影响无一致规律**: 高/低分辨率对不同模型的影响方向不一致，可能取决于训练数据的分辨率分布
7. **开源最优模型（Qwen2.5-VL）已追平闭源第二名（Gemini-1.5-Pro）**: 均为 ~45%

## 亮点与洞察

- **产品驱动的基准设计**: 源自 Meta Reality Labs 的智能眼镜产品，数据用 RayBan Meta 实拍，问题来源于真实可穿戴场景（导航、购物、DIY 维修等），比学术构造的基准更贴近部署需求
- **前瞻性难度过滤**: 预先移除所有模型一致正确的简单问题，使基准在模型快速迭代中保持挑战性；这一设计思路值得其他基准借鉴
- **LLM-as-a-judge 的可穿戴适配**: 在通用评估维度外增加"第一人称视角"维度，要求回答以佩戴者视角表述（"the word is Strombolli"而非"the image shows..."），这对交互自然性至关重要
- **"未放大"是最大瓶颈的洞察**: 这一发现对可穿戴设备设计有直接启示——硬件端增加光学变焦或软件端集成超分辨率可能比提升模型本身更有效
- **三维度交叉分析**: 跨领域 × 任务 × 质量的系统性分析,精确识别模型薄弱环节,为针对性优化提供路线图

## 局限与展望

1. **仅覆盖"不需外部知识"的问题**: 实际可穿戴场景大量需要 RAG（如"这瓶酒配什么菜"），但基准刻意排除，MM-RAG 场景评估缺失
2. **仅支持英文**: 可穿戴设备的全球用户需要多语言 VQA 能力，单语基准限制了评估的代表性
3. **静态图像而非视频**: 可穿戴设备自然产出视频流,静态图像无法捕捉运动、光照变化等时序动态
4. **数据集规模有限（2520）**: 相比 VQAv2（140万+），规模偏小；虽然前瞻性过滤提高了区分度,但某些切片（如 Next-state Prediction 仅 65 个）统计显著性不足
5. **评估依赖 GPT-4o**: LLM judge 本身也在被评估的模型之中，存在潜在偏差；且 API 调用成本高
6. **未涉及多轮对话**: 可穿戴交互通常是多轮追问（如"那个标志写的什么？→ 距离多远？"），单轮设置偏离真实使用模式

## 相关工作与启发

- **VQAv2 / OK-VQA**: 经典 VQA 基准，但图像质量好且非第一人称视角，WearVQA 在此基础上引入可穿戴特有挑战
- **VizWiz**: 视障用户手机拍摄的低质量图像 VQA，部分涉及质量退化但缺少系统化任务分类和推理类问题
- **MMMU / MMBench / MMVet**: 综合多模态评估，分别侧重专家推理、细粒度能力和集成能力，但均基于高质量第三人称图像
- **EgoVQA**: 第一人称视频 VQA，关注动作理解，但问题类型有限且仅针对视频
- **启发**: 基准的"三维度交叉 + 前瞻性过滤"设计范式,可推广到其他垂直场景（如车载 VQA、医疗可穿戴等）；"未放大"作为核心瓶颈的发现,暗示**硬件-软件协同优化**（光学变焦 + 超分 + 模型微调）可能比单独提升模型更有效

## 评分

| 维度 | 评分 | 理由 |
|------|------|------|
| 新颖性 | ⭐⭐⭐⭐ | 首个系统化的可穿戴 VQA 基准，三维度交叉设计和前瞻性过滤是有意义的方法论贡献，但核心工作是数据构造而非方法创新 |
| 技术深度 | ⭐⭐⭐ | 数据集设计和评估框架扎实，统计显著性分析充分，但作为基准论文缺少新的模型或方法贡献 |
| 实验充分度 | ⭐⭐⭐⭐ | 覆盖 10 个 SOTA 模型，沿四个维度（领域、任务、质量、分辨率）进行系统分析，发现丰富 |
| 工程实用性 | ⭐⭐⭐⭐⭐ | 直接来源于 Meta Reality Labs 的产品需求，数据集和评估框架均已开源，对可穿戴 AI 开发有直接指导价值 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Are Vision Language Models Ready for Clinical Diagnosis? A 3D Medical Benchmark for Tumor-centric Visual Question Answering](are_vision_language_models_ready_for_clinical_diagnosis_a_3d_medical_benchmark_f.md)
- [\[NeurIPS 2025\] FOCUS: Internal MLLM Representations for Efficient Fine-Grained Visual Question Answering](focus_internal_mllm_representations_for_efficient_fine-grained_visual_question_a.md)
- [\[NeurIPS 2025\] Benchmarking Retrieval-Augmented Multimodal Generation for Document Question Answering](benchmarking_retrievalaugmented_multimodal_generation_for_do.md)
- [\[CVPR 2026\] VQ-VA World: Towards High-Quality Visual Question-Visual Answering](../../CVPR2026/multimodal_vlm/vq-va_world_towards_high-quality_visual_question-visual_answering.md)
- [\[ACL 2025\] WikiMixQA: A Multimodal Benchmark for Question Answering over Tables and Charts](../../ACL2025/multimodal_vlm/wikimixqa_a_multimodal_benchmark_for_question_answering_over_tables_and_charts.md)

</div>

<!-- RELATED:END -->
