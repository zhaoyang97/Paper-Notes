---
title: >-
  [论文解读] MMOU: A Massive Multi-Task Omni Understanding and Reasoning Benchmark for Long and Complex Real-World Videos
description: >-
  [NeurIPS 2026][多模态VLM][全模态理解] 针对现有 MLLM 缺乏长时程音视频联合推理评测的问题，本文提出了包含 20,000 道专家标注多选题与开放式问答、涵盖 11,877 段真实长视频（最长 121 分钟）与 13 种基础推理技能的大规模全模态理解基准 MMOU，揭示当前最强闭源模型仅获 64.2% 准确率、开源模型仅 46.8% 的严峻能力鸿沟。
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "全模态理解"
  - "多模态长视频推理"
  - "音视频跨模态对齐"
  - "评测基准"
  - "开放式生成评测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/mmou_a_massive_multi-task_omni_understanding_and_reasoning_benchmark_for_long_an/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/mmou_a_massive_multi-task_omni_understanding_and_reasoning_benchmark_for_long_an/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MMOU: A Massive Multi-Task Omni Understanding and Reasoning Benchmark for Long and Complex Real-World Videos

**会议**: NeurIPS 2026  
**arXiv**: [2603.14145](https://arxiv.org/abs/2603.14145)  
**OpenReview**: [https://openreview.net/forum?id=i7REhEhgfx](https://openreview.net/forum?id=i7REhEhgfx)  
**代码**: [https://mmou.pages.dev/](https://mmou.pages.dev/)  
**领域**: 多模态VLM  
**关键词**: 全模态理解, 多模态长视频推理, 音视频跨模态对齐, 评测基准, 开放式生成评测  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/mmou_a_massive_multi-task_omni_understanding_and_reasoning_benchmark_for_long_an/](https://papernotes.org/NeurIPS2026/multimodal_vlm/mmou_a_massive_multi-task_omni_understanding_and_reasoning_benchmark_for_long_an/)  

## 一句话总结
针对现有 MLLM 缺乏长时程音视频联合推理评测的问题，本文提出了包含 20,000 道专家标注多选题与开放式问答、涵盖 11,877 段真实长视频（最长 121 分钟）与 13 种基础推理技能的大规模全模态理解基准 MMOU，揭示当前最强闭源模型仅获 64.2% 准确率、开源模型仅 46.8% 的严峻能力鸿沟。

## 研究背景与动机
多模态大语言模型（MLLMs）在孤立维度的视觉与音频感知任务中展现出令人瞩目的性能，无论是看图问答、OCR、视频时序定位，还是自动语音识别与通用声学事件分类，均已大幅超越传统判别模型。然而，真实世界中的多媒体信息从来不是割裂的单峰信号，而是视觉画面、说话人语音与非语音环境声学线索在统一时空维度下的紧密交织。当模型面对长达数十分钟甚至数小时的真实复杂视频时，其感知与推理机制必须能够在漫长的时序轴上跨越视听模态实现语义对齐、线索绑定与时序因果溯源。令人遗憾的是，现有主流 MLLMs 普遍偏重于单模态优化（如仅视觉或仅音频），在需要同时听与看并联合推理的场景下往往表现出灾难性的性能退化。

这一瓶颈很大程度上源于现有评测基准与训练语料的结构性失衡。一方面，已有的视频理解基准绝大多数将音频信号彻底忽略或仅视作次要的字幕转录文本，且数据普遍局限于数十秒的碎片化短片段，无法检验跨越数十乃至数百秒的全局长程依赖；另一方面，近年来涌现的少数音视频联合基准（如 AV-Odyssey、OmniBench、DailyOmni、WorldSense）往往局限于“静态图像配音频”或短视频，且问题设计大多存在明显的单一主导模态倾向——模型仅凭画面或单凭台词即可直接命中答案，并未真正建立跨模态双向绑定的严苛门槛。

面对全模态长视频在时长跨度、真实物理交互以及深层音视频联合依赖上的评测空白，本文系统构建了面向复杂长视频的全模态多任务理解与推理基准 MMOU。**核心 idea：构建严格要求视听双模态联合印证且不可单模态剥离的 20,000 道长视频专家级评测基准 MMOU，涵盖 13 类基础时序推理技能与 10 大真实场景领域，并设计“类内/类外”平衡难干扰项与开放式多维判分协议，系统暴露最强 MLLM 在长程多模态推理中的根本性缺陷。**

## 方法详解

### 整体框架
MMOU 的核心构建体系是一个严谨的、专家主导驱动的全模态数据工程与评测验证流水线。整个体系旨在确保三项核心约束：(1) **严格的音视频跨模态双向依赖**：任意单模态剥离（仅听声音或仅看画面）均导致无法作答；(2) **覆盖真实长时程与多领域动态**：视频时长跨越 7 秒至 121 分钟（平均 522.9 秒），涵盖 10 大主类别与 35 个细分领域；(3) **对抗浅层捷径与虚假理解**：包含多轮人工专家标注、GPT-5.2 生成的高混淆度难干扰项、全时序证据分散分布，以及涵盖闭卷选择题（MCQ）与开放式生成（Open-Ended）的双轨评测机制。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长视频采集与域筛选<br/>11,877段真实网络长视频 (7s-121min)"] --> B["13类跨模态技能本体定义<br/>时序/计数/因果/实体绑定/反虚假关联等"]
    B --> C["双模态强依赖专家问答标注<br/>11位专业标注员全片观看 + 证据时间戳锚定"]
    C --> D["难干扰项构建与选项去偏<br/>GPT-5.2生成4个类内+5个类外选项，插入None选项"]
    D --> E["双重同行专家盲审质检<br/>多模态依赖过滤，Fleiss' Kappa=0.86一致性"]
    E --> F["双轨评测与多维裁决协议<br/>微调紧凑判官与加权开放式生成评分标准"]
```

### 关键设计

**1. 13类全模态推理技能本体与跨模态强依赖设计：彻底杜绝单模态捷径作答**
针对传统基准中“伪多模态”普遍存在（仅看文字或单靠画面即可猜中答案）的严重缺陷，MMOU 确立了 13 类正交的视听推理技能体系，包括：时序理解与事件序列排序（Temporal & Sequential）、子场景解析（Subscene）、全局全景推理（General Holistic Reasoning）、因果与语境推断（Inference & Context）、长视频大海捞针（Needle-in-the-haystack）、视听指代对齐（Referential Grounding）、计数与比较推理（Counting & Comparative）、物体交互动作理解（Object Interaction）、音视频剪辑拼接分析（Audio-Visual Stitching）以及反直觉虚假关联追踪（Tackling Spurious Correlations）。所有题目在立项之初即强制打上视听双模态标签，标注协议严格禁止是非题（Yes/No）或常识可答题，且要求必须同时感知画面中发生的动作实体与音频中的环境音或画外音提示方能推理出唯一真值。在事后随机抽样 20% 的专家审计中，MMOU 实现了 100% 的答案事实正确性与 100% 的严格音视频依赖性。

**2. 时序去偏与全片动态证据锚定：粉碎长上下文模型的位置先验**
针对长序列大模型普遍存在的“首尾偏置”（Lost-in-the-Middle 或先验偏向视频开头/结尾片段）弊端，MMOU 在数据标注流程中引入了证据时间戳强制分散协议。11 位拥有跨学科背景（文学、语言学、声学工程、计算数学等）的专业标注员在完整观看视频后，必须明确标定支撑该问题回答的起始与结束时间戳（earliest and latest evidence timestamps），并被激励将提问焦点均匀分布在视频各个时间区段。全集平均证据出现位置为 302.36 秒，证据在整片归一化相对时间轴上的分布平坦均匀。这一设计彻底瓦解了模型仅凭开头几秒抽样帧做投机推测的捷径，迫使模型在整个长视频时空上下文跨度内持续保持高保真检索与理解。

**3. 平衡难干扰项与对抗选项注入：粉碎选择题启发式排除策略**
针对标准 4 选 1 选择题中选项区分度低、易被 LLM 浅层语言统计先验排除的问题，MMOU 采用了 10 选项（1 个真值 + 9 个强干扰项）的高难度选择题范式。利用 GPT-5.2 在结合问题、金标答案以及全片视频元数据的条件下生成 9 个高混淆度干扰项。其核心机制在于采用严格的平衡结构：其中 4 个干扰项为“视频内真实发生（In-Video）”但属于其他时段或动作的混淆事实，用于针对只捕捉到部分画面/声音的模型；另 5 个干扰项为语义高度契合但“视频外虚构（Out-of-Video）”的合理伪造选项。此外，借鉴抗投机评测思路，在测试集中随机抽取 13% 的样本将真实答案替换为“以上均不是（None of the above）”，另在 13% 的样本中将某个错误干扰项替换为该选项。干扰项质量实证分析表明，模型在做错时有高达 77%~91% 的概率掉入“视频内混淆”陷阱（远超随机猜测的 44.4%），证明该干扰项机制成功倒逼模型执行深层音视频真值验证。

**4. 开放式生成评测与轻量化判官蒸馏：解耦识别与表述的真实能力剖析**
为了探究多模态模型是真正具备物理世界认知还是仅仅擅长基于给定选项做模式识别与排除，MMOU 进一步引入了开放式生成评测（Open-Ended Evaluation）。评测摆脱预设选项，要求模型在接收长视频与提问后自由生成自然语言回答。评估体系由四维评分细则（正确性 Correctness、完整性 Completeness、忠实度/抗幻觉 Faithfulness、清晰度 Clarity）构成，满分 1-5 分。鉴于事实正确性对推理任务的决定性权重，综合得分采用非均匀加权公式定义：
$$
\text{Overall} = 0.5 \times \text{Correctness} + \frac{0.5}{3} \times \bigl(\text{Completeness} + \text{Faithfulness} + \text{Clarity}\bigr)
$$
评测既支持以 GPT-5 作为全模态字幕辅助的高级判官（LLM Judge），同时研究团队通过对 ShareGPT 格式的错误类型控制微调，成功蒸馏出轻量级专有评估模型 Qwen-3.5-0.8B（采用 LoRA 指令微调），在本地即可高效、可复现地完成与专有前沿裁判高度一致的四维自动化评估。

## 实验关键数据

### 主实验
在涵盖 20+ 款闭源商业模型、开源全模态模型、纯视觉模型、纯音频模型及级联系统的全量 Test 集（15,000 道多选题，10 选项，随机基线仅 10.0%）评测中，各主流模型的整体及跨领域、跨时长表现对比如下：

| 模型类型 / 方法 | 类别 | Overall (全部) | 视频时长 <5min | 视频时长 5-10min | 视频时长 >30min | 体育 (Sports) | 学术 (Academic) | 恶作剧 (Pranks) |
|---|---|---|---|---|---|---|---|---|
| 人类基准 (Human Baseline) | 人工上限 | 84.3 | 87.2 | 85.6 | 81.5 | 86.3 | 83.5 | 83.9 |
| 随机基线 (Random Selection) | 盲猜 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 |
| **Gemini 2.5 Pro** | 闭源全模态 | **64.2** | 62.2 | 66.2 | 58.5 | 61.2 | 71.4 | 71.0 |
| Gemini 2.5 Flash | 闭源全模态 | 55.8 | 55.9 | 57.4 | 45.6 | 56.2 | 57.5 | 54.3 |
| **MiniCPM-o 4.5** | 开源全模态 | **46.8** | 48.1 | 49.8 | 9.1 | 50.7 | 43.6 | 35.1 |
| Qwen3-Omni-30B-A3B-Instruct | 开源全模态 | 46.0 | 48.2 | 47.9 | 43.6 | 50.3 | 40.3 | 27.4 |
| Qwen2.5-Omni-7B | 开源全模态 | 31.3 | 35.4 | 32.6 | 22.6 | 35.8 | 26.4 | 20.4 |
| Phi-4 Multimodal | 开源全模态 | 31.4 | 33.6 | 32.0 | 27.9 | 34.9 | 27.1 | 24.5 |
| Gemma 3n | 开源全模态 | 30.7 | 33.8 | 31.3 | 27.5 | 36.6 | 23.4 | 26.3 |
| Video-LLaMA 2 | 开源全模态 | 24.8 | 26.7 | 25.9 | 22.7 | 27.1 | 24.7 | 23.3 |
| OmniVinci | 开源全模态 | 24.7 | 28.4 | 26.1 | 9.9 | 27.9 | 27.6 | 19.1 |
| Baichuan-Omni-1.5 | 开源全模态 | 23.2 | 28.9 | 25.2 | 8.5 | 27.9 | 21.9 | 16.9 |
| Qwen3-Omni-30B-Thinking | 开源全模态 (思考) | 19.4 | 20.4 | 20.1 | 18.2 | 20.3 | 23.9 | 11.8 |
| Qwen3-VL-32B-Instruct | 纯视觉 (Video-Only) | 44.0 | 44.5 | 45.3 | 44.1 | 47.8 | 37.2 | 41.9 |
| Qwen3-Omni-30B-A3B (Audio-only) | 纯音频 (Audio-Only) | 35.6 | 40.6 | 36.7 | 34.5 | 35.9 | 38.9 | 33.1 |
| Audio Flamingo 3 | 纯音频 (Audio-Only) | 17.7 | 18.7 | 19.1 | 13.9 | 18.7 | 15.6 | 11.1 |
| Qwen3-(VL+O-A) + Qwen3-235B | 级联系统 (Cascaded) | 33.1 | 32.8 | 33.4 | 30.8 | 34.5 | 39.0 | 20.8 |
| Qwen3-235B | 纯文本 (Text-Only) | 37.5 | 40.5 | 37.6 | 36.4 | 40.8 | 29.7 | 28.4 |
| GPT-4.1 | 纯文本 (Text-Only) | 33.9 | 35.5 | 35.0 | 33.3 | 37.4 | 28.6 | 22.2 |

### 消融与分析实验：开放式生成评测与模态剥离剖析
通过在 Test 集上开展多维度开放式评测（满分 5.0，GPT-5 裁判）以及对错误模式的深入剖析，揭示了模型深层推理机理的局限：

| 模型名称 | 正确性 (Correct.) | 完整性 (Complete.) | 忠实度/抗幻觉 (Faithful.) | 清晰度 (Clarity) | 综合得分 (Overall) | 开放式错误中MCQ命中率 |
|---|---|---|---|---|---|---|
| **Gemini 2.5 Pro** | **3.71** | **3.86** | **3.80** | **4.62** | **3.90** | 21.1% |
| Qwen3-Omni-30B-Instruct | 2.27 | 2.34 | 3.36 | 4.62 | 2.86 | 13.5% |
| Qwen3-Omni-30B-Thinking | 2.31 | 2.55 | 2.45 | 4.05 | 2.66 | 13.5% |
| OmniVinci | 2.06 | 2.17 | 3.06 | 4.40 | 2.64 | 12.9% |
| Audio Flamingo 3 | 1.77 | 1.86 | 2.99 | 4.03 | 2.37 | - |
| Gemma 3n | 1.71 | 1.92 | 2.48 | 4.15 | 2.28 | - |
| Qwen2.5-VL-7B-Instruct | 1.53 | 1.64 | 2.63 | 3.83 | 2.12 | - |
| Qwen3-VL-8B-Instruct | 1.30 | 1.41 | 2.06 | 3.18 | 1.76 | - |

### 关键发现
- **音视频强双向绑定的不可替代性**：单模态消融证实，即便是顶级纯视觉模型 Qwen3-VL-32B 在 MMOU 上也仅能达到 44.0% 的准确率，而纯音频模型 Qwen3-Omni 音频版仅为 35.6%，纯文本模型仅 33.9%~37.5%。这表明 MMOU 中的题目必须同时依赖画面动作与声音细节，任何单一模态都无法达成 SOTA 解题。
- **长序列时序遗忘与超长视频雪崩**：几乎所有开源模型在视频时长超过 30 分钟时均发生严重性能暴跌。例如 MiniCPM-o 4.5 在短视频（<5min）上保持 48.1% 的最高开源表现，但在 >30min 视频上断崖式下挫至 9.1%（跌破随机猜测水平）；OmniVinci（9.9%）与 Baichuan-Omni（8.5%）亦出现类似崩溃，唯有 Gemini 2.5 Pro 依然能在 >30min 下维持 58.5%，凸显当前开源模型在超长序列上下文注意力与显存管理机制上的根本缺陷。
- **选择题表现对真实理解的严重高估**：开放式评测表明，多数模型在流畅度与清晰度（Clarity 均达 4.0 以上）上表现优异，但在事实正确性（Correctness）上全面不及格（开源最高仅 2.31/5.0）。在开放式回答极其糟糕（<2 分）的题目中，Gemini 2.5 Pro 仍能在选择题形式下猜对 21.1%，证明传统多选题提供的选项支架掩盖了模型未能真正推导事实的假象。
- **推理技能的非均衡瓶颈**：在技能细分统计中，所有模型在计数推理（Counting，Gemini 2.5 Flash 仅 55.5%）与时序关联追踪（Temporal Understanding）上得分最低，而在全局综合理解（General Holistic Reasoning）上得分相对较高，说明当前全模态模型善于捕捉全局模糊氛围，但在精细的时空离散计数与事件前后因果链追踪上依然严重欠缺。

## 亮点与洞察
- **大规模真实长时程全模态基准**：MMOU 首次将音视频全模态评测推进到万级视频（11,877 段）与两万道深度题目的超大规模，时长跨越至两小时以上，构建了迄今为止最严苛的长视频跨模态评估集。
- **双轨抗投机干扰项生成与质检**：精心配置“4 个视频内真实混淆项 + 5 个视频外虚构项 + None 选项对抗注入”，促使错误选项中有超过 80% 属于视频内细节混淆，从算法机制上杜绝了利用浅层语言共现与排除法破题的投机可能。
- **可本地复现的微调评估轻量级判官**：除了依赖顶级专有裁判外，论文探索了基于 Qwen-3.5-0.8B 进行定向指令微调以对标 GPT-5 评分标准，为社区提供了可低成本私有部署的四维评测方案。

## 局限与展望
- **网络公开视频的潜在数据污染**：评测视频均源自公开网络平台（如 YouTube），无法彻底排除部分前沿闭源或开源模型在预训练或多模态指令微调阶段已见过相关视频甚至元数据，存在一定的测试集泄露风险。
- **多选题形式与真实交互的偏差**：尽管设计了严密的 10 选项与开放式评测子集，多选题仍然无法完全模拟真实人类与智能体交互时的动态追问、交互澄清与长链多轮推理过程。
- **未来扩展方向**：后续工作计划将全模态理解从精选网络视频扩展到第一人称（Egocentric）具身场景与无人驾驶长时程时空推理，并进一步完善长视频开放式判官对微小事实幻觉的自动化量化度量能力。

## 相关工作与启发
- **vs WorldSense / DailyOmni**: 传统音视频基准视频时长大多在 40~140 秒以内，且问题常常侧重单模态主导。MMOU 将视频平均时长扩展到 522 秒以上，最长达 121 分钟，且通过专家双盲标注强制实现 100% 视听双向依赖，题目难度显著提高。
- **vs Video-MME / LongVideoBench**: 现有主流长视频基准主要关注视觉帧与转录文字，对环境声学信号与非语言音效视而不见。MMOU 将声学事件、语音与视觉信号置于完全同等的因果地位，补全了全模态长程推理的拼图。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立严格要求视听双模态强依赖的小时级长视频全模态推理基准，填补了多模态评测的关键空白。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 20+ 款前沿开源与商业模型，结合时长、领域、13 种技能及开放式判官进行全景深度剖析。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰紧凑，标注规范与干扰项质量验证翔实，统计数据与图表严谨完整。
- 价值: ⭐⭐⭐⭐⭐ 为长视频与全模态多模态大模型的长上下文表征、跨模态线索绑定与训练优化提供了极具挑战性的检验标尺。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] VisualWorldBench: A Fine-Grained Multi-Task Benchmark for Evaluating Visual World Knowledge in MLLMs](https://papernotes.org/NeurIPS2026/multimodal_vlm/visualworldbench_a_fine-grained_multi-task_benchmark_for_evaluating_visual_world/)
- [\[NeurIPS 2026\] MDPBench: A Benchmark for Multilingual Document Parsing in Real-World Scenarios](mdpbench_a_benchmark_for_multilingual_document_parsing_in_real_world_scenar.md)
- [\[NeurIPS 2026\] Reinforcing VLAs in Task-Agnostic World Models](https://papernotes.org/NeurIPS2026/multimodal_vlm/reinforcing_vlas_in_task-agnostic_world_models/)
- [\[CVPR 2026\] MMSD3.0: A Multi-Image Benchmark for Real-World Multimodal Sarcasm Detection](../../CVPR2026/multimodal_vlm/mmsd30_a_multi-image_benchmark_for_real-world_multimodal_sarcasm_detection.md)
- [\[ICLR 2026\] WorldSense: Evaluating Real-World Omnimodal Understanding for Multimodal LLMs](../../ICLR2026/multimodal_vlm/worldsense_evaluating_real-world_omnimodal_understanding_for_multimodal_llms.md)

</div>

<!-- RELATED:END -->
