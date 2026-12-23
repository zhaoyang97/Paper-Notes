---
title: >-
  [论文解读] UrbanFeel：A Comprehensive Benchmark for Temporal and Perceptual Understanding of City Scenes through Human Perspective
description: >-
  [ICLR2026][多模态VLM][城市街景理解] UrbanFeel 构建了一个面向城市街景的多模态大模型评测基准，用 11 个任务、14.3K 个视觉问答样本同时考察静态场景识别、长期时序变化理解和安全/美观/富裕/活力等主观感知一致性，并发现当前 MLLM 在主观单帧判断上已接近人类，但在跨时间排序和城市演化推理上仍明显落后。
tags:
  - "ICLR2026"
  - "多模态VLM"
  - "城市街景理解"
  - "多模态基准"
  - "时序变化"
  - "人类感知"
  - "主观环境评价"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/multimodal_vlm/urbanfeela_comprehensive_benchmark_for_temporal_and_perceptual_understanding_of_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/multimodal_vlm/urbanfeela_comprehensive_benchmark_for_temporal_and_perceptual_understanding_of_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# UrbanFeel：A Comprehensive Benchmark for Temporal and Perceptual Understanding of City Scenes through Human Perspective

**会议**: ICLR2026  
**OpenReview**: [https://openreview.net/forum?id=OtLC2JNGZf](https://openreview.net/forum?id=OtLC2JNGZf)  
**代码**: https://github.com/Hejun0915/UrbanFeel  
**领域**: 多模态VLM  
**关键词**: 城市街景理解、多模态基准、时序变化、人类感知、主观环境评价  
**网页版**: [https://papernotes.org/ICLR2026/multimodal_vlm/urbanfeela_comprehensive_benchmark_for_temporal_and_perceptual_understanding_of_/](https://papernotes.org/ICLR2026/multimodal_vlm/urbanfeela_comprehensive_benchmark_for_temporal_and_perceptual_understanding_of_/)  

## 一句话总结
UrbanFeel 构建了一个面向城市街景的多模态大模型评测基准，用 11 个任务、14.3K 个视觉问答样本同时考察静态场景识别、长期时序变化理解和安全/美观/富裕/活力等主观感知一致性，并发现当前 MLLM 在主观单帧判断上已接近人类，但在跨时间排序和城市演化推理上仍明显落后。

## 研究背景与动机
**领域现状**：城市分析长期依赖遥感影像、街景图像和传统视觉模型来理解建成环境，例如识别道路、建筑、绿化、街区功能，或者估计城市视觉质量。随着 GPT-4o、Gemini、Qwen2.5-VL、InternVL 等多模态大模型的发展，研究者开始期待 MLLM 能直接读懂街景图像，并把这种能力用于城市规划、更新监测和人本城市治理。

**现有痛点**：已有城市多模态 benchmark 多数停留在静态、客观、单时间点任务上，例如地理定位、基础设施识别、导航或城市功能判断。这些任务能测试模型是否看见了道路和建筑，却很难回答两个更贴近真实城市研究的问题：第一，同一街区十几年间发生了什么变化；第二，这些物理变化是否改变了人对安全、美观、富裕和活力的感受。

**核心矛盾**：城市不是一张静态照片，而是带有长期演化轨迹和人类主观体验的复杂场景。街景图像虽然比卫星影像更接近人的视角，但多模态模型如果只在单帧识别上表现好，并不代表它能理解“翻新、衰败、扩张、绿化增长”这类时序过程，也不代表它的主观判断真的和人的感受对齐。

**本文目标**：作者希望建立一个更接近人类城市感知过程的评测框架，把任务拆成三个层次：先看模型能否识别静态场景元素和视角一致性，再看它能否理解同一位置跨年份的物理变化，最后看它能否在主观环境感知上给出与人类相近的判断和局部视觉证据。

**切入角度**：论文选择街景图像作为核心视觉来源，因为它天然是行人视角，能够捕捉建筑立面、道路维护、绿化、店铺、人车活动等与日常体验直接相关的细节。同时，作者收集单视角和全景街景，并覆盖 2007 到 2024 的长期跨度，使 benchmark 能同时测试空间视角、时间演化和主观感知。

**核心 idea**：UrbanFeel 的核心创新是把“城市物理变化”和“人类主观感知”放进同一个多模态评测基准里，用街景时序样本和人工感知标注检验 MLLM 是否真的具备以人为中心的城市理解能力。

## 方法详解
### 整体框架
UrbanFeel 不是提出一个新的 MLLM 模型，而是提出一个基准构建与评测流程。整体上，作者先从 11 个全球代表城市收集单视角与全景街景图像，再通过时空聚类、质量过滤和人工标注形成同一位置的多视角、多年份样本，随后围绕静态场景、时序变化和主观感知设计 11 个子任务，最后用统一协议评测 20 个闭源和开源 MLLM。

这个流程的关键在于：数据不是普通街景截图集合，而是尽量把“同一城市位置在不同年份、不同视角下的可比图像”组织起来；问题也不是只问“图里有什么”，而是逐步从客观识别推到变化解释，再推到和人类感受一致的主观判断。论文因此把 UrbanFeel 定位为一个 human-centered urban understanding benchmark，而不是单纯的城市 VQA 数据集。

### 关键设计
**1. 三层认知任务体系：从看见街景到理解城市变化与人类感受**

UrbanFeel 最重要的设计是把城市理解拆成三个递进维度。第一层是静态场景感知，考察模型能否识别街景中的主导元素，以及判断单视角图像和全景图像是否来自同一地点。这一层仍然接近传统视觉理解，但加入了街景视角一致性，使模型不能只靠物体标签答题。

第二层是时序变化理解，关注跨年份街景中的城市演化。模型需要识别结构变化、判断变化类型，甚至对多张图像按发展阶段排序。这里的难点不只是比较两张图的像素差异，而是要区分临时因素和长期变化，例如车辆、天气、拍摄角度不应被误认为城市更新，而建筑立面翻新、道路维护、绿化增长或拆建才是更稳定的变化线索。

第三层是主观环境感知，覆盖 beautiful、safe、wealthy、lively 四个维度。作者要求模型不仅给出判断，还要对应到局部视觉证据，例如用绿化、街道整洁度、照明、人流、商业活动、建筑维护状态等线索解释自己的判断。这样设计的价值在于，它把 MLLM 的“看图回答”推进到“是否像人一样感受城市环境”的层面。

**2. 多视角多时序街景构建：让城市样本具备可比较的历史轨迹**

UrbanFeel 从 Mapillary 和 Google Street View API 收集超过 4,000 张街景图像，覆盖 11 个城市和 2007 到 2024 的时间范围。城市选择兼顾全球北方和全球南方，例如 Paris、Washington, D.C.、Kuala Lumpur、Tolyatti 等，用来避免 benchmark 只反映单一地区的城市形态。

为了让跨时间比较成立，作者对图像做了时空组织。全景图会根据相机朝向旋转到真北方向，减少视角差异带来的噪声；图像会基于经纬度和时间戳做聚类，用 50 米阈值寻找同一城市位置附近的多视角、多年份序列。由于街景原始数据中常有室内图、模糊图、遮挡图和过曝图，作者还用 OneFormer 语义分割过滤天空占比过低的疑似室内样本，再配合人工过滤清理低质量图像。

这套构建方式解决的是城市时序 benchmark 的一个根本问题：如果样本不是同一地点、同一视角附近的历史序列，模型答对或答错都很难解释。UrbanFeel 通过空间聚类和方向标准化把样本变成可比对象，使后续的变化识别、时序排序和主观感知变化判断更有评测意义。

**3. 混合式问答生成与人工证据标注：兼顾规模、可解释性和主观一致性**

UrbanFeel 共包含 14.3K 个视觉问题，其中测试集约 11.0K，验证集约 3.3K。问题格式包括二分类判断、多选、排序和开放式问答。不同任务使用不同生成方式：同地匹配、未来视角预测等任务可以利用时空元数据和规则生成；变化类型识别先借助通用分割模型初始化，再人工校正；主观感知任务则完全由人工标注者编写。

主观任务的人工标注不是简单给一个“好/不好”的全局标签。标注者来自地理相关背景，并在 beauty、safety、wealthy、lively 四个维度上依据操作指南判断，同时标出支持判断的局部视觉证据。比如安全感可以看照明、步道、交通秩序、监控设施和是否有破败痕迹；富裕感可以看建筑现代程度、商业活动、基础设施维护和高端车辆等。

这种设计让 UrbanFeel 的评测对象不只是答案正确率，还隐含了“模型理由是否落在真实视觉证据上”的约束。对于主观环境感知尤其关键，因为安全、美观和活力都不是绝对标签，而是某个标注群体的共识倾向。论文也明确把这些标注视为参考标签，而不是跨文化通用真理。

**4. 统一评测协议与质量控制：把自由输出压回可复现指标**

MLLM 的输出往往很啰嗦，直接用字符串匹配会低估模型能力；但完全交给 LLM judge 又可能引入新偏差。UrbanFeel 因此采用混合评测策略：对判断、多选和排序题，先做严格标签解析和精确匹配；如果模型输出了长解释但没有干净标签，就用轻量 LLM 只抽取选项，不改变语义内容；对开放式问答，则用 Sentence-BERT 的语义相似度判断，阈值设为 $\tau=0.6$。

整体准确率定义为 $ACC=N_{correct}/N_{total}$。其中 objective tasks 的 $N_{correct}$ 来自标签或序列是否匹配，open-ended tasks 的 $N_{correct}$ 来自预测答案与参考答案的语义相似度是否超过阈值。作者还设置了人类 baseline：两组互不重叠的 10 名地理相关背景参与者分别负责标注和评测，减少标注者同时当评测者造成的偏差。

质量控制贯穿推理和样本筛选过程。模型推理时强制输出格式，自动评估后再对含糊或不合逻辑的样本进行人工复核、重分类或删除。这使 UrbanFeel 更像一个可复现的 benchmark 管线，而不是一次性问答集合。

## 实验关键数据
### 主实验
论文在 zero-shot 设置下评测 20 个 MLLM，包括 GPT-4o、Gemini-2.5-Pro 两个闭源模型，以及 DeepSeek-VL2、Qwen2.5-VL、InternVL3、LLaVA、Phi、Gemma、Aria、MiniCPM-V、Idefics3 等开源模型。总体结果显示，Gemini-2.5-Pro 的整体得分最高，达到 65.9，接近人类整体 67.4；GPT-4o 为 59.4，Qwen2.5-VL-72B 为 60.2。

| 模型 / 基线 | 整体得分 | TSR 时序排序 | GP 全局主观感知 | PCR 全景变化识别 | 主要观察 |
|--------|------|------|------|------|------|
| Human | 67.4 | 70.0 | 66.6 | 21.2 | 人类在长程时序排序最强，但对全景中的细小像素变化不敏感 |
| Gemini-2.5-Pro | 65.9 | 52.1 | 67.7 | 36.5 | 整体最接近人类，主观感知可达人类水平，但 TSR 仍落后 17.9 点 |
| GPT-4o | 59.4 | 38.9 | 60.2 | 40.5 | 静态和部分变化任务较强，时序排序明显不足 |
| Qwen2.5-VL-72B | 60.2 | 26.0 | 65.7 | 40.9 | 开源模型中整体较强，在 PCR 上显著超过人类 |
| Random | 31.5 | 3.9 | 51.0 | 19.5 | 多数任务远低于模型，说明 benchmark 不是靠先验偏置即可完成 |

这个表最核心的信息是能力分布不均。模型可以在某些静态识别或局部变化题上很强，甚至在全景像素级变化识别中超过人类；但一旦任务要求把多张街景按城市发展阶段排序，模型仍会大幅掉点。TSR 上 Gemini-2.5-Pro 为 52.1，人类为 70.0，统计分析显示差异显著，说明“长期城市演化理解”仍不是当前 MLLM 的稳定能力。

### 消融实验
论文最有价值的分析之一是 TSR prompt 消融：作者比较 Direct Sorting、General CoT 和 Re-Thinking 三种策略，结果发现显式推理并不总是提升城市时序理解，强模型反而常因过度解释而退化。

| 模型 | Direct Sorting | General CoT | Re-Thinking | 说明 |
|------|------|------|------|------|
| Phi-4 | 5.5 | 4.1 | 7.3 | 小模型略受益于 re-thinking，但绝对性能很低 |
| InternVL3-8B | 4.6 | 3.2 | 5.0 | 接近随机，难以处理多图时序关系 |
| Qwen2.5-VL-72B | 32.0 | 24.7 | 29.7 | CoT 反而降低准确率 |
| GPT-4o | 46.1 | 38.4 | 37.0 | 显式推理导致从 46.1 降到 37.0 |
| Gemini-2.5-Pro | 52.5 | 52.1 | 52.1 | 直接排序略优，推理提示没有带来收益 |
| o3 | 60.3 | 59.8 | 60.7 | 差异很小，仍低于人类 70.0 |
| Gemini-2.5-Pro-Thinking | 54.8 | 49.8 | 51.1 | thinking 版本在复杂提示下也会下降 |

作者把这个现象解释为 over-reasoning：模型为了构造合理的时序叙事，会放大临时噪声或幻觉细节，例如把植被大小、车流、路面状态误读成单调发展的证据，却忽略真正稳定的建筑结构和道路布局线索。这对城市任务尤其重要，因为城市演化不是简单的“越新越干净、越旧越破败”，还存在拆除、衰退、翻修和再开发。

### 关键发现
- UrbanFeel 的总体难点不在“看见图像里有什么”，而在跨视角、跨年份地组织证据。大多数模型在 TCR 等较直接任务上能达到较高准确率，但在 TSR 上明显崩塌，说明时间顺序推理仍是瓶颈。
- 主观环境感知呈现出有趣的“局部接近人类”现象。模型在 safe、beautiful、lively 等维度上能达到人类相当甚至更高的一致性，但 wealthy 维度平均低于人类约 10.1%，可能因为财富感知更依赖文化、地区和社会经济语境。
- 全景图并不一定比单视角更容易。虽然全景提供更大视野，但几何畸变和信息混合会增加 MLLM 负担；论文报告单视角平均比全景高 11.7 个百分点。
- 城市身份提示会影响主观判断。加入 Cape Town、Paris、Washington, D.C. 等假设城市身份后，不同模型的“美观/富裕/安全/活力”判断会发生变化，暴露出潜在地理偏见或语义先验。
- 人类与模型各有盲点。人类更擅长把城市变化放进合理时序中，模型更敏感于全景图中的细小像素级差异，因此 PCR 上模型能显著超过人类。

## 亮点与洞察
- UrbanFeel 的亮点在于把城市 benchmark 从客观空间理解推进到人类感知对齐。它不是只问模型“这里是不是有道路”，而是追问“这条街变了吗、怎么变的、这种变化是否让人觉得更安全或更有活力”。
- 三层任务体系很适合诊断 MLLM 的能力边界。静态感知、时序变化、主观感知分别对应识别、推理和对齐，结果能清楚显示模型到底在哪一层失败，而不是只给一个总体分数。
- 对主观任务加入局部视觉证据是一个可迁移设计。未来做医疗影像可信解释、遥感灾害评估、机器人场景理解时，也可以要求模型把判断落到可定位证据上，而不是只生成漂亮解释。
- 论文对 CoT 的负面结果很有启发。它提醒我们，在视觉时序任务中，更长的自然语言推理不一定等价于更好的视觉证据整合；有时直接让模型排序反而减少幻觉叙事。
- 城市身份干预实验把 benchmark 从“能力评测”扩展到了“偏见诊断”。对于城市治理场景，模型是否因为地名改变美观和富裕判断，本身就是需要被公开评估的风险。

## 局限与展望
- UrbanFeel 目前覆盖 11 个城市，已经比很多城市 benchmark 更丰富，但全球代表性仍有限，尤其是非洲、南美等地区不足。主观感知任务对文化背景敏感，这种地理不均衡可能影响结论泛化。
- 主观标注来自特定背景的标注者群体，虽然有指南和训练，但 beauty、safety、wealthy、lively 仍不是绝对真值。未来需要引入本地居民、跨文化标注和一致性分析，才能更可靠地解释“人类感知”。
- benchmark 关注可视变化，但缺少结构化社会经济和政策因果标签。例如一条街变得更整洁，可能来自新地铁、商业投资、治理政策或人口变化；仅凭图像很难支撑更深层因果推理。
- 当前任务更偏 atomic perception/reasoning，距离真实城市规划工作流还有距离。未来可以把多个 UrbanFeel 子任务组合成多轮评估，例如先识别变化，再解释感知变化，最后提出更新建议并校验偏见。
- 使用 Google Street View 全景图时，论文出于合规考虑不直接发布原始图像，而发布 Panorama ID 和检索脚本。这对复现实验是合理的，但也意味着后续用户需要自己的 API 访问条件。

## 相关工作与启发
- **vs CityBench / CityGPT / USTBench**: 这些 benchmark 主要评估城市基础设施、导航、功能建模或短时动态，更多关注静态/事件级城市理解。UrbanFeel 的差异在于引入多年街景序列和主观环境感知，把问题从城市客观识别扩展到长期演化与人类体验。
- **vs UrBench**: UrBench 强调多视角城市场景中的空间推理，而 UrbanFeel 进一步加入历史数据和 subjective perception，使模型不仅要识别空间，还要理解时间上的城市变化以及人的感受变化。
- **vs Place Pulse / 传统城市感知模型**: Place Pulse 这类工作通过众包比较训练传统模型来预测城市感知分数，通常是静态图像和判别式模型。UrbanFeel 则把主观感知做成 MLLM benchmark，并要求模型给出局部证据，适合研究解释性和人机感知对齐。
- **vs Visual Chronicles / 街景变化检测工作**: Visual Chronicles 用 VLM 从大规模图像集合中挖掘开放式视觉趋势，CityPulse、Street2Vec 等关注街景变化量化。UrbanFeel 更强调受控评测任务和统一指标，能系统比较不同 MLLM 在变化理解上的差异。
- **对后续研究的启发**: 如果要把 MLLM 用在智慧城市，不能只看单帧 VQA 成绩。更关键的是测试模型能否抵抗视角变化、避免把临时噪声当成发展趋势，并在主观判断中显式检查地理和文化偏见。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 把时序城市变化和主观人类感知放进同一个 MLLM benchmark，问题设定很有辨识度，但核心贡献是数据与评测设计而非算法突破。
- 实验充分度: ⭐⭐⭐⭐⭐ 评测了 20 个模型，覆盖闭源和开源系列，并有任务维度分析、视角分析、城市身份干预、推理提示消融和统计显著性检验。
- 写作质量: ⭐⭐⭐⭐☆ 主线清楚，任务动机和结果解释充分；不足是任务缩写较多，读者需要反复对照表格和附录才能完全掌握 11 个子任务。
- 价值: ⭐⭐⭐⭐⭐ 对城市智能、街景理解、多模态评测和 AI 偏见诊断都有直接参考价值，尤其适合作为未来人本城市 MLLM 评测的基础数据集。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] HumanPCR: Probing MLLM Capabilities in Diverse Human-Centric Scenes](humanpcr_probing_mllm_capabilities_in_diverse_human-centric_scenes.md)
- [\[CVPR 2026\] PosterIQ: A Design Perspective Benchmark for Poster Understanding and Generation](../../CVPR2026/multimodal_vlm/posteriq_a_design_perspective_benchmark_for_poster_understanding_and_generation.md)
- [\[NeurIPS 2025\] Face-Human-Bench: A Comprehensive Benchmark of Face and Human Understanding for Multi-modal Assistants](../../NeurIPS2025/multimodal_vlm/face-human-bench_a_comprehensive_benchmark_of_face_and_human_understanding_for_m.md)
- [\[ICLR 2026\] MME-Unify: A Comprehensive Benchmark for Unified Multimodal Understanding and Generation Models](mme-unify_a_comprehensive_benchmark_for_unified_multimodal_understanding_and_gen.md)
- [\[ICLR 2026\] Human-MME: A Holistic Evaluation Benchmark for Human-Centric Multimodal Large Language Models](human-mme_a_holistic_evaluation_benchmark_for_human-centric_multimodal_large_lan.md)

</div>

<!-- RELATED:END -->
