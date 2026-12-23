---
title: >-
  [论文解读] MCHDoc: A Comprehensive Benchmark for Reading Multi-Carrier Chinese Historical Documents
description: >-
  [CVPR 2026][多模态VLM][中国历史文献] MCHDoc 把跨越 3000 多年、来自六种书写载体（古籍纸、简牍、书法宣纸、碑刻、缣帛、甲骨）的 15,724 张高分辨率历史文献整理成一个统一基准，模仿专家"先识别再考据校正"的工作流，设计了页级识别、字级识别、纯 LLM 后校正、知识库增强后校正四类任务，系统评测 20 多个开闭源 MLLM/LLM，发现即便顶级模型也很难做到跨载体泛化。
tags:
  - "CVPR 2026"
  - "多模态VLM"
  - "中国历史文献"
  - "OCR"
  - "后校正"
  - "MLLM评测"
  - "检索增强"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2026/multimodal_vlm/mchdoc_a_comprehensive_benchmark_for_reading_multi-carrier_chinese_historical_do/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2026/multimodal_vlm/mchdoc_a_comprehensive_benchmark_for_reading_multi-carrier_chinese_historical_do/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MCHDoc: A Comprehensive Benchmark for Reading Multi-Carrier Chinese Historical Documents

**会议**: CVPR 2026  
**论文**: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Sheng_MCHDoc_A_Comprehensive_Benchmark_for_Reading_Multi-Carrier_Chinese_Historical_Documents_CVPR_2026_paper.html)  
**代码**: https://github.com/blackprotoss/MCHDoc （论文承诺发布）  
**领域**: 多模态VLM / 文档识别基准  
**关键词**: 中国历史文献, 多载体OCR, 后校正, MLLM评测, 检索增强  
**网页版**: [https://papernotes.org/CVPR2026/multimodal_vlm/mchdoc_a_comprehensive_benchmark_for_reading_multi-carrier_chinese_historical_do/](https://papernotes.org/CVPR2026/multimodal_vlm/mchdoc_a_comprehensive_benchmark_for_reading_multi-carrier_chinese_historical_do/)  

## 一句话总结
MCHDoc 把跨越 3000 多年、来自六种书写载体（古籍纸、简牍、书法宣纸、碑刻、缣帛、甲骨）的 15,724 张高分辨率历史文献整理成一个统一基准，模仿专家"先识别再考据校正"的工作流，设计了页级识别、字级识别、纯 LLM 后校正、知识库增强后校正四类任务，系统评测 20 多个开闭源 MLLM/LLM，发现即便顶级模型也很难做到跨载体泛化。

## 研究背景与动机
**领域现状**：中国历史文献的数字化与释读长期依赖少数专家手工抄录加考据校正，过程极其耗时，且每种载体（甲骨、简牍、碑刻……）需要高度专门化的专家知识——精于明代刻本的人未必能准确转录商代甲骨。近期 MLLM/LLM 在中文文档上展现出潜力，于是自然要问：它们究竟能不能读懂这些跨载体的历史文献？

**现有痛点**：作者指出已有研究有三处不足。其一，多数工作偏重"文化分析"而非最基础的"读出文字"这一识别能力；其二，不少工作只做识别、忽视了"通过考据与引证做文本后校正"——而后校正恰恰是保证史料完整性、支撑可靠学术研究的关键环节；其三，现有中文历史文献基准载体单一、规模偏小，难以支撑对中国历史的系统性研究。

**核心矛盾**：历史文献的真实复杂性来自"载体异质性"——不同材质带来差异巨大的图像尺寸、版式、退化程度和字形风格，而过去的基准都只覆盖单一或少数载体，无法暴露模型在"跨载体泛化"上的真实短板。

**本文目标**：构建一个覆盖多载体、同时支持识别与后校正、规模足够大的综合基准，并在其上诚实地量出当前大模型的能力边界与失效模式。

**切入角度**：把评测设计成对专家工作流的镜像——专家先逐字识别，再查阅史料或凭领域知识订正。基准也据此拆成识别 + 后校正两大环节，后者还区分"只用模型内部知识"与"接入外部古籍知识库"。

**核心 idea**：用一个 15,724 页、六载体、横跨公元前 16 世纪到公元 20 世纪的大规模基准，配合四类任务和三套指标，把"大模型读历史文献"这件事做成可标准化、可复现、有史学根基的系统评测。

## 方法详解
MCHDoc 本质是一套数据集 + 评测协议，而非一个新模型，因此重点在"数据怎么收、知识库怎么建、任务与指标怎么定"，不存在多阶段的可训练 pipeline，这里用文字与公式讲清。

### 整体框架
基准由三部分拼成：① 跨六种载体的文献图像语料（含人工标注的碑刻子集）；② 一个超过 17 亿字、近 1.6 万部古籍的外部知识库；③ 四类评测任务 + 三套相似度指标。给定一张历史文献图像，模型要么直接输出整页文本（页级识别）或单字（字级识别），要么在已有识别结果上做后校正——后校正又分"只凭模型内部知识改"和"先从知识库检索相关史料、再据此订正"。整套设计刻意贴合专家"识别→考据→订正"的真实流程。

### 关键设计

**1. 六载体异质语料：把"跨载体泛化"做成可量化的硬骨头**

基准刻意覆盖材质与年代都差异极大的六类载体：古籍（麻纸，取自 M5HisDoc）、简牍（竹简，取自 DeepJianDu）、书法（宣纸，取自 CalliBench）、碑刻（石/金属，作者自采博物馆藏并人工标注）、缣帛（取自 Wa-net，因退化特殊只做字级）、甲骨（取自 OBI-Bench，殷墟出土，字级）。这种异质性直接体现在统计上（见 Tab. 2）：图像尺寸从甲骨碎片的 $77\times135$ 到古籍页的 $2327\times2039$ 横跨两个数量级；古籍单页常含数百字（200–1000 较均衡），而简牍、书法、碑刻多在百字以内。作者据此总结出三大挑战因子——像素尺度的巨大方差、字数分布的高度不均衡、跨载体的字形多样性，正是这三点让 MCHDoc 成为真正考验跨载体泛化的基准，而非单载体上的"刷分练习"。

**2. 碑刻人工标注与外部知识库构建：把"后校正"从口号变成可执行任务**

为提升载体多样性与时间跨度，作者对最难的碑刻（拓片）做了大规模人工标注：由受过古文字训练的标注员逐张转录，经同行复核，疑难字查证金石文献，分歧由第三方裁决，最后按朝代与碑名结构化归档。后校正任务则依托一个以"殆知阁"为主源的外部知识库——近 1.6 万部古籍、横跨经史子集等十大类、总字数逾 17 亿。由于古籍长度差异巨大，知识库采用自适应分层 chunking 策略来切分（细节在附录）。有了这个知识库，"带引证的后校正"才从抽象目标落地为可检索、可复现的评测环节。

**3. 四类任务 + 三套相似度指标：把专家工作流拆成可打分的环节**

四类任务依次是：页级识别（端到端读整页，是大规模数字化的主流范式）、字级识别（对页级精度 <15% 的难页裁出单字、每载体均匀采 500 个，弱化长程语言建模、聚焦视觉解码）、纯 LLM 后校正（把 Doubao 的页级输出喂给各 LLM、不许外检）、知识库增强后校正（接入金石知识库）。评测用三套字符串相似度指标：Accurate Rate $\mathrm{AR}=(N_t-D_e-S_e-I_e)/N_t$ 与 Correct Rate $\mathrm{CR}=(N_t-D_e-S_e)/N_t$（$D_e,S_e,I_e$ 分别为删除、替换、插入错误数，$N_t$ 为标注总字数，CR 不计插入错误故恒 $\ge$ AR），以及 $1\text{-NED}=1-\frac{D_{edit}}{\max(L_{pred},L_{true})}$（$D_{edit}$ 为 Levenshtein 编辑距离，值越高越相似）。⚠️ 三套指标的具体公式以原文为准。为反映实用性，因模型限制/网络/API 安全拦截而缺失的预测（总占比 <3%）一律按 0 分计入。

## 实验关键数据

### 主实验
基准对比上，MCHDoc 在规模与覆盖度上明显超过既有数据集，且是唯一同时支持 OCR 与后校正、且覆盖全部六载体的基准。

| 基准 | 规模 | 古籍 | 简牍 | 书法 | 碑刻 | 缣帛 | 甲骨 | OCR | 后校正 |
|------|------|------|------|------|------|------|------|-----|--------|
| M5HisDoc | 8,000 | ✓ | × | × | × | × | × | ✓ | × |
| CalliBench | 3,192 | × | × | ✓ | × | × | × | ✓ | × |
| AncientDoc | 3,000 | ✓ | × | × | × | × | × | ✓ | × |
| OBI-Bench | 1,500 | × | × | × | × | × | ✓ | ✓ | × |
| **MCHDoc（本文）** | **15,724** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

各载体统计反映出尺度与字数的巨大差异：

| 载体 | 规模 | 平均尺寸 | 平均字数 |
|------|------|----------|----------|
| 古籍 | 3,000 | 2327×2039 | 577 |
| 简牍 | 3,000 | 278×1834 | 14 |
| 书法 | 3,192 | 1211×1647 | 38 |
| 碑刻 | 5,152 | 691×1594 | 15 |
| 缣帛 | 881 | 114×162 | —（字级） |
| 甲骨 | 499 | 77×135 | —（字级） |

页级识别上，闭源 Doubao-Seed-1.6-VL 综合最强，但所有模型在简牍上都崩盘，凸显跨载体难题（数值为 AR/CR/1-NED，%）：

| 模型 | 古籍 (1-NED) | 简牍 (1-NED) | 书法 (1-NED) | 碑刻 (1-NED) |
|------|------|------|------|------|
| GPT-4o | 3.92 | 4.35 | 25.20 | 18.91 |
| GPT-5 | 6.87 | 10.42 | 31.23 | 50.86 |
| Doubao-Seed-1.6-VL | 56.52 | 18.82 | 49.81 | ⚠️ ~68（原文表中碑刻列） |

### 消融实验
这里"消融"对应按任务/设置切换观察模型行为的对比：

| 任务设置 | 关键现象 | 说明 |
|----------|---------|------|
| 页级 vs 字级识别 | 字级下 InternVL3.5-1B(LoRA) 可媲美甚至超过更大通用模型 | 领域适配比单纯堆参数更重要，字级比页级更明显 |
| 纯 LLM 后校正 | 几乎所有 LLM 都拉低原始 1-NED，碑刻掉得最狠 | 无外部知识的盲目校正对高风险史料数字化"不安全" |
| 知识库增强后校正 | 古籍/书法多数模型明显提升，常超原始识别与纯内部校正 | 接入外部金石知识库后，带推理的变体反而更强 |

### 关键发现
- **简牍是最难载体**：无论页级还是字级，所有模型都表现糟糕，其严重退化与独特纹理仍是硬骨头；简牍上极低的识别质量还会拖垮下游后校正。
- **领域适配 ≈ 模型规模**：微调后的 Qwen2.5-VL-3B(SFT) 在难载体上几乎追平闭源 Doubao；参数放大并非单调增益，紧凑的领域适配模型常能与更大的通用模型抗衡。
- **推理是把双刃剑**：仅凭内部知识时，推理更激进的 Gemini/Deepseek 系列反而引入更大退化；一旦接入外部知识库，带推理的变体（如 Gemini-2.5-Flash-Think、Deepseek-V3.1-Think）又稳定优于非推理版——说明"有据可查"才是推理发挥正面作用的前提。

## 亮点与洞察
- **把专家工作流拆成可评测的四段式**：识别→纯内部校正→知识库校正的设计，让"读历史文献"这件原本依赖人的事变得可量化、可复现，且后校正这一被忽视的环节首次被系统纳入基准。
- **六载体异质性是真正的难点制造机**：用两个数量级的像素尺度差、高度不均衡的字数分布和巨大的字形多样性，把"跨载体泛化"做成了具体可测的指标，而不是空泛口号。
- **"内部校正不安全、外部校正才有效"的发现可迁移**：这一结论对任何高风险、需要事实依据的文本订正场景（古籍、法律、医疗）都有警示意义——盲目让 LLM 改文本可能越改越错，必须先检索可靠依据。

## 局限与展望
- **基准而非方法**：MCHDoc 只量出了问题、给出了分析方向，并未提出能跨载体泛化的新模型，真正的"解法"留给后续工作。
- **载体规模不均衡**：缣帛（881）、甲骨（499）样本量明显偏小且只能做字级，跨载体结论在这两类上的统计稳健性弱于古籍/碑刻。
- **后校正依赖单一识别源**：纯 LLM 后校正统一用 Doubao 的页级输出做输入，结论可能受这一特定识别器的错误分布影响；换不同识别源是否仍成立值得验证。
- **评测时间切片**：所有模型版本以 2025 年 10 月 1 日前发布为限，结论是某个时间点的快照，模型迭代后需重测。

## 相关工作与启发
- **vs M5HisDoc / AncientDoc**：它们都是单载体（古籍）大规模识别基准，只做 OCR；MCHDoc 把载体扩到六种、并首次加入后校正任务，规模也更大。
- **vs CalliBench / OBI-Bench / DeepJianDu / CIRI**：这些分别聚焦书法、甲骨、简牍、碑刻修复等单一载体；MCHDoc 把它们的载体整合进同一框架，并补上自采人工标注的碑刻，构成统一的跨载体评测。
- **vs 现代中文文本纠错（PLOME / GrammarGPT 等）**：现代汉语纠错模型因语法与语言结构差异，难以直接迁移到古文；MCHDoc 用接入古籍知识库的检索增强后校正路线，绕开了"现代纠错器读不懂古文"的障碍。

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个六载体、识别+后校正一体的中文历史文献基准，但本质是数据集整合+评测设计，非方法创新。
- 实验充分度: ⭐⭐⭐⭐⭐ 20+ 开闭源模型 × 四任务 × 三指标，跨载体分析细致、结论有据。
- 写作质量: ⭐⭐⭐⭐ 任务与指标交代清楚，分析有洞察；部分载体规模不均衡的讨论可更充分。
- 价值: ⭐⭐⭐⭐⭐ 为数字人文与历史文献 OCR 提供了标准化、有史学根基的硬基准，社区价值高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] MMSD3.0: A Multi-Image Benchmark for Real-World Multimodal Sarcasm Detection](mmsd30_a_multi-image_benchmark_for_real-world_multimodal_sarcasm_detection.md)
- [\[CVPR 2026\] Beyond Single Images: A Comprehensive Benchmark for Album-Level Vision-Language Understanding](beyond_single_images_a_comprehensive_benchmark_for_album-level_vision-language_u.md)
- [\[CVPR 2026\] Is your VLM Sky-Ready? A Comprehensive Spatial Intelligence Benchmark for UAV Navigation](is_your_vlm_sky-ready_a_comprehensive_spatial_intelligence_benchmark_for_uav_nav.md)
- [\[CVPR 2026\] Twin-T & TwintVQA: A Reliable Structure-Detail Separating VLM and a Comprehensive Benchmark for Chart and Table Tasks](twin-t_twintvqa_a_reliable_structure-detail_separating_vlm_and_a_comprehensive_b.md)
- [\[ACL 2025\] AGRI-CM3: A Chinese Massive Multi-Modal Multi-Level Benchmark for Agricultural Understanding](../../ACL2025/multimodal_vlm/agri-cm3_a_chinese_massive_multi-modal_multi-level_benchmark_for_agricultural_un.md)

</div>

<!-- RELATED:END -->
