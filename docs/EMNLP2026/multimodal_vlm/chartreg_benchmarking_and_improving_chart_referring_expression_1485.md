---
title: >-
  [论文解读] ChartREG++: Benchmarking and Improving Chart Referring Expression Grounding under Diverse referring clues and Multi-Target Referring
description: >-
  [EMNLP 2026][多模态VLM][图表指称表达定位] 针对现有图表指称定位基准受限于粗糙边界框、单一目标及狭隘提示线索的缺陷，本文提出了首个支持点/框/掩码多定位格式、多目标与13类多源线索的ChartREG++评测基准，并设计了无需LLM的Matplotlib内部Artist层级掩码合成管线，通过两阶段Set-of-Mark框架显著提升了图表指称分割定位性能。
tags:
  - "EMNLP 2026"
  - "多模态VLM"
  - "图表指称表达定位"
  - "多模态大模型"
  - "实例分割"
  - "Set-of-Mark提示"
  - "细粒度图表理解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/multimodal_vlm/chartreg_benchmarking_and_improving_chart_referring_expression_1485/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/multimodal_vlm/chartreg_benchmarking_and_improving_chart_referring_expression_1485/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ChartREG++: Benchmarking and Improving Chart Referring Expression Grounding under Diverse referring clues and Multi-Target Referring

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1485/)  
**领域**: 多模态VLM  
**关键词**: 图表指称表达定位, 多模态大模型, 实例分割, Set-of-Mark提示, 细粒度图表理解  
**网页版**: [https://papernotes.org/EMNLP2026/multimodal_vlm/chartreg_benchmarking_and_improving_chart_referring_expression_1485/](https://papernotes.org/EMNLP2026/multimodal_vlm/chartreg_benchmarking_and_improving_chart_referring_expression_1485/)  

## 一句话总结
针对现有图表指称定位基准受限于粗糙边界框、单一目标及狭隘提示线索的缺陷，本文提出了首个支持点/框/掩码多定位格式、多目标与13类多源线索的ChartREG++评测基准，并设计了无需LLM的Matplotlib内部Artist层级掩码合成管线，通过两阶段Set-of-Mark框架显著提升了图表指称分割定位性能。

## 研究背景与动机
随着多模态大语言模型在图表问答、图表解析和图表描述生成等任务上的爆发式进展，图表理解系统正逐渐走向实用化。然而绝大多数既有系统通常仅以纯文本形式输出最终答案或描述，缺乏将推论直接锚定到图表原始视觉证据上的能力，导致用户无法快速核验模型结论的可靠性与事实支撑。为了构建透明可信的图表交互系统，将细粒度视觉定位信号引入多模态推理链已成为必然趋势，包括利用视觉定位轨迹辅助问答推理的Point-RFT与ChartPoint，以及强调答案与支持证据区域联合输出的归因问答评测基准RefChartQA、ChartLens和DOGR。

尽管指称表达定位在自然图像中已被广泛用作诊断空间定位与多模态对齐能力的核心任务，但将其向图表领域迁移时，现有基准暴露出四个显著瓶颈：首先，已有工作几乎全盘采用轴对齐边界框作为证据表示，但在面对误差棒（error bars）、细折线等极度狭长或不规则图表图元时，边界框会引入大量背景噪声与空间混淆；其次，现有数据集中超过80%至90%的查询仅指向1到2个孤立实例，严重忽视了多目标实例联合引用的现实分布；再者，语言表达式过度依赖显式文本提示或简单的极值数据排序，无法反映真实图表交互中跨序列对比、局部形态模式、形状色彩与填充样式的多样化表达；最后，覆盖的图表图元类型通常极少（如RefChartQA仅覆盖3类），无法支持图表从低级图元到高级语义部件的多层级解析。

为打破上述限制，本文从评测基准构建与高质量监督数据合成两个维度协同攻坚。一方面，基于贴近真实科研图表分布的ChartMimic与ECDBench构建涵盖18类多粒度图元、均值9.7个目标、支持点/框/掩码全格式的ChartREG++评测基准；另一方面，直击图表实例分割掩码标注昂贵且繁复的痛点，创新性地发掘可执行Matplotlib代码内部绘图对象（Artist）层级与渲染像素之间的固有语义对齐，构建了一套无需LLM介入的高保真多粒度实例掩码合成管线。**核心 idea：通过解构Matplotlib内部Artist层级与API语义构建免LLM的细粒度实例掩码合成管线，并联合评测基准打造「候选生成+SoM多模态对齐」的两阶段图表指称分割定位系统。**

## 方法详解

### 整体框架
本文提出的方法包含两部分核心工作：其一是系统化构建覆盖多格式、多目标与多元线索的ChartREG++指称表达定位评测基准；其二是设计基于Matplotlib内部对象层级的免LLM掩码合成管线，并将其用于训练两阶段图表指称分割系统。

在评测基准构建中，研究团队定义了包含18类多粒度图表图元与3大类（13种子类）指称线索的分类体系，借助多源前沿LLM结合底层绘图代码生成精准的指称表达与目标对应关系，并通过两轮独立的人工校验确保语义无歧义且证据完备。在定位方法设计上，采用两阶段「检测-选择」（Detect-Select）架构：第一阶段由在合成掩码数据上微调的Mask2Former实例分割模型从输入图表中生成高召回的实例掩码候选；第二阶段利用Set-of-Mark（SoM）提示机制，将候选掩码带有独立数字标识叠加回原图，引导多模态大语言模型（MLLM）根据输入的自然语言指称表达直接筛选出匹配的目标候选集合。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图表图像 I 与指称表达 q"] --> B["Matplotlib内部Artist层级映射<br/>可执行绘图代码解析与渲染对象追踪"]
    B --> C["免LLM多粒度掩码与细粒度标签合成<br/>图元/部件/完整语义对象层级解构"]
    C --> D["Mask2Former图表候选掩码生成器<br/>在合成图表数据上微调生成高质量候选"]
    D --> E["Set-of-Mark标记叠加与多模态对齐<br/>MLLM根据多元线索筛选目标掩码集合"]
    E --> F["输出目标定位结果（点 / 框 / 掩码）"]
```

### 关键设计

**1. Matplotlib内部Artist层级映射：代码图元与渲染像素的无缝绑定**
传统自顶向下的SVG解析方法只能接触到缺乏高级语义的底层路径指令（如path或g），必须设计极为脆弱的后聚合规则，且难以区分视觉相似图元（如单点散点与折线上的标记点）。针对此瓶颈，本文直接切入Python执行环境，追踪Matplotlib绘图API所返回的具体Artist对象层次（如ax.plot返回的Line2D、ax.boxplot返回的BoxPlot集合）。通过在图形渲染流水线中拦截并抽取各个底层Artist及其子组件在画布坐标系中的实际绘制像素，构建了从代码变量到图像空间像素集合的直接确定性映射。

**2. 免LLM多粒度掩码与细粒度标签合成：多层级语义图元无歧义标注**
纯视觉提取往往无法对同构几何图元进行语义消歧，而依赖LLM推理图表内容又易引入幻觉且成本高昂。本文机制通过深度融合Artist元数据与调用上下文API语义，实现全自动化细粒度类别标注。例如，针对箱线图（BoxPlot），管线不仅能以整体语义单位提取包含胡须（whiskers）、端盖（caps）、中位线（median line）与矩形块（box patch）的「Full Box」完整掩码，还能逐层向下分解为独立的「BoxMedianLine」、「BoxPlot_Boxpatch」以及误差棒等原子部件掩码。对于折线标记与散点，系统依据创建函数是ax.plot还是ax.scatter赋予不同角色标签，完全摆脱了对LLM的依赖，实现了大规模可扩展的无人工高质量掩码合成。

**3. ChartREG++多维指称表达分类体系构建：多元线索与多目标约束解耦**
现有基准绝大部分样本属于单目标或依赖极端值排序，导致模型评测同质化严重。本文设计了覆盖三大类别共13个子维度的指称线索体系：数据特征（数值范围过滤、排序区间段选择、局部形态模式、跨序列关系）、视觉特征（色彩属性、形状样式、线条笔触样式、填充样式）以及文本定位特征（坐标轴标签、非数据刻度值及位置、图例条目及位置、子图标题标识、图表直接文本标注），并引入结合两类线索的混合特征。在表达生成中强制要求以特定图元主语开头（如“all bars whose left boundaries are strictly higher than 0.8”），约束描述必须严格依赖指定主线索，并经过两轮双人独立审核过滤歧义，使多目标（平均9.7个目标）与多线索得到系统化解耦评估。

**4. 基于SoM提示的两阶段图表指称分割系统：候选生成与语义对齐解耦**
端到端定位模型（如Sa2VA）在面对密集微小图表元素时无法区分独立实例且极易丢失细小线段，而通用分割大模型SAM3缺乏图表特异性常产生大量背景噪声或碎片。本文将密集分割转化为「高质量候选生成+离散符号选择」：在第一阶段使用由微调Mask2Former提供的候选掩码（相比SAM3具有针对细线和多粒度图元的精确感知）；在第二阶段通过Set-of-Mark机制将候选数字编号显式标记于图表上，多模态大模型只需在文本侧推理出满足复杂语言逻辑的编号子集，从而大幅降低了连续空间几何坐标回归的难度。

### 损失函数 / 训练策略
在掩码合成阶段，模型微调依托40K条来自ChartCoder的真实图表代码样本与ECDBench训练集，采用Mask2Former标准架构（像素解码器与基于Transformer的掩码查询解码器）。训练目标为标准的二值交叉熵损失与Dice损失加权求和，配合分类交叉熵损失：
$$\mathcal{L} = \lambda_{\text{cls}} \mathcal{L}_{\text{cls}} + \lambda_{\text{bce}} \mathcal{L}_{\text{bce}} + \lambda_{\text{dice}} \mathcal{L}_{\text{dice}}$$
在第二阶段推理评估时，输入图像叠加SoM编号后，多模态大模型采用贪婪采样（Greedy Sampling），完全基于零样本提示进行标签匹配，无需额外的文本对齐微调参数。

## 实验关键数据

### 主实验
在ChartREG++基准上评测了主流闭源商业模型与开源基础多模态模型在点定位、边界框定位及分割定位上的表现。表1展示了点和框定位评测结果（宏平均Precision、Recall、F1），表2汇总了实例分割定位的主对比表现。

| 评估格式与模型配置 | ECDBench P (%) | ECDBench R (%) | ECDBench F1 (%) | ChartMimic P (%) | ChartMimic R (%) | ChartMimic F1 (%) |
|---|---|---|---|---|---|---|
| **点定位 (Point-Based)** | | | | | | |
| Gemini3-Pro | 32.9 | 39.4 | 33.4 | 36.8 | 44.8 | 37.0 |
| GPT-5.2 | 18.3 | 24.2 | 18.7 | 31.7 | 40.3 | 30.5 |
| Molmo-v2-7B | 31.0 | 33.6 | 30.0 | 46.9 | 51.7 | 45.2 |
| Qwen3-VL-8B | 8.4 | 10.6 | 8.5 | 10.5 | 13.4 | 10.3 |
| **边界框定位 (BBox-Based)** | | | | | | |
| Gemini3-Pro | 24.2 | 23.9 | 23.9 | 30.3 | 29.8 | 29.8 |
| GPT-5.2 | 10.5 | 10.4 | 10.4 | 23.3 | 23.0 | 23.0 |
| Qwen3-VL-7B | 8.6 | 7.9 | 8.1 | 15.6 | 14.9 | 14.9 |
| Qwen3-VL-32B | 15.0 | 14.8 | 14.6 | 15.8 | 15.7 | 15.5 |
| InternVL3.5-8B | 2.2 | 2.0 | 2.0 | 5.8 | 5.4 | 5.5 |

在分割定位（Segmentation Grounding）任务上，对比了端到端Zero-shot模型、基于SAM3候选的两阶段Baseline以及基于本文合成掩码微调的两阶段方案：

| 评估范式与候选配置 | ECDBench P (%) | ECDBench R (%) | ECDBench F1 (%) | ChartMimic P (%) | ChartMimic R (%) | ChartMimic F1 (%) | mIoU_union (%) |
|---|---|---|---|---|---|---|---|
| Sa2VA-Qwen2.5-VL-7B (E2E) | – | – | – | – | – | – | 21.00 |
| Sa2VA-InternVL3-14B (E2E) | – | – | – | – | – | – | 24.00 |
| SAM3-SoM-QwenVL-32B | 28.18 | 24.22 | 25.01 | 29.55 | 21.55 | 22.91 | 22.13 |
| SAM3-SoM-InternVL3.5-30B-A3B | 24.57 | 21.44 | 21.84 | 24.05 | 18.39 | 19.16 | 18.79 |
| **Ours-SoM-QwenVL-32B (全部候选)** | **44.64** | **52.55** | **43.82** | **43.75** | **49.85** | **43.79** | **42.93** |
| Ours-SoM-InternVL3.5-30B-A3B | 34.60 | 35.58 | 34.25 | 41.81 | 40.88 | 37.29 | 34.70 |
| Ours-SoM-QwenVL-32B (Gold类别过滤) | 59.65 | 57.46 | 56.77 | 59.78 | 58.34 | 56.73 | 52.42 |
| Ours-SoM-QwenVL-8B (Oracle真值候选) | 75.85 | 66.85 | 67.86 | 76.35 | 68.14 | 68.38 | 64.26 |

在真实非Matplotlib渲染图表（ChartLens-ChartQA评估子集）上的跨域泛化能力测试如下表所示（使用Qwen3VL-32B作为Backbone）：

| 候选生成方法 | 水平柱状图 HBar F1 (%) | 垂直柱状图 VBar F1 (%) | 饼图 Pie F1 (%) | 折线与标记点检出率 (%) | 平均误检覆盖面积比例 (%) |
|---|---|---|---|---|---|
| ChartLens-SOM | 78.79 | 92.86 | 87.50 | 22.55 | 40.43 |
| SAM3-SOM | 36.36 | 78.90 | 84.97 | 3.92 | 0.02 |
| **Ours-SOM** | **90.91** | **88.74** | **94.52** | **75.49** | **1.43** |

### 消融实验
为严格解耦微调模型架构与掩码监督信号质量的影响，在保持相同Mask2Former架构、相同初始化及训练步数的前提下，对训练掩码监督来源进行了严格受控的消融对比（在ECDBench上评测实例分割指标）：

| 训练监督信号配置 | $AP_{[0.50:0.95]}$ | $AP_{50}$ | $AP_{75}$ | 核心说明 |
|---|---|---|---|---|
| Bbox-as-mask | 0.164 | 0.313 | 0.148 | 将外接框粗暴填充为矩形掩码，缺乏几何轮廓 |
| Bbox-prompt-SAM3-as-mask | 0.280 | 0.410 | 0.293 | 用外接框Prompt引导SAM3生成伪标签 |
| **Ours (像素级合成掩码)** | **0.313** | **0.462** | **0.315** | 利用Artist映射提取的高保真多粒度真值掩码 |

在COCO-style实例分割直接评测中（表9），Ours-Detection达到mAP 51.59%、$mAP_{50}$ 69.34%，极大超越了通用开集模型GroundingSAM2（mAP 0.58%）与SAM3-Detection（mAP 10.25%）。

### 关键发现
- **模型基线普遍低迷，基准极具挑战性**：即使性能最好的Gemini3-Pro与Molmo-v2-7B，在点定位和边界框定位下的F1也均低于50%；由于框定位需要更加严苛的几何约束，BBox-based F1普遍显著低于Point-based F1。
- **合成监督质量直接决定候选分割上限**：受控消融表明，即便SAM3在获得紧致框提示下生成的伪标签，训练出的模型性能（$AP_{50}=0.410$）依然远逊于直接由Artist合成的像素级掩码（$AP_{50}=0.462$），印证了细微图元（如误差棒、刻度线）的高保真几何形态是通用分割模型无法仅凭外部框弥补的。
- **线索类别性能分化明显**：细分分析揭示模型在感知型线索（视觉特征F1约为0.54-0.66、文本定位特征F1约为0.58-0.68）上表现良好，但在需要横向跨序列比对和数值逻辑推理的「数据特征」（Data Feature，F1仅约0.33-0.49）上遭遇断崖式下跌。
- **多目标与图表代码复杂度呈负相关**：随着图表代码行数增加（>100行代码）以及被指称目标实例数目增多（>25个），模型F1持续下滑，证明密集复杂场景下的多目标指称仍是多模态模型的核心短板。
- **Oracle上限尚存广阔空间**：即便在第二阶段喂入100%完美的Ground-Truth掩码（Oracle设置），QwenVL-8B的F1也仅达到67.86%，说明图表指称对齐任务中复杂语言推理与多标记匹配本身仍是极难的技术挑战。

## 亮点与洞察
- **巧妙利用Matplotlib渲染图元天然对齐**：摒弃复杂的启发式几何聚类和不稳定的LLM代码解析，直接利用内部Artist对象层次提取绘制像素，以零标注成本换取了绝对精准的多粒度像素级掩码。
- **图表指称表达维度全面升级**：首次将图表视觉定位从传统单一实例、单一轴对齐框推向「多目标（平均9.7个）+多格式（点/框/掩码）+多维线索（数据/视觉/文本13子类）」的全新评测广度。
- **开箱即用的跨域泛化能力**：虽然模型仅在Matplotlib生成的代码数据上微调训练，但在由完全不同的绘图引擎渲染的ChartLens-ChartQA真实图表集上，折线标记检出率由基线的22.55%跃升至75.49%，展现了极强的泛化鲁棒性。

## 局限与展望
- **图表库源头单一限制**：目前的掩码合成管线高度依附于Matplotlib的底层Artist API，对于D3.js、ECharts或Seaborn高级封装图表尚无法直接无损提取，未来需要向更多前端绘图库扩展。
- **缺乏端到端微调数据三元组**：当前合成数据集产出的主要是「图像-实例掩码」对，无法直接提供供端到端指称分割模型（如Sa2VA）端到端训练所需的「图像-自然语言指称表达-目标掩码」三元组，限制了E2E架构在图表领域的进一步演进。
- **复杂异构复合指称尚待探索**：目前基准仍假设单次查询所指向的目标属于同一图表类别（同构目标），无法直接一步定位类似「最高的柱子以及它顶端的数值标签和误差棒」等跨类型的异构复合实体。

## 相关工作与启发
- **vs ChartRef (Tjandrasuwita et al., 2025)**：ChartRef仅支持单目标边界框定位，依赖文本提示且需要LLM介入推断数据语义；ChartREG++支持点/框/掩码三种格式及平均9.7个多目标定位，覆盖13类丰富线索，且合成管线完全摆脱对LLM的依赖。
- **vs RefChartQA (Vogel et al., 2025) & ChartLens (Suri et al., 2025)**：RefChartQA与ChartLens关注归因问答（必须同时输出文字答案），其指称目标单一（平均1.8-2.1个）且90%以上依赖简单数据极值排序；ChartREG++将评测重心纯粹解耦至细粒度图元指称定位，涵盖大量形状、线条、填充等视觉特征与复合数据关系。
- **vs InfoDet (Zhu et al., 2026)**：InfoDet主要通过SVG解析生成目标检测框，但底层SVG的path/g缺乏图表语义对齐，无法构建多粒度部件关系；ChartREG++通过Python Artist层级自然保留了图元与其子组件（如箱线图整体与中位线）的语义隶属。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将图表指称定位系统化拓展至多目标、多线索与多格式，Artist层级免LLM掩码合成极具创意
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖闭源商业模型、主流开源模型、端到端与两阶段对比、细粒度子维度消融以及跨域真实图表评测
- 写作质量: ⭐⭐⭐⭐⭐ 问题论述层层递进，任务定义清晰严密，实验图表规范详实
- 价值: ⭐⭐⭐⭐⭐ 为可验证、可信赖的细粒度图表视觉理解提供了兼具评测基准与高质量监督生成的坚实底座

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] DOGR: Towards Versatile Visual Document Grounding and Referring](../../ICCV2025/multimodal_vlm/dogr_towards_versatile_visual_document_grounding_and_referring.md)
- [\[ICML 2026\] Referring Multiple Regions with Large Multimodal Models via Contextual Latent Steering](../../ICML2026/multimodal_vlm/referring_multiple_regions_with_large_multimodal_models_via_contextual_latent_st.md)

</div>

<!-- RELATED:END -->
