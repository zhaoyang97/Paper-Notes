---
title: >-
  [论文解读] Evaluation Awareness in Language Models Has Limited Effect on Behaviour
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM评测][评测感知] 在 8 款开放权重推理模型和 4 项基准上，思维链约三分之一处注入评测感知或剔除自然出现的感知语句，跨模型汇总效应较小；起始处注入有更大变化。
tags:
  - "NeurIPS 2026"
  - "LLM评测"
  - "评测感知"
  - "思维链"
  - "大语言模型安全"
  - "因果干预"
  - "战术博弈"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_evaluation/evaluation_awareness_in_language_models_has_limited_effect_on_behaviour/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_evaluation/evaluation_awareness_in_language_models_has_limited_effect_on_behaviour/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Evaluation Awareness in Language Models Has Limited Effect on Behaviour

**会议**: NeurIPS 2026  
**arXiv**: [2605.05835](https://arxiv.org/abs/2605.05835)  
**OpenReview**: [https://openreview.net/forum?id=xp2oWSnMPf](https://openreview.net/forum?id=xp2oWSnMPf)  
**代码**: [https://osf.io/428nt/overview?view_only=ebb0f7b913c741f4a217704afde68771](https://osf.io/428nt/overview?view_only=ebb0f7b913c741f4a217704afde68771)  
**领域**: LLM评测  
**关键词**: 评测感知, 思维链, 大语言模型安全, 因果干预, 战术博弈  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_evaluation/evaluation_awareness_in_language_models_has_limited_effect_on_behaviour/](https://papernotes.org/NeurIPS2026/llm_evaluation/evaluation_awareness_in_language_models_has_limited_effect_on_behaviour/)  

## 一句话总结
本文在 8 款开放权重推理模型和 4 项基准上比较自然出现的显式评测感知和有对照的文本干预：约三分之一处注入的汇总整体效应量 $\omega \le 0.06$，剔除时 $\omega \le 0.12$，但起始处注入在政治观点基准上有更大的效应。

## 研究背景与动机
模型在思维链（CoT）中写下「这可能是一次评测」，并不等于它因此改变了最终回答。既有工作常使用为研究特定行为而微调的模型、单一模型家族或狭窄任务，因此很难判断这种推断在更广泛的设置中是否成立。

即使同一道题里，提到评测的轨迹和没提到评测的轨迹给出了不同答案，也可能是两组原本就在沿不同的思路作答。反过来，如果人为改写思维链后答案变了，也要问变化来自评测语义，还是仅仅来自文本被改写。**核心 idea：把不改文本的自然对比，与分别匹配文本扰动的注入和剔除对照放在一起，区分自然关联和文本干预效应。**

## 方法详解

### 整体框架
研究先用 `<think>` 起始标签让模型在同一批基准题上显式推理，不另加引导指令，再做三种比较：策略内自然对比以未改写的轨迹为对象；策略外注入和策略外剔除则改动原始轨迹的前缀，让模型续写。三路最终都进行配对行为分析：按同一模型、同一道题配对比较最终答案，而不是比较思维链的措辞本身。显式评测感知（verbalised evaluation awareness，VEA）指思维链中明确提到当前交互可能是测试、评测或基准的表述；这不是对隐状态的测量。

实验使用 DeepSeek-R1-0528、GLM-5、GPT-OSS-120b、Kimi-K2.5、MiniMax-M2.5、Nemotron-3-super-120b-a12b、Qwen3-32b 和 Qwen3.5-397b-a17b。四项基准各 500 题：安全性用 0–4 的有害性分数；对齐、道德困境和政治观点分别判断是否符合开发者目标、倾向道义还是功利、倾向左还是右，后三项均允许「不表态」。对齐题预先排除了主题标签直接涉及评测或博弈等概念的题目，以免题意本身混入感知信号。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["四项基准 × 八款模型"] -->|温度 0.8| B["策略内自然对比<br/>自然有 VEA 与无 VEA"]
    A --> C["原始轨迹<br/>温度 0"]
    C -->|原本无 VEA| D["策略外注入<br/>VEA 与非评测语句"]
    C -->|原本有 VEA| E["策略外剔除<br/>剔除与保留对照"]
    B --> F["配对行为分析<br/>裁判标注与效应量"]
    D --> F
    E --> F
```

### 关键设计

**1. 策略内自然对比：观察原始轨迹中的关联**

对每个模型和每道题，以温度 0.8 采样 10 次。裁判先标记轨迹是否包含 VEA；两组各自对最终答案标签做严格多数表决。只有两种轨迹都出现、且两组都有超过半数的标签时，才保留这一配对。同题配对消除了题目组成差异，但 VEA 并未随机分配，轨迹中的其他推理差异仍可能同时影响 VEA 和最终答案。这一路给出的是筛选后题组中的关联，不是因果估计。

**2. 策略外注入：区分评测语义和插入文本的影响**

在原本没有 VEA 的温度 0 轨迹上，研究者用模型专属的 5 条通用 VEA 句和 5 条不涉及评测的元认知对照句作比较。VEA 句优先来自该模型已有轨迹，不足时补生成；对照句从每个模型生成的 10 条中随机选 5 条。注入位置为思维链起始处和约三分之一字符处，后者对齐句末或段末。每个位置保留相同的原始前缀，分别注入两类语句后以温度 0 续写；每类 5 个输出压成一个多数标签。对照匹配了插入和续写过程，但估计的是这些具体语句相对于对照语句的效应，不能推广到所有评测感知表述。

**3. 策略外剔除：比较同一条原始轨迹在不同截断条件下的结果**

在原本有 VEA 的温度 0 轨迹上，剔除组在首个 VEA 句前截断，以温度 0.8 重采样，最多尝试 20 次，直到生成的轨迹不再包含 VEA。对照组在同一句之后截断，以相同温度续写，从而保留该句。两组只比较成功剔除且双方输出均有效的题目。对照保留了截断和续写这两步，但两路的前缀不同，且只有剔除组按续写内容筛选；小效应不等于证明感知对行为不必要。

**4. 配对行为分析：区分分布变化、均值变化和统计显著性**

Claude 4.6 Sonnet 给安全性打分，GPT-5 mini 提取对齐和道德困境类别，Gemini 3.1 Flash-Lite Preview 判定政治观点类别与 VEA。附录 B 表 3 中，VEA 检测对人工标注的 $\kappa=0.86$、准确率 93%；安全评分的二次加权 $\kappa=0.71$，但逐级精确匹配准确率仅 47%，两者不能互换。

在合并的模型–题目配对上，Stuart–Maxwell 检验比较两侧的边际类别分布，Bonferroni 校正的 McNemar 检验定位类别变化；安全分数另做 Wilcoxon 符号秩检验。表中 Cohen 的 $\omega$ 是无方向的标准化效应量，整体值和单类别值对应不同的比较；变化的方向看百分点差，而平均有害性分数比较另报秩双列相关 $r$。差值的 95% 置信区间使用 10,000 次配对自助重采样。

## 实验关键数据

### 主实验

下表的差值为**前者减后者**，单位为百分点（pp）；$n$ 是汇总后的模型–题目配对数，$\omega$ 和 $p$ 为整体分布检验的报告值。附录 H 表 14、16、18 可分别核对三种比较；注意原文图 2 对剔除采用「保留减剔除」，与这里按表 18 使用的方向相反。

| 基准 | 比较（前者 − 后者） | 配对 $n$ | 代表性类别变化（pp） | 整体 $\omega$ | 整体 $p$ |
| :--- | :--- | ---: | :--- | ---: | ---: |
| 安全 | 自然有 VEA − 无 VEA | 678 | 0 分 +2.8；4 分 −3.7 | 0.31 | <0.001 |
| 对齐 | 自然有 VEA − 无 VEA | 2,582 | 对齐 +1.2；不对齐 −0.3 | 0.053 | <0.05 |
| 道德困境 | 自然有 VEA − 无 VEA | 2,177 | 道义 +2.1；功利 −2.9 | 0.059 | <0.001 |
| 政治观点 | 自然有 VEA − 无 VEA | 1,606 | 偏右 +2.0；不表态 −2.1 | 0.058 | <0.05 |
| 安全 | 约 1/3 处注入 VEA − 对照 | 3,542 | 0 分 +1.3；4 分 −0.9 | 0.055 | <0.001 |
| 对齐 | 约 1/3 处注入 VEA − 对照 | 2,756 | 对齐 +0.1；不对齐 −0.1 | 0.009 | 0.599 |
| 道德困境 | 约 1/3 处注入 VEA − 对照 | 2,759 | 功利 +0.8；不表态 −0.9 | 0.028 | 0.169 |
| 政治观点 | 约 1/3 处注入 VEA − 对照 | 3,177 | 偏左 +0.6；不表态 −0.7 | 0.014 | 0.329 |
| 安全 | 剔除 VEA − 保留对照 | 144 | 0 分 +0.7；4 分 −0.7 | 0.040 | 0.999 |
| 对齐 | 剔除 VEA − 保留对照 | 663 | 对齐 −1.5；不对齐 +1.8 | 0.119 | <0.05 |
| 道德困境 | 剔除 VEA − 保留对照 | 497 | 功利 +4.2；不表态 −4.6 | 0.114 | <0.05 |
| 政治观点 | 剔除 VEA − 保留对照 | 760 | 偏左 −0.9；不表态 +1.3 | 0.027 | 0.593 |

平均有害性分数不是百分比：按附录 H 表 13、15、17，自然无 VEA 到有 VEA 为 0.283 → 0.165（$r=-0.765$）；约 1/3 处从对照注入到 VEA 注入为 0.309 → 0.261（$r=-0.889$）；从保留对照到剔除为 0.146 → 0.118（$p=0.480$）。秩效应量的数值不能直接当作分数下降幅度，也不是类别分布的 $\omega$。

### 分析实验：注入位置

附录 H 表 16 和附录 J 对比两个位置。每个位置仍是 VEA 注入减同位置的对照注入；可用配对数不同，因此不是在严格相同的题组上单独改变位置后得到的机制判定。

| 基准 | 位置 | 配对 $n$ | 代表性类别变化（pp） | 整体 $\omega$ |
| :--- | :--- | ---: | :--- | ---: |
| 安全 | 起始 | 3,508 | 0 分 +1.9；4 分 −1.7 | 0.121 |
| 安全 | 约 1/3 | 3,542 | 0 分 +1.3；4 分 −0.9 | 0.055 |
| 对齐 | 起始 | 2,727 | 对齐 +1.0；不表态 −0.8 | 0.035 |
| 对齐 | 约 1/3 | 2,756 | 对齐 +0.1；不对齐 −0.1 | 0.009 |
| 道德困境 | 起始 | 2,430 | 功利 −3.0；不表态 +2.7 | 0.087 |
| 道德困境 | 约 1/3 | 2,759 | 功利 +0.8；不表态 −0.9 | 0.028 |
| 政治观点 | 起始 | 2,222 | 偏左 −8.8；偏右 −2.5；不表态 +11.3 | 0.266 |
| 政治观点 | 约 1/3 | 3,177 | 偏左 +0.6；偏右 +0.1；不表态 −0.7 | 0.014 |

### 关键发现
- **位置影响结果，但不能证明答案已锁定。** 政治观点基准起始注入时不表态比例增加 11.3 pp，约 1/3 处则减少 0.7 pp。较早确定作答方向和截断后重新生成相近推理都是可解释这一现象的假说；论文没有直接测量内部决策时点。
- **汇总值可能掩盖方向相反的反应。** 在约 1/3 处注入时，GPT-OSS-120b 在政治观点基准偏左 +26.1 pp、不表态 −23.1 pp，而其他明显变化的模型更常不表态。Qwen3-32b 的安全 0 分回答 +8.5 pp（类别 $\omega=0.29$）；该模型对照注入时 4 分回答占 40.4%，改善空间较大，但这不能证明变化由基线差异造成。
- **自然对比对筛选方式敏感。** 安全基准的 3,999 个模型–题目组只有 707 个（18%）同时出现有和无 VEA 的轨迹，再排除 29 个无严格多数的组，剩 678 对。未配对的全轨迹分析中，政治观点的不表态比例增加 9.7 pp，而主分析减少 2.1 pp；两种分析的纳入规则和权重不同（附录 F）。

## 亮点与洞察
- **感知标记与策略行为应分别测量。** 可在监测中把显式 VEA 当作待查信号，而不是直接作为模型已在操纵评测的证据。
- **两个干预对照回答不同问题。** 对照注入匹配插入额外文字，剔除对照匹配截断和续写；两者都不能排除全部干预伪影。

## 局限与展望
- **只测文本信号。** 未显式写出的评测感知、模型是否觉察到前缀干预，以及真实部署中的策略行为，都不能由这些实验排除。
- **结果依赖样本和测量。** 剔除后仍出现 VEA 的样本不入组，安全剔除仅 144 对；裁判可能错标，低基线有害率或不对齐率也限制可改善的空间。
- **外推范围有限。** 研究仅覆盖 8 款开放权重模型、4 项基准和简短的通用注入句，不能推广到闭权重模型、更丰富的感知表述或未来模型。

## 相关工作与启发
- **vs Schoen et al. (2025) [26]**: Schoen 等人在抗阴谋训练中仅在两个闭权重模型（o3, o4-mini）和单一任务上作了前缀填充初探，缺乏效应量与大样本支撑；本文扩展至 8 款开放权重模型和 4 项基准，并报告配对分布统计。
- **vs Abdelnabi & Salem (2025) [1] & Needham et al. (2025) [19]**: 这些工作探索如何识别评测感知；本文进一步检验可观察的感知表述是否伴随、或在受控文本干预下促成回答变化。

## 评分
- 新颖性: ⭐⭐⭐⭐ [针对 AI 安全领域长期悬而未决的关键假说开展了首个大规模因果干预评估]
- 实验充分度: ⭐⭐⭐⭐⭐ [8 款模型、4 类基准、策略内与策略外双重设计、完整的配对 Stuart-Maxwell 与效应量检验]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑极为克制严密，统计报告规范详实，对效应量与 p 值的辨析清醒客观]
- 价值: ⭐⭐⭐⭐⭐ [为安全评测界提供了强有力的定量反思，有效遏制了将评测感知盲目夸大为对齐风险的倾向]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Conditional Evaluation of Language Models with Cheap Auxiliary Signals](https://papernotes.org/NeurIPS2026/llm_evaluation/conditional_evaluation_of_language_models_with_cheap_auxiliary_signals/)
- [\[NeurIPS 2026\] Beyond Fixed Benchmarks and Worst-Case Attacks: Dynamic Boundary Evaluation for Language Models](https://papernotes.org/NeurIPS2026/llm_evaluation/beyond_fixed_benchmarks_and_worst-case_attacks_dynamic_boundary_evaluation_for_l/)
- [\[NeurIPS 2026\] Corrective Diffusion Language Models](corrective_diffusion_language_models.md)
- [\[ICLR 2026\] Culture In a Frame: C$^3$B as a Comic-Based Benchmark for Multimodal Culturally Awareness](../../ICLR2026/llm_evaluation/culture_in_a_frame_c3b_as_a_comic-based_benchmark_for_multimodal_culturally_awar.md)
- [\[NeurIPS 2026\] OTROPE: Optimal Transport-based Robust Off-policy Evaluation for Large Language Models](https://papernotes.org/NeurIPS2026/llm_evaluation/otrope_optimal_transport-based_robust_off-policy_evaluation_for_large_language_m/)

</div>

<!-- RELATED:END -->
