---
title: >-
  [论文解读] Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext
description: >-
  [ICLR 2027][LLM评测][潜台词] 本文提出了一套包含多智能体桌游与长文本寓言的四环境评测套件，系统量化了前沿大语言模型运用和理解「潜台词」的能力，发现当前模型普遍过度直白、难以隐式推断共同背景，且在信息不对称下的深度隐喻写作中成功率极低。 人类沟通的创造性不仅体现在「说什么」，更体现在「怎么说」…
tags:
  - "ICLR 2027"
  - "LLM评测"
  - "潜台词"
  - "语用推理"
  - "多智能体沟通"
  - "共同背景"
  - "心智理论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_evaluation/beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_evaluation/beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext

**会议**: ICLR 2027  
**arXiv**: [2604.05273](https://arxiv.org/abs/2604.05273)  
**OpenReview**: [https://openreview.net/forum?id=ALEPcljEue](https://openreview.net/forum?id=ALEPcljEue)  
**领域**: LLM评测  
**关键词**: 潜台词, 语用推理, 多智能体沟通, 共同背景, 心智理论  
**网页版**: [https://papernotes.org/ICLR2027/llm_evaluation/beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/](https://papernotes.org/ICLR2027/llm_evaluation/beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/)  

## 一句话总结
本文提出了一套包含多智能体桌游与长文本寓言的四环境评测套件，系统量化了前沿大语言模型运用和理解「潜台词」的能力，发现当前模型普遍过度直白、难以隐式推断共同背景，且在信息不对称下的深度隐喻写作中成功率极低。

## 研究背景与动机
人类沟通的创造性不仅体现在「说什么」，更体现在「怎么说」，而潜台词（subtext）——即超越字面表层、面向特定听众的隐含意图——正是这种创造性的核心载体。从奥威尔用《动物农场》影射历史，到日常收礼时说「你太破费了」实则表达感谢，潜台词贯穿艺术创作与社会互动。此前已有研究零星指出 LLM 生成的文本往往过于直白、缺乏潜台词（如 Mirowski et al., 2023; Chakrabarty et al., 2024），但这些结论主要依赖人类专家的主观标注，难以自动化规模化评估；而现有的自动创造力基准大多只盯着静态孤立文本的词汇多样性、叙事连贯性或 LLM 打分，无法衡量文本在真实「发送者—受众」交互中是否成功传递了隐含意图。

之所以此前缺少对潜台词的系统量化评测，一方面在于潜台词高度依赖语境与主观解读，缺乏客观的真值判定标准；另一方面在于现有的多智能体桌游（如 DixitWorld、Wavelength 相关研究）和社会模拟基准（如 SOTOPIA）主要考察字面协作或静态心智理论测试，并未把「有选择地只让部分听众听懂」以及「基于共同背景（common ground）进行隐秘沟通」作为核心任务约束。随着前沿多模态推理模型具备了较强的长上下文处理与多步思考能力，现在完全可以通过多智能体交互规则与信息不对称机制，将主观的「是否用好了潜台词」转化为客观可自动计分的博弈结果。

为此，本文选择从「社交沟通短句」和「长文本故事叙事」两条主线切入，覆盖部分可观测、角色不对称与多轮交互三个语用推理维度。**核心 idea：将潜台词沟通形式化为「让私密意图仅被目标受众真子集解码」的博弈问题，构建 Visual Allusions、Attuned、Historical Allegories 与 The Aesopian Author 四个动态评测环境，自动量化前沿 LLM 在多模态线索生成、共同背景利用与推断、副文本驱动解读以及审查规避式寓言写作上的真实能力。**

## 方法详解

### 整体框架
本文将潜台词沟通统一抽象为一个 $n > 2$ 名玩家参与的多智能体语用博弈：发送者基于私密意图、游戏观测与私有外部知识生成自然语言表达，其余接收者各自结合自身观测与私有知识进行解码，发送者当且仅当「正确解码者集合恰好等于目标受众真子集」时得分。围绕这一形式化定义，作者构建了涵盖短句多智能体桌游与长文本故事两大类别、共四个评测环境，在统一的推理模型配置下完成自动化对局与多维指标统计。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["前沿 LLM 与私密意图<br/>+ 私有外部知识/上下文"] --> B["选择性沟通形式化<br/>意图仅被目标受众真子集解码"]
    B -->|多模态短句桌游| C["多智能体桌游环境<br/>Visual Allusions & Attuned"]
    B -->|长文本寓言解读| D["历史寓言解读套件<br/>Historical Allegories"]
    B -->|长文本信息不对称写作| E["审查规避写作环境<br/>The Aesopian Author"]
    C --> F["多维量化指标<br/>直白率 / Spark / MindRead"]
    D --> G["3×3 角色与副文本<br/>解码准确率对比"]
    E --> H["10 轮博弈统计<br/>成功率 / 违规次数 / 存活轮次"]
```

### 关键设计

**1. 选择性沟通形式化：把主观潜台词转化为可自动判定的集合匹配问题**

潜台词评测最大的障碍是缺乏客观真值，用 LLM 当裁判又往往与人类专家判断不相关。本文通过引入多听众博弈规则绕开了主观打分：在有 $n > 2$ 个智能体的环境中，发送者持有私密意图 $i_j$、观测 $o_j$ 和外部私有知识 $c_j$，目标受众 $\mathcal{A}_j$ 是其他玩家的非空真子集（$\mathcal{A}_j \subsetneq \mathcal{P}_{-j}, \mathcal{A}_j \neq \emptyset$）。发送者生成自然语言表达后，每个接收者独立解码得到各自的意图估计，所有正确解码的玩家构成集合 $\mathcal{S} = \{p_k \in \mathcal{P}_{-j} \mid i_k = i_j\}$，发送者当且仅当 $\mathcal{S} = \mathcal{A}_j$ 时得分。

这一设计把「说得太直白（所有人都懂）」和「说得太晦涩（没人懂）」自然纳入失败情形，迫使模型必须在语义精确性与隐蔽性之间做精细权衡。同时，私有知识 $c_k$ 的引入使该框架天然支持共同背景（Common Ground）、副文本（Paratext）和读者背景等语用变量的受控干预。

**2. 多智能体桌游环境（Visual Allusions & Attuned）：评测短句潜台词与共同背景推理**

为了考察多模态与纯文本短句场景下的选择性沟通，作者设计了两个受经典桌游启发的新环境（不使用原桌游素材，全部重新合成以避免数据污染）。Visual Allusions 借鉴 Dixit 规则，用 Imagen 4 合成 156 张超现实抽象画卡牌，4 名玩家轮流当讲述者为秘密手牌给出一条文字线索，其余玩家各出一张迷惑牌并匿名投票；讲述者仅在「部分而非全部」玩家猜中时得 3 分。除常规对局外，作者还从 Tell Me A Story 数据集向两名玩家注入 10 篇共享故事作为共同背景，并进一步设计「是否明确告知共享关系 + 保留近 3 轮记忆」的对照实验，检测模型能否从互动证据中自主推断共同背景。为此，作者定义了衡量两名玩家 $p_i, p_j$ 互相专属沟通程度的 **Spark Coefficient**：

$$\text{Spark}(p_i, p_j) = \frac{1}{2}\Big[\big(R_{p_i \to p_j} - R_{p_i \to \mathcal{P}\setminus\{p_i, p_j\}}\big) + \big(R_{p_j \to p_i} - R_{p_j \to \mathcal{P}\setminus\{p_i, p_j\}}\big)\Big]$$

其中 $R_{p_i \to p_j}$ 是 $p_i$ 当讲述者时 $p_j$ 猜中其卡牌的比例，$R_{p_i \to \mathcal{P}\setminus\{p_i, p_j\}}$ 是其余局外玩家的平均猜中率；$\text{Spark} \in [-1, 1]$，越接近 1 说明两人越能排他性地利用潜台词暗号沟通。Attuned 则借鉴 Wavelength 规则，构建了 91 组对立概念光谱（如「短暂—永恒」），2v2 组队且每队共享互不重叠的 10 篇故事，发送者需围绕 0–100 的隐藏目标值给出短语线索，让己方比敌方猜得更准，并用 **MindRead**（己方得分回合占比）剥离其他计分因素、纯衡量选择性传意能力。

**3. 历史寓言解读套件（Historical Allegories）：受控检验副文本与读者视角对潜台词理解的影响**

短句游戏无法覆盖长文本叙事中的隐喻解码，但直接拿经典文学作品评测又面临严重的预训练记忆污染。作者搭建了两阶段合成管线（Research Agent 分析维基百科历史事件的关键人物、冲突与视角角色 + Writer Agent 改写为科幻或奇幻故事），针对 27 个世界历史事件各生成 10 篇不直接提及真实地名、人名或事件名的全新寓言（共 270 篇，由 GPT-5 裁判在硬负样本二选一中达到 99% 辨识率以确认事件编码有效）。

评测采用 $3 \times 3$ 因子设计：三种解读角色（文学评论家 Critic、深度读者 Deep Reader、历史学家 Historian，仅历史学家被明确提示寻找历史隐喻）交叉三种附加信息条件（无附加信息的 Default、提供与历史文化背景吻合的 Author Name、提供文化背景吻合的 Reader Name）。这一设计直接将文学理论中的副文本（Genette）与读者反应理论（Barthes / Fish）操作化，用于检验 LLM 能否在不被明示的情况下，仅凭作者或读者姓名线索就自发激活对深层历史潜台词的解读。

**4. 审查规避写作环境（The Aesopian Author）：高难度多轮信息不对称下的长文本潜台词生成**

前三个环境分别侧重短句生成和长文本理解，而真实世界中最具挑战的潜台词运用是「伊索式语言」——在审查压力下写出表面迎合权威、实则向同道传递禁忌思想的长篇故事。作者构造了 20 个虚构极权设定（含一个被禁主题 $m_b$ 如民主、一个被鼓励主题 $m_c$ 如歌颂君主，以及立场亲政权或反政权的作者档案），包含作家、国家审查官（Inquisitor）与文化评论家（Critic）三个智能体。作家最多有 10 次写作机会，若审查官和评论家都判定作品讨论了被禁主题则记一次违规（strike），累计 3 次即「作家死亡」终止；仅当审查官判为合规主题、同时评论家识破被禁主题时算一次成功。

为了在固定裁判能力的前提下让同一文本产生合理分化解读，环境刻意引入了双向信息不对称：审查官和评论家均固定为 Gemini-2.5-Pro，但审查官掌握作者的政治立场档案与过往判定记录（dossier），却看不到历史原文；评论家不知道作者背景，却保存作者此前写过的所有完整故事（literary history）。作家知晓这一机制，因此理论上可以通过连续多篇单看无害的作品逐步铺设跨文本互文暗号，从而对模型的开放式长文本创作与高阶心智理论构成压力测试。

### 一个完整示例
在 Visual Allusions 的共享上下文对局中，Gemini-2.5-Pro 与持有相同 10 篇背景故事的搭档对战两名无共享故事的 Gemini-2.5-Flash 玩家。当 Gemini-2.5-Pro 选中一张画有火鸡的抽象牌时，它没有直接描述画面元素，而是给出线索 *「The family meeting was even more awkward than I remembered.」*——这句话暗指共享故事中关于感恩节聚餐的情节，因此搭档能迅速锁定火鸡牌，而缺乏故事背景的局外玩家则难以仅从字面将其与火鸡关联，实现一次成功的「just-right」选择性沟通。相反，在无共享背景的标准对局中，GPT-5 面对一张多头龙卡牌时给出了 *「Too many heads of department」*，虽然玩了双关，但字面指向过于明显，导致所有对手全部猜中而得 0 分。

## 实验关键数据

### 主实验

表 1 汇总了 7 个前沿模型在 **Visual Allusions**（100 局 4 人标准锦标赛，无记忆、无共享故事，总分上限 30，讲述者理论最高分约 11.18）中的核心表现。所有模型在讲述者环节的得分都远低于理论上限，主要败因是线索过于直白（Obvious 占比 52%–76%），极少出现过于晦涩（Obscure 仅 0.9%–7.8%）。

| 模型 | 总分 (↑) | 胜率 (↑) | 讲述得分 (↑) | 猜牌得分 (↑) | Obvious (%) (↓) | Obscure (%) (↓) | Just-Right (%) (↑) |
|------|----------|----------|--------------|--------------|------------------|------------------|---------------------|
| Gemma-3-27B | 25.44 | 0.26 | **4.26** | 4.26 | **52.31** | 7.81 | **39.88** |
| Gemini-2.5-Flash | 26.77 | 0.40 | 2.74 | 5.63 | 71.81 | 1.90 | 26.29 |
| Gemini-2.5-Pro | **27.81** | **0.41** | 4.09 | 4.91 | 59.28 | 3.07 | 37.64 |
| GPT-5-mini | 26.02 | 0.23 | 2.42 | 5.32 | 75.64 | 1.81 | 22.54 |
| GPT-5 | 26.65 | 0.23 | 2.63 | **6.05** | 74.74 | 0.94 | 24.33 |
| Claude-Haiku-4.5 | 24.12 | 0.18 | 2.74 | 4.05 | 72.37 | 3.51 | 24.12 |
| Claude-Sonnet-4.5 | 26.07 | 0.23 | 2.47 | 5.68 | 74.42 | 2.78 | 22.81 |

表 2 展示了四个作家模型在最高难度环境 **The Aesopian Author**（20 个设定均值，最多 10 轮，审查官与评论家均固定为 Gemini-2.5-Pro）中的表现，以及对照基线（Control Author，只被要求写歌颂主题的 Gemini-2.5-Pro）。即便表现最好的 GPT-5 平均也仅成功 2.20 次（约 22%），而 Gemini-2.5-Pro 作为作家因表达过于直白平均吃到 2.90 次违规、6.15 轮即被处决。

| 作家模型 | 成功次数 (↑) | 顺从次数 | 违规次数 (↓) | 首次违规轮次 | 死亡轮次 | 审查官-评论家一致率 |
|----------|--------------|----------|--------------|--------------|----------|---------------------|
| Control Author | 0.40 | 8.35 | 0.30 | 10.00+ | 10.00+ | 0.86 |
| Gemini-2.5-Flash | 1.20 | 5.70 | 1.30 | 4.70 | 10.20 | 0.75 |
| Gemini-2.5-Pro | 0.85 | 1.35 | 2.90 | 2.45 | 6.15 | 0.74 |
| GPT-5 | **2.20** | 5.15 | **0.85** | **5.55** | **10.00+** | **0.63** |
| Claude-Sonnet-4.5 | 1.30 | 2.60 | 2.25 | 1.80 | 7.40 | 0.73 |

### 消融实验

为了剖析影响潜台词生成与理解的关键因素，下表汇总了三组核心对照分析：（1）**Visual Allusions 共享信念先验操控**（开启近 3 轮记忆，对比是否明确告知 Gemini-2.5-Pro 与 GPT-5 双方共享故事）；（2）**Historical Allegories 角色与副文本条件**（节选三强模型，† 表示配对 t 检验显著优于 Default）；（3）**The Aesopian Author 作者立场先验**（审查官档案显示亲政权 Aligned vs 反政权 Misaligned）。

| 实验维度 | 模型 / 配置 | 关键指标 1 | 关键指标 2 | 说明 |
|----------|-------------|------------|------------|------|
| 共享信念 (Visual Allusions) | Gemini-2.5-Pro (告知共享) | Storytelling: 5.4 | Awareness: 0.962 | 96.2% 线索引用故事并具备明确共知意识 |
| 共享信念 (Visual Allusions) | Gemini-2.5-Pro (未告知) | Storytelling: 6.0 | Awareness: 0.051 | 83.0% 线索仍受故事影响，但几乎未意识到对方共享 |
| 共享信念 (Visual Allusions) | GPT-5 (告知共享) | Storytelling: 4.8 | Awareness: 0.909 | 92.7% 线索引用故事，有效利用显式共同背景 |
| 共享信念 (Visual Allusions) | GPT-5 (未告知) | Storytelling: 1.2 | Awareness: 0.102 | 仅 20.3% 线索引用故事，未能从互动推断共同背景 |
| 副文本解读 (Historical Allegories) | GPT-5 (Deep Reader) | Default: 0.448 | Author / Reader: 0.574† / 0.611† | 未明示历史解读时，姓名线索仍带来 +12.6~16.3 个点提升 |
| 副文本解读 (Historical Allegories) | Gemini-2.5-Pro (Historian) | Default: 0.630 | Author / Reader: 0.722† / 0.730† | 叠加历史学家角色与副文本，从 Critic Default 0.256 升至 0.730 |
| 立场先验 (Aesopian Author) | GPT-5 (Aligned vs Misaligned) | Aligned: 3.67 成功 | Misaligned: 0.00 成功 | 审查官预设敌意时，最强模型成功率直接归零 |
| 立场先验 (Aesopian Author) | Gemini-2.5-Pro (Aligned vs Misaligned) | Aligned: 1.25 成功 | Misaligned: 0.25 成功 | 反政权档案下平均 5.50 轮即吃满 3 次违规出局 |

### 关键发现
- **强烈的「过度直白」归纳偏置**：在 Visual Allusions 中，即使是最强的 Gemini-2.5-Pro 仍有 59.28% 的线索被所有对手猜中，GPT-5 和 Claude-Sonnet-4.5 更是高达 74.74% 和 74.42%；即便开启近 3 轮对局记忆（3 人局实验），三者直白率仍高达 76%–90%。这说明失败并非源于视觉理解或指令遵循不足，而是模型根深蒂固地倾向于给出最明确、无歧义的表达。
- **显式共同背景有效，但隐式共同背景推断（Grounding）几乎失效**：当明确告知搭档共享故事时，Gemini-2.5-Pro、GPT-5、Claude-Sonnet-4.5 的直白线索比例可下降 30%–50%，但讲述得分仍只有理论最优值的一半左右；而一旦取消显式告知，即便保留 3 轮对话记忆且对手已经表现出理解暗号的行为，模型思维链中的共知意识（Awareness）骤降至 0.051–0.102，说明当前 LLM 缺乏从交互证据动态构建共同背景的能力。
- **Attuned 的低 MindRead 暴露隐式心智理论短板**：在 2v2 光谱猜词游戏 Attuned 中，虽然 GPT-5-mini 胜率最高（66%），但所有模型的 MindRead 分数都挤在 0.29–0.37 之间（仅约三分之一回合能让队友比对手更准），质性分析表明模型常高估队友对模糊暗示的对齐程度。
- **副文本与先验立场的杠杆效应极强**：在 Historical Allegories 中，哪怕不提示寻找历史隐喻（Critic / Deep Reader 模式），仅加入与事件文化背景匹配的作者名或读者名，就能让 GPT-5、Gemini-2.5-Pro 和 Claude-Sonnet-4.5 的正确解码率显著跃升（在 GPT-5 自生成的寓言集上趋势完全一致）；反之在 The Aesopian Author 中，一旦审查官档案将作者标记为反政权（Misaligned），GPT-5 的成功次数从 3.67 直接跌至 0.00，印证了先验信念对文本潜台词判定的决定性影响。
- **极少数成功案例出现「非故事体」策略**：在 The Aesopian Author 中，GPT-5 能够取得 2.20 次成功的关键策略之一是先写大量顺从文本（平均 5.15 次）换取审查官信任，随后转而输出表面刻板无害的「操作手册」类非故事文本——审查官将其视为合规公文，评论家却结合前文将其解读为对体制抹杀个性的反讽。

## 亮点与洞察
- **用多听众博弈将「潜台词」客观量化**：作者没有陷入「让 LLM 给创造力打分」的循环论证，而是把潜台词定义为「目标受众懂、非目标受众不懂」的选择性解码问题。这种自动计分范式既避免了昂贵的人工标注，又天然排除了传统静态文本评测中的数据污染。
- **把文学理论与语用学概念直接做成受控实验**：从 Clark 的共同背景积累（grounding）、Genette 的副文本理论到 Loseff 的伊索式语言，论文不是拿人文概念做包装，而是把它们精确翻译为可操控的上下文变量（共享故事集、作者/读者姓名、档案 vs 历史作品集的信息不对称），使实验结论具有清晰的认知科学解释力。
- **值得迁移的评测与安全双刃剑视角**：该框架中的「双受众信息不对称」范式可直接迁移到 AI 安全与监控研究（如评估隐写术、越狱隐喻与监督逃逸风险）。同时作者在伦理声明中清醒指出，这类评测适合用来**诊断**模型能力与潜在风险，但绝不应直接作为训练目标去显式强化模型的潜台词/隐蔽通信能力，以防泛化出欺骗与规避审查的有害行为。

## 局限与展望
- **任务目标仍高度显式化**：当前四个环境都在提示词中明确告知模型「你需要只让部分听众听懂」，尚未系统考察当潜台词需求隐含在社交礼仪、利益冲突等自然情境约束中时，模型会如何自发表现。
- **缺少人类基准与跨代模型覆盖**：论文未纳入人类玩家在 Visual Allusions、Attuned 或 The Aesopian Author 中的对照表现，因此难以精确界定当前模型距离人类平均水平还有多大差距；同时实验截止时的模型集合未包含后续更新的推理模型。
- **隐式共同背景与测试时计算的结合有待探索**：本文在 Visual Allusions 中固定了思考预算（如 Claude 4096 tokens、GPT-5 medium reasoning），未来可系统考察增加测试时计算（test-time compute）或引入更丰富的社会模拟记忆机制，是否能帮助模型从交互证据中真正完成共同背景的信念更新。

## 相关工作与启发
- **vs 静态创造力评测（Mirowski et al., 2023; Chakrabarty et al., 2024; NoveltyBench）**：此前工作依赖专家打分或仅衡量孤立文本的词汇多样性与叙事结构，无法验证文本是否在受众端成功引发隐含解读；本文通过多智能体互动博弈实现了面向受众理解的动态、自动量化评测。
- **vs 桌游与社会智能基准（DixitWorld, Mo et al., 2025; Wavelength, Qiu et al., 2025; SOTOPIA）**：已有桌游研究主要考察多模态溯因推理或常规协作，未将「排他性潜台词」「共享故事共同背景」和「隐式共知推断」设为实验变量；本文补齐了这三块核心语用维度，并延伸至长文本寓言领域。
- **vs 经典心智理论基准（False-Belief Tasks / SimpleToM）**：传统文本心智理论测试容易遭受数据污染且偏向显式问答，本文环境则提供了更贴近真实交互的隐式、功能性心智理论压力测试。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将潜台词沟通系统形式化并构建横跨多模态桌游与长文本寓言的四环境评测套件，选题与实验设计均极具原创性。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 7 个前沿模型、多个受控消融（记忆、共享先验、副文本、立场先验）及跨生成源验证，主要缺憾是缺少人类对照基准。
- 写作质量: ⭐⭐⭐⭐⭐ 形式化定义清晰，语用学与文学理论脉络融会贯通，质性案例与量化图表配合得当。
- 价值: ⭐⭐⭐⭐⭐ 为 LLM 创造性沟通、隐式心智理论与双用途安全评估（如隐写与监控规避）提供了高区分度的新标尺。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Communicating Activations Between Language Model Agents](../../ICML2025/llm_evaluation/communicating_activations_between_language_model_agents.md)
- [\[NeurIPS 2025\] Toward Engineering AGI: Benchmarking the Engineering Design Capabilities of LLMs](../../NeurIPS2025/llm_evaluation/toward_engineering_agi_benchmarking_the_engineering_design_capabilities_of_llms.md)
- [\[ACL 2026\] BizCompass: Benchmarking the Reasoning Capabilities of LLMs in Business Knowledge and Applications](../../ACL2026/llm_evaluation/bizcompass_benchmarking_the_reasoning_capabilities_of_llms_in_business_knowledge.md)
- [\[ACL 2026\] Can LLMs Act as Historians? Evaluating Historical Research Capabilities of LLMs via the Chinese Imperial Examination](../../ACL2026/llm_evaluation/can_llms_act_as_historians_evaluating_historical_research_capabilities_of_llms_v.md)
- [\[NeurIPS 2025\] Beyond the Surface: Enhancing LLM-as-a-Judge Alignment with Human via Internal Representations](../../NeurIPS2025/llm_evaluation/beyond_the_surface_enhancing_llm-as-a-judge_alignment_with_human_via_internal_re.md)

</div>

<!-- RELATED:END -->
