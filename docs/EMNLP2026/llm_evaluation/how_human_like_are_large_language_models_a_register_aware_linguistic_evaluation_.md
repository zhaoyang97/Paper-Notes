---
title: >-
  [论文解读] How Human-Like Are Large Language Models? A Register-Aware Linguistic Evaluation Framework
distinctions: [Oral]
description: >-
  [EMNLP 2026][LLM评测] 提出基于语域感知的语言学评测框架，将拟人度形式化为语域特定特征空间下的双样本检验问题，利用67项词汇语法特征与最大均值差异揭示大模型在微观语言学层面尚未实现真正拟人化。
tags:
  - "EMNLP 2026"
  - "LLM评测"
  - "拟人化评测"
  - "语域感知"
  - "计算语言学"
  - "最大均值差异"
  - "词汇语法特征"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_evaluation/how_human_like_are_large_language_models_a_register_aware_linguistic_evaluation_/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_evaluation/how_human_like_are_large_language_models_a_register_aware_linguistic_evaluation_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How Human-Like Are Large Language Models? A Register-Aware Linguistic Evaluation Framework

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.34/)  
**代码**: [https://github.com/BjoernNieth/Register_Aware_LLMs](https://github.com/BjoernNieth/Register_Aware_LLMs)  
**领域**: LLM评测  
**关键词**: 语域感知, 语言学评测, 最大均值差异, Biber特征, 人类相似度  
**网页版**: [https://papernotes.org/EMNLP2026/llm_evaluation/how_human_like_are_large_language_models_a_register_aware_linguistic_evaluation_/](https://papernotes.org/EMNLP2026/llm_evaluation/how_human_like_are_large_language_models_a_register_aware_linguistic_evaluation_/)  

## 一句话总结

提出首个语域感知的语言学评测框架，基于 67 项 Biber 词汇语法特征与核最大均值差异（MMD）构建双样本检验，揭示主流开源大模型在各类语域下的特征分布均显著偏离人类基线，且语言拟人度强烈依赖语域情境而非单纯由模型参数规模决定。

## 研究背景与动机

大语言模型的现有评估体系长期聚焦于下游任务性能、事实准确性或基准榜单得分，但很少在微观语言学层面系统探究模型生成文本到底在多大程度上接近真实人类的语言使用习惯。在现实语境中，人类语言产出具有天然的情境依赖性，交际目的、受众群体、交互模态以及生产环境等情境因素共同定义了语言的“语域”（Register）。即使一段机器生成的文本在事实与逻辑上完全正确，如果它背离了特定语域固有的词汇频率与语法共现模式，在人类读者看来依然会显得生硬失真，甚至破坏人机交互体验并偏离实际交际目的。

既有关于大模型语言学特征的分析工作存在显著局限。一方面，主流方法通常采用显式语域条件（例如让模型对一段长人类前缀进行续写），此时语域特征已在上下文提示中被显式触发，评测反映的仅仅是模型的续写模式而非其内在的语域表征认知；另一方面，多数文献仅对比单项特征的边际频率或借助不透明的黑盒神经网络嵌入（如 MAUVE），缺乏兼具严格统计检验与人类语言学可解释性的定量度量准则。

面对这些挑战，评测大模型拟人度需要摆脱粗粒度泛化分析，将语域作为评测的一等公民。**本文的核心 idea 是：将生成文本的拟人度形式化为语域特定特征空间下的双样本检验问题，通过隐式语域情境提示引导模型自主推断语域规范，并结合 67 项 Biber 词汇语法特征与最大均值差异（MMD）实现严密且具可解释性的量化评估。**

## 方法详解

### 整体框架

该框架的核心管线分为四个紧密协作的阶段：语域情境构建与数据生成、多维词汇语法特征抽取、特征标准化与核均值嵌入映射、以及双样本统计检验与人类可解释维度投影。对于任意目标语域，系统首先采样基准人类参考语料，提取其交际元数据以构造不泄露正文的自然语言指令；随后让受试大模型在零样本或少样本条件下自回归生成对应文本；接着利用词汇语法分析工具对人类与模型语料抽取 67 项标准化特征向量；最后在再生核希尔伯特空间（RKHS）中计算两者的最大均值差异，并与人类内部重采样置信区间对比。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["目标语域与情境元数据<br/>R = {r_1, ..., r_K}"] --> B["隐式语域条件生成<br/>元数据任务指令生成配对语料"]
    B --> C["67项Biber语言学特征抽取<br/>pybiber频数统计与长度标准化"]
    C --> D["特征空间标准化与核映射<br/>全人类基准Z-score与中位数启发式RBF"]
    D --> E["MMD双样本统计检验<br/>计算模型与人类距离及人类基准CI"]
    E --> F["Biber六大功能维度投影<br/>信息度/叙事性/说服力等细粒度归因"]
```

### 关键设计

**1. 隐式语域条件生成：消除直接续写诱导的捷径偏差**

现有研究多采用提供人类语料前缀让模型顺着续写的方式，但这混淆了模型的提示跟随能力与内在语域掌握程度。为解决这一痛点，本文提出隐式语域条件生成机制。系统严格隔离人类参考文本本身，仅将生成情境元数据（如口语对话中的参与者关系、社会背景、谈话活动；学术论文的标题与摘要；操作指南的步骤标题等）转化为自然语言提示指令。模型必须自主理解情境需求并合成符合语域风格的连贯文本。为保证公平性，在少样本设置下引入的示例同样采用不重合的异构上下文情境，确保模型是在语境抽象层面而非词面复制层面进行推理。

**2. 67 项 Biber 词汇语法特征体系与可解释功能维度投影**

传统黑盒嵌入（如 MAUVE）无法揭示具体的语言学偏差来源，而零散指标又难以表征宏观文体风格。为此，本文引入语料库语言学中奠基性的 Biber 多维分析（MDA）框架，精确提取 67 项涵盖时态、体态、代词分布、名词化、分词从句、被动语态及介词短语等语法特征。更重要的是，这 67 项特征被线性加权组合映射至 6 个具有明确交际功能的宏观维度：卷入度与信息产出（Involved vs. Informational Production）、叙事与非叙事关注（Narrative vs. Non-Narrative Concerns）、显式指代情境（Explicit Reference）、显式说服表达（Overt Expression of Persuasion）、抽象度（Abstract Style）以及在线实时信息修饰（On-line Informational Elaboration），从而将抽象的统计距离转化为可清晰解释的语言风格诊断。

**3. 基于 MMD 与全量人类基准标准化的双样本统计检验**

针对高维语言学分布难以直接估计连续概率密度函数的问题，本文采用最大均值差异（Maximum Mean Discrepancy, MMD）将拟人度判定转化为再生核希尔伯特空间 $\mathcal{H}_k$ 中的核均值嵌入距离：

$$\text{MMD}^2(P_r, P_{r,\theta}) = \|\mu_{P_r} - \mu_{P_{r,\theta}}\|^2_{\mathcal{H}_k} = \mathbb{E}_{x,x'}[k(x,x')] - 2\mathbb{E}_{x,y}[k(x,y)] + \mathbb{E}_{y,y'}[k(y,y')]$$

其中采用 RBF 核函数 $k(x, y) = \exp(-\gamma \|x - y\|^2)$，核带宽参数由该语域全量人类样本池上的两两距离中位数启发式确定。所有特征向量均使用全量人类语料的均值与方差做标准化处理。为了建立可靠的参照系，算法对全量人类数据集进行重采样（样本量固定为兼顾分布代表性与计算开销的 $n=600$），构建人类-人类 MMD 的 95% 置信区间上界。一旦模型与人类的距离超出该区间，即可在统计学上确证模型生成文本存在显著的语域风格偏离。

### 一个完整示例

以学术论文引言（S2ORC_ACL 语域）生成为例：
1. **情境元数据输入**：输入论文标题与摘要元数据（如机器翻译领域），系统提示：“You are an author of ACL papers. Your task is to write the introduction of a paper given its title and abstract. Write an introduction of at least 400 words.”
2. **模型生成与长度规整**：受试模型（如 Llama-3.3-70B）自回归输出，文本按句子边界截断至 400–440 tokens 区间，避免长度差异引入位置统计偏差。
3. **特征向量化**：通过 pybiber 提取文本的 67 维频数向量，如名词化结构出现频次为 24.1、分词从句频次为 2.2、分词不定式频次为 1.3 等。
4. **标准化与 MMD 检验**：代入 ACL 领域均值与标准差归一化，与 $n=600$ 的真实 ACL 引言语料计算 MMD² 距离（约 0.095）。对比人类内部重采样上限（约 0.0025），检测出显著超标。
5. **细粒度归因**：投影到 Biber 维度发现，该模型在叙事维度得分偏高，且使用了远超人类的高频分裂不定式（Split Infinitives）与短语并列（Phrasal Coordination）。

## 实验关键数据

### 主实验

实验涵盖五大典型语域：日常口语对话（BNC2014Spoken）、学术论文引言（S2ORC_ACL）、步骤说明指南（wikiHow）、网络虚构故事创作（WritingPrompts）以及新闻报道（XSum）。评测模型包括 Apertus-70B、Llama-3.3-70B、Llama-3.1-8B、Qwen-3-32B、Qwen-3-8B、Gemma-3-27B 和 Gemma-3-12B。

下表展示了各模型在零样本设置下相对于人类参考语料的 $\text{MMD}^2$ 表现（数值越小越拟人，加粗表示最接近人类基准）：

| 语域类别 | 数据集 | 人类基准 95% CI 上界 | 最佳模型及 MMD² | 次优模型及 MMD² | 最差模型及 MMD² |
|---|---|---|---|---|---|
| 日常口语对话 | BNC2014Spoken | ~0.0025 | **Qwen-3-8B (0.138)** | Llama-3.3-70B (0.162) | Gemma-3-27B (0.335) |
| 学术写作引言 | S2ORC_ACL | ~0.0025 | **Apertus-70B (0.048)** | Llama-3.1-8B (0.076) | Gemma-3-12B (0.285) |
| 步骤操作指南 | wikiHow | ~0.0025 | **Apertus-70B (0.016)** | Qwen-3-8B (0.024) | Gemma-3-12B (0.108) |
| 网络创意写作 | WritingPrompts | ~0.0025 | **Qwen-3-32B (0.052)** | Qwen-3-8B (0.065) | Llama-3.1-8B (0.420) |
| 极限新闻报道 | XSum | ~0.0025 | **Qwen-3-32B (0.018)** | Apertus-70B (0.022) | Llama-3.1-8B (0.215) |

### 消融实验

针对评估有效性与关键配置，论文设计了语域判别分类器验证（验证 Biber 67 项特征是否具备区分 AI 与人类文本的充分判别力）以及少样本示例驱动（Few-shot Demonstrations）对 MMD² 的消融影响。

语域判别器采用逻辑回归模型（5折交叉验证）基于标准化特征进行分类，分类性能如下表所示：

| 评估配置 / 语域 | 分类准确率 (Accuracy) | ROC AUC | 说明 |
|---|---|---|---|
| 全语域混合训练 (All Registers) | 0.881 | 0.949 | 跨语域混合由于特征模式冲突导致判别力下降 |
| 口语对话 (BNC2014Spoken) | 0.988 | 0.999 | 语法特征差异极大，线性边界即可接近完美区分 |
| 学术写作 (S2ORC_ACL) | 0.951 | 0.989 | 词汇复杂度和句法并列结构呈现显著机器偏置 |
| 操作指南 (wikiHow) | 0.920 | 0.981 | 祈使句与名词化偏好形成稳定判别分界 |
| 创意写作 (WritingPrompts) | 0.923 | 0.970 | 时态选择与情态表达存在可判别偏差 |
| 新闻报道 (XSum) | 0.954 | 0.992 | 复杂复合主语与被动从句特征差异鲜明 |

### 关键发现

- **所有模型全语域显著偏离人类基线**：在所有 5 种语域与 7 种开源模型中，没有任何模型能够进入人类内部抽样的 MMD 置信区间（其 MMD² 距离通常高出基线数倍乃至数十倍），这表明当前开源大模型在微观语言学层面尚未实现真正拟人化。
- **拟人度强烈取决于具体语域而非模型规模**：更庞大的参数量并不直接换取更高的拟人度。例如参数量较小的 Qwen-3-8B 在日常口语、创意写作和新闻语域上的拟人度显著击败了 Llama-3.3-70B；而在学术写作与操作指南中，纯开源完全公开训练数据的 Apertus-70B 表现最佳。
- **系统性跨语域机器偏置**：所有受试模型几乎在所有语域中均表现出生成更长词汇（Mean Word Length）、更高频使用现在分词从句（Present Participle Clauses）以及名词化（Nominalizations）的倾向；而在口语对话中普遍欠缺人类自然的交互卷入度（Involved Production），并呈现出过度规范化的文体偏见。
- **提示敏感性与少样本效应有限**：提示稳定性消融表明不同语气、语序的 Prompt 扰动下模型排名保持高度一致（Spearman 相关系数 $\ge 0.985$）；少样本示范对特定小模型（如 Llama-8B）有改善作用，但无法从根本上消除其与人类特征分布的结构性鸿沟。

## 亮点与洞察

- 首次将经典语料库语言学的 Biber 多维分析框架与统计学习的 MMD 双样本检验方法结合，建立起兼具数学严谨性与人类语言学深度可解释性的评测范式。
- 揭穿了单纯以大模型参数规模作为拟人度标尺的迷思，证明语域适配性具有强烈的任务情境特异性，为针对特定垂直场景的后训练对齐与数据筛选提供了科学的量化依据。
- 提出的 MMD 目标具备作为奖励模型或对齐正则项的潜力，可直接用于在后训练阶段引导模型收敛到完整的人类语域分布，抑制机器特有的模式坍缩（Mode Collapse）。

## 局限与展望

- **语言单一与特征有限性**：目前仅覆盖英语语料，且依赖预定义的 67 项固定语法规则体系，虽具代表性但仍无法覆盖所有高级语义交互模式。
- **交互策略局限**：实验主要基于常规的零样本与少样本推断设置，尚未充分考察现代复杂推理链路（如 CoT 或自我反思搜索）对最终语言学生成特征分布的影响。
- **独立于功能实用性**：评估仅聚焦于纯语言学风格分布的匹配度，模型文本即便在语言学统计上更贴近人类，并不直接保证事实无误或叙事逻辑更加吸引人。

## 相关工作与启发

- **vs MAUVE**: MAUVE 使用量化后的神经网络黑盒嵌入计算散度边界，虽能捕捉整体流形相似度但完全丧失了人类可解释性；本文基于显式词汇语法特征与核方法，既具备距离度量能力又可直接定位到具体语法维度的偏差。
- **vs 常规续写型风格评估**: 既往方法让模型直接对长篇真实文本续写，实质是测试模型的注意力记忆与局部条件概率延续；本文采用纯情境元数据的隐式诱导，真实反映了大模型在自主构思时的语域掌握深度。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ [将语域功能语言学与 RKHS 双样本检验深度融合，开辟了可解释拟人度评测的新视角]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 7 大主流模型、5 种差异悬殊的语域，包含重采样置信区间及详尽的提示稳定性消融]
- 写作质量: ⭐⭐⭐⭐⭐ [论述严谨周密，统计推导规范，语言学背景与大模型实验结合自然顺畅]
- 价值: ⭐⭐⭐⭐⭐ [为解决模型文本模式坍缩、提升特定语境人机交互逼真度提供了标准化基准与可操作度量工具]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Unpacking Human Preference for LLMs: Demographically Aware Evaluation with the HUMAINE Framework](../../ICLR2026/llm_evaluation/unpacking_human_preference_for_llms_demographically_aware_evaluation_of_long-fo.md)
- [\[ACL 2026\] SciCustom: A Framework for Custom Evaluation of Scientific Capabilities in Large Language Models](../../ACL2026/llm_evaluation/scicustom_a_framework_for_custom_evaluation_of_scientific_capabilities_in_large_.md)
- [\[ICLR 2026\] Don't Pass@k: A Bayesian Framework for Large Language Model Evaluation](../../ICLR2026/llm_evaluation/dont_passk_a_bayesian_framework_for_large_language_model_evaluation.md)
- [\[ACL 2026\] Enhancing Linguistic Competence of Language Models through Pre-training with Language Learning Tasks](../../ACL2026/llm_evaluation/enhancing_linguistic_competence_of_language_models_through_pre-training_with_lan.md)

</div>

<!-- RELATED:END -->
