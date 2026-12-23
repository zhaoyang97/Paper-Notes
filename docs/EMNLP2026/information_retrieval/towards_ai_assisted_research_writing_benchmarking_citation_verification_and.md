---
title: >-
  [论文解读] Towards AI-Assisted Research Writing: Benchmarking Citation Verification and Claim Grounding
description: >-
  [EMNLP 2026][信息检索/RAG][科学引文验证] 本文构建了首个面向大语言模型科学引言生成（SciIG）的大规模基准数据集与评估框架，提出覆盖 3,900 篇顶会论文端到端数据流水线与 30 项多维度指标，揭示了当前前沿模型在多源文献引证、叙事连贯性与事实溯源上的真实边界。 随着现代人工智能与计算机科学研究成果的…
tags:
  - "EMNLP 2026"
  - "信息检索/RAG"
  - "科学引文验证"
  - "引言生成基准"
  - "声明溯源与事实性"
  - "检索增强生成"
  - "多维度评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/information_retrieval/towards_ai_assisted_research_writing_benchmarking_citation_verification_and/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/information_retrieval/towards_ai_assisted_research_writing_benchmarking_citation_verification_and/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Towards AI-Assisted Research Writing: Benchmarking Citation Verification and Claim Grounding

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1288/)  
**代码**: [https://kgarg8.github.io/emnlp26-sciig/](https://kgarg8.github.io/emnlp26-sciig/)  
**领域**: 信息检索/RAG  
**关键词**: 科学引文验证, 引言生成基准, 声明溯源与事实性, 检索增强生成, 多维度评估  
**网页版**: [https://papernotes.org/EMNLP2026/information_retrieval/towards_ai_assisted_research_writing_benchmarking_citation_verification_and/](https://papernotes.org/EMNLP2026/information_retrieval/towards_ai_assisted_research_writing_benchmarking_citation_verification_and/)  

## 一句话总结
本文构建了首个面向大语言模型科学引言生成（SciIG）的大规模基准数据集与评估框架，提出覆盖 3,900 篇顶会论文端到端数据流水线与 30 项多维度指标，揭示了当前前沿模型在多源文献引证、叙事连贯性与事实溯源上的真实边界。

## 研究背景与动机
随着现代人工智能与计算机科学研究成果的爆发式增长，顶级学术会议的投稿量呈现指数级上升趋势。仅在近期的审稿周期中，AAAI 2027 投稿突破 50,000 篇，EMNLP 2026 超过 17,000 篇，ICLR 2026 达到约 19,000 篇，而 NeurIPS 2026 更突破了 40,000 篇大关。在如此庞大的学术产出洪流下，科研人员面临着沉重的写作与文献综述负担。论文引言（Introduction）作为整篇研究的门面与逻辑基石，承担着确立研究领域（Territory）、定位未决瓶颈（Gap）以及严谨阐释自身核心贡献（Contribution）的关键使命。大语言模型（LLM）因其强大的文本生成潜力被广泛视为极具前景的学术写作辅助工具，但现有辅助写作工具往往仅依赖于短文本摘要或泛化的无约束生成，无法满足学术写作对逻辑链条与证据溯源的严苛要求。

现有针对大语言模型辅助学术写作的研究主要存在两大瓶颈：其一，多文档摘要（Multi-Document Summarization, MDS）与通用综述生成（如 SurveyGen、AutoSurvey）更侧重于对大规模文献的宽泛覆盖，缺乏论文引言所必需的精确论证结构、严密的问题切入视角以及与特定研究贡献的衔接；其二，现有的文献生成评估基准所采用的数据大多早已包含在大语言模型的预训练语料库中，导致评估结果虚高且无法真实反映模型的泛化写作与跨文献整合推理能力。更严重的是，模型在整合多篇关联工作时极易出现虚假引证（Citation Hallucination）、证据断裂、文献内容错配以及论据上下文语义漂移等致命缺陷，缺乏系统化的基准与度量体系来诊断模型在声明溯源（Claim Grounding）与引证正确性（Citation Correctness）上的真实表现。

为了填补这一关键研究空白，本文将科学论文引言生成（Scientific Introduction Generation, SciIG）形式化为一个严谨的条件文本生成与声明溯源任务，排除了非学术训练语料的干扰，直接采集 2025 年最新发表的顶会论文构建全新的隔离基准。**本文的核心 idea 是构建包含 3,900 篇论文的科学引言生成基准与全自动文献元数据富集流水线，设计涵盖字面重叠、语义相似度、内容覆盖率、事实忠实度、逻辑一致性、引文正确性及叙事质量 7 大维度、30 项细粒度指标的综合评测体系，全面解构前沿 LLM 在学术引证与论证溯源中的能力边界。**

## 方法详解

### 整体框架
本文提出的科学引言生成（SciIG）基准框架将引言生成定义为条件映射 $f: (T, A, R) \mapsto I$。输入包含目标论文的标题 $T$、摘要 $A$，以及一组富集的关联文献节点 $R = \{r_1, r_2, \dots, r_k\}$，其中每个相关文献条目 $r_i$ 均包含精确的论文标题、摘要与作者列表；目标输出为符合学术规范、具有严密论证逻辑且正确引述相关工作的完整引言 $I$。整个系统的实现包含端到端数据构建流水线、多策略提示引导与高阶全景评估体系三大核心模块。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入: 目标论文 (Title, Abstract) 与相关论文集合 R"] --> B["端到端数据集构建流水线<br/>PDF解析、正文引文抽取、LLaMA-4映射与Semantic Scholar富集"]
    B --> C["多层级指令与少样本提示策略<br/>Short, Medium, Elaborate, Few-Shot 与 AutoCoT 认知推理架构"]
    C --> D["声明溯源与引证正确性度量<br/>Keyphrase 抽取、Longformer 语义相关度与 APA 引证精度/召回率分析"]
    D --> E["多维度全景评估与仲裁体系<br/>公式自动化度量、LLM-as-a-Judge 与双盲人工专家评测"]
    E --> F["输出: 规范化学术引言评估与诊断报告"]
```

### 关键设计

**1. 端到端数据集构建流水线：跨多源异构元数据的高保真抽取与富集**
针对学术 PDF 文档格式多样、内文引文难以精准匹配参考文献元数据的技术难题，本文设计了五阶段全自动处理管线。首先从官方收录页面与 arXiv 获取 NAACL 2025（800 篇）和 ICLR 2025（3,100 篇）全部接收论文的高清 PDF，利用 S2ORC 的 grobid2json 工具将原始 PDF 解析为包含标题、摘要、引言与参考文献列表的标准化 TEI-XML/JSON 树状结构；随后采用鲁棒正则模式从引言正文中精确抽取引文锚点标识符（如 "Author et al., Year"）；接着调用专门优化的 LLaMA-4-Maverick 依据严格的 JSON 约束提示，将引言中的正文引文字符串一对一映射到论文参考文献表中的完整条目与标题，避免了规则匹配在多作者缩写或同名冲突时的失准；最后通过两阶段检索策略（非官方端点初步检索联合官方 Semantic Scholar Graph API 相似度阈值 $\ge 0.85$ 校验回退），为 59,619 次关联文献查询实现了高达 94.0% 的高精度元数据解析与摘要补全，排除了因缺乏外部知识导致的虚假幻觉干扰。

**2. 多层级指令与少样本提示策略：认知规划与结构化约束解耦**
为全面探测模型在不同上下文引导与推理负荷下的生成质量，研究系统设计了七种差异化提示策略，划分为两大实验范式：指令层级范式与少样本学习范式。指令层级涵盖提供极简上下文的 Short 策略、强调研究空白与文献定位的 Medium 策略，以及强制实施严格四段式学术论证框架的 Elaborate 策略（段落 1：宏观背景与意义；段落 2：支持性文献与痛点识别；段落 3：针对现有缺陷提出创新贡献与方法对比；段落 4：研究价值与重要意义升华，每段严格限制在 100–150 词）。进一步地，研究引入了 AutoCoT 单阶段自主推理机制，促使模型在直接生成正文之前显式构建中间推理链（包括研究领域界定、现有挑战抽象与创新贡献映射），实现了学术论证构思与正文字面表达的有效解耦。而在少样本范式中，系统从严格隔离的独立验证集（NAACL 54 篇、ICLR 52 篇）中抽取范例，系统检验零样本（0-Shot）至三样本（3-Shot）对引文植入自然度与行文严谨性的增益规律。

**3. 声明溯源与引证正确性度量：细粒度事实接地与语义关联量化**
针对生成文本中引文虚构与断章取义难以被传统 ROUGE/BLEU 捕捉的问题，本文提出了细粒度的声明溯源（Claim Grounding）与引证正确性量化公式。在内容覆盖度与真实性方面，系统采用 KeyBERT 结合 all-MiniLM-L6-v2 骨干网络，在提取生成引言关键短语集合 $K_{gen}$、真实引言集合 $K_{GT}$ 以及输入摘要上下文集合 $K_{ctx}$ 后经 Porter 词干还原，定义基于参考文献的覆盖率（Reference-based Coverage, RBC）与免参考文献覆盖率（Reference-free Coverage, RFC）：
$$RBC = \frac{|\{k \in K_{GT} \mid \exists k' \in K_{gen}, \text{stem}(k) = \text{stem}(k')\}|}{|K_{GT}|}, \quad RFC = \frac{|\{k \in K_{ctx} \mid \exists k' \in K_{gen}, \text{stem}(k) = \text{stem}(k')\}|}{|K_{ctx}|}$$
对应地定义基于关键短语的忠实度（Faithfulness）与一致性（Consistency）。为衡量引言与复杂输入集合的全局语义对齐，提出上下文相关度指标（Contextual Relevance），通过 Longformer-base-4096 统一提取生成引言向量 $g$ 与各输入上下文组件（标题、摘要及相关文献摘要）向量 $c_i$，计算掩码平均池化后的余弦相似度均值：
$$\text{Contextual Relevance} = \frac{1}{n} \sum_{i=1}^n \frac{g \cdot c_i}{|g| |c_i|} + \epsilon$$
在引证正确性上，利用抽取模型识别生成文本中的引文标识并对比真实参考文献池，分别计算引文精准率（Citation Precision，惩罚虚构引文与无关引证）与引文召回率（Citation Recall，衡量原始支撑文献的召回程度），彻底将学术引述的严密性转化为可数学度量的统计量。

**4. 多维度全景评估与仲裁体系：七大质量范畴的混合度量**
本基准构建了涵盖字面重叠（ROUGE-1/2/L, BLEU, METEOR）、语义相似度（BERTScore, BLEURT, Contextual Relevance）、内容覆盖（RBC, RFC, Judge）、忠实度（Keyphrase Faithfulness, Judge）、一致性（Keyphrase Consistency, Judge）、引文正确性（Precision, Recall, Judge Citation Quality）以及叙事质量（GPT-2 困惑度 PPL, Judge Narrative Quality）共 30 项具体指标的评价体系。为避免纯统计指标对合理释义与句法重构的严厉惩罚，引入基于 GPT-4o 的结构化 JSON 提示裁判，对生成引言的事实支撑度、论证逻辑流与学术语调进行细致打分，同时开展严格的专家双盲人工评测，确保评估体系在表层字面与深层语义层面上均具备高区分度。

## 实验关键数据

### 主实验
实验评测了五大具备强劲推理与长上下文能力的代表性大模型：DeepSeek-V3-0324（671B MoE 开源旗舰）、Gemma-3-12B-it、LLaMA-4-Maverick（17B active 稀疏专家/长文本架构）、Mistral-Small-3.1-24B 以及闭源商业基线 GPT-4o。所有模型统一使用 Elaborate 结构化提示策略，并在解码参数上严格保持一致（核采样 $T=0.7, p=0.95$）。

下表为两大数据集上的主评测结果：

| 数据集 | 评估指标 | DeepSeek-V3 | Gemma-3-12B | LLaMA-4-Mav | Mistral-Small | GPT-4o |
|---|---|---|---|---|---|---|
| **NAACL 2025** | ROUGE-1 | 0.4161 | 0.4361 | **0.4402** | 0.4388 | 0.4282 |
| | ROUGE-2 | 0.1232 | 0.1304 | **0.1509** | 0.1340 | 0.1310 |
| | ROUGE-L | 0.1649 | 0.1725 | **0.1765** | 0.1754 | 0.1531 |
| | BLEU | 0.1175 | **0.1232** | 0.1198 | 0.1043 | 0.0781 |
| | BERTScore | 0.8415 | **0.8475** | 0.8448 | 0.8467 | 0.8422 |
| | Contextual Relevance | 0.9691 | 0.9684 | 0.9694 | **0.9696** | 0.9687 |
| | Ref-based Coverage (RBC) | 0.4435 | 0.4513 | **0.4845** | 0.4692 | 0.4713 |
| | Ref-free Coverage (RFC) | 0.3913 | 0.3666 | **0.4367** | 0.3959 | 0.4035 |
| | Keyphrase Faithfulness | 0.3138 | 0.2933 | 0.3230 | **0.3263** | 0.2892 |
| | Citation Recall | 0.5158 | **0.5763** | 0.5574 | 0.4914 | 0.4826 |
| | Citation Precision | 0.8819 | 0.9049 | 0.8889 | **0.9097** | 0.8686 |
| | Perplexity (PPL) $\downarrow$ | 28.5031 | 32.3897 | **18.4870** | 25.6458 | 21.8494 |
| | Judge Narrative Quality | 0.8892 | 0.8888 | 0.9001 | 0.8928 | **0.9004** |
| **ICLR 2025** | ROUGE-1 | 0.3863 | **0.4342** | 0.4298 | 0.4326 | 0.4154 |
| | ROUGE-2 | 0.1195 | 0.1340 | **0.1537** | 0.1344 | 0.1289 |
| | ROUGE-L | 0.1700 | 0.1715 | 0.1689 | **0.1894** | 0.1830 |
| | Contextual Relevance | 0.9696 | 0.9700 | 0.9707 | 0.9713 | **0.9729** |
| | Ref-based Coverage (RBC) | 0.4461 | 0.4732 | **0.4794** | 0.4725 | 0.4697 |
| | Citation Recall | 0.4954 | 0.5413 | **0.5505** | 0.4671 | 0.4657 |
| | Citation Precision | 0.8965 | 0.8822 | 0.8942 | **0.9357** | 0.9238 |
| | Perplexity (PPL) $\downarrow$ | 36.9546 | 29.1004 | **21.1194** | 29.2585 | 22.0046 |

### 消融实验与输入上下文敏感性
以整体表现最佳的 LLaMA-4-Maverick 为核心，研究系统消融了输入信息丰富度对生成质量的影响，对比三种输入配置：仅标题（Title-only）、标题+摘要（Title+Abstract）、标题+摘要+相关文献（T+A+Related），分别在 Elaborate 与 Medium 两种提示下进行评测：

| 提示策略 | 输入上下文配置 | ROUGE-1 | ROUGE-2 | BERTScore | Citation Precision | Citation Recall | Judge Citation Quality | PPL $\downarrow$ |
|---|---|---|---|---|---|---|---|---|
| **Elaborate** | Title-only | 0.3545 | 0.0772 | 0.8324 | 0.2399 | 0.0918 | 0.5174 | **14.5978** |
| | Title+Abstract | 0.4093 | 0.1202 | 0.8408 | 0.3610 | 0.1199 | 0.5184 | 19.9132 |
| | **T+A+Related** | **0.4402** | **0.1509** | **0.8448** | **0.9357** | **0.5574** | **0.8051** | 18.4870 |
| **Medium** | Title-only | 0.3356 | 0.0660 | 0.8235 | 0.0012 | 0.0001 | 0.3696 | **16.6799** |
| | Title+Abstract | 0.3949 | 0.1084 | 0.8320 | 0.0175 | 0.0039 | 0.5184 | 20.7426 |
| | **T+A+Related** | **0.4513** | **0.1625** | **0.8471** | **0.8548** | **0.6193** | **0.8388** | 26.2687 |

在人工专家评测（20 篇代表作，80 份盲审样本，1–5 星级制）中，LLaMA-4-Maverick (3-shot) 在内容覆盖率（4.50）、行文流畅度（4.60）、研究动机明晰度（4.40）以及核心贡献总结（4.20）上全面超越 0-shot 配置；而 GPT-4o (0-shot) 在抗虚假引言幻觉评分（Hallucination Resistance）上达到完美的 5.00，但在真实引言特异性贡献细节的还原上仍存在明显欠缺。

### 关键发现
- **相关文献输入是引文精准度产生飞跃的决定性支柱**：消融实验清晰展示，当仅提供标题或标题+摘要时，模型的引文精度（Precision）骤降至 0.0012–0.3610，召回率几乎为零（0.0001–0.1199），模型被迫捏造外部常识或虚构文献；而引入富集的相关文献后，引文精度暴涨至 0.8548–0.9357，证明大模型具备极强的上下文文献吸收与就地引述能力，但无法依靠参数化记忆进行自主准确引证。
- **少样本示例显著拉高内容覆盖度与行文下限**：在少样本实验中，3-Shot 提示在 ROUGE-1（0.4460）、ROUGE-2（0.1647）以及免参考覆盖率 RFC（0.4755）上均显著优于 0-Shot（分别为 0.4402, 0.1509, 0.4367），人类专家评分也从 0-shot 的全面落后跃升为所有方案中的最高综合水准，表明 1–3 个高质量格式样例能大幅约束模型的学术行文结构。
- **自动化指标与专家判断存在领域特异性分歧**：相关性分析表明，LLM-as-a-Judge 与自动化公式指标在忠实度（$\rho=0.35$）和一致性（$\rho=0.45$）上保持中度一致，但与人工打分在引文质量上存在负相关（$\rho=-0.19$），印证了表层字面重叠度指标惩罚了模型合理的句式改写与引文合并，强调了综合评价学术生成的必要性。

## 亮点与洞察
- **从“虚幻全知”回归“严格受限输入”的基准哲学**：本研究果断放弃将包含后续方法与结论的整篇论文灌入上下文的“后验作弊”设定，仅以科研人员在构思引言时真实拥有的标题、摘要和相关文献为输入，极好地平衡了评测真实性与大规模计算开销。
- **开源巨头与闭源旗舰的差异化定位**：具备超长上下文与精细指令微调的 LLaMA-4-Maverick 在文本流畅度（PPL 18.4870）和引述召回率上拔得头筹，而 GPT-4o 则在防伪造引文（Hallucination Resistance 5.00）和语义对齐上更为保守稳健，为构建混合式学术写作智能体提供了选型参考。
- **认知链与叙事流畅度的张力权衡**：AutoCoT 虽然大幅提升了模型在关键短语层面的事实忠实度（Keyphrase-based Faithfulness 提升至 0.3610），但由于思维链推理引入的额外扰动，导致困惑度升高且在人类评审中低于直接结构化指令（Elaborate 0-shot），揭示了显式推理在学术叙事流畅性上的负面溢出效应。

## 局限与展望
- **输入模态局限于纯文本而缺失科研图表**：真实论文引言中通常包含核心研究框架图（Teaser Figure）或关键对比示意图，当前基准未考察模型跨模态构思图文并茂引言的能力。
- **对论文特异性深层贡献与实验发现的还原天然不足**：由于输入端刻意剔除了实验与具体算法章节，导致所有测试模型生成的“贡献总结”段落均倾向于泛泛而谈的结论性语言，难以自发推导出原文深层的多项具体研究问题（Research Questions）。
- **未来方向**：探索引入算法伪代码骨架或关键实验数字摘要的轻量化中间表征输入，同时研究人机协作循环下交互式引言润色与引文推荐协议。

## 相关工作与启发
- **vs PRIMERA / 传统多文档摘要**：传统多文档摘要依靠图网络（AMR）或层次树结构拼接文档片段，面向宽泛的新闻或通用文档汇总；本文针对学术论文特定文体（Swales CARS 论证模型），不仅要求归纳先前工作，更强调针对特定研究鸿沟（Gap）展开防御性论证与自身贡献的对齐。
- **vs AutoSurvey / SurveyGen**：综述生成系统以构建数十页的宽泛文献综述为目标，侧重宏观文献分类与高召回检索；本文则聚焦于微观论据推演，探索大语言模型如何在极短篇幅内完成高密度的技术论证与无幻觉引文锚定。
- **vs Liebling et al. (2025) 交互式辅助系统**：Liebling 等人关注人机回环中的实时引文推荐与草稿微修；本文则构建了离线、标准化、单次生成的非交互评测基准，确立了首个严谨可复现的 SciIG 评测基线。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将学术论文引言生成与引文验证确立为标准化、具备时效隔离的独立生成基准。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 3,900 篇高质量顶会论文，融合 30 项跨表层、语义、LLM 裁判与人工专家打分的立体度量。
- 写作质量: ⭐⭐⭐⭐⭐ 论文行文流畅严密，数据清洗细节与评估提示词附录详尽完备。
- 价值: ⭐⭐⭐⭐⭐ 为科研辅助 AI 系统的研发提供了扎实的数据基底，指明了多文献声明溯源与抗幻觉引述的未来改进方向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] eTracer: Towards Traceable Text Generation via Claim-Level Grounding](../../ACL2026/information_retrieval/etracer_towards_traceable_text_generation_via_claim-level_grounding.md)

</div>

<!-- RELATED:END -->
