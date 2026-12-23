---
title: >-
  [论文解读] Beyond Tables: Doc2DB-Bench for Relationally Faithful Document-to-Database Construction
description: >-
  [ICLR 2027][LLM评测][文档到数据库构建] 本文提出面向文档到关系数据库构建（Doc2DB）的评测基准 Doc2DB-Bench，通过双支柱能力分类体系与可控的 DB2Doc 逆向合成管线生成 203 篇跨 7 大领域的长文档实例，系统揭示了当前前沿 LLM 在局部实体抽取之外仍难以胜任跨表关系对齐、多跳结构推理与完整性约束检验。
tags:
  - "ICLR 2027"
  - "LLM评测"
  - "文档到数据库构建"
  - "关系型信息抽取"
  - "逆向数据合成"
  - "能力分类体系"
  - "长文档评测基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_evaluation/beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_evaluation/beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Tables: Doc2DB-Bench for Relationally Faithful Document-to-Database Construction

**会议**: ICLR 2027  
**arXiv**: [2608.08459](https://arxiv.org/abs/2608.08459)  
**OpenReview**: [https://openreview.net/forum?id=XOELT3GRtB](https://openreview.net/forum?id=XOELT3GRtB)  
**代码**: [https://github.com/SetonLiang/Doc2DB-Bench](https://github.com/SetonLiang/Doc2DB-Bench)  
**领域**: LLM评测  
**关键词**: 文档到数据库构建, 关系型信息抽取, 逆向数据合成, 能力分类体系, 长文档评测基准  
**网页版**: [https://papernotes.org/ICLR2027/llm_evaluation/beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/](https://papernotes.org/ICLR2027/llm_evaluation/beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/)  

## 一句话总结
本文提出面向文档到关系数据库构建（Doc2DB）的评测基准 Doc2DB-Bench，通过双支柱能力分类体系与可控的 DB2Doc 逆向合成管线生成 203 篇跨 7 大领域的长文档实例，系统揭示了当前前沿 LLM 在局部实体抽取之外仍难以胜任跨表关系对齐、多跳结构推理与完整性约束检验。

## 研究背景与动机
金融财报、临床病历、商业合同与企业记录等长文档承载着组织的核心业务知识，但下游 BI 看板、合规审计与 SQL 分析系统并不能直接消费自由文本，而需要范式化的关系数据库——包含规范模式、实体标识、主外键关联以及全局完整性约束。然而，现有结构化信息抽取评测（如 Rotowire、LiveSum、InstructIE、StructText、DTBench）大多停留在文档到单表（Doc2Table）的设定，把多实体证据强行拍平到一张宽表中，不仅会造成实体重复、多对多关系丢失与大量 `NULL` 稀疏记录，也根本无法检验抽取结果是否构成合法、可查询的数据库实例；即便是近期探索文本到关系库生成的 SQUiD，也主要针对简短描述下的逻辑视图恢复，缺乏长上下文聚合与跨表约束验证。

之所以此前缺少真正面向 Doc2DB 的系统评测基准，核心障碍在于两条现实瓶颈。其一，直接人工标注极难扩展：标注员需要同时收集真实长文档、设计多表 ER 模式并逐条构造实体表与关系表真值，成本高昂且极易出错。其二，真实业务文档中的数据库构建远不止表面字段抽取，还混合了单位换算、指代消解、多跳组合推理、时序状态演化与否定性约束排除等异质能力，仅靠自然收集难以精确控制难度分布并定位模型的细粒度短板。

随着 BIRD、Spider 等高质量真实关系数据库基准以及强推理长上下文 LLM 的成熟，作者反向切入：不再从文档出发手工标数据库，而是以真实关系数据库为真值锚点，在能力分类体系的显式约束下逆向合成风格逼真的长文档，再通过覆盖率追踪与重抽取同构校验封闭数据质量环路。**核心 idea：提出“表内提取 + 跨表推理”双支柱能力分类体系，结合五阶段可控 DB2Doc 逆向合成管线与去主键依赖的数据库级评测协议，构建可诊断、关系忠实的 Doc2DB-Bench 基准。**

## 方法详解

### 整体框架
给定目标数据库规范 $\mathcal{S}=(E,\Sigma)$（包含实体表 $\mathcal{E}$、关系表 $\mathcal{R}$ 以及关系/业务约束 $\Sigma=\Sigma_{\mathrm{rel}}\cup\Sigma_{\mathrm{app}}$）与异质文档集合 $F$，Doc2DB 任务要求构造满足约束 $D \models \Sigma$ 且贴近真值 $D^*$ 的关系数据库实例。为可扩展地构建该任务的评测基准，论文采用 DB2Doc 逆向合成范式：以 BIRD 与 Spider 中筛选并清洗后的 42 个真实多表关系数据库为起点，围绕双支柱能力分类体系 $\mathcal{H}$，依次经由能力路由与联合证据分解、可控序列化与风格化迭代生成、以及双重逆向一致性验证，产出满足完备性、排他性与能力感知三项性质的 203 篇长文档（平均 43,326 tokens）；在评测阶段，则采用去主键依赖的全局最大权匹配与 Oracle 实体关系评测，对模型进行单元格级与数据库级双层诊断。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    S0["真实关系数据库<br/>BIRD / Spider (42 模式) + 领域参考文档"] --> C1["双支柱能力分类体系<br/>表内提取 (Pillar 1) + 跨表推理 (Pillar 2)"]
    C1 --> C2["能力路由与联合证据分解<br/>Labeling Agent 标注 → Refiner 分解 + 四维校验"]
    C2 --> SG1
    subgraph SG1["可控序列化、风格化生成与双重逆向验证"]
        direction TB
        N1["Serializer 策略序列化<br/>水平 / 垂直 / 随机垂直"] --> N2["Writer 滑动窗口迭代生成<br/>长度 / 噪声 / 领域风格控制"]
        N2 --> N3["Verifier 双重逆向验证<br/>覆盖标签追踪 + 重抽取同构检验"]
        N3 -->|未通过：错误反馈重写| N2
    end
    N3 -->|通过 + 7 位博士生人工复核| M0["Doc2DB-Bench<br/>203 篇长文档 · 117 实体表 · 132 关系表"]
    M0 --> C4["去主键依赖的数据库级评测协议<br/>全局最大权二分匹配 + Oracle 关系评测 + 完整性指标"]
```

### 关键设计

**1. 双支柱能力分类体系：将 Doc2DB 拆解为表内值构建与跨表关系推理**

传统 Doc2Table 评测只区分字段提取的对错，无法解释模型究竟是算错了单位、漏掉了跨段指代，还是违背了外键约束。为此，作者将 Doc2DB 所需能力组织为两大正交支柱：Pillar 1（表内能力，Intra-Table）关注“哪些值应填入实体记录”，涵盖变换对齐（TA，如将“18,524（千）”规范化为 `18,524,000`）、推理计算（RI，基于多处数值推导目标值）、目标判别（TD，在历史或干扰数据中选定当前目标）与证据忠实度（EF，未提及属性严格保留 `NULL`）；Pillar 2（跨表能力，Inter-Table）则聚焦“实体记录之间如何建立合法关联”，细分为身份消解（IDR：实体消歧与跨句共指消解）、关系链接（RL：一对多展开、多实体绑定、条件外键关联）、结构推理（SR：传递推理、跨段全局聚合、时序动态变化）以及完整性约束（IC：空关系识别/参照完整性与互斥规则排除）。

这一双支柱体系既是后续逆向合成的“控制旋钮”，也是评测阶段的诊断坐标系。在最终的 Doc2DB-Bench 中，超过 25% 的单元格（11,205 个）和超过 40% 的行（3,129 行）带有显式能力标注，其余未标注部分对应可直接原样抽取的基础事实，从而在真实分布与高难推理测试之间取得平衡。

**2. 能力路由与联合证据分解：把数据库单元格转化为受约束的原子证据池**

若直接让大模型对着整个数据库写文章，模型往往会退化成机械罗列键值对的模板文本，或遗漏需要推理的隐式条件。DB2Doc 管线先将“测什么”与“怎么写”解耦：第一步由 Labeling Agent 充当语义路由器，结合单元格取值、模式属性上下文及所在元组，为每个单元格分配可组合的多标签能力集合（例如同时需要求和与货币换算的单元格标记为 `{RI-AR, TA-UT}`），输出带标注矩阵；第二步由 Refiner Agent 对每个标注单元格执行联合分解，同时满足属性级（Pillar 1）与行级（Pillar 2）两套正交约束，产出多条原子证据并汇总为全局证据池。

为防止分解阶段引入事实偏差或标签空转，Refiner 环节内置了基于 LLM-as-a-verifier 的四维检查清单，逐条核验值/关系正确性、标签忠实度、模式与主外键链接一致性，以及数据完整性与空值忠实度（禁止编造未支持值或把 `NULL` 实体化）。未通过检验的条目会收到具体诊断反馈并迭代修改，直到通过或触及重试上限。

**3. 可控序列化、风格化生成与双重逆向验证：合成逼真且唯一可恢复的长文档**

拿到全局原子证据池后，文档的宏观信息组织方式直接决定跨段聚合难度。Serializer Agent 按实体索引 $i$ 与属性索引 $j$ 为每条原子证据分配排序键 $V(e)=(\pi_1,\pi_2,\epsilon)$（其中 $\epsilon \sim U(0,1)$ 为随机破平项），支持三种可控策略：水平序列化 $(i,j,\epsilon)$ 按实体聚拢证据、垂直序列化 $(j,i,\epsilon)$ 按属性跨实体排布，以及随机垂直序列化 $(\pi(j),i,\epsilon)$ 在垂直排布基础上随机打乱属性顺序，以模拟真实报告中分散交叉的叙述结构。随后，Writer Agent 依托上下文感知滑动窗口（当前证据块 + 有界历史文本）逐块生成长文档，并通过即插即用配置模块调节文档长度、噪声水平（$\in [0,1]$，控制无关背景、排版噪点与页眉页脚干扰）及领域文风（锚定自 DocBench、MMLongBench、MMDocRAG、LongDocURL 等真实参考文档）。

为确保合成文档满足完备性与排他性（即真值数据库是该文档下唯一可恢复的实例），Verifier Agent 在末端执行双重逆向一致性验证：一方面利用生成期注入的显式边界标签 `<frag_i>...</frag_i>` 做覆盖率验证，确定性地把文本片段回溯到每条源原子证据，防止遗漏或语义扭曲；另一方面做抽取一致性验证，尝试从合成文档重新抽取数据库实例并比对结构同构与取值等价性。凡检出幻觉关系、证据缺失或指代冲突的文档均退回 Writer Agent 携带错误反馈定点重写，最后再由 7 位计算机博士生按领域逐一人工复核过滤。

**4. 去主键依赖的数据库级评测协议：精准分离实体对齐、关系推理与完整性**

评测 Doc2DB 时，简单的按行顺序比对会因单行漏抽或错位引发级联错配，而直接拿主键对齐同样不合理——真实文档往往不包含系统生成的代理主键（surrogate key），不同模型为等价实体分配的 ID 天然不同。为此，作者设计了基于共享非键属性的四阶段全局最大权二分匹配：先在真值行集与预测行集之间计算复合相似度矩阵

$$s(r_i^*, r_j) = \frac{1}{|\mathcal{K}|}\sum_{k \in \mathcal{K}} \mathrm{sim}\bigl(r_i^*[k],\, r_j[k]\bigr)$$

其中数值列经规范化后做精确匹配，文本列采用归一化编辑距离相似度；再对所有相似度不低于阈值 $\tau=0.3$ 的候选行对全局降序排列，执行贪心“双锁”一对一分配（防止模型靠重复生成行刷分），最后在匹配行对内按单元格统计 Precision、Recall 与 F1（精确数值一致或文本相似度 $\ge 90\%$），未匹配真值行与预测行分别计入漏抽与幻觉。在此基础上，评测补充了 GPT-4o 语义质量分（LLM Score，0–100）、面向关系抽取的 Oracle 实体设定 $T_{\text{rel}}=\mathcal{M}(D,S,E^*)$（屏蔽上游实体误差以纯粹度量跨表推理），以及实体覆盖率、关系覆盖率与参照完整性比率（RRIR）三项数据库级结构指标。

## 实验关键数据

### 主实验
实验在 Doc2DB-Bench（203 篇长文档、42 个模式、117 张实体表、132 张关系表、41,935 个单元格）上统一使用相同提示与温度为 0 的贪心解码，评测了 3 个开源模型、7 个闭源模型及 4 个专用信息抽取系统（除 LlamaExtract 使用自有模型外，其余专用系统均以 GPT-5.4 为底座）。下表摘录 Table 3 核心结果：

| 模型 / 系统 | 类别 | 实体级 F1 | 关系级 F1 (Oracle) | 总体 F1 | LLM Score |
|---|---|---|---|---|---|
| Qwen2.5-14B-Ins | 开源模型 | 44.07 | 28.92 | 32.97 | 39.39 |
| LLaMA-3.1-70B-Ins | 开源模型 | 17.25 | 16.97 | 14.29 | 22.76 |
| Qwen2.5-72B-Ins | 开源模型 | 45.03 | 31.98 | 36.07 | 39.53 |
| GPT-4o | 闭源模型 | 70.30 | 50.68 | 59.05 | 47.52 |
| DeepSeek-V4-Flash | 闭源模型 | 67.30 | 48.93 | 57.06 | 49.05 |
| Qwen3-Max | 闭源模型 | 75.77 | 55.96 | 63.44 | 52.48 |
| Gemini-2.5-Flash | 闭源模型 | 74.21 | 59.50 | 65.99 | 53.74 |
| Gemini-2.5-Pro | 闭源模型 | 78.13 | 65.46 | 70.81 | 57.19 |
| Claude-opus-4-6 | 闭源模型 | **84.93** | 63.17 | 73.60 | 61.95 |
| GPT-5.4 | 闭源模型 | 80.09 | **72.33** | **75.25** | **69.02** |
| LangExtract | 专用 IE 系统 | 33.49 | 22.00 | 28.72 | 23.55 |
| LlamaExtract | 专用 IE 系统 | 56.58 | 47.39 | 49.10 | 40.26 |
| LangChain | 专用 IE 系统 | 69.09 | 36.33 | 53.83 | 44.14 |
| DocETL | 专用 IE 系统 | 74.91 | 41.51 | 60.82 | 49.87 |

### 消融实验
为定位跨表推理的具体瓶颈，Table 4 在 Pillar 2 的细粒度子能力上拆解了不同模型的表现（Cell-level F1；参照完整性因普遍存在幻觉依赖未给出单列数值，另在 Appendix D.1 的 RRIR 中评估）：

| 跨表能力大类 | 子能力 | Qwen2.5-14B | LLaMA-3.1-70B | GPT-4o | Qwen3-Max | Claude-opus-4-6 | Gemini-2.5-Pro | GPT-5.4 |
|---|---|---|---|---|---|---|---|---|
| 身份消解 (IDR) | 实体消歧 | 51.58 | 59.92 | 69.24 | 64.57 | 72.96 | **80.03** | 79.49 |
| 身份消解 (IDR) | 共指消解 | 37.84 | 50.13 | 61.14 | 56.76 | 67.61 | 77.71 | **82.18** |
| 关系链接 (RL) | 一对多分配 | 49.06 | 51.90 | 65.63 | 64.77 | 70.38 | 78.18 | **81.83** |
| 关系链接 (RL) | 多实体绑定 | 47.65 | 53.85 | 60.18 | 58.57 | 64.82 | 67.26 | **82.97** |
| 关系链接 (RL) | 条件外键关联 | 52.02 | 57.47 | 69.10 | 61.80 | 69.64 | 75.81 | **79.16** |
| 结构推理 (SR) | 传递推理 | 40.80 | 57.83 | 65.51 | 53.78 | 59.48 | 70.82 | **78.47** |
| 结构推理 (SR) | 全局聚合 | 49.23 | 48.30 | 71.59 | 62.15 | 64.25 | 73.03 | **82.20** |
| 结构推理 (SR) | 时序动态变化 | 36.51 | 51.83 | 58.11 | 58.36 | 66.26 | 78.69 | **79.27** |
| 完整性约束 (IC) | 互斥约束排除 | 36.41 | 56.94 | 60.18 | 54.61 | 61.96 | 70.39 | **74.46** |

### 关键发现
- **关系构建显著难于实体抽取，且专用 IE 框架在跨表任务上反而失血**：即便在给定真值实体表的 Oracle 设定下，所有模型的关系级 F1 仍远低于实体级 F1（例如 Claude-opus-4-6 实体 F1 高达 84.93，但关系 F1 跌至 63.17；GPT-5.4 凭借全局对齐优势以 72.33 夺得关系级第一）。值得注意的是，以 GPT-5.4 为底座的 DocETL（60.82）、LangChain（53.83）和 LangExtract（28.72）总体 F1 均明显低于直接调用 GPT-5.4（75.25），说明现有面向单表或分块抽取的工程流水线会破坏长文档中的跨表全局上下文。
- **能力标注确实拉升了难度，互斥约束与结构推理是最顽固的短板**：对比带能力标注与无标注文档（Fig. 5），所有模型均显著掉点——实体级上 GPT-5.4 从 74.15 降至 56.75、Qwen3-Max 从 66.70 降至 52.37；关系级上 GPT-5.4 从 67.77 降至 58.69。细粒度诊断表明，即便是 SOTA 模型，在互斥约束排除（74.46）、传递推理（78.47）与时序动态变化（79.27）上依然难以突破 80%，而 14B 开源模型在这些维度跌至 40% 以下。
- **高覆盖率不等于高数据库完整性，且文档长度并非唯一难度来源**：Appendix D.1 显示各模型的实体覆盖率普遍比关系覆盖率高出 12.17–24.52 个百分点，且 Gemini-2.5-Pro 虽然覆盖率很高，参照完整性比率（RRIR）却最低，暴露出频繁的外键错指问题。跨领域分析（Table 6）进一步表明，平均文档最长的交通领域（53,091 tokens）反而平均分最高（63.25），而元组密集的教育领域（每库均值 276.7 行、8.0 张表）得分最低（47.03），说明元组体量、模式宽度与关系密度（如金融域关系/实体表比高达 1.70）的交互才是核心难度来源。
- **合成文档的真实感接近人类撰写文本**：在 5 分制四维量表（词汇丰富度、逻辑一致性、文本连贯性、文体忠实度）上，DeepSeek-V3.2 评测均分为 4.38，5 位文档智能方向研究生对 50 篇抽样文档的独立人工均分为 4.03；商业 AI 检测器 FastGPT 对 Doc2DB-Bench 的打分为 37.50%，几乎与真实参考文档（35.38%）持平（ZeroGPT 为 35.20% vs 23.12%）。

## 亮点与洞察
- **用 DB2Doc 逆向合成绕开人工标注死结**：直接从长文档人工构建多表关系数据库几乎无法规模化，作者反过来从 BIRD/Spider 的真实关系库出发，经由“能力路由 → 联合分解 → 策略序列化 → 风格生成 → 双重逆向校验”保证完备性与排他性，思路干净且可复用到其他复杂结构化评测（如文档到知识图谱或工作流图谱）。
- **显式片段标签 + 重抽取同构检验的闭环质控**：生成阶段埋入 `<frag_i>...</frag_i>` 边界标记，让覆盖率核验变成确定性回溯，再配合逆向重抽取比对同构性，有效压低了合成基准最常见的“幻觉增生”与“信息漏写”风险。
- **去主键依赖的全局最大权匹配评测**：跳过文档中本就不存在的代理主键，改用共享非键属性构建二分图并做双锁贪心对齐，既避免了顺序敏感的级联错配，又堵住了模型靠重复生成行刷分的漏洞，非常适合作为所有多表抽取任务的通用评测原语。

## 局限与展望
- **合成链路仍依赖单一强模型与人工兜底**：所有合成智能体均以 Gemini-2.5-Pro 为底座，并需 7 位博士生人工复核，一方面可能带来模型特定的语言风格偏好（尽管已做参考文风锚定与检测器验证），另一方面也存在生成成本与规模扩展的平衡问题。
- **评测覆盖范围与多模态布局假设**：论文假设低层 OCR 与版面解析已完成，输入为纯文本长文档，尚未考察 PDF 跨页表格、扫描件噪点或图表混排等真实多模态文档形态；此外 Table 4 中 Referential Integrity 一栏缺失具体数值，仅在附录以整体 RRIR 讨论，若能补全分能力约束违背统计会更具诊断价值。
- **未来改进方向**：可将 Doc2DB-Bench 扩展至端到端多模态 PDF 输入与原生 SQL 执行正确性评测（在抽取出的数据库上直接跑 BIRD/Spider 原生 SQL 查询验证结果一致性），并探索面向 Doc2DB 的约束感知解码或迭代自校验智能体架构。

## 相关工作与启发
- **vs DTBench**：DTBench 同样引入了能力感知的合成评测思路，但仅限于文档到单张扁平表的提取；本文将其表内能力延伸为 Pillar 1，并新增 Pillar 2 跨表关系推理与多表数据库级评测，把问题从字段抽取推进到关系库构建。
- **vs SQUiD**：SQUiD 探索了从非结构化文本合成关系数据库，但主要面向简短文本的逻辑关系视图恢复，缺乏长上下文跨段聚合与细粒度能力诊断；Doc2DB-Bench 将平均长度推至 43K tokens，并通过能力标注与 Oracle 关系评测精准定位了多跳推理和完整性约束短板。
- **vs DocETL / LangChain / LlamaExtract 等专用 IE 系统**：这些系统在单表或分块抽取上工程成熟，但在 Doc2DB-Bench 上以同款 GPT-5.4 为底座时仍大幅落后于直接长上下文提示，启发后续系统设计必须把跨表模式约束与全局实体对齐纳入规划层，而非简单分块抽取后拼接。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 Doc2Table 系统推进至关系忠实的 Doc2DB，双支柱能力分类与可控 DB2Doc 逆向合成管线设计扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 14 个模型/系统、细粒度能力拆解、Oracle 关系评测、跨域分析及人机双路真实性验证，诊断维度非常全面。
- 写作质量: ⭐⭐⭐⭐☆ 问题定义、合成流程与评测公式清晰紧凑，仅个别处存在小幅数字/表格细节不一致（如正文中 Claude 实体 F1 写为 84.95 而表 3 为 84.93）。
- 价值: ⭐⭐⭐⭐⭐ 精准命中企业级文档结构化与可审计 SQL 数据管线的核心痛点，开源基准与去主键评测协议对社区有很高复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] KITAB-Bench: A Comprehensive Multi-Domain Benchmark for Arabic OCR and Document Understanding](../../ACL2025/llm_evaluation/kitab-bench_a_comprehensive_multi-domain_benchmark_for_arabic_ocr_and_document_u.md)
- [\[ACL 2026\] StratMem-Bench: Evaluating Strategic Memory Use in Virtual Character Conversation Beyond Factual Recall](../../ACL2026/llm_evaluation/stratmem-bench_evaluating_strategic_memory_use_in_virtual_character_conversation.md)
- [\[ICML 2026\] BuildArena: A Physics-Aligned Interactive Benchmark of LLMs for Engineering Construction](../../ICML2026/llm_evaluation/buildarena_a_physics-aligned_interactive_benchmark_of_llms_for_engineering_const.md)
- [\[ACL 2025\] READoc: A Unified Benchmark for Realistic Document Structured Extraction](../../ACL2025/llm_evaluation/readoc_a_unified_benchmark_for_realistic_document_structured_extraction.md)
- [\[ICCV 2025\] ForCenNet: Foreground-Centric Network for Document Image Rectification](../../ICCV2025/llm_evaluation/forcennet_foreground-centric_network_for_document_image_rectification.md)

</div>

<!-- RELATED:END -->
