---
title: >-
  [论文解读] Working with AI: Measuring the Applicability of Generative AI to Occupations
description: >-
  [NeurIPS 2026][社会计算][生成式AI] 基于 20 万条真实 Microsoft Bing Copilot 对话，提出区分“用户目标”与“AI动作”的双轨分类管线与覆盖率-完成率-范围综合适用性评分，揭示生成式 AI 主要赋能与重塑信息工作并切入广泛职业。 通用技术（General Purpose Techn…
tags:
  - "NeurIPS 2026"
  - "社会计算"
  - "生成式AI"
  - "职业适用性"
  - "人机协作"
  - "O*NET"
  - "劳动力经济学"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/social_computing/working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/social_computing/working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Working with AI: Measuring the Applicability of Generative AI to Occupations

**会议**: NeurIPS 2026  
**arXiv**: [2507.07935](https://arxiv.org/abs/2507.07935)  
**代码**: [https://github.com/microsoft/working-with-ai](https://github.com/microsoft/working-with-ai)  
**领域**: 社会计算 / Social Computing  
**关键词**: 生成式AI, 职业适用性, 人机协作, O*NET, 劳动力经济学  
**网页版**: [https://papernotes.org/NeurIPS2026/social_computing/working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations/](https://papernotes.org/NeurIPS2026/social_computing/working_with_ai_measuring_the_applicability_of_generative_ai_to_occupations/)  

## 一句话总结
基于 20 万条真实 Microsoft Bing Copilot 对话，提出区分“用户目标”与“AI动作”的双轨分类管线与覆盖率-完成率-范围综合适用性评分，揭示生成式 AI 主要赋能与重塑信息工作并切入广泛职业。

## 研究背景与动机
通用技术（General Purpose Technologies, GPT）如蒸汽机、电力和计算机，历史上曾深刻重塑各行各业的生产力结构。近年来，生成式人工智能（Generative AI）作为新一代通用技术迅速普及，近 40% 的美国成年人已开始使用，其扩散速度远超当年的个人电脑与互联网。然而，面对其颠覆性的经济影响潜力，全社会最核心的关切在于：生成式 AI 究竟在赋能哪些具体的工作任务？这些任务又对应劳动力市场中的哪些职业？

传统的经济学研究通常依赖两类路径来评估 AI 的职业冲击：要么是基于少数专家前瞻性打分、基准评测表现或专利文本所做的能力推断与理论假设，要么是局限于特定企业内某单一工种（如呼叫中心坐席或软件工程师）的局部田野实验。前者缺乏真实人机交互中任务落地情况的实证检验，难以区分理论可行性与现实采纳度；后者则视野狭窄，无法提供全经济体维度的全局画像。即便近期有研究尝试分析真实对话数据，也往往将单次对话武断地压缩映射到单一、孤立的职业特定任务上，割裂了 AI 能力跨职业复用的本质特征。

本文的核心洞察在于从真实人机交互的双向关系切入：单次人机交互中，“用户想达成的目标”（User Goal）与“AI 实际承担的操作”（AI Action）是两个非对称但互补的维度。**核心 idea：通过解构 20 万条真实用户与大模型（Bing Copilot）的对话交互，构建“用户目标 vs. AI 动作”双轨映射管线，并结合 O*NET 中间工作活动（IWA）的覆盖度、完成率与影响范围，建立首个基于真实大规模人机交互行为的全经济体职业 AI 适用性量化体系。**

## 方法详解

### 整体框架
本文的方法 pipeline 围绕真实对话数据与美国劳工部职业信息网络（O*NET 29.0）及劳工统计局（BLS）经济数据的对齐展开。首先，从 2024 年 1 月至 9 月间抽取 10 万条代表真实用户交互分布的匿名对话（Copilot-Uniform）和 10 万条带有真实点赞/点踩反馈的对话（Copilot-Thumbs）。其次，使用大语言模型流水线将每段对话分别标注为其涉及的全部 O*NET 中间工作活动（IWAs），严格区分“用户目标”与“AI 动作”。接着，针对匹配出的活动计算任务完成率（Completion Rate）与能力介入范围（Scope of Impact）。最后，结合 O*NET 任务重要性与相关性权重，聚合得到每个 SOC 细分职业及各大类的 AI 适用性评分（Applicability Score），并利用主成分分析（PCA）解构“人机协同辅助”与“直接任务委托”的结构性差异。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["真实 Bing Copilot 对话数据<br/>100k 均匀采样 + 100k 反馈采样"] --> B["用户目标与 AI 动作双轨 IWA 匹配<br/>两阶段 LLM 生成摘要与嵌入检索分类"]
    B --> C["有效活动筛选与成效度量<br/>覆盖率阈值 + 完成率 + 影响范围"]
    C --> D["职业适用性聚合评分<br/>重要性/相关性赋权 + 物理任务剔除"]
    D --> E["宏观职业分析与主成分拆解<br/>PCA 区分协作辅助 vs 任务委托"]
```

### 关键设计

**1. 用户目标与 AI 动作双轨 IWA 匹配：解决人机协作中的角色与任务不对称问题**

以往研究在利用 O*NET 分析对话时，往往将对话作为一个整体打上单一标签，忽视了对话中人类与 AI 的角色分工。例如，当用户咨询如何排查打印机故障时，用户的目标是“操作办公设备”，而 AI 实际执行的操作是“培训他人使用设备或解决技术问题”。针对这种不对称性，本文构建了两阶段 LLM 匹配流水线：第一阶段采用 GPT-4o 分别以 O*NET IWA 风格总结用户目标和 AI 动作，并各生成 4 种同义改写；随后计算总结与全部 332 个 IWA 的文本嵌入余弦相似度，将候选活动按相关性排序并划分为 20 个一组的块；第二阶段利用 GPT-4o 对每个块内的 IWA 进行二元判定（是否匹配），并给出依据与干预范围。实证表明，在 40% 的对话中用户目标与 AI 动作的 IWA 集合完全不相交，而在 96% 的对话中两者各具独特活动；平均而言，用户提出 1 项工作目标，AI 会并行执行 2 项辅助活动。

**2. 结合覆盖率、完成率与介入范围的活动成效度量：摆脱单一频次或粗暴阈值的敏感性陷阱**

仅统计对话频次容易引入消费级场景的分布偏差，而直接统计“受 AI 影响的任务比例”又对任意选定的阈值极度敏感（阈值在 0.01% 到 1% 变动时，受影响劳动力比例在 ~0% 与 ~100% 间剧烈震荡）。为此，本文构建了平滑的连续成效度量：首先设定 0.05% 的活动份额（Activity Share）作为覆盖门槛 $\mathbf{1}[f_j \ge 0.0005]$，该阈值在数学上最优化了区分度（使覆盖率为 0 或 1 的职业数量最小化）；其次，利用 GPT-4o-mini 评估每次对话的真实任务完成情况，得到完成率 $c_j$（与人工点赞率加权相关性 $r > 0.75$）；再次，由大模型在 6 级序数尺度（无、极小、有限、中等、显著、完全）上评定 AI 能力覆盖该 IWA 整体工作内涵的范围，提取达到中等及以上比例 $s_j$。最终单个 IWA 的有效产出为指示变量、完成率与高范围比例的三者连乘。

**3. 职业适用性聚合评分与物理任务过滤：构建劳动力加权的真实经济暴露指标**

为了将 IWA 级别的成效无偏聚合至 2018 年标准职业分类（SOC）代码，本文利用 O*NET 中每个任务 $k$ 的重要性与相关性赋予基础权重：
$$w_{ik} = 2^{\text{importance}_{ik}} \cdot \text{relevance}_{ik}$$
在聚合到职业 $i$ 的活动权重 $w_{ij}$ 时，多对多映射均分权重并做职业内归一化。更重要的是，针对许多看似属于智力支持但实际依赖物理操作的场景（如乘务员的“提供一般协助”），本文引入 GPT-5 对 O*NET 全部 18,796 个具体任务进行物理接触/移动标注（经人工验证一致性 $\kappa \ge 0.82$），构建非物理权重 $w_{ij}^{\text{nonphys}}$。职业 $i$ 的最终用户目标适用性得分与 AI 动作适用性得分分别定义为：
$$a_i^{\text{user}} = \sum_{j \in \text{IWAs}(i)} \mathbf{1}[f_j^{\text{user}} \ge 0.0005] \, c_j^{\text{user}} s_j^{\text{user}} w_{ij}$$
$$a_i^{\text{AI}} = \sum_{j \in \text{IWAs}(i)} \mathbf{1}[f_j^{\text{AI}} \ge 0.0005] \, c_j^{\text{AI}} s_j^{\text{AI}} w_{ij}^{\text{nonphys}}$$
整体综合得分取两者均值 $a_i = (a_i^{\text{user}} + a_i^{\text{AI}})/2$。

**4. 基于主成分分析的工作形态解构：识别“任务委托”与“协同辅助”的职业分化**

为回答职业受 AI 影响究竟是“被自动化替代”还是“被赋能增强”，本文避免粗暴的主观预判，而是利用主成分分析（PCA）挖掘用户目标得分与 AI 动作得分的几何正交特征。由于两者高度正相关，第一主成分（PC1）解释了职业的全局适用度；而第二主成分（PC2）则正交于整体趋势，精准捕捉职业是相对偏向 AI 动作（说明该职业的任务更容易直接“委托”给 AI 执行，让从业者腾出手做其他事）还是相对偏向用户目标（说明该职业需要人类在实际场景中主导执行，AI 充当“协同辅助”工具）。该分析为理解劳动力市场异质性重塑提供了全新的实证坐标轴。

### 一个完整示例
以一位中学教师使用 Copilot 辅助教学为例：
1. **原始对话**：教师向 Copilot 输入：“请帮我设计一份针对八年级学生的光合作用实验课堂活动指南，包含所需器材、安全提示与讨论问题。”
2. **第一阶段摘要**：GPT-4o 生成用户目标摘要“设计教学课程活动与方案”，AI 动作摘要“编写教学与培训材料”，并扩展 4 组同义表述。
3. **第二阶段 IWA 判定与范围评估**：
    - 用户侧：匹配到 IWA “开发教学或培训课程”（Develop instructional or training programs），GPT-4o 判定干预范围达到“显著”（Significant）。
    - AI 侧：匹配到 IWA “准备培训或教学材料”（Prepare training or instructional materials），判定范围达到“完全”（Complete）。
4. **成效评估**：GPT-4o-mini 判定该任务状态为 `complete`，且为高范围交互。
5. **职业聚合计算**：该交互不仅计入“中学教师”的 $a_i^{\text{user}}$ 贡献，其产生的 AI 动作成效还按其非物理权重注入到教育学、企业培训师等多个相关 SOC 职业的 $a_i^{\text{AI}}$ 中。

## 实验关键数据

### 主实验
论文基于 2023 年 BLS 就业人数加权，分析了各 SOC 大类群体的 AI 适用性得分，以及覆盖率、完成率和范围的具体分布：

| SOC 大类职业群体 (Major Group) | 覆盖率 (Coverage) | 完成率 (Completion) | 高范围比例 (Scope) | 适用性得分 (Score) | 覆盖就业人数 (BLS Employment) |
|---|---|---|---|---|---|
| 计算机与数学职业 (Computer & Mathematical) | 0.64 | 0.86 | 0.48 | 0.29 | 5,177,390 |
| 销售及相关职业 (Sales & Related) | 0.56 | 0.89 | 0.51 | 0.29 | 13,266,370 |
| 办公与行政支持 (Office & Admin. Supp.) | 0.56 | 0.89 | 0.49 | 0.26 | 18,163,760 |
| 社区与社会服务 (Community & Social Service) | 0.51 | 0.88 | 0.44 | 0.25 | 2,216,930 |
| 艺术/设计/娱乐/媒体 (Arts/Design/Media) | 0.59 | 0.80 | 0.49 | 0.24 | 2,039,830 |
| 商业与财务运营 (Business & Financial Ops.) | 0.49 | 0.89 | 0.47 | 0.23 | 10,087,850 |
| 建筑与工程职业 (Architecture & Engineering) | 0.49 | 0.84 | 0.46 | 0.22 | 2,523,090 |
| 教育、教学与图书馆 (Edu. Instruction & Library) | 0.46 | 0.89 | 0.46 | 0.21 | 8,328,920 |
| 自然科学与社会科学 (Life, Physical, Social Sci.) | 0.39 | 0.88 | 0.46 | 0.19 | 1,381,930 |
| 个人护理与服务 (Personal Care & Service) | 0.39 | 0.90 | 0.45 | 0.18 | 2,959,620 |
| 餐饮制备与服务 (Food Prep. & Serving) | 0.32 | 0.91 | 0.43 | 0.17 | 13,142,870 |
| 管理类职业 (Management) | 0.27 | 0.90 | 0.45 | 0.13 | 10,445,050 |
| 法律职业 (Legal) | 0.33 | 0.89 | 0.42 | 0.13 | 1,196,870 |
| 医疗诊断与治疗 (Healthcare Prac. & Tech.) | 0.25 | 0.91 | 0.39 | 0.12 | 9,251,930 |
| 交通与物料搬运 (Transport. & Material Moving) | 0.21 | 0.92 | 0.38 | 0.10 | 13,664,940 |
| 建筑施工与采掘 (Construction & Extraction) | 0.16 | 0.92 | 0.40 | 0.07 | 6,188,720 |
| 医疗支持职业 (Healthcare Support) | 0.13 | 0.90 | 0.38 | 0.05 | 7,063,540 |

### 细分职业极端对比分析
在具体职业层面，AI 适用性最高与最低的细分职业展现了极强的两极分化，高适用性集中于信息创造与传递，低适用性集中于手工操作与物理接触：

| 细分职业名称 (SOC Detailed Occupation) | 覆盖率 | 完成率 | 介入范围 | 适用性得分 | 就业人数 |
|---|---|---|---|---|---|
| **口译员与翻译员 (Interpreters & Translators)** | 0.980 | 0.883 | 0.568 | **0.492** | 51,560 |
| 历史学家 (Historians) | 0.906 | 0.852 | 0.564 | **0.462** | 3,040 |
| 作家与撰稿人 (Writers and Authors) | 0.850 | 0.841 | 0.603 | **0.454** | 49,450 |
| 服务业销售代表 (Sales Reps. of Services) | 0.842 | 0.902 | 0.573 | **0.449** | 1,142,020 |
| 数控机床程序员 (CNC Tool Programmers) | 0.899 | 0.869 | 0.528 | **0.419** | 28,030 |
| 客户服务代表 (Customer Service Reps) | 0.720 | 0.901 | 0.591 | **0.408** | 2,858,710 |
| 数据科学家 (Data Scientists) | 0.765 | 0.863 | 0.506 | **0.357** | 192,710 |
| ... | ... | ... | ... | ... | ... |
| 汽车玻璃安装与维修工 (Auto Glass Installers) | 0.045 | 0.930 | 0.342 | **0.025** | 16,890 |
| 抽血检验员 (Phlebotomists) | 0.057 | 0.952 | 0.286 | **0.022** | 137,080 |
| 危险物质清理工 (Hazmat Removal Workers) | 0.045 | 0.953 | 0.347 | **0.022** | 49,960 |
| 洗碗工 (Dishwashers) | 0.029 | 0.947 | 0.301 | **0.018** | 463,940 |
| 屋顶工 (Roofers) | 0.018 | 0.942 | 0.376 | **0.009** | 135,140 |
| 家政保洁员 (Maids & Cleaners) | 0.022 | 0.935 | 0.336 | **0.008** | 836,230 |
| 护工与勤杂工 (Orderlies) | 0.000 | 0.761 | 0.181 | **0.000** | 48,710 |

### 关键发现
- **信息工作的全面渗透**：高适用性活动压倒性地集中于信息的生成、加工、总结与交流（如“编辑书面材料”、“回应客户咨询”）；低适用性活动主要涉及手工、体力操作及物理交互。由于绝大多数现代职业都包含一定比例的信息工作组件，因此近乎全量职业都显现出大于 0 的 AI 适用性。
- **与专家前瞻预测高度吻合，但纠正了工资关联偏差**：本文测算的得分与 Eloundou 等人基于专家预测的 E1 暴露度高度吻合（加权 $r = 0.73$）。然而，在就业人数加权后，AI 适用性与职业平均工资的关联极弱（$r = 0.13$），与此前文献认定的“高薪职业显著更易受 AI 冲击”形成鲜明对比。这是因为大量拥有极高从业人数但属于中低薪资的销售和行政岗位具有极高的 AI 适用性，若不按就业人数加权会导致严重的样本偏差。
- **用户目标 vs. AI 动作呈现显著异质性**：
    - 偏向用户目标（协作辅助）的职业主要为计算机、数学及物理餐饮等行业——从业人员在现实世界中操作，将 Copilot 作为辅助参考。
    - 偏向 AI 动作（任务委托）的职业主要为媒体传播、商业运营与财务分析——AI 直接担任培训者、起草者或分析顾问，完成整项活动交接。

## 亮点与洞察
- **解耦“用户目标”与“AI 动作”的范式创新**：不仅识别了“AI 可以帮人做什么”，更精准描摹了“AI 在人机对话中扮演什么角色”，为研究劳动经济学中自动化（Automation）与增强（Augmentation）的界限提供了首个微观行为学抓手。
- **以真实交互纠偏前瞻性投射**：摆脱了以往依赖合成 Benchmark 或专家先入为主假定造成的虚高暴露估计，用 20 万真实用户会话证明了普通大众目前在图像生成与专业数据分析上满意度最低，而在文本协作与知识问答上采纳度最高。
- **劳动加权方法论纠偏**：清晰揭示了计量经济学中未做劳动力加权导致的统计假象，指出大模型对中低收入白领工种（如客服、行政前台）的广泛覆盖。

## 局限与展望
- **消费级单平台样本偏差**：数据源自 Bing Copilot（免费消费级与搜索引擎集成界面），未包含企业内部专属工作流、API 直连或特定垂直领域的专业 AI 系统，可能低估了深度开发与垂直分析类工作的落地渗透。
- **IWA 语义跨场景泛化差异**：O*NET 的任务描述在实际职业场景与聊天界面中存在语境差异（例如客运服务员的“提供一般协助”包含现场端茶送水，而 Copilot 只能进行线上答疑）。
- **静态分类难以预测动态重构**：本研究度量的是当下已有职业技能在 AI 面板下的静态重合度，无法预测未来随技术普及而产生的新工种与职业边界重组。

## 相关工作与启发
- **vs Eloundou et al. (Science 2024)**: Eloundou 等人采用人工与模型联合前瞻预测各 O*NET 任务能否节省 50% 时间，属于假想能力暴露分析；本文直接挖掘真实用户的实际调用记录并验证成效，两者加权相关达 0.73，证实了前瞻性研究的有效性，但修正了其关于薪资正相关的过度断言。
- **vs Handa et al. (Claude 对话分析, 2025)**: Handa 等人强制将每段对话归入单一且特定的 O*NET 职业任务，无法捕捉跨职业通用的通用能力；本文采用跨职业的 IWA 层级并支持多标签匹配与范围度量，能够更准确地将 AI 能力投影至全经济体。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次在真实大规模交互数据上解耦用户目标与 AI 动作并量化职业全景]
- 实验充分性: ⭐⭐⭐⭐⭐ [20万对话样本、三级成效度量、物理任务清洗与详尽的人工一致性标注验证]
- 写作质量: ⭐⭐⭐⭐⭐ [经济学严谨性与社会计算分析紧密结合，数据链路与论述极其清晰]
- 实用价值: ⭐⭐⭐⭐⭐ [为公共政策制定、劳动力转型、AI 产品路线规划提供了扎实且高价值的实证基础]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Imperfectly Cooperative Human-AI Interactions: Comparing the Impacts of Human and AI Attributes in Simulated and User Studies](../../ACL2026/social_computing/imperfectly_cooperative_human-ai_interactions_comparing_the_impacts_of_human_and.md)
- [\[NeurIPS 2025\] Policy-as-Prompt: Turning AI Governance Rules into Guardrails for AI Agents](../../NeurIPS2025/social_computing/policy-as-prompt_turning_ai_governance_rules_into_guardrails_for_ai_agents.md)
- [\[ICLR 2026\] The Value of Information in Human-AI Decision-Making](../../ICLR2026/social_computing/the_value_of_information_in_human-ai_decision-making.md)
- [\[ICLR 2026\] INTIMA: A Benchmark for Human-AI Companionship Behavior](../../ICLR2026/social_computing/intima_a_benchmark_for_human-ai_companionship_behavior.md)
- [\[ICLR 2026\] Propaganda AI: An Analysis of Semantic Divergence in Large Language Models](../../ICLR2026/social_computing/propaganda_ai_an_analysis_of_semantic_divergence_in_large_language_models.md)

</div>

<!-- RELATED:END -->
