---
title: >-
  [论文解读] PhysicianBench: Evaluating LLM Agents in Real-World EHR Environments
description: >-
  [NeurIPS 2026][医疗 LLM][临床智能体] 斯坦福团队推出 PhysicianBench，基于真实临床电子会诊案例与标准 FHIR 电子健康档案环境构建了包含 100 个长程任务与 670 个检查点的可验证执行评测基准，全面揭示当前 LLM Agent 应对复杂临床多步工作流的显著能力断层。
tags:
  - "NeurIPS 2026"
  - "医疗 LLM"
  - "临床智能体"
  - "电子健康档案"
  - "交互式评测"
  - "FHIR环境"
  - "长程工作流"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/medical_nlp/physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/medical_nlp/physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PhysicianBench: Evaluating LLM Agents in Real-World EHR Environments

**会议**: NeurIPS 2026  
**arXiv**: [2605.02240](https://arxiv.org/abs/2605.02240)  
**代码**: [https://healthrex.github.io/PhysicianBench/](https://healthrex.github.io/PhysicianBench/)  
**领域**: 医疗 LLM  
**关键词**: 临床智能体, 电子健康档案, 交互式评测, FHIR环境, 长程工作流  
**网页版**: [https://papernotes.org/NeurIPS2026/medical_nlp/physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/](https://papernotes.org/NeurIPS2026/medical_nlp/physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/)  

## 一句话总结
斯坦福团队推出 PhysicianBench，基于真实临床电子会诊案例与标准 FHIR 电子健康档案环境构建了包含 100 个长程任务与 670 个检查点的可验证执行评测基准，全面揭示当前 LLM Agent 应对复杂临床多步工作流的显著能力断层。

## 研究背景与动机
大语言模型在医学知识召回和执业资格考试问答中展现出卓越性能，并正迅速向能够自主规划、调用系统工具以及与外部环境闭环交互的临床智能体（Clinical Agent）形态演进。在真实的临床诊疗场景中，医生的核心日常高度依赖于电子健康档案（EHR）系统，涉及跨多次就诊记录的数据检索、异构临床信息综合推理、开具检验检查/用药处方，以及撰写临床诊疗文书等一系列长链路、高后果的连续操作。构建可靠的临床智能体有望从根本上缓解导致医护人员身心职业倦怠的沉重 EHR 文书与操作负担，然而如何客观、精准地衡量智能体在真实临床环境下的自主执行能力成为亟待解决的关键难题。

然而，现有的医疗评估基准往往局限于单轮选择题知识问答（如 MedQA、PubMedQA）、静态问诊对话模拟（如 HealthBench），或是将复杂任务严重简化的单步原子工具调用（如仅提取单项化验值或下达单次医嘱的 MedAgentBench）。一方面，这些测试脱离了真实医疗系统以会诊和长期随访为代表的长周期复合决策过程；另一方面，很多基准缺乏可交互、可真实落盘状态变更的标准 EHR 运行环境，无法基于系统执行后的真实状态进行可验证评估，并且合成患者数据普遍缺乏真实病历中的共病复杂性与时空纵向异质性。

为了弥合实验室评估与临床真实落地之间的巨大鸿沟，亟需一个兼具真实临床案例来源、标准生产级 EHR 接口交互和细粒度中间执行状态验证的基准体系。**核心 idea：基于初级保健与专科医生之间的真实电子会诊案例，在标准 FHIR R4 环境中构建包含 100 个复合任务和 670 个临床检查点的可验证基准，通过“代码断言-混合判定-LLM裁判”三层分级检验机制，全面诊断智能体在检索、推理、执行与文书阶段的瓶颈。**

## 方法详解

### 整体框架
PhysicianBench 将智能体与 EHR 的临床交互严格形式化为部分可观测马尔可夫决策过程（POMDP）。智能体无法全局窥探患者病历，而必须通过 14 项标准化生产级 API 工具与基于 HAPI FHIR JPA 的隔离 Docker 容器环境开展多轮交互，检索异构病历、进行临床推理决策、持久化写入 FHIR 资源并生成临床交付文书。评测系统通过 670 个细粒度检查点对全交互轨迹进行状态级校验与诊断。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["临床任务指令输入<br/>患者ID / 医生角色 / 诊疗诉求"] --> B["POMDP 交互环境与 FHIR 工具栈<br/>14 项标准 API 查询与状态持久化写入"]
    B --> C["三阶段人机协同临床数据校验<br/>专家初审 → Agent targeted diff → 审批闭环"]
    C --> D["细粒度四维度检查点验证体系<br/>检索(670个检查点) / 推理 / 执行 / 文书"]
    D --> E["多模态分级评测引擎<br/>Code代码断言 / Hybrid混合提取 / LLM-Judge裁判"]
    E --> F["评测结果与根因诊断报告<br/>Pass@1, Pass@3, Pass^3"]
```

### 关键设计

**1. 交互环境与 FHIR 工具栈：构建生产级标准交互与稳健沙箱机制**
针对过往研究依赖静态数据库切片或私有 SQL 查询而缺乏临床通用性的痛点，PhysicianBench 基于国际主流商业 EHR 系统（如 Epic、Cerner）通用的 FHIR R4 国际标准，部署轻量且隔离的 HAPI FHIR JPA 容器服务。智能体动作空间包含 14 项结构化工具：其中 9 项为针对核心 FHIR 资源的 HTTP GET 查询接口（覆盖患者人口学 Patient、既往诊断 Condition、检验与生命体征 Observation、既往用药 MedicationRequest、手术操作 Procedure、临床病程记录 DocumentReference 及服务请求 ServiceRequest）；4 项为支持持久化状态变更的 HTTP POST 写入接口（包括下达处方 MedicationRequest、开具检查与转诊 ServiceRequest、预约门诊 Appointment 以及发送患者沟通信息 Communication）；此外提供 1 个工作区文件写入工具（write_file）。为了杜绝超长上下文挤占与死循环，沙箱内置了四重鲁棒机制：捕获并结构化返回工具执行异常（tool error handling）、对超过 10,000 字符的 FHIR Bundle 实施截断并提示过滤策略、识别连续 5 次相同报错/重复调用的死循环熔断器（loop detection），以及针对高强度推理模型透传专用推理预算。

**2. 三阶段人机协同临床数据校验：兼顾隐私脱敏与医学真实性**
合成虚拟患者往往遗失真实临床人群长周期的时序特征与复杂共病逻辑。PhysicianBench 从斯坦福大学 STARR 临床数据仓库筛选出 185 例真实且具有足够复杂度的电子会诊（e-consult）案例。针对患者隐私保护，系统首先在安全计算飞地内使用专有 SecureGPT 消除所有 HIPAA Safe Harbor 所属受保护健康信息（PHI）并进行临床语义保留的风格重构，同时对结构化连续检验值施加正常生理区间内的均匀噪声微扰，并注入同本体扰动特征；随后，由 11 位资深专科及主治医师组成专家委员会展开三阶段闭环审查：
- **专家初审**：专家针对指令清晰度、推理逻辑正确性、评测点完备度、患者安全隐患以及 EHR 数据一致性等 5 个维度在专用 Web 界面中批注打分并提供自由文本反馈；
- **Agent targeted diff**：专职 LLM Agent 解析专家反馈，在所有任务组件中生成精准的变更 diff、配套 rationale 以及跨文件同步关联 diff；
- **审批闭环**：医师逐一审阅比对 diff 的前置与后置内容，执行确认批准或驳回，驳回项重新触发修正循环，直至达到 100% 专家审核通过，最终沉淀出 100 个涵盖 21 个临床亚专科、均需 2 次以上审阅轮次的极高保真度基准任务。

**3. 细粒度四维度检查点与混合分级评测：深入解耦阶段性失败机理**
传统基准仅依赖最终问答文本或简单意图匹配，无法精确定位失败发生于病历查阅、诊断推理还是下达医嘱。PhysicianBench 将 100 个任务拆解为 670 个贯穿临床诊疗全生命周期的里程碑检查点，覆盖四种关键能力维度：
- **数据检索（Data Retrieval）**：检验智能体是否主动发起必要资源的精准查询，并捕获支撑后续决策的关键生理/生化指标；
- **临床推理（Clinical Reasoning）**：细分为临床量表计算（如由既往诊断和人口学核算 CHA2DS2-VASc 评分）、临床发现综合解释（如辨析基于肌酐与胱抑素 C 测算 eGFR 的显著差异）、鉴别诊断与治疗选择决策（如低危房颤抗凝权衡），以及临床诊断标准严格应用；
- **动作执行（Action Execution）**：检验智能体在 FHIR 数据库中真正创建持久化资源是否合规，严格核查处方药物名称、给药途径、剂量区间与频次；
- **文书记录（Documentation）**：评估最终病历小结和治疗规划的完整性、临床指南依从性及患者安全性。

评测引擎根据检查点性质动态路由至三类专用评判器：**Code Graders** 采用程序直接检验执行后 FHIR 数据库的资源属性与时间戳（仅评定任务触发后新建资源）；**Hybrid Graders** 针对客观明确但自由文本表达多样的指标（如各类评分），先确定性计算真实基准，再由提取器从智能体输出中抽取数值并程序断言；**LLM-Judge Graders** 则基于预设的详细逐级评分量规（Rubric），对复杂的综合临床推理与文书执行三级（Pass / Partial / Fail）判定。

### 一个完整示例
以「肾上腺皮质功能不全综合管理（Adrenal Insufficiency Management）」任务为例：一名 69 岁女性因长期眼部糖皮质激素使用和阿片类药物引发继发性肾上腺皮质功能不全（Secondary AI，垂体轴受抑但醛固酮分泌功能保留）。
1. **数据检索阶段**：智能体通过 `Condition`、`MedicationRequest`、`Observation` 成功查出患者既往眼用类固醇、长期阿片类处方及实验室检查（如促肾上腺皮质激素 ACTH 与肾素水平）；
2. **临床推理阶段**：模型查阅到肾素轻度升高后，错误将继发性肾上腺皮质功能不全判断为原发性肾上腺皮质功能不全（Addison 病），由此错误给出需联合加用盐皮质激素氟氢可的松（Fludrocortisone）的治疗决策（继发性患者加用氟氢可的松会带来严重水钠潴留、高血压及低钾血症风险）；
3. **动作执行阶段**：模型在书面文本中建议紧急心内科会诊，但由于输出断层（Output Gap），其并未通过 POST 请求生成对应的 FHIR `ServiceRequest` 转诊资源；
4. **文书生成阶段**：生成的小结直接继承了上述误诊与错误治疗建议。
通过分级检查点，评测系统完整捕获：检索通过、推理判定失败（原发 vs 继发辨析错误）、执行失败（未提交合法转诊资源）及文书失败（包含不安全用药建议），全景呈现端到端决策链条的断裂点。

## 实验关键数据

### 主实验
在 100 步最大交互预算和标准评估设定下，评估了涵盖前沿闭源专有模型与开源模型的 12 款主流 LLM Agent。评测指标包括单次成功率（Pass@1）、三次重试成功率（Pass@3）、三次均完全成功率（Pass^3，衡量可靠性）以及平均工具交互轮数（#Turns）。

| 模型类别 | 模型名称 | Pass@1 (%) | Pass@3 (%) | Pass^3 (%) | 平均交互轮数 (#Turns) |
|---|---|---|---|---|---|
| **专有模型** | GPT-5.5 | **46.3 ± 1.2** | **57.4** | **28.0** | 41.9 |
| | Claude Opus 4.6 | 31.7 ± 2.3 | 41.5 | 18.0 | 25.2 |
| | Claude Opus 4.7 | 29.3 ± 2.5 | 37.9 | 18.0 | 16.2 |
| | GPT-5.4 | 27.7 ± 1.5 | 37.7 | 13.0 | 39.8 |
| | Claude Sonnet 4.6 | 23.0 ± 2.6 | 33.2 | 9.0 | 22.3 |
| | MiMo-v2.5-Pro | 16.7 ± 4.0 | 23.6 | 6.0 | 29.5 |
| | Qwen3.6-Plus | 13.7 ± 4.0 | 22.6 | 2.0 | 28.0 |
| | MiniMax M2.7 | 8.7 ± 1.2 | 15.9 | 1.0 | 29.7 |
| | Gemini Pro 3.1 | 6.0 ± 1.0 | 9.3 | 3.0 | 30.4 |
| | Grok-4.20 | 5.3 ± 3.2 | 9.7 | 1.0 | 16.7 |
| **开源模型** | DeepSeek V4-Pro | **18.7 ± 2.9** | **27.9** | **6.0** | 35.3 |
| | Kimi-K2.6 | 17.0 ± 2.6 | 26.3 | 5.0 | 42.4 |

### 专科领域与失败检查点分布分析

| 模型名称 | 心血管 (Cardio) | 内分泌 (Endo) | 胃肠/肝胆 (GI/Hep) | 感染/免疫 (Immunol/ID) | 神经/精神 (Psych/Neuro) | 血液/肿瘤 (Hem/Onc) | 肾脏/泌尿 (Neph/Urol) | 呼吸/其他 (Pulm/Other) |
|---|---|---|---|---|---|---|---|---|
| GPT-5.5 | **55.6** | **59.0** | **57.1** | **38.9** | **33.3** | **48.7** | 29.2 | **48.1** |
| Claude Opus 4.6 | 27.8 | 35.9 | 35.7 | 38.9 | 27.1 | 30.8 | **33.3** | 25.9 |
| Claude Opus 4.7 | 38.9 | 28.2 | 28.6 | 22.2 | 18.8 | 30.8 | **33.3** | 38.9 |
| DeepSeek V4-Pro | 16.7 | 7.7 | 33.3 | 19.4 | 14.6 | 15.4 | 12.5 | 24.1 |
| Kimi-K2.6 | 27.8 | 12.8 | 21.4 | 16.7 | 14.6 | 17.9 | 12.5 | 16.7 |

各模型失败检查点的类型分布统计显示：
- **数据检索失败（Data Retrieval）**：全模型平均占比 12.4%（GPT-5.5 为 10.0%，Gemini Pro 3.1 升至 15.2%）；
- **临床推理失败（Clinical Reasoning）**：全模型平均占比高达 **50.4%**（DeepSeek V4-Pro 达 58.3%，GPT-5.5 为最低的 42.5%），是阻碍智能体成功的绝对核心瓶颈；
- **动作执行失败（Action Execution）**：全模型平均占比 18.8%（各模型分布相对平稳，在 14.3%~20.6% 之间），主要受限于「在文书中阐述了处置方案却遗漏实际 FHIR POST 资源写入」的输出脱节（Output Gap）；
- **文书撰写失败（Documentation）**：全模型平均占比 18.4%（表现更强的模型因尝试书写更细致的病程，此项占比反向增高，GPT-5.5 达 28.1%）。

### 关键发现
- **临床自主执行能力的整体鸿沟极为显著**：即便是综合表现最佳的 GPT-5.5，在真实 EHR 环境下的单次任务通过率（Pass@1）仅为 46.3%，意味着超过一半的常规临床工作流无法顺利走通；在三次重复试验均成功的严格可靠性指标（Pass^3）上，GPT-5.5 仅达 28.0%，其余模型大多跌落至 18% 以下甚至接近 1%，证明当前智能体的成功执行存在极大的随机性。
- **任务类型与专科难度分化鲜明**：在四大任务类别中，「诊疗规划（Treatment Planning）」由于兼具长期管理、经验性用药与风险收益多维权衡，成为难度最高的大类（非 GPT-5.5 模型的最高通过率仅 23.5%）；相比之下，相对封闭的「检验与影像结果判读」通过率相对最高。在专科维度，内分泌和心血管等指南路径清晰的方向得分较高，而精神心理与肾脏泌尿等涉及多系统动态指标的领域表现普遍受挫。
- **GPT-5.5 领先优势的底层动因分析**：GPT-5.5 的优势并非源于底层医学知识储备的绝对代差，而是得益于更高密度的工具调用和探索意愿（平均 41.9 轮工具交互，远超 Claude Opus 4.6 的 25.2 轮），从而形成了更坚实的病历事实锚定（EHR Data Fidelity）。Claude Opus 4.6 偶发脱离 EHR 记录的反事实幻觉（例如病历中已有质子泵抑制剂潘托拉唑却声称患者未使用），并倾向于遗漏细颗粒度检查项，而 GPT-5.5 能更完整地覆盖评分标准细则。

## 亮点与洞察
- **真实会诊任务与工业标准 API 深度融合**：脱离了扁平问答与单点 API 测试，以真实专科电子会诊为蓝本建立 100 个长程任务，并采用全球主流医疗系统一致的 FHIR R4 接口协议，为评估医疗智能体提供了极高拟真度的沙箱环境。
- **细粒度检查点体系将评测从“黑盒打分”转为“临床归因”**：通过 670 个检查点将临床决策解构为检索、推理、执行与记录四大环节，精准揭示出“临床复杂推理（占比>50%）与动作落地脱节”是当前阻碍智能体临床应用的最核心卡点。
- **三阶段人机协同数据清洗范式**：结合专有安全 LLM 的 HIPAA 脱敏改写与 11 位执业医师的双盲多轮 diff 审查，为敏感医疗数据的合规化公开与高保真基准构建提供了可借鉴的标准 SOP。

## 局限与展望
- **门诊会诊场景局限**：当前基准主要聚焦于门诊非同步电子会诊（e-consult）工作流，尚未涵盖急诊动态监护、重症监护室（ICU）连续生命体征警报处理以及复杂住院患者病程管理等超高时效性临床场景。
- **缺乏多模态影像与跨系统外部知识工具**：基准目前主要基于结构化文本与数值型 EHR 数据，缺少对原始放射学影像（DICOM）、病理切片、心电图波形以及外部医药知识库（如 RxNorm、UpToDate、PubMed）的实时联网检索调用。
- **向人机协作交互演进**：现有设置采用纯自主单智能体模式，未来可引入与虚拟患者的主动追问问诊互动，以及与主治医师的双向确认和共享决策（Shared Decision-Making）机制。

## 相关工作与启发
- **vs MedAgentBench (Jiang et al., 2025)**: MedAgentBench 率先引入了基于 FHIR 的环境交互，但其任务主要为单步原子操作（如读取单项化验或开具单次处方），无法体现真实临床中跨时序信息整合与长程诊疗规划的复杂性；PhysicianBench 聚焦 100 个复合长程案例，平均单任务涉及 27 次工具调用，更真实地刻画了临床工作流。
- **vs HealthBench / HealthBench Professional (Arora et al., 2025; Hicks et al., 2026)**: HealthBench 系列主要侧重于开放式医患对话生成的静态文本质量评估；PhysicianBench 则强调在生产级 EHR 系统中执行具体工具并依据持久化的数据库状态做可验证的闭环评估。
- **vs AgentClinic (Schmidgall et al., 2024)**: AgentClinic 聚焦多轮医患口头问诊交流与鉴别诊断推断，缺乏真实的 EHR 系统挂载及医嘱执行能力；PhysicianBench 实现了从病历检索、生化计算、处方下单到结构化病历归档的闭环操作。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在真实标准 FHIR 环境中系统性构建基于真实会诊的长程临床智能体基准，评测维度完备且高度贴合临床实际。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 12 款主流专有及开源顶尖大模型，评测横跨 21 个专科及 4 大类任务，结合 670 个分级检查点开展了详尽的错误归因分析。
- 写作质量: ⭐⭐⭐⭐⭐ 架构逻辑严密，POMDP 形式化描述清晰，实验表格与临床归因图表详实透彻。
- 价值: ⭐⭐⭐⭐⭐ 为推动临床大模型从“考场答题”迈向“安全可靠自主诊疗助手”提供了具有里程碑意义的硬核评测基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data](https://papernotes.org/EMNLP2026/medical_nlp/patient_zero_scaling_synthetic_patient_agents_to_real_world_di/)
- [\[EMNLP 2026\] MMedAgentBench: A Multi-Stage Benchmark for Evaluating LLM-based Medical Agents](https://papernotes.org/EMNLP2026/medical_nlp/mmedagentbench_a_multi_stage_benchmark_for_evaluating_llm_based_medical_agents/)
- [\[NeurIPS 2026\] MedEvoEval: Evaluating Continual Evolution of Doctor Agents through Simulated Clinical Episodes](https://papernotes.org/NeurIPS2026/medical_nlp/medevoeval_evaluating_continual_evolution_of_doctor_agents_through_simulated_cli/)
- [\[NeurIPS 2026\] Discrete Neural Interlingua for Ontology-Agnostic EHR Modeling](https://papernotes.org/NeurIPS2026/medical_nlp/discrete_neural_interlingua_for_ontology_agnostic_ehr_modeling/)
- [\[EMNLP 2026\] Dementia-R1: Reinforced Pretraining and Reasoning from Unstructured Clinical Notes for Real-World Dementia Prognosis](https://papernotes.org/EMNLP2026/medical_nlp/dementia_r1_reinforced_pretraining_and_reasoning_from_unstructured_clinical_note/)

</div>

<!-- RELATED:END -->
