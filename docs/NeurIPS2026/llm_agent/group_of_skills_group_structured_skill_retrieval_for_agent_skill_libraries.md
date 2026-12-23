---
title: >-
  [论文解读] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries
description: >-
  [NeurIPS 2026][LLM Agent][智能体技能库] 提出 GoSkills 推理期技能检索框架，将面向智能体的检索对象由离散原子技能或隐式依赖包转变为以锚点为核心、带有明确角色分工与执行契约的角色化技能组，在极小上下文预算下显著提升代码与交互任务的执行成功率与推理效率。 大语言模型驱动的智能体（LLM Age…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "智能体技能库"
  - "技能检索"
  - "组级检索"
  - "执行契约"
  - "覆盖债务"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries

**会议**: NeurIPS 2026  
**arXiv**: [2605.06978](https://arxiv.org/abs/2605.06978)  
**代码**: [https://anonymous.4open.science/r/Group-of-Skills-E861](https://anonymous.4open.science/r/Group-of-Skills-E861)  
**领域**: LLM Agent  
**关键词**: 智能体技能库, 技能检索, 组级检索, 执行契约, 覆盖债务  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries/](https://papernotes.org/NeurIPS2026/llm_agent/group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries/)  

## 一句话总结
提出 GoSkills 推理期技能检索框架，将面向智能体的检索对象由离散原子技能或隐式依赖包转变为以锚点为核心、带有明确角色分工与执行契约的角色化技能组，在极小上下文预算下显著提升代码与交互任务的执行成功率与推理效率。

## 研究背景与动机
大语言模型驱动的智能体（LLM Agents）正日益依赖由代码片段、测试校验器、预处理工具和操作规范构成的外部技能库。随着技能库规模迅速扩增至数千量级，将完整技能库直接填入系统提示词的全库提示法变得昂贵且不可持续。现有的密集向量检索虽然成本低廉，但在面对具有复杂前置依赖的多步骤任务时极易遗漏关键支持技能；而近期的图检索方法（如基于技能依赖图的扩散与包组装）虽然能够凭借拓扑关系提高召回率，却往往把一组离散的原子技能或平铺依赖包直接丢给下游智能体。

这种平铺暴露的核心矛盾在于：**技能的相关性召回并不等于给智能体提供了可直接执行的上下文**。在对校验要求严苛的代码生成与环境交互任务中，智能体面对平铺返回的若干工具或函数，依然必须消耗大量的上下文推理能力去猜测哪个是执行入口（Entry Point）、哪些仅仅是辅助性的解析器或格式化工具、任务可见的显式约束（如格式要求或公共测试）是否已被覆盖，以及哪些负向路径需要避开。一旦执行入口选错或者依赖时序颠倒，智能体就会陷入反复试错的死循环。

本文的切入角度是改变检索对象本身的粒度与语义层次：不再把检索停留于原子技能的排序或后验打包，而是在离线阶段就将具有互补角色的局部邻域构造成“以锚点技能为核心的小型技能组”，并在推理期将检索划分为锚点选择、支持组扩展与负载暴露。**核心 idea：将面向智能体的检索单元从扁平的原子技能列表重塑为带角色标注的执行契约，通过组图在线扩展与覆盖债务安全回填，在严格上下文预算下输出包含入口、支撑、校验与避坑规则的即用型结构化上下文。**

## 方法详解

### 整体框架
GoSkills 是一个纯推理期的组级技能检索与上下文组织框架，在完全不修改下游智能体基座模型、技能本身实现以及执行交互环境的前提下工作。整个方案分为离线构建与在线上下文生成两个阶段：离线阶段从类型化技能图中挖掘以主导技能为核心的有界技能组并建立组图；在线阶段则先解析任务查询的显式约束模式，激活并检索锚点技能组，随后在组图上贪婪扩展支持组，最后通过预算瓶颈机制控制暴露给智能体的原子技能数量，并生成确定性的角色化执行契约。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务查询 + 初始种子检索"] --> B["阶段1：查询模式解析与候选组激活<br/>提取可见约束并根据种子与模式筛选候选"]
    B --> C["阶段2：锚点组选择与组图支持扩展<br/>选定入口组并在组图正向边上贪心扩展"]
    C --> D["阶段3：负载瓶颈化与覆盖债务回填<br/>主导技能优先，安全回填高置信未覆盖约束"]
    D --> E["阶段4：执行契约确定性渲染<br/>生成 Start/Support/Check/Avoid/Debt 结构"]
    E --> F["下游智能体执行环境"]
```

### 关键设计

**1. 离线锚点技能组构建与类型化组图：将原子拓扑提升为可复用的组级角色语义**

现有依赖图在推理时需要从头遍历多跳拓扑，且节点之间缺乏明确的上下级执行角色。GoSkills 在离线阶段遍历技能库 $\mathcal{S}$ 中的每个技能作为潜在主导技能 $s_g^{\mathrm{lead}}$，从一跳类型化邻域中挖掘至多包含 2 个辅助成员 $M_g$ 的有界技能组 $g$。每个技能组均通过规则赋予内部成员确定性角色：主导技能为锚点（Anchor），依赖前驱为前置条件（Prerequisite），工作流前驱为预处理器（Preprocessor/Setup），产物输出后继为格式化或解析器（Formatter/Parser），可见校验邻居为校验器（Checker），可替代边对应降级备选（Fallback）。在此基础上，GoSkills 进一步构建类型化组图 $\mathcal{H} = (\mathcal{G}, E_{\mathcal{G}}, \rho_{\mathcal{G}}, \omega)$，将边标注为支持、产物、可见校验或不兼容等类型。这使得在线阶段无需反复探索低层次的原子图，而是直接在表达力更强的组级结构上跳转。

**2. 层次化多阶段评分与支持扩展：从孤立匹配转向协同上下文规划**

在线接收到查询 $q$ 后，系统先提取包含核心目标、技术栈、操作、产物、约束与校验的查询模式 $\psi(q)$。针对候选组、边际支持组和最终原子技能，GoSkills 引入三套解耦且权重固定的确定性打分函数：
$$U_{\mathrm{grp}}(g,q) = \boldsymbol{\beta}^{\top}\mathbf{x}(g,q) + \lambda_{\pi}\pi_g$$
$$U_{\mathrm{sup}}(g \mid \mathcal{P}, q) = \boldsymbol{\eta}^{\top}\mathbf{z}(g, \mathcal{P}, q)$$
$$U_{\mathrm{bot}}(s \mid B, \mathcal{P}, q) = \boldsymbol{\gamma}^{\top}\mathbf{h}(s, B, \mathcal{P}, q)$$
其中特征涵盖检索相关度、要素覆盖率、锚点精确匹配度、可见校验支持度、图连通性、冗余度惩罚、负向冲突惩罚和上下文成本。系统先按 $U_{\mathrm{grp}}$ 与显式锚点增益选择全局唯一的锚点组 $g_a$，作为执行流的核心起点；随后从入围候选集和组图正向邻域 $\mathcal{N}_{\mathcal{H}}^{+}(\mathcal{P},q)$ 中，依据边际增益 $U_{\mathrm{sup}}$ 贪婪拉入至多 3 个支持组，完成组计划 $\mathcal{P}(q)$ 的组装。

**3. 负载瓶颈化与覆盖债务安全回填：在严格预算下兼顾角色引导与关键要素闭环**

选定的组计划可能包含过多原子技能，如果全量平铺注入提示词会导致上下文爆炸。GoSkills 实行瓶颈化（Bottlenecking）策略：组结构仅用于内部逻辑规划，面向智能体呈现的技能集 $B(q)$ 严格受限于预算 $\tau$（默认上限仅 4 个技能）。算法强制优先注入组计划中的主导技能，剩余槽位由 $U_{\mathrm{bot}}$ 择优填充。更关键的是，为了防止关键格式或测试校验在预算截断中丢失，系统计算高置信可见需求要素集合 $\mathcal{F}_{\mathrm{high}}(q)$ 的未覆盖债务：
$$D(q, B) = \mathcal{F}_{\mathrm{high}}(q) \setminus \bigcup_{s \in B} F_s$$
若存在未覆盖的高置信要素（如指定的输出扩展名、确定性单元测试、特定框架 API），算法在可用候选池中挑选能补全债务、且满足负向适用性检查的技能实施回填（至多追加 2 个技能）。若预算耗尽仍无法解决，债务不会被掩盖，而是如实记录并透传。

**4. 结构化执行契约渲染：消除智能体认知负担的固定交互协议**

经过瓶颈化与债务回填后，GoSkills 并不将技能散装输出，而是渲染出具备固定字段的标准执行契约 $C(q) = \langle C_{\mathrm{start}}, C_{\mathrm{support}}, C_{\mathrm{check}}, C_{\mathrm{avoid}}, B(q), D(q, B) \rangle$。其中：
- `Start` 明确指出主导锚点技能及其作为入口的原因；
- `Support` 说明被选中辅助技能的具体职责（如前置依赖或输出格式化）；
- `Check` 明确陈述执行必须满足的公开格式、测试用例与确定性验收条件；
- `Avoid` 给出负向适用性警示与易错误区；
- `Skills` 提供最终保留原子技能的完整代码或文档实现；
- `Debt` 显式警告尚未被技能直接覆盖的任务需求。
该契约彻底免除了智能体在规划初期反复组织上下文和推断调用顺序的试错成本。

### 一个完整示例
以 SkillsBench 中的发票异常检测与解析任务为例：
1. **模式解析**：从任务描述中识别出技术锚点为非精确文本匹配，产物格式为结构化表格与 JSON 输出，可见校验为保留原始发票 ID 并执行一致性断言。
2. **组激活与锚点选取**：种子检索召回 `fuzzy-match`、`pdf-reading` 与 `regex-tool`。离线组库激活以 `fuzzy-match` 为主导的技能组，其包含辅助解析成员 `pdf-reading`；该组因完美匹配操作锚点被选定为 $g_a$（Start）。
3. **支持扩展与瓶颈化**：通过组图正向边，扩展包含 `xlsx` 结构化表格处理的支持组。总成员汇聚后受限于 4 个技能预算，算法保留核心负载，排除冗余的通用正则工具。
4. **契约落地**：渲染生成契约，明确规定：以 `fuzzy-match` 作为主体匹配入口，调用 `pdf-reading` 抽取版面文字并以 `xlsx` 维护行级标识；`Check` 标明必须比对公开字段格式；`Avoid` 强调禁止仅凭字符串完全不一致直接判定欺诈。智能体接收到该契约后直奔核心流程，无需经历错误的入口试探。

## 实验关键数据

### 主实验
论文在技术技能与严苛校验基准 SkillsBench 以及多轮具身决策基准 ALFWorld 上，针对 6 种主流大模型基座（Gemini 3 Pro、MiniMax M2.7、GPT-5.4、Claude Sonnet 4.5、Qwen 3.5、Kimi K2.5）进行了全面评测。每项实验重复运行 3 次取均值。

| 模型基座 | 检索方案 | SkillsBench Reward (%) | SkillsBench Tokens | SkillsBench Runtime (s) | ALFWorld Reward (%) | ALFWorld Runtime (s) |
|---|---|---|---|---|---|---|
| **GPT-5.4** | No Skills | 18.6 | 612,870 | 748.4 | 85.7 | 91.5 |
| | Vanilla Skills | 28.4 | 832,786 | 686.8 | 89.3 | 83.3 |
| | Vector Skills | 25.0 | 569,353 | 742.1 | 92.9 | 57.0 |
| | Graph of Skills | 36.4 | 380,199 | 603.7 | 93.6 | 65.0 |
| | **GoSkills (本文)** | **48.9** | 694,825 | **352.9** | **95.3** | **38.2** |
| **Claude Sonnet 4.5** | No Skills | 20.8 | 712,460 | 605.4 | 84.7 | 82.4 |
| | Vanilla Skills | 29.6 | 905,420 | 641.5 | 91.4 | 78.9 |
| | Vector Skills | 26.2 | 610,730 | 707.2 | 94.3 | 55.8 |
| | Graph of Skills | 38.7 | 421,884 | 571.9 | 94.6 | 62.7 |
| | **GoSkills (本文)** | **46.8** | 714,360 | **347.6** | **96.4** | **39.5** |
| **Gemini 3 Pro** | No Skills | 14.8 | 724,306 | 431.6 | 82.1 | 60.9 |
| | Vanilla Skills | 25.0 | 967,791 | 465.8 | 89.3 | 53.2 |
| | Vector Skills | 19.3 | 894,640 | 357.3 | 93.6 | 37.8 |
| | Graph of Skills | 31.0 | 864,577 | 366.2 | 95.0 | 42.6 |
| | **GoSkills (本文)** | **38.6** | 881,492 | **327.9** | **97.9** | 49.2 |

### 消融实验
在 SkillsBench 基准上以 GPT-5.4 为基座，对 GoSkills 的各个核心组件进行消融测试。同时引入一组严格受控对比实验（Graph of Skills + GoSkills Contract），即保持基线 Graph of Skills 检索出的技能负载不变，仅将其套入 GoSkills 契约模板中。

| 配置变体 | Reward (%) | 输入 Tokens | 运行时间 Runtime (s) | 必备技能命中率 (Must-hit) | 说明 |
|---|---|---|---|---|---|
| **GoSkills (完整模型)** | **48.9** | 694,825 | **352.9** | **1.00** | 完整的组检索 + 瓶颈化 + 执行契约 |
| Graph of Skills 基线 | 36.4 | 380,199 | 603.7 | 0.84 | 传统的拓扑依赖图扩散与平铺包 |
| Graph of Skills + GoSkills 契约 | 41.2 | 534,079 | 516.2 | 0.84 | 仅改格式证明提示并非全部收益来源 |
| 去掉锚点选择 (w/o Anchor Selection) | 40.6 | 438,720 | 421.4 | 0.82 | 入口定位缺失导致执行方向混乱 |
| 去掉组扩展 (w/o Group Expansion) | 41.8 | 516,390 | 396.7 | 0.78 | 丢失协同支持组导致能力受限 |
| 去掉组图 (w/o Group Graph) | 40.2 | 552,713 | 439.1 | 0.88 | 丧失组间高层跳转能力 |
| 去掉角色标签 (w/o Role Labels) | 44.3 | 681,240 | 436.2 | 1.00 | 仅提供平铺技能，智能体需自行推断分工 |
| 去掉覆盖债务回填 (w/o Coverage Backfill) | 42.1 | 627,510 | 374.6 | 0.73 | 关键要素遗漏，必选命中率暴跌至 0.73 |
| 去掉 Avoid 避坑字段 (w/o Avoid Field) | 46.2 | 692,880 | 381.5 | 1.00 | 丢失负向约束提示，导致探索试错增加 |
| 仅平铺呈现检索技能 (Retrieved Skills Only) | 38.7 | 492,640 | 468.9 | 0.76 | 无组规划与契约，性能接近传统基线 |

### 关键发现
- **结构化上下文大幅削减智能体运行时耗**：虽然引入结构化契约使输入 token 数略高于极其简略的 Graph of Skills（例如 GPT-5.4 上为 694k vs 380k），但智能体执行时间几乎减半（352.9s vs 603.7s）。这表明执行契约中的明确分工与避坑建议有效消除了下游智能体的无效推理与试错循环。
- **覆盖债务回填是严苛校验任务的胜负手**：在检索门禁（Retrieval Gate）测试中，GoSkills 在 40 个显式需求项上实现了 100% 的满分覆盖（Must-hit = 1.00），平均呈现技能数仅为 2.9~3.1 个；而在消融实验中一旦去除覆盖债务回填机制，Must-hit 率立即从 1.00 跌至 0.73，奖励得分同步下降 6.8 个百分点。
- **对技能库规模扩张具备极强鲁棒性**：在技能库从 200 扩增至 2,000 的扩展性实验中，平铺检索（Vector Skills）因混淆项增加而准确率显著滑坡，全库提示（Vanilla Skills）开销激增，而 GoSkills 借助离线组剪枝与在线组图约束，成功保持了最高的任务奖励和高度稳定的运行时间。

## 亮点与洞察
- **检索粒度的范式转移**：跳出“原子技能排序”与“检索后事后打包”的旧思路，将“以锚点为核心的技能组”确立为第一等检索公民。使检索系统不仅负责找全相关工具，还直接接管了执行入口与辅助角色的初步拓扑划分。
- **覆盖债务（Coverage Debt）显式闭环机制**：在严格的提示词预算下，敢于对未能被原子技能覆盖的任务显式约束进行债务核算，并通过定向安全回填予以补齐；即使预算耗尽也显式将债务暴露在契约中，让智能体在无工具辅助时保持对特定约束的警惕。
- **可复用的设计模式**：固定格式的执行契约（Start / Support / Check / Avoid）解耦了复杂的底层图检索算法与多样化的下游智能体架构，非常适合作为即插即用的中间件集成到各类 Agent 框架中。

## 局限与展望
- **依赖显式前置信息**：方法高度依赖任务描述中可直接抽取的显式需求（Visible Requirements）与清晰的技能元数据。当面对模糊任务需求、极少前置上下文或依赖多轮运行时动态反馈才能确定的隐式障碍时，组模式匹配的准确度会有所衰减。
- **缺乏运行时执行自适应修复**：GoSkills 是严格的推理前静态检索方案，本身不包含执行时的工具调用参数绑定、运行时错误拦截或动态技能重规划机制；若离线组图本身存在连接缺口，系统只能以报告债务的形式停摆。
- **未来方向**：探索将运行时的错误反馈与异常 Trace 动态反哺到组图边权更新机制中，形成兼具“执行前契约规划”与“执行中动态容错修复”的闭环技能检索生态。

## 相关工作与启发
- **vs Graph of Skills (Li et al., 2026a)**: Graph of Skills 依赖原子图上的随机游走或图扩散来挖掘依赖包，返回给智能体的仍是平铺的工具代码堆叠；GoSkills 在检索前就建立了以锚点为中心的组结构，并在暴露时通过执行契约显式赋予每个技能 Start/Support 角色，因此在下游大幅降低了运行时间并提升了准确率。
- **vs ToolLLM / Gorilla (Qin et al., 2024; Patil et al., 2024)**: 传统的工具检索侧重于单 API 的语义匹配与调用格式对齐；GoSkills 针对复杂编程与复合代理环境，关注多技能之间的依赖协同、测试校验与负向边界约束。
- **vs GRASP (Xia et al., 2026)**: GRASP 专注于执行期的动态技能合成与故障修复；GoSkills 则将重心置于执行前的上下文规划与结构化呈现，二者具有高度的互补空间。

## 评分
- 新颖性: ⭐⭐⭐⭐ [打破传统的扁平原子技能检索，提出以锚点为中心的技能组检索与面向执行的结构化契约]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 6 种主流前沿大模型基座，包含代码生成与多轮交互双重基准，评测维度完备]
- 写作质量: ⭐⭐⭐⭐⭐ [形式化定义清晰，算法伪代码与参数设置详尽，动机与实验设计自洽闭环]
- 价值: ⭐⭐⭐⭐⭐ [直击大模型智能体面对海量工具库时的上下文膨胀与执行试错痛点，工程落地性极高]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Defense-as-Skill: Evolving Runtime Guard Skill for Skill-Augmented Agents](https://papernotes.org/NeurIPS2026/llm_agent/defense_as_skill_evolving_runtime_guard_skill_for_skill_augmented_agents/)
- [\[NeurIPS 2026\] From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills](from_raw_experience_to_skill_consumption_a_systematic_study_of_model_generated_a.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents.md)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
