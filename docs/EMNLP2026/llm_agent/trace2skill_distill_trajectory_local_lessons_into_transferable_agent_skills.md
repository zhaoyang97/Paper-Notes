---
title: >-
  [论文解读] Trace2Skill: Distill Trajectory-Local Lessons into Transferable Agent Skills
distinctions: [Oral]
description: >-
  [EMNLP 2026][LLM Agent][智能体技能] Trace2Skill 通过冻结 Agent 收集成功与失败轨迹、非对称分析师并行提取轨迹级补丁、多层级合并归纳共性标准作业程序（SoP），将局部轨迹教训提炼为无需测试期检索、跨模型尺度与家族可迁移的便携技能目录。 随着大语言模型智能体（LLM Agent）逐步进…
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "智能体技能"
  - "轨迹提炼"
  - "归纳推理"
  - "跨模型迁移"
  - "标准作业程序 (SoP)"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_agent/trace2skill_distill_trajectory_local_lessons_into_transferable_agent_skills/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_agent/trace2skill_distill_trajectory_local_lessons_into_transferable_agent_skills/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Trace2Skill: Distill Trajectory-Local Lessons into Transferable Agent Skills

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.758.pdf)  
**代码**: [https://github.com/Qwen-Applications/Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill)  
**领域**: LLM Agent  
**关键词**: 智能体技能, 轨迹提炼, 归纳推理, 跨模型迁移, 标准作业程序 (SoP)  
**网页版**: [https://papernotes.org/EMNLP2026/llm_agent/trace2skill_distill_trajectory_local_lessons_into_transferable_agent_skills/](https://papernotes.org/EMNLP2026/llm_agent/trace2skill_distill_trajectory_local_lessons_into_transferable_agent_skills/)  

## 一句话总结
Trace2Skill 通过冻结 Agent 收集成功与失败轨迹、非对称分析师并行提取轨迹级补丁、多层级合并归纳共性标准作业程序（SoP），将局部轨迹教训提炼为无需测试期检索、跨模型尺度与家族可迁移的便携技能目录。

## 研究背景与动机
随着大语言模型智能体（LLM Agent）逐步进入复杂的专业文件处理、工具调用与日常办公自动化工作流中，Agent 的瓶颈不再仅仅取决于底层模型参数的能力强弱，而日益依赖于能否为目标领域构建并维护高可用性的专家技能（Skills）。目前依赖人工编写技能不仅成本高昂且难以规模化，更关键的是人工技能在不同智能体之间难以一致受益——例如 Anthropic 官方编写的 xlsx 技能虽然大幅增强了 122B 规模的电子表格 Agent，但在 35B 小模型上使用时反而导致性能下降；而纯粹依赖 LLM 参数化知识生成的技能草稿又普遍偏向泛泛而谈，严重缺乏实际代码执行和环境交互中才会暴露的细微陷阱与边缘故障模式。

现有基于经验自我演进的工作主要存在两类局限：一类是 ReasoningBank 式的动态经验检索系统，在推理阶段从经验记忆库中检索历史局部片段，这不仅面临语义鸿沟、对跨分布任务检索失效，而且依赖测试期的检索延迟与召回质量；另一类是串行技能编辑系统，每到来一条轨迹就对技能文件做一次局部更新，不仅累计处理时间随轨迹规模线性恶化，而且后序更新极易受早期修改次序与语义冲突干扰，产生次序依赖（order-dependency）与严重退化。人类专家在沉淀 SOP 时通常采取归纳总结范式——先并行审阅大量真实执行轨迹，提炼跨场景复现的系统性共性规律，最后汇总成一份紧凑、通用的操作规程。

针对上述矛盾，本文提出了一种通过经验归纳推理将局部执行轨迹提炼为便携式技能目录的端到端框架。**核心 idea：将轨迹演化显式解耦为并行补丁提炼与多层级分层合并归纳，利用非对称成功/失败分析师由经验轨迹诱导通用标准作业程序（SoP），无需修改模型参数与测试期检索即可实现跨模型规模、跨模型家族及分布外任务的高效迁移。**

## 方法详解

### 整体框架
Trace2Skill 将技能演化流程形式化为：在不更新底层冻结智能体策略 $\pi_\theta$ 参数的前提下，给定初始技能 $S_0$ 与演化任务集 $D_{\text{evolve}}$，通过轨迹交互与经验归纳构建演化后的紧凑技能目录 $S^* = (M, R)$，使得智能体在未知测试集 $D_{\text{test}}$ 上的表现满足 $P(S^*; \pi_\theta, D_{\text{test}}) > P(S_0; \pi_\theta, D_{\text{test}})$。其中根文档 $M$（即 `SKILL.md`）承载跨任务通用的高频操作规程，辅助资源目录 $R$（如 `references/`）沉淀低频的长尾边缘案例与专用工具脚本。

整个系统分为三个串联阶段：
1. **轨迹生成（Trajectory Generation）**：基于 ReAct 模式并行执行演化任务，收集包含推理历史、环境交互日志、输出产物与二元判定结果的执行语料库 $\mathcal{T} = \mathcal{T}^+ \cup \mathcal{T}^-$。
2. **并行补丁提炼（Parallel Patch Proposal）**：启动由成功分析师 $\mathcal{A}^+$ 与具身环境交互的失败分析师 $\mathcal{A}^-$ 构成的非对称分析群，并行对各条单轨迹执行因果溯源并产出独立的技能补丁候选池 $\mathcal{P} = \mathcal{P}^+ \cup \mathcal{P}^-$。
3. **分层补丁合并归纳（Patch Consolidation）**：以分支因子 $B_{\text{merge}}$ 执行 $\lceil \log_{B_{\text{merge}}} |\mathcal{P}| \rceil$ 轮归纳式合并，优先保留多轨迹复现的共性行为模式，消除局部过拟合与冲突，并将低频长尾知识解耦到专用参考库，最终编译为 Diff 形式打入目标技能中。

整个系统流程如下图所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始技能 S0 + 演化任务集"] --> B["阶段 1：轨迹生成<br/>并行运行冻结 Agent 收集经验语料"]
    B --> C{"结果判定分流"}
    C -->|成功轨迹 T+| D["成功分析师 A+<br/>单轮提取高效行为模式与准备策略"]
    C -->|失败轨迹 T-| E["具身失败分析师 A-<br/>ReAct 环境交互、因果归因与最小修复验证"]
    D --> F["独立补丁池 P = P+ ∪ P-"]
    E --> F
    F --> G["阶段 3：分层补丁合并归纳<br/>多轮树状去重、冲突消解与共性优先归纳"]
    G --> H["层次化知识解耦<br/>SKILL.md 承载通用 SoP / references/ 承载长尾规则"]
    H --> I["输出便携式技能 S*<br/>无需检索即插即用、跨模型跨任务部署"]
```

### 关键设计

**1. 非对称分析师架构：交互式根因验证对抗日志幻觉**

直接让 LLM 单次读取执行日志提炼错误原因极易发生表面伪因归因。在电子表格等复杂工具环境中，代码报错往往是中间试错产物，最终输出错误往往源自静默的逻辑缺陷（如写入了非目标工作表、未重算公式导致缓存为空、单元格偏移等）。为此，Trace2Skill 针对成功与失败轨迹设计了非对称角色：
- **成功分析师（$\mathcal{A}^+$）** 采用单轮分析工作流，专注于提炼让任务稳定成功的先验行为习惯（如修改前探查工作簿结构、校验目标范围等），形成正向规范。
- **具身失败分析师（$\mathcal{A}^-$）** 强制采用 ReAct 智能体循环，拥有访问运行产物文件、调用本地工具测试、比对 Ground Truth 的完整执行权限。其分析流程被严格约束为四个确定性步骤：(1) 定位最终产物与标准答案的精确差异；(2) 逆向追踪产生该差异的关键决策节点或代码；(3) 编写并执行最小补丁代码修复产物，确认该修复确实能使结果与 Ground Truth 严格一致；(4) 只有因果关系被验证的失败才生成补丁，剔除无法解释或偶然扰动轨迹。

实测表明，纯日志型分析在遇到解析错误时有 57% 的概率将其误判为根本死因，而具身分析师仅占 14%；这种基于物理产物验证的闭环极大提升了提炼补丁的真实性和鲁棒性。

**2. 归纳式分层补丁合并：以出现频次打破次序依赖**

如果采用单条或小批次轨迹流式更新技能，早期修改会直接改变后序分析的上下文，导致后来的补丁频繁覆盖早期规则或引入局部退化。Trace2Skill 引入归纳式并行合并机制：假设第 $\ell$ 层的补丁集合为 $\{p_i^{(\ell)}\}$，设定合并桶上限为 $B_{\text{merge}}$（实验中设为 32），通过合并算子 $\mathcal{M}$ 进行两两或多路归纳：
$$p^{(\ell+1)} = \mathcal{M}\left(S_0, \{p_1^{(\ell)}, \dots, p_{B_{\text{merge}}}^{(\ell)}\}; \pi_\theta\right)$$
在合并过程中，合并算子 $\mathcal{M}$ 遵循强偏置规则（Prevalent Pattern Bias）：若多个独立补丁针对同类现象提出了修改建议，则判定该模式属于所处任务领域的**系统性规律**而非个别样本的随机巧合，予以高优先级抽象并升格为核心 Standard Operating Procedure (SoP)；反之，若某项补丁仅在单一样本出现且不具普遍性，则将其弱化、泛化或剥离。最终合并产生的抽象补丁被转译为严格的 Diff 形式，并经过一致性检查（禁止向不存在文件应用修改、禁止行列冲突），确保生成的最终技能格式稳定。

**3. 技能目录结构解耦与组合效应处理**

为了避免所有具体操作细节无节制地膨胀导致根提示词上下文爆炸，Trace2Skill 将归纳出的知识解耦为两层架构：
- **核心规程（Core SoP）**：占据主 `SKILL.md`，只收录高频支持（如公式重算与缓存检查占 55.1%、选择 `openpyxl` 替代 `pandas.to_excel()` 占 54.8%、写入后回读目标单元格占 42.7%、自底向上删除行以防索引偏移占 16.4%）；
- **专用外挂参考（On-demand References）**：低频但有价值的特殊业务规则（如特定单元格颜色解析规则、FIFO 与 LIFO 会计逻辑核对等，通常占比仅 3%~5%）被自动沉淀至 `references/` 文件夹中的 13 个独立 Markdown 文件，通过在主文档提供索引按需引导 Agent 查阅。

在补丁组合层面，研究揭示了局部补丁存在显著的“补丁无关退化”（Patch-irrelevant regression）与语义重叠。贪心按序添加补丁会出现准确率迅速饱和且伴随大幅振荡现象（在修复部分任务的同时由于副作用破坏原本正确的任务）；而全局分层归纳与贝叶斯优化（BO）子集搜索能够从整体上协调补丁交互，实现多模块规则的协同增强。

### 一个完整示例
以 SpreadsheetBench 中智能体处理包含公式和多层级工作表任务为例：
1. **轨迹生成**：Agent $\pi_\theta$（如 Qwen3.5-122B）根据初始技能在任务上执行 Python 脚本，使用 `pandas.to_excel()` 保存计算结果并结束，评测判定为 Failure（得分 0，因为原表格内置的公式、多级格式被清空且动态计算单元格失效）。
2. **具身失败分析师诊断**：$\mathcal{A}^-$ 调取输出 xlsx 与 Ground Truth 产物比对，发现数值虽对但所有关联公式被扁平化为静态空值。$\mathcal{A}^-$ 编写最小测试脚本，改用 `openpyxl` 读取并更新单元格后调用 `recalc.py` 重算公式，再次读取确认数值生效且格式保留。由此确认根因，生成局部补丁：建议强制使用 `openpyxl` 维持工作簿结构并在写入公式后必须显式调用重算脚本。
3. **分层合并归纳**：合并阶段发现有超过 50% 的补丁均独立提出了“公式重算缺失”与“pandas 破坏结构”的问题。合并算子触发 Prevalent Pattern Bias，将这些碎片化警告统合为 `SKILL.md` 中的顶级全局红线规范：`### CRITICAL WARNING: Formula Recalculation Is Mandatory` 与 `### Tool Selection Warning: openpyxl over pandas`，并补全回读校验逻辑。最终得到的强化版技能直接使得同类任务成功率从基线的 27.67% 跃升至 65.83%。

## 实验关键数据

### 主实验
在电子表格主流基准 SpreadsheetBench-Verified（包含 Verified 单任务、完整集的 Soft/Hard 分数）以及跨分布迁移数据集 WikiTableQuestions (WikiTQ) 和 HiTab 上进行评测，平均分 Avg 等权综合了同分布与分布外泛化表现。下表展示了以 Qwen3.5-122B 为技能作者分别在技能深化（Deepening，基线为 Anthropic 官方人工编写技能）与技能创建（Creation，基线为纯 LLM 参数化知识草稿）下的主要结果：

| 条件 (Condition) | Skill User | Vrf (%) | Soft (%) | Hard (%) | WikiTQ (%) | HiTab (%) | Avg (%) |
|---|---|---|---|---|---|---|---|
| **基线参考 (绝对分)** | | | | | | | |
| No Skill | 122B | 27.67 | 28.90 | 17.57 | 21.50 | 14.42 | 18.19 |
| Human-Written | 122B | 48.33 | 36.30 | 17.03 | 74.68 | 41.31 | 26.93 |
| Parametric | 122B | 26.17 | 36.60 | 17.50 | 23.73 | 17.36 | 19.23 |
| **技能深化 (Deepening, $\Delta$ 基线)** | | | | | | | |
| Trace2Skill +Error | 122B | **+17.50** | +10.30 | +10.40 | +1.62 | +2.14 | +9.28 |
| Trace2Skill +Success | 122B | +18.00 | +8.60 | +8.70 | -10.35 | -0.95 | +8.15 |
| Trace2Skill +Combined | 122B | **+21.50** | **+10.87** | **+12.50** | **+4.56** | **+2.97** | **+9.65** |
| **技能创建 (Creation, $\Delta$ 基线)** | | | | | | | |
| Trace2Skill +Error | 122B | +22.83 | +3.77 | +5.87 | +7.89 | -1.70 | +6.79 |
| Trace2Skill +Success | 122B | +15.33 | -0.93 | +4.33 | +23.70 | +19.89 | +16.96 |
| Trace2Skill +Combined | 122B | +14.00 | -0.63 | +3.53 | **+32.32** | **+23.11** | **+18.62** |
| **跨尺度作者迁移 (35B Author $\rightarrow$ 122B User)** | | | | | | | |
| 35B Deepening +Combined | 122B | +6.67 | +3.87 | +4.17 | +2.65 | +2.44 | +14.04 |
| 35B Creation +Error | 122B | +1.00 | -7.70 | +1.03 | **+57.65** | **+28.25** | +15.22 |

在跨模型家族通用性方面，将 Qwen 生成的轨迹提炼技能给 Gemma-4-31B-it 与 GPT-5.5-high 评测时，Gemma-4-31B-it 的 Vrf 从 No Skill 的 41.2% 和 Human-Written 的 37.7% 分别提升至 **55.5%**（122B 技能）和 **60.5%**（Self +Error）；GPT-5.5-high 的 Vrf 更是从 52.0%（Human-Written）跃升至 **78.5%**（122B 技能）与 **83.5%**（Self +Error），充分验证了轨迹蕴含的领域 SoP 具备独立于模型权重的普适指导意义。

### 消融实验
核心模块机制消融聚焦于并行分层归纳与串行更新对比、单一技能与经验库动态检索对比、以及分析师互动性对比：

| 实验维度 / 方案对比 | 评测设置 (Skill User: 122B) | Vrf (%) | Soft (%) | Hard (%) | 生成耗时 (Time) | 说明 |
|---|---|---|---|---|---|---|
| **核心机制：并行归纳 vs 串行** | | | | | | |
| Seq-B=1 (逐条更新) | 122B Deepening +Error | 61.83 | 44.40 | 25.40 | ~60 min | 次序依赖，容易破坏已学规则 |
| Seq-B=4 (4条小批更新) | 122B Deepening +Error | 59.00 | 40.63 | 20.63 | ~15 min | 速度与质量居中 |
| **Parallel Consolidation (本文)** | 122B Deepening +Error | **65.83** | **46.60** | **27.43** | **~3 min** | 速度提升 20 倍，全局归纳避免局部退化 |
| **经验复用：静态技能 vs 检索** | | | | | | |
| ReasoningBank (经验检索) | 122B Deepening 同轨迹库 | 56.00 | 40.10 | 21.30 | - | Top-1 经验片段检索注入，无法跨任务迁移 |
| **Trace2Skill +Combined (本文)** | 122B Deepening 同轨迹库 | **69.83** | **47.17** | **29.53** | - | 全局提炼紧凑 SoP，无需测试期检索 |
| **分析师设计：具身 vs 日志** | | | | | | |
| +Error LLM (纯日志分析) | 122B Deepening | 67.00 | 43.93 | 25.23 | - | Avg 28.00%，易受日志伪因误导 |
| **Agentic +Error (本文具身分析)** | 122B Deepening | 65.83 | **46.60** | **27.43** | - | **Avg 36.21%**，在 OOD 与全面指标上更稳定 |

此外，在其他模态与任务拓展上，Trace2Skill 同样表现卓越：
- **数学推理（Math Reasoning）**：在 DAPO 数据集进化，迁移至 AIME 2026 竞赛题，122B User 在 +Error 技能下 AIME 得分由 90.4% 提升至 **93.3%**（+2.9%），35B User 由 83.3% 提升至 **88.3%**（+5.0%）。
- **文档视觉问答（DocVQA）**：基于 50 条样本演化并在 5,299 验证集评测，122B 模型的 ANLS 从 0.6300 提高到 **0.8833**，准确率从 70.27% 跃升至 **92.52%**（+22.25%）。
- **多类复杂文档技能深化**：在 PDF 抽取（VRDU $\rightarrow$ VAREX）、PPTX 幻灯片编辑（TSBench OOD）与 DOCX 文档操作（OfficeBench）中，分别带来 **+8.4 pp**、**+16.3 pp**、**+7.8 pp** 的显著提升。

### 关键发现
- **错误轨迹的最高信噪比与普适性**：在所有对比设置中，`+Error` 轨迹提取出的 SoP 表现出最强的单调提升性与抗过拟合能力。失败轨迹直击环境工具的物理限制与死角，从而沉淀出“强硬且普遍必须遵守”的操作边界（如强制重算、类型保护）。
- **成功轨迹带来正向引导与 OOD 迁移增益**：`+Success` 轨迹倾向于提炼前瞻性的探索行为（例如预先检查各 Sheet 名称与行列排布），在从头创建（Creation）以及大跨度 OOD 数据集（如 WikiTQ、HiTab）中表现出色（WikiTQ 带来超 30% 的跃迁），与 `+Error` 结合的 `+Combined` 在多项复杂基准上达到最高综合平均表现。
- **经验规模效应（Trace Availability）**：演化轨迹集规模对归纳至关重要。将 SpreadsheetBench 样本从 200 压缩至 100 和 50 时，122B Deepening +Error 的 Vrf 从 65.83% 骤降至 55.33% 与 51.50%，说明只有具备充足样本覆盖度，频次偏置才能有效过滤偶然噪声、沉淀出真正的通用 SoP。

## 亮点与洞察
- **多对一归纳推理超越动态记忆检索**：以往自演进系统往往执着于在测试期检索最相似的历史经验（如 Reflexion、ReasoningBank），但这既增加了推理开销，又极易在 OOD 场景因语义匹配失准而召回无关干扰项。Trace2Skill 证明在离线阶段将大量经验归纳提炼为固定技能目录，具有更高的执行确定性与跨域泛化能力。
- **具身检验作为经验提炼的前提**：让 LLM 充当反思分析师时，若仅提供文字执行 Log，LLM 会本能地根据报错信息编造解释。通过赋予分析师代码执行环境与修改产物并验证修复效果的权限，从根源上截断了反思中的幻觉传递。
- **可迁移的智能体技术资产**：实验证明小模型（35B）生成的失败轨迹提炼出的技能，能直接赋能 122B 甚至跨家族的闭源模型（GPT-5.5），这表明智能体交互中暴露出的环境操作缺陷具有模型无关的客观物理属性，使技能沉淀成为可长期积累的复用资产。

## 局限与展望
- **依赖确定性的环境 Outcome 验证**：当前框架高度依赖二元客观对错判断（如单元格数值完全一致、编译器执行成功、VQA 答案匹配），以支撑失败分析师验证最小修复；在开放式对话、主观写作或复杂多步模糊任务中，难以构建自动化因果检验闭环。
- **全局全量合并对长尾补丁的组合次优性**：虽然默认的全量分层合并消除了贪心算法的 Churn 震荡，但消融显示采用贝叶斯优化（BO）搜索最优补丁子集仍能进一步带来数个百分点的提升（Vrf 由 65.83% 升至 69.83%），但 BO 搜索计算成本高昂，如何轻量化进行组合补丁选择仍待探索。
- **未结合在线强化学习做策略内化**：当前技能以 Markdown 形式在 Prompt 层面注入上下文，随着技能文档增多仍会占用上下文窗口，未来可研究将提炼出的 SoP 进一步通过 SFT 或 RLVR 蒸馏回主干模型参数中。

## 相关工作与启发
- **vs ReasoningBank / Reflexion**: 后者在每次执行后存储局部反思片段并在后续推理时检索相似经验，不仅引入检索延迟与向量召回误差，在 OOD 场景容易失效；Trace2Skill 离线并行归纳全局经验并写入结构化 Markdown 技能文件，推理期零开销且泛化更强。
- **vs EvoSkill / XSkill / SkillGen**: 现有自进化技能工作多采用单线串行更新或无具身验证的单次 LLM 归纳，耗时长且极易受到次序与日志伪因干扰；Trace2Skill 采用非对称并行分析师 + 树状分层合并归纳，速度提升 20 倍且在相同基准测试下显著超越上述前序系统。
- **vs Anthropic skill-creator**: Anthropic 官方的 skill-creator 依赖通用提示词与交互，在同等轨迹输入下对复杂专业领域工具往往无法沉淀精确的硬性限制；Trace2Skill 引入自动化因果诊断与频次偏置归纳，提炼出的规范能够有效补足官方技能的不足。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出多对一并行经验轨迹向静态便携技能的归纳蒸馏框架，设计了具身验证与分层归纳机制。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4 种基础模型、多尺度/跨家族验证、同分布/分布外迁移、电子表格/数学/视觉文档问答等多领域，消融对比细致。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨清晰，系统动机与实验设计层层递进，附录提供的具体 Prompt 与合并范例极具参考价值。
- 价值: ⭐⭐⭐⭐⭐ 为解决 Agent 复杂专业工具使用中的技能自动构建与长效维护提供了可落地的工程化与学术化新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] SkillsVote: Lifecycle Governance of Agent Skills from Collection, Recommendation to Evolution](skillsvote_lifecycle_governance_of_agent_skills_from_collection_recommendation_t.md)

</div>

<!-- RELATED:END -->
