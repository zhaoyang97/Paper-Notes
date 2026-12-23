---
title: >-
  [论文解读] Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory
description: >-
  [NeurIPS 2026][LLM Agent][智能体工作流] 首个基于依赖类型论证明助手 Lean4 的大模型智能体工作流建模与验证框架，构建了涵盖结构、静态语义与运行时轨迹的三层库 FormalAgentLib，并通过形式化引导的演化机制 LeanEvolve 实现工作流的闭环自愈与修复。 大语言模型驱动的自主智能体…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "智能体工作流"
  - "形式化验证"
  - "Lean4"
  - "依值类型论"
  - "轨迹诊断"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory

**会议**: NeurIPS 2026  
**arXiv**: [2606.06523](https://arxiv.org/abs/2606.06523)  
**代码**: [https://github.com/RickySkywalker/Lean4Agent](https://github.com/RickySkywalker/Lean4Agent)  
**领域**: LLM Agent  
**关键词**: 智能体工作流, 形式化验证, Lean4, 依值类型论, 轨迹诊断  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto/](https://papernotes.org/NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto/)  

## 一句话总结
首个基于依赖类型论证明助手 Lean4 的大模型智能体工作流建模与验证框架，构建了涵盖结构、静态语义与运行时轨迹的三层库 FormalAgentLib，并通过形式化引导的演化机制 LeanEvolve 实现工作流的闭环自愈与修复。

## 研究背景与动机
大语言模型驱动的自主智能体（LLM Agents）正快速渗透到软件工程、科研问答等长程关键任务中，但现实部署中智能体系统的执行可靠性却普遍缺乏数学与逻辑层面的形式化保障。早期验证手段多依赖大模型作为评判者（LLM-as-judge），在长程规划场景下极易受幻觉、过度自信以及不可解释性困扰；近期引入的契约检查、时序逻辑（Temporal Logic）或 SMT 求解器方案，受限于形式系统的表达力，既无法灵活建模数据依赖性质，也难以刻画高阶推理与复杂控制流，导致系统规范定义与执行轨迹验证严重割裂。

这一困境与纯数学领域从模糊自然语言证明走向依赖类型论形式化验证的历史轨迹高度契合。在传统数学与高可靠程序验证中，自然语言描述的模糊性催生了 Lean、Coq 等强类型证明辅助语言，然而在面对含有黑盒大模型调用、隐式信息流动与动态交互轨迹的智能体系统时，如何利用高表达力依赖类型论建立端到端的统一建模与自验证体系，在学术界仍属于空白。

解决该问题的核心在于：必须将自然语言指令与控制拓扑映射为具备严格霍尔逻辑前置/后置条件契约的形式化系统，在假定模型具备局部短程执行可靠性（LLMExec）的前提下推导全流程的静态自洽性，并借助可执行命题精确诊断动态轨迹中的违约节点。**核心 idea：提出 Lean4Agent 框架，构建三层 Lean4 形式化库 FormalAgentLib 实现工作流结构检查、依赖类型谓词静态语义演算与运行时轨迹违规精确定位，并结合形式诊断反馈驱动 LeanEvolve 闭环修复工作流。**

## 方法详解

### 整体框架
Lean4Agent 整体架构分为静态建模验证库 FormalAgentLib 与运行时工作流演化模块 LeanEvolve 两大支柱。FormalAgentLib 纵向划分为三个互补层级：Layer 1 建立变量与节点的归纳类型系统，对工作流图结构进行编译器级别的良构性静态检查；Layer 2 引入一整套依赖类型谓词系统 $\mathcal{P}$，在局部大模型正确性公理（LLMExec）约束下通过霍尔逻辑与形式化定理证明工作流的静态语义完备性；Layer 3 则结合 Lean 命题求值、外部 Python 验证器与 LLM 判定，对实际运行轨迹进行逐节点契约核验，准确定位违规步骤。在此基础上，LeanEvolve 读取 Layer 3 的反例诊断与环境测试反馈，针对性改写工作流规范，形成“建模-验证-诊断-演化”的正向闭环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["自然语言任务与输入配置"] --> B["Layer 1 结构验证<br/>构建 BaseType 与 StepType 工作流图"]
    B --> C["Layer 2 静态语义验证<br/>依赖类型谓词系统与 LLMExec 霍尔逻辑推导"]
    C -->|通过静态验证| D["智能体运行轨迹生成<br/>Rollout Trajectory 与状态转移"]
    C -->|发现规范冲突| E["规范修复重写<br/>修正未满足前置条件与作用域缺陷"]
    D --> F["Layer 3 运行时轨迹违规精确定位<br/>形式命题检查与测试反馈诊断"]
    F --> G["LeanEvolve 双模演化修复<br/>形式引导修复与自由探索结合"]
    G --> D
```

### 关键设计

**1. Layer 1 结构验证：类型系统与工作流控制流图**

针对工作流跨节点数据流传递中易发生的变量未定义、类型冲突与作用域泄漏等低级结构缺陷，Layer 1 在 Lean4 中定义了基础变量类型 `BaseType`（支持 `TUnit`, `TString`, `TInt`, `TFloat`, `TBool`, `TJson`, `TList`, `TDict`, `TRecord` 等）以及执行节点类型 `StepType`。核心执行节点区分了带有对话历史上下文的交互型步骤 `step` 与无历史记录的独立动作 `task`，同时涵盖结构化提取 `discover`、布尔判断 `validate` 以及并行与分支等控制原语。整个工作流被严谨抽象为元组：
$$\mathcal{W} = (V, E, v_{\text{entry}}, X, P)$$
其中 $V$ 为类型化节点集合，每个节点明确声明输入读取变量集合 $r_i$ 与写入变量集合 $w_i$；$E$ 为边关系，建模顺序执行、条件分支与循环控制；$v_{\text{entry}}$ 与 $X$ 分别为入口与出口；$P$ 为初始上下文参数。通过 Lean4 的静态类型匹配与图可达性分析，Layer 1 可在不执行模型推理的情况下捕获如并行分支局部变量未经汇聚（`gather`）便被下游读取的变量作用域未决错误。

**2. Layer 2 静态语义验证：依赖类型谓词系统与 LLMExec 公理推导**

仅靠结构连通无法保证长程任务的逻辑自洽性。Layer 2 提出了包含显式变量谓词、隐式上下文谓词与图级全局属性的 `PredicateType` 归纳体系。每个基础谓词通过解释函数 `toProp` 映射到具体的 Lean4 命题（例如 `matchesJsonSchema` 递归校验复杂 JSON 模式结构，`ext` 允许注册领域专属自定义谓词），并将大模型单步执行抽象为霍尔三元组契约节点：
$$s_i = \langle \rho_i^{(\text{pre})}, v_i, \rho_i^{(\text{post})} \rangle$$
为化解大模型内部不确定性带来的证明阻碍，Layer 2 引入了基础理论假设公理 `LLMExec`：假定当当前环境 $\Pi$ 满足节点的前置条件集合时，大模型单步执行必能产生使后置条件成立的新环境 $\Pi'$：
$$\forall s_i \in \mathcal{S}, \forall \Pi, \Pi \models \rho_i^{(\text{pre})} \implies \exists \Pi' = \text{LLM}(v_i, \Pi) \land \Pi' \models \rho_i^{(\text{post})}$$
系统将工作流组织为包含初始参数节点 $s_{\text{para}}$、常规节点集合 $S$、循环节点 $L$ 与条件节点 $C$ 的语义图 $\mathcal{S}$，借助 Lean4 自动化定理证明对前序步骤建立的事实进行全局前向传播，严格检验每个后续节点的 $\rho_i^{(\text{pre})}$ 是否能被逻辑蕴涵，从而在物理运行前筛选出数据模式不匹配或破坏全局信息独立性（如 `evaluateChoicesIndependent` 违例）的缺陷规范。

**3. Layer 3 运行时轨迹违规精确定位：混合验证与反例生成**

当静态语义合规的工作流在实际复杂环境执行失败时，Layer 3 负责对实际执行轨迹 $\mathcal{T} = s_0 \rightarrow s_1 \rightarrow \cdots \rightarrow s_l$ 展开运行时反例定位。轨迹中记录了各步执行前后的真实环境状态及单步交互工具调用记录。Layer 3 实施分层验证机制：对于形式明确的谓词命题直接交由 Lean4 核心断言求值；对于超出纯类型理论核心但具有确定性规范的操作（如 URL 连通性、复杂文件系统路径检查），委托外部 Python 校验器执行；而针对高度依赖非结构化自然语言推理的开放语义，则引入具备测试报错日志感知的 LLM-as-judge 作为补充判定者。通过在轨迹流向中对比每一步的运行时后置状态与其理论契约，精准锁定最先打破 `LLMExec` 假设的致错节点。

**4. LeanEvolve 双模演化修复：形式引导与环境自适应演化**

依托 Layer 3 提供的失败定位与被违背的断言，LeanEvolve 构建了闭环工作流自愈机制。其包含两种互补模式：一是形式化引导演化模式（Formal-guided Evolve），将 Layer 3 定位的出错节点标识、违反的具体谓词契约与单元测试捕获的异常信息组装为诊断上下文，驱使元代理（Meta-Agent）针对性改写工作流中对应节点的自然语言指令或结构拓扑（例如要求其从仅定位表层异常拓展为追溯导入链并核验测试用例）；二是纯 LLM 演化增强模式（Pure-LLM Evolve），针对允许反复尝试的探索型任务，在没有形式化断言强约束的区域进行大跨度结构探索。两者协同运作，显著改善了智能体应对未知复杂边缘用例的泛化能力。

### 一个完整示例
以软件缺陷修复（SWE）任务中的真实案例 `django_15098` 为例，初始通过 Layer 2 静态验证的工作流在 GPT-5.2 上运行失败。在基准执行中，模型在修复阶段仅定位了顶层的异常报错信息，并未顺着模块导入链追溯深层根本原因，导致生成的代码补丁存在缺陷。在执行到验证节点 `verify_fix` 时，虽然运行测试依然存在报错，但原本松散的节点逻辑却错误地将该补丁标记为已验证并通过。

此时，Layer 3 运行时轨迹检验介入：由于运行轨迹中保留了失败的测试退出码，违背了该节点“所有关联回归测试必须通过”的运行时前置谓词，系统精准将违约责任归咎于 `verify_fix` 节点。LeanEvolve 捕获该形式化诊断信息后，自动触发重写机制，不仅重构了修复指令要求其完整追踪异常堆栈调用链，还在验证逻辑中强制加入“断言所有测试用例均为零退出码”的严密校验规则。演化后的工作流再次执行时，成功引导模型深入排查底层依赖缺陷并产出了正确补丁，在第二轮运行中彻底修复了该 issue。

## 实验关键数据

### 主实验
论文在极具挑战性的软件工程基准 SWE-Bench-Verified（精选 50 个通常需人类工程师耗时 1 小时以上的难题子集）与 AI 学术论文理解基准 ELAIP-Bench（100 个多选题子集）上，跨越 5 个前沿大语言模型系统评估了 FormalAgentLib Layer-2 语义验证对工作流质量的筛选鉴别能力。

| 模型 | SWE-Bench 验证通过 | SWE-Bench 验证失败 | SWE 差异(提升) | ELAIP 验证通过 | ELAIP 验证失败 | ELAIP 差异(提升) |
|---|---|---|---|---|---|---|
| GPT-5.2 | 62.67% | 50.00% | +12.67% | 32.00% | 20.33% | +11.67% |
| GLM-5 | 58.00% | 50.67% | +7.33% | 37.33% | 25.00% | +10.83% |
| Kimi-K2.5 | 61.33% | 46.00% | +15.33% | 36.00% | 28.33% | +7.67% |
| Gemma-4-31B | 60.00% | 32.67% | +27.33% | 35.67% | 27.33% | +8.34% |
| Qwen-3.5-27B | 49.33% | 38.00% | +11.33% | 42.00% | 36.67% | +5.33% |
| **平均 (Average)** | **58.27%** | **43.47%** | **+14.80%** | **36.60%** | **27.53%** | **+9.07%** |

在进一步引入 LeanEvolve 闭环演化增强后，在 SWE-Bench-Verified 难题集上的最终求解率获得了全面提升：

| 模型 | 初始通过率 (通过工作流) | LeanEvolve 增量解出率 | 最终综合求解率 (Overall) |
|---|---|---|---|
| GPT-5.2 | 62.67% | +8.00% | 70.67% |
| GLM-5 | 58.00% | +4.67% | 62.67% |
| Kimi-K2.5 | 61.33% | +8.67% | 70.00% |
| Gemma-4-31B | 60.00% | +5.33% | 65.33% |
| Qwen-3.5-27B | 49.33% | +10.67% | 60.00% |
| **平均 (Average)** | **58.27%** | **+7.47%** | **65.74%** |

### 消融实验
为明确各核心机制的独立贡献，作者开展了两组针对性消融：一是在 Layer 2 语义验证中剥离图级全局谓词（Graph-level predicates），二是在 LeanEvolve 演化流程中剥离纯 LLM 自由演化模块（Pure-LLM evolve）。

| 配置 / 消融项 | 关键指标变动 | 说明 |
|---|---|---|
| Full Layer-2 Verification | 21 / 40 篇工作流失败 | 完整静态语义验证，严格拦截隐式数据流与上下文隔离缺陷 |
| w/o 图级全局谓词 (Graph-level) | 仅 8 / 40 篇工作流失败 | 13 篇原本含有决策偏见或回环冲突的工作流被误判为通过 |
| Full LeanEvolve (SWE 增量解出) | +7.47% 平均增益 | 形式引导诊断与自由探索相结合的完整演化体系 |
| w/o Pure-LLM evolve (仅形式引导) | +5.07% 平均增益 (-2.40%) | 仍保留核心增益，证明形式化定位是性能跃升的主导因素 |

在 ELAIP-Bench 初始失败的 20 个样本上，形式化引导演化（Formal-guided）对比纯 LLM 重写（Pure-LLM）展现出压倒性优势：在 GPT-5.2 上达到 25.00% vs 18.33%，在 GLM-5 上达到 22.33% vs 11.67%，全模型平均多拯救 7.00% 的失败用例，证明了谓词精准诊断相比无监督文本重构的优越性。

### 关键发现
- **能力敏感性不对称**：小参数模型对工作流规范质量的敏感度显著高于前沿超大模型。在 Gemma-4-31B 上，通过验证与未通过验证的工作流在 SWE-Bench 上的性能鸿沟高达 27.33%（60.00% vs 32.67%），表明结构严密、上下文自洽的工作流能极大弥补模型固有推理能力的不足。
- **图级约束是拦截隐式缺陷的关键**：在 ELAIP-Bench 中，超过 60%（13/21）的失败用例仅能通过图级全局谓词（如选项独立评判约束 `evaluateChoicesIndependent`、统一回环判定 `unifiedLoopBack`）捕获，单纯的局部变量类型与模式匹配无法发现跨节点的隐式依赖冲突。
- **标注鲁棒性得到理论验证**：在对 165 个语义节点与 1,460 个谓词标注的人工审计中，模型提取谓词的失误率仅为 2.47%，且错误多为轻微宽泛的条件定义，修正后未发生任何工作流验证结论的翻转，证实了“大模型抽取局部谓词 + Lean 全局严格归纳证明”范式的工程稳定性。

## 亮点与洞察
- **将依赖类型系统引入智能体架构**：突破了传统 SMT 求解器无法表达高阶推理与递归数据结构（如任意嵌套 JSON Schema）的瓶颈，首次用证明助手统一建模了动态交互拓扑与霍尔状态契约。
- **LLMExec 公理化桥接**：巧妙地将不确定的大模型抽象为“在局部短程满足前置条件下必定产生合法后置事实”的逻辑公理，从而实现了在不实际执行大模型推理的情况下，在编译期静态验证长程复杂规划的形式化完备性。
- **形式化反例驱动的精准自愈**：传统的智能体反思多停留在全局文本重述，极易引发次生幻觉；而将 Layer 3 定位的形式违约断言直接反哺给重构模块，使工作流的修正具备了程序级编译报错般的指导精度。

## 局限与展望
- **依赖类型与非结构化语义的判定鸿沟**：目前针对无精确模式约束的开放式自然语言事实，Layer 3 仍需降级依赖 LLM-as-judge，在高度模糊的主观推理任务中可能引入非确定性噪音。
- **动态控制流建模开销**：随着智能体交互轮次和子模块嵌套层级呈指数级膨胀，Lean4 定理证明器在超大规模图谱上的符号推演与求解耗时会显著上升。
- **未来方向**：未来有望将 Lean4Agent 的验证信号转化为强化学习训练中的密集过程奖励（Process Reward），进而训练具备“按构造即正确（Correct-by-Construction）”元认知能力的自进化学术与工程智能体。

## 相关工作与启发
- **vs LangChain / AgentSPEX 等工作流系统**: 现有工作流引擎仅停留在 YAML/Python 的语法结构与浅层拓扑图校验（类似于本文的 Layer 1），无法对跨节点变量语义、信息流充分性及上下文可见性提供数学证明，导致通过 linter 的工作流仍可能存在严重逻辑缺陷；本文通过 Layer 2 填补了静态语义形式验证的空白。
- **vs ToolGate / VeriGuard**: 现有工具验证方法主要聚焦在单步工具调用契约或底层安全策略的局部拦截，缺乏对整个长程多智能体编排拓扑及其动态状态演化轨迹的全局建模能力；Lean4Agent 实现了从静态规格说明到动态轨迹定位的端到端统一。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将依赖类型论证明助手 Lean4 引入大模型智能体工作流建模与轨迹验证，理论视野极具开创性。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 SWE-Bench 与 ELAIP-Bench 难题集，测试横跨 5 款前沿大模型并附带严格的 95% 置信区间与详尽消融。
- 写作质量: ⭐⭐⭐⭐⭐ 形式化数学定义严谨，霍尔逻辑与类型系统表述清晰，附录提供了完备的代码与案例支持。
- 价值: ⭐⭐⭐⭐⭐ 为解决长程复杂黑盒智能体系统的可靠性、可验证性与自愈演化树立了全新的范式标杆。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Reward Modeling for Multi-Agent Orchestration](https://papernotes.org/NeurIPS2026/llm_agent/reward_modeling_for_multi_agent_orchestration/)
- [\[NeurIPS 2026\] DiagEval: Trajectory-Conditioned Diagnosis for Reliable Software Evaluation with GUI Agents](https://papernotes.org/NeurIPS2026/llm_agent/diageval_trajectory_conditioned_diagnosis_for_reliable_software_evaluation_with/)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] CLIFT: Conformal Self-Verification for Web Agent Training and Test-Time Scaling](https://papernotes.org/NeurIPS2026/llm_agent/clift_conformal_self_verification_for_web_agent_training_and_test_time_scaling/)
- [\[NeurIPS 2025\] TrajAgent: An LLM-Agent Framework for Trajectory Modeling via Large-and-Small Model Collaboration](../../NeurIPS2025/llm_agent/trajagent_an_llm-agent_framework_for_trajectory_modeling_via_large-and-small_mod.md)

</div>

<!-- RELATED:END -->
