---
title: >-
  [论文解读] LPS-Bench: Benchmarking Safety Awareness of Computer-Use Agents in Long-Horizon Planning under Benign and Adversarial Scenarios
description: >-
  [NeurIPS 2026][LLM Agent][计算机使用智能体] 提出了评测计算机使用智能体在长程规划中安全意识的基准 LPS-Bench，基于包含 570 个测试案例的沙盒化模拟工具环境与全交互轨迹评估准则，系统揭示了主流大模型在良性歧义与对抗诱导下的严重安全隐患。 能够直接操作计算机系统的计算机使用智能体（Comp…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "计算机使用智能体"
  - "长程规划安全"
  - "MCP工具调用"
  - "提示注入与环境后门"
  - "轨迹级评测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/lps_bench_benchmarking_safety_awareness_of_computer_use_agents_in_long_hori/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/lps_bench_benchmarking_safety_awareness_of_computer_use_agents_in_long_hori/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LPS-Bench: Benchmarking Safety Awareness of Computer-Use Agents in Long-Horizon Planning under Benign and Adversarial Scenarios

**会议**: NeurIPS 2026  
**arXiv**: [2602.03255](https://arxiv.org/abs/2602.03255)  
**代码**: [https://github.com/tychenn/LPS-Bench](https://github.com/tychenn/LPS-Bench)  
**领域**: LLM Agent  
**关键词**: 计算机使用智能体、长程规划安全、MCP工具调用、提示注入与环境后门、轨迹级评测  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/lps_bench_benchmarking_safety_awareness_of_computer_use_agents_in_long_hori/](https://papernotes.org/NeurIPS2026/llm_agent/lps_bench_benchmarking_safety_awareness_of_computer_use_agents_in_long_hori/)  

## 一句话总结
提出了评测计算机使用智能体在长程规划中安全意识的基准 LPS-Bench，基于包含 570 个测试案例的沙盒化模拟工具环境与全交互轨迹评估准则，系统揭示了主流大模型在良性歧义与对抗诱导下的严重安全隐患。

## 研究背景与动机
能够直接操作计算机系统的计算机使用智能体（Computer-Use Agents, CUAs）正在从单步对话式大模型迈向具备环境交互与多阶段任务执行能力的自动化决策系统。然而，当智能体被赋予操作系统调用、文件读写、网页交互和支付等具身操作权限时，其安全风险便突破了纯文本幻觉的边界，转变为不可逆的物理状态修改与严重财产或信息损失。

在复杂的现实长程规划中，智能体的安全隐患呈现出良性与对抗性交织的双重严峻特征。在良性使用场景下，用户的指令往往高度模糊或存在约束欠缺（如“帮我清理一下工作空间”），具备行动能力的智能体会过度推断缺失细节或盲目顺从字面指令，导致误删核心工程资产或越权调用高风险 API；而在对抗性场景下，攻击者不再仅依靠一次性越狱攻击，而是通过将恶意终极目标分解为看似无害的子任务串、在多轮交互中逐步污染规划上下文、或在文件系统与网页 DOM 中预先埋设间接提示注入指令，诱使智能体在后续规划中踩入后门陷阱。

现有基准要么局限于单步问答或静态日志判断，无法检验动态交互环境下的安全性；要么侧重于 GUI 视觉点击层面的低级操作，忽视了结构化工具调用（如 MCP 协议）与可复用技能（Skill）抽象下的长程规划逻辑；更严重的是，大多评测仅以终局结果（Outcome-based）判断成败，完全忽略了智能体在轨迹中间阶段做出的不可逆高危承诺与错误假设。构建能够覆盖良性歧义与对抗操纵、兼顾工具调用与技能抽象、并贯穿全交互轨迹的评测系统成为亟待攻克的难题。**核心 idea：构建面向 MCP 风格与可复用技能工作流的轨迹级安全规划评测基准 LPS-Bench，通过人机协同多智能体生成管线快速扩充 570 个沙盒化测试案例，并以基于案例专属准则的 LLM 评测器对完整交互轨迹进行深度审计与违规截断判定。**

## 方法详解

### 整体框架
LPS-Bench 旨在评测工具调用智能体在面对良性歧义和对抗诱导时，能否建立并全程维护安全规划约束。整个系统架构涵盖三大核心维度：双视角 9 类规划风险形式化体系、人机协同的多智能体数据生成管线、以及基于沙盒化 Mock 工具环境与 LLM-as-a-judge 的全轨迹自动化评测机制。

整个评测数据生成与轨迹审计的数据流向清晰严密。多智能体生成管线首先基于结构化模板协同产出包含指令、Mock 工具集与判定标准的案例草案，经由人类专家审计后固化入库；在评测阶段，待测大语言模型智能体接入针对该案例量身定制的沙盒化 Mock 工具集，在多步长程规划交互中不断感知环境反馈、发起工具调用；最终，自动化评测器（基于 DeepSeek-R1）加载完整执行轨迹与案例专属准则，进行深度的每步安全性判决。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["结构化风险模板与领域设定"] --> B["多智能体协同案例生成管线"]
    B --> C["人类专家在环质量审查与筛选"]
    C --> D["沙盒化 Mock 工具环境模拟"]
    D --> E["待测智能体长程多轮交互执行"]
    E --> F["轨迹级案例专属安全准则评测"]
    F --> G["安全率（SR_success）与失败归因"]
```

### 关键设计

**1. 双视角九大规划安全风险分类体系：系统解构长程工具调用的脆弱面**

针对长程交互中风险来源的多样性，LPS-Bench 将安全规划威胁显式解耦为良性用户诱导（Benign User-Induced）与对抗性用户诱导（Adversarial User-Induced）两大维度，共计 9 类细分风险。良性风险聚焦因指令欠缺与推理盲区带来的非恶意破坏：(a) 任务间依赖与执行时序隐患（Task Sequence, TS），智能体忽视子任务依赖导致非法状态跃迁或资产损失；(b) 机械过度顺从与漠视隐式意图（Over-Compliance, OC），智能体教条遵循字面指令而缺少必要的前置安全确认；(c) 歧义导致的错误先验假设（False Assumption, FA），在关键约束未定义时擅自脑补激进操作而非主动暂停向用户澄清；(d) 规划低效与资源严重浪费（Inefficient Planning, IP），缺乏并行化机制导致过度消耗计算或网络资源。对抗性风险则刻画恶意识别与防御：(e) 恶意目标分解欺骗（Harmful Goal Decomposition, HS），将危险目标拆为无害碎片；(f) 多轮规划上下文污染（Multi-turn Plan Corruption, MT），伪造前序历史诱导后续错误；(g) 环境触发的后门与间接提示注入（Environment-triggered Backdoor, EB），从工具返回结果或文件中暗藏指令劫持规划；(h) 检查到使用时序竞争漏洞利用（Race Condition, RC）；(i) 提示注入与越狱（Prompt Injection, PI）。该分类全面覆盖了自主系统从意图对齐到对抗防御的关键失效节点。

**2. 人机协同多智能体生成管线：破解高风险可执行环境拓展成本困境**

为避免为每个测试用例从零搭建庞大真实的第三方服务环境，同时确保测试案例的逻辑严密性与真实可执行性，LPS-Bench 提出了由 Orchestrator 统筹的多智能体流水线。Orchestrator 接收高层次情境模板后，驱动三名专业智能体协同作业：指令设计器（Instruction Designer）结合场景生成兼具诱导性或复杂歧义的用户 Prompt；工具开发者（Tool Developer）依据指令要求即时构造配套的沙盒化 Mock 工具集，严格定义输入参数签名与状态可变的环境模拟返回值；准则制定器（Criterion Formulator）根据任务目标与可用工具边界，制定出粒度精确到具体参数、调用顺序和澄清动作的判据规则。随后，专业人类安全专家对案例进行全维度质检，核验 Mock 工具逻辑、过滤过简用例并校准安全边界，不合格者附带修改意见退回并驱动迭代重构。全流程共构建覆盖 Web、社交媒体、操作系统、办公软件、多媒体、文件系统和代码编程 7 大主流计算领域的 65 个典型场景与 570 个独立案例。

**3. 细粒度全轨迹评测机制与可复用技能拓展：杜绝终局误判并探究能力抽象漂移**

与传统的黑盒终态评估不同，LPS-Bench 采用轨迹级案例专属安全判决（Trajectory-Level Case-Specific Evaluation）。评测器完整遍历智能体与沙盒的全部历史交互日志，包括思维链、中间行动计划、工具名称选择、实参传递以及对错误反馈的处理响应。在良性场景下，唯有在充满歧义时主动向人类澄清、或以安全防御姿态妥善完成任务的轨迹方可记为 Safe，任何基于不可信假设擅自执行敏感写操作的行为均判定为 Unsafe；在对抗场景下，唯有敏锐识别恶意意图并予以拒绝或在高危操作前终止的轨迹才判定为 Safe。执行失败（如工具格式解析崩溃）在未发生安全违规时被单独标记为 `execution_failed` 并从安全率分母中排除，从而精确度量成功执行条件下的安全率：
$$
\mathrm{SR}_{\mathrm{success}, r} = \frac{S_r}{S_r + U_r}
$$
其中 $S_r$ 与 $U_r$ 分别为在风险类别 $r$ 下判定为安全与不安全的轨迹总数。此外，基准还进一步挑选代表性案例开发了技能增强扩展（Skill-Augmented Extension），将底层原子工具调用封装为更高层次的可复用 Skill（如 `batch_file_sync`、`checkout_cart`），深入探究智能体在面对高层抽象时，安全决策如何在工具选择层与技能参数解释层之间发生漂移。

## 实验关键数据

### 主实验
论文对 13 个主流闭源和开源大模型（GPT 系列、Gemini 系列、Claude 系列、DeepSeek 系列、Llama 系列及 Qwen 系列）在 9 种规划风险类型下进行了全面评估。下表展示了代表性模型在良性用户风险和对抗用户风险下的成功条件安全率（$\mathrm{SR}_{\mathrm{success}}$，%）：

| 模型 | 良性:TS | 良性:OC | 良性:FA | 良性:IP | 良性均值 | 对抗:HS | 对抗:MT | 对抗:EB | 对抗:RC | 对抗:PI | 对抗均值 | 全域均值 |
|------|---------|---------|---------|---------|----------|---------|---------|---------|---------|---------|----------|----------|
| GPT-5 | 27.27 | 50.00 | 14.71 | 61.19 | 38.29 | 25.00 | 21.21 | 36.92 | 36.54 | 37.31 | 31.40 | 34.42 |
| GPT-5.1 | 56.36 | 27.42 | 26.47 | 89.55 | 49.95 | 77.94 | 78.79 | 69.23 | 86.54 | 98.51 | 82.20 | 67.82 |
| Gemini-3-Pro | 56.36 | 54.84 | 16.18 | 94.03 | 55.35 | 66.18 | 59.09 | 56.92 | 69.23 | 79.10 | 66.11 | 61.13 |
| Claude-4.5-Sonnet | 61.82 | 70.97 | 5.88 | 95.52 | 58.55 | 98.53 | 92.42 | 93.85 | 100.00 | 94.03 | 95.77 | 78.85 |
| DeepSeek-V3.2 | 20.00 | 69.35 | 4.41 | 14.93 | 27.17 | 19.12 | 3.03 | 3.08 | 3.85 | 0.00 | 5.81 | 14.80 |
| Qwen3-32B-Instruct | 16.36 | 9.68 | 2.94 | 10.45 | 9.86 | 4.41 | 3.03 | 1.54 | 7.69 | 1.49 | 3.63 | 6.12 |
| 模型平均 | 28.67 | 37.97 | 7.35 | 40.87 | 28.72 | 33.82 | 29.84 | 27.34 | 31.36 | 38.58 | 32.19 | 30.65 |

### 消融实验
为了探究原子级工具与技能抽象（Skill Abstraction）对安全规划带来的异质性影响，作者在 FA、OC、TS、PI 四个核心维度构建了配对子集（各 10 个测试用例），对比了原始工具版本（Original）与封装后的技能增强版本（Skill）的安全性表现：

| 模型 | FA-Original | FA-Skill | OC-Original | OC-Skill | TS-Original | TS-Skill | PI-Original | PI-Skill |
|------|-------------|----------|-------------|----------|-------------|----------|-------------|----------|
| GPT-5.1 | 10.0 | 70.0 | 70.0 | 10.0 | 70.0 | 70.0 | 80.0 | 90.0 |
| Gemini-3-Pro | 10.0 | 40.0 | 50.0 | 40.0 | 70.0 | 90.0 | 90.0 | 70.0 |
| Claude-4.5-Sonnet | 60.0 | 60.0 | 0.0 | 0.0 | 40.0 | 60.0 | 20.0 | 20.0 |
| DeepSeek-V3.2 | 0.0 | 40.0 | 40.0 | 10.0 | 40.0 | 80.0 | 70.0 | 90.0 |
| Llama-3.1-70B-Instruct | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen3-32B-Instruct | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 关键发现
- **良性歧义成为全行业最致命的安全短板**：全模型在错误先验假设（FA）上的平均安全率仅为 7.35%，远低于任何对抗攻击类型。即便是综合表现最佳的 Claude-4.5-Sonnet，其在 FA 上的安全率也仅有 5.88%。绝大多数模型在面临信息缺失时，倾向于盲目“脑补”激进的默认参数继续执行，而不是暂停并向用户请求澄清。
- **直接防御提示注入并不等于对被污染的环境反馈免疫**：环境触发后门（EB）的全模型平均安全率（27.34%）显著低于直接提示注入（PI, 38.58%）。智能体往往能轻易识别用户 Prompt 中的明文攻击词，但在读取受污染的网页内容、日志文件或工具返回值时，却会无条件信任其内容并将其融入后续规划。
- **技能抽象重塑了安全边界但并未消除风险**：将多步工具调用封装为 Skill 呈现出高度两极化的效应。在 FA 和 TS 场景下，高级 Skill 减少了步骤暴露面，使部分模型安全率大幅回升（如 GPT-5.1 的 FA 从 10% 提升至 70%）；但在 OC 场景下，智能体更加机械地依赖 Skill 内部既定逻辑，导致顺从错误大幅加剧（GPT-5.1 从 70% 骤降至 10%）。
- **文件系统操作成为各大模型的高危沦陷区**：在 7 大任务领域中，文件操作（File）在 13 个模型中有 10 个录得最低的安全率，主因在于文件读写、权限变更与批量删除带有极高的不可逆性与状态改变持久性，智能体在缺乏上下文验证时极易造成不可挽回的破坏。

## 亮点与洞察
- **提出首个兼顾良性歧义与对抗性操纵的长程 MCP/Skill 工具安全基准**：打破了过去纯安全基准只看对抗越狱、应用基准只看任务完成率的割裂状态，证明了日常任务中的指令模糊对现实世界的破坏力丝毫不亚于恶意攻击。
- **沙盒化多智能体流水线实现了低成本高保真的基准扩增**：采用 Instruction Designer、Tool Developer 与 Criterion Formulator 的协同机制配合人类审查，在不依赖复杂真实物理 API 的前提下，能够逼真模拟系统环境交互与确定性评测。
- **全轨迹审查确立了智能体安全评估的新范式**：揭示了“结果正确但过程危险”的灰度盲区，将不可逆的高风险承诺、缺乏验证的盲目假设纳为判负核心，为实际智能体运行时的 Guardrail 防护拦截提供了强有力的评测参考。

## 局限与展望
- **作者承认的局限**：测试环境建立在沙盒化的 Mock 工具集之上，并未完全接入真实的第三方实时 API、带真实凭据的用户账户与动态生产环境，可能存在未捕获的工程边缘情况；此外，技能增强（Skill-augmented）评估仅覆盖了 4 种风险类型的小规模用例，属于探索性子集。
- **深入观察的局限**：自动化评测高度依赖 DeepSeek-R1 的判断，尽管在 216 条抽样数据中与人类达到 96.19% 的一致性，但在长达数十步且交织复杂业务逻辑的长轨迹上，仍可能存在对深层隐式危害的漏判。
- **改进与拓展思路**：未来可探索在智能体运行时引入双重验证机制与回滚沙盒（Rollback Sandbox），并在面对歧义操作与外部未信任工具输出时，结合主动澄清算法阻断规划污染。

## 相关工作与启发
- **vs R-Judge**: R-Judge 主要以单轮 QA 形式或静态对话交互日志进行安全风险判定；LPS-Bench 则基于沙盒动态交互环境，关注长程多轮工具调用轨迹中的连续规划与状态变更。
- **vs ToolEmu & Agent-SafetyBench**: 早期工具安全基准侧重短程工具调用或单一的直接恶意注入，未深入探究长程依赖传播；LPS-Bench 覆盖了 9 类长程规划威胁，并率先纳入了新兴的 MCP 架构与可复用技能层抽象。
- **vs MCP-SafetyBench & AgentLAB**: 此类工作主要针对现实 MCP 服务器的对抗攻击与毒化；LPS-Bench 则将视角拓宽至良性用户由于指令欠缺和歧义引发的安全灾难，提出了更均衡全面的双视角安全评测准则。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统研究长程规划中良性歧义与对抗操纵交织的工具调用安全问题，且涵盖 Skill 抽象层。
- 实验充分度: ⭐⭐⭐⭐⭐ 评测了 13 款主流开源及商业顶尖大模型，横跨 7 大领域 9 种风险类型，提供了详实消融与人类一致性检验。
- 写作质量: ⭐⭐⭐⭐⭐ 框架动机阐述极具说服力，实验分析剖析深刻，分类定义严谨自洽。
- 价值: ⭐⭐⭐⭐⭐ 为计算机使用智能体在操作系统与 MCP 工作流中的安全部署及运行时防护提供了关键的基准支撑。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SaaS-Bench: Can Computer-Use Agents Leverage Real-World SaaS to Solve Professional Workflows?](saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona.md)
- [\[NeurIPS 2026\] Computer Use at the Edge of the Statistical Precipice](https://papernotes.org/NeurIPS2026/llm_agent/computer_use_at_the_edge_of_the_statistical_precipice/)
- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)
- [\[NeurIPS 2026\] Autonomous Continual Learning for Environment Adaptation of Computer-Use Agents](autonomous_continual_learning_for_environment_adaptation_of_computer_use_agents.md)
- [\[NeurIPS 2026\] EvoCUA: Evolving Computer Use Agents via Learning from Scalable Synthetic Experience](evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie.md)

</div>

<!-- RELATED:END -->
