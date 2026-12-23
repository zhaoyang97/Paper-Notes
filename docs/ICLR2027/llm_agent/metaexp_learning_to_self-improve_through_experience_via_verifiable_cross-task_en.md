---
title: >-
  [论文解读] MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling
description: >-
  [ICLR 2027][LLM Agent][经验学习] MetaExp 通过构建「共享工具」与「共享工作流」两类可验证的跨任务家族并采集顺序交互与反思轨迹来微调模型，使冻结参数的 LLM Agent 在未见过的任务分布上仅靠从零积累外部技能即可持续自我提升（SpreadsheetBench +8.5、APEX-Agents 峰值 +2.3、AutomationBench +14.8）。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "经验学习"
  - "智能体自我进化"
  - "跨任务环境扩展"
  - "Agent Skills"
  - "测试时适应"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling

**会议**: ICLR 2027  
**arXiv**: [2610.21492](https://arxiv.org/abs/2610.21492)  
**OpenReview**: [https://openreview.net/forum?id=ZJIqqHVTnE](https://openreview.net/forum?id=ZJIqqHVTnE)  
**领域**: LLM Agent  
**关键词**: 经验学习, 智能体自我进化, 跨任务环境扩展, Agent Skills, 测试时适应  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en/](https://papernotes.org/ICLR2027/llm_agent/metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en/)  

## 一句话总结
MetaExp 通过构建「共享工具」与「共享工作流」两类可验证的跨任务家族并采集顺序交互与反思轨迹来微调模型，使冻结参数的 LLM Agent 在未见过的任务分布上仅靠从零积累外部技能即可持续自我提升（SpreadsheetBench +8.5、APEX-Agents 峰值 +2.3、AutomationBench +14.8）。

## 研究背景与动机
大语言模型智能体（LLM Agent）已经能够在交互式环境中调用工具完成长程任务并响应执行反馈，但绝大多数智能体仍然是「单轮健忘」的：解完一道题并不会让下一道题变得更容易，交互中摸索出的有效经验往往随着回合结束而丢失。经验驱动的自我进化（experience-driven self-evolution）试图把历史轨迹和反馈沉淀成持久化的外部经验（如结构化的 Agent Skills），但保存经验并不等于会从经验中学习——智能体必须能准确归因成功与失败、抽象出跨任务仍有效的知识、动态维护经验库并在新任务中恰当调用。

现有工作主要沿两条路线推进，但都卡在同一个核心瓶颈上。系统级方法（如 Reflexion、ExpeL、EvoSkill、SkillGrad、Trace2Skill）冻结底座模型，专注于优化外部经验的表示、检索、修订与验证流程，但生成与复用经验的质量依然受限于预训练模型本身诊断轨迹和抽象知识的能力，强任务求解模型在测试时演化中甚至可能因为低质量技能而退化；模型级方法（如 EvolveR、SkillRL、Skill0）虽然通过参数训练优化经验获取或技能条件执行，但其训练信号与评测往往绑定在相同或高度相近的任务分布上，难以区分模型到底学会了「通用经验学习能力」，还是只记住了目标领域的特定解法。而在真实部署中，智能体面对全新任务分布时既没有预先策划好的技能库，也无法针对每个场景重新训练参数，必须从空经验库出发，在冻结参数的前提下靠顺序交互和反馈逐步进化。

要训练这种可迁移的「元经验学习（meta experience learning）」能力，孤立的单任务轨迹远远不够，因为独立任务主要监督回合内解题，无法揭示交互中哪些知识在后续任务里依然有用。**核心 idea：按照「可迁移但不可直接复用旧解」的原则规模化构建可验证的跨任务家族（共享黑盒工具的 Shared-Tool 家族与共享潜在流程的 Shared-Workflow 家族），让教师模型在家族任务序列上从空技能库出发完成执行与反馈驱动反思，用过滤后的顺序轨迹微调模型，从而把获取、更新与复用外部经验的能力训练成一种可跨领域迁移的通用模型能力。**

## 方法详解

### 整体框架
MetaExp 将问题形式化为冷启动顺序进化（SeqEvo）：模型在单一通用训练阶段后冻结参数，面对每个未见过的目标分布都从空技能库 $B_0=\varnothing$ 出发，按序处理 $K$ 个适应任务（每步执行任务、接收评测分数与反馈、更新文件型 Agent Skills 技能库），再在不修改技能库的情况下评测固定且不相交的目标测试集，并以 $\Delta(k;\theta)=S(k;\theta)-S(0;\theta)$ 将「测试时经验积累带来的增益」与「零经验解题基线」解耦。

为提供跨回合监督信号，MetaExp 先基于异构种子构建并验证两类互补的跨任务家族，再让教师模型在按难度递增并混入少量跨家族干扰任务的序列上运行「执行—评测—反思更新」闭环，最后对通过验证的轨迹做标准助手词元监督微调（训练结束后丢弃训练期技能库，仅保留模型参数中学到的经验学习行为）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["异构种子<br/>语料 / 任务示例 / 工具模式"] --> B["跨任务家族设计<br/>Shared-Tool + Shared-Workflow"]
    B --> C["可验证家族规模化构建<br/>脚手架→环境实例化→提出-求解-确认"]
    C --> D["顺序经验轨迹采集<br/>难度递增 + 跨家族混入<br/>执行→验证/反馈→反思更新技能库"]
    D -->|过滤有效轨迹与技能产物| E["元经验监督微调<br/>仅对助手词元算损失，丢弃训练技能库"]
    E --> F["冷启动顺序进化评测 SeqEvo<br/>冻结参数 + 空技能库出发"]
```

### 关键设计

**1. 跨任务家族设计：用互补结构提供「可迁移但不复用旧解」的跨回合监督**

孤立任务轨迹无法告诉模型什么经验值得跨回合保留，而过于相似的任务又会让模型直接套用上一次的具体解法而非抽象通用规律。MetaExp 将每个任务家族形式化为共享一个家族级可复用因子、同时对每个成员独立变化任务特定实现的集合，在「共享什么」上设计了两种互补类型。

Shared-Tool 家族在所有成员间固定一套黑盒工具库及其文档，仅变化具体任务数据与需求，引导模型沉淀关于稳定接口、参数约定与工具组合的**操作型经验（operational experience）**。Shared-Workflow 家族则反过来固定一条对求解器不可见的潜在多步流程，而在每个成员中同时更换领域、API 与文档、数据和具体请求，迫使模型提炼能跨越不同工具和领域的**过程型经验（procedural experience）**。两类家族分别覆盖具体操作规律与抽象流程模式，互为补充。

**2. 可验证家族规模化构建：三阶段自动化合成带可执行检查的沙箱环境**

人工搭建上千个具备跨任务关联的交互环境成本极高，因此 MetaExp 从三类异构种子（预训练风格语料提供 28 个领域的语义上下文、任务示例提供流程原型、工具模式提供可执行能力）出发，通过三阶段流水线自动扩展。首先是家族脚手架阶段，每个家族只构建一次共享因子：Shared-Tool 生成并验证一套可执行工具库及文档，Shared-Workflow 从种子任务抽象出领域无关的潜在工作流。

接着在环境实例化阶段，通过改变任务特定实现生成 5 个难度、数据规模和输出结构各异的家族成员。最后通过「提出—求解—确认（propose-solve-confirm）」闭环合成任务请求、参考解与可执行验证器：生成器先探索工具和数据再命题求解，随后在干净沙箱中完整重跑，只有参考解成功执行并通过验证的任务包才会被保留。整个流程采用非对称验证，参考解、验证器和潜在工作流仅在合成阶段使用，绝不暴露给求解器。

**3. 顺序经验轨迹采集：在混入干扰任务的序列中联合监督执行与反思**

拿到 1,000 个验证通过的家族（500 个 Shared-Tool 与 500 个 Shared-Workflow，每家族 5 个任务）后，MetaExp 将每个家族的成员按难度递增排序，让教师模型（GLM-5.2）从空技能库出发依次完成。为了防止模型养成「不管有没有用都硬套技能库」的习惯，每条家族序列都会穿插少量从其他家族采样的任务，把潜在无关经验引入技能库，迫使模型学习选择性复用。

每个任务在独立 Linux 沙箱中运行并挂载当前技能库：教师模型先基于现有技能执行任务并调用 `task_done`，随后运行任务专属验证器；对于未通过的评分项，引入 LLM 裁判复核以纠正假阴性，输出最终分数与细粒度失败反馈。接着系统用固定反思提示把反馈注入同一会话，让教师模型基于完整执行上下文创建、修订或删除 `SKILL.md` 技能文件，并将更新后的技能库带入下一任务。数据过滤只保留执行、评测与反思连贯、任务验证通过且技能产物合法的轨迹，最终得到 4,956 条高质量轨迹。

**4. 元经验监督微调：用单阶段助手词元损失解耦通用能力与特定技能库**

采集到的每条轨迹天然同时监督两种核心能力：执行阶段的动作教模型「如何利用已有技能解题」，反思阶段的动作教模型「如何根据执行反馈提炼与整合技能」。MetaExp 直接在基座模型上对两阶段记录做标准监督微调，损失函数仅计算助手生成的词元，屏蔽系统提示、用户输入和环境观测：

$$\mathcal{L}_{\mathrm{ME}}(\theta)=-\sum_{x\in\mathcal{D}_{\mathrm{ME}}}\sum_{t\in\mathcal{A}(x)}\log p_{\theta}(x_{t}\mid x_{<t})$$

作者在附录中说明，虽然合成环境本身支持强化学习，但经验更新的真实效用具有延迟性——一条技能写得好不好要到后续任务复用时才能体现，直接做跨回合 RL 会面临棘手的信用分配与高昂的下游 rollout 成本。因此本文选择「可执行验证拒绝采样 + 监督微调」作为高效务实的第一步；训练完成后直接丢弃训练期间积累的所有技能库，仅保留更新后的模型参数进入冷启动评测。

### 损失函数 / 训练策略
- **底座与教师模型**：教师模型为 GLM-5.2（通过标准化 agent harness 采集），微调底座为 Qwen3.5-122B-A10B。
- **训练配置**：4,956 条过滤轨迹，微调 2 个 epoch，上下文窗口 256K，仅对助手词元计算交叉熵损失。
- **SeqEvo 评测协议**：每个基准的适应集与测试集严格不相交，独立随机打乱适应顺序重复 3 次；每道适应题仅见一次，最多允许 3 次反思重试（若全失败则沿用上一版已验证技能库）。技能库容量上限：SpreadsheetBench 为 10、APEX-Agents 每领域 5、AutomationBench 每领域 10。

## 实验关键数据

### 主实验
在 SpreadsheetBench（40 适应 / 350 测试）、APEX-Agents（3 领域各 40 适应 / 120 测试）与 AutomationBench（6 领域各 20 适应 / 80 测试）上的冷启动顺序进化结果如下。

| 基准 | 模型 | 协议 | $k=0$ (%) | 最终 $k$ (%) | 进化增益 $\Delta$ | 备注 |
|------|------|------|-----------|--------------|-------------------|------|
| SpreadsheetBench | GLM-5.2 | SeqEvo | 88.3±1.2 | 89.4±0.4 ($k=40$) | +1.1 | 峰值 $k=20$ 为 89.6 (+1.3)，轮数 +2.7 |
| SpreadsheetBench | Qwen3.6-Plus | SeqEvo | 76.0±0.9 | 74.3±3.1 ($k=40$) | -1.7 | 经验积累导致退化 |
| SpreadsheetBench | Qwen3.5-122B-A10B | SeqEvo | 68.9±1.8 | 66.7±1.3 ($k=40$) | -2.2 | 匹配底座在积累经验后持续下降 |
| SpreadsheetBench | **MetaExp-Qwen3.5-122B-A10B** | SeqEvo | 65.0±2.2 | **73.5±3.4** ($k=40$) | **+8.5** | $k=10$ 即达 +7.9，轮数仅 +0.5 |
| SpreadsheetBench | **Strict-OOD MetaExp** | SeqEvo | 62.7±1.4 | **72.0±0.8** ($k=40$) | **+9.3** | 剔除相关领域训练后，$k=20$ 达 +9.8 |
| SpreadsheetBench | GPT-5.4 (SkillGrad) | SkillGrad | 62.5 | 71.1±1.7 ($k=40$) | +8.6 | 文献报告原协议，非 SeqEvo 直接对比 |
| APEX-Agents | **MetaExp-Qwen3.5-122B-A10B** | SeqEvo | 12.2±1.7 | **14.0±1.4** ($k=40$) | **+1.8** | $k=20$ 峰值 14.5 (+2.3)；法律 +2.8、咨询 +5.0、投行 -2.5 |
| AutomationBench | **MetaExp-Qwen3.5-122B-A10B** | SeqEvo | 14.5±0.9 | **29.3±3.3** ($k=20$) | **+14.8** | 增益约为匹配底座的 2 倍；金融单域 +32.9 |

在固定外部专家技能的 SkillsBench-v1.1（87 题，11 领域）上，MetaExp-Qwen3.5-122B-A10B 平均分从底座的 33.3% 提升至 **41.4% (+8.1)**，通过率从 47.1% 提升至 **62.1% (+15.0)**，说明其不仅更会写技能，也更善于利用外部提供的现成技能。

### 消融实验
分别只用 Shared-Tool 或 Shared-Workflow 轨迹从同一底座微调，对比完整 MetaExp（数值为 3 次随机种子均值±总体标准差，括号内为 $\Delta = S_{\mathrm{final}} - S_{\mathrm{initial}}$）。

| 配置 | SpreadsheetBench 成功率 (%) | APEX-Agents 成功率 (%) | AutomationBench 成功率 (%) | AutomationBench 轮数变化 |
|------|----------------------------|------------------------|---------------------------|--------------------------|
| Shared-Tool Only | 62.7 → 72.4 (+9.7) | 13.2 → 12.7 (-0.5) | 7.2 → 14.8 (+7.6) | 43.0 → 44.5 (+1.5) |
| Shared-Workflow Only | 63.6 → 69.7 (+6.1) | 12.2 → 12.6 (+0.4) | 8.5 → 15.6 (+7.1) | 45.7 → 43.3 (-2.4) |
| **Full MetaExp** | **65.0 → 73.5 (+8.5)** | **12.2 → 14.0 (+1.8)** | **14.5 → 29.3 (+14.8)** | **49.4 → 42.4 (-7.0)** |

### 关键发现
- **强任务求解不等于强经验学习**：原始 Qwen3.5-122B-A10B 和 Qwen3.6-Plus 在 SpreadsheetBench 上零经验分数更高（68.9 / 76.0），但积累经验后反而退化（-2.2 / -1.7）；即便是绝对最强的 GLM-5.2 也仅微增 +1.1，说明通用解题能力不会自动转化为有效的经验获取与复用能力。
- **两类跨任务家族高度互补**：Shared-Tool 在稳定工具密集的 SpreadsheetBench 上单点增益最大（+9.7），但在跨工具长程任务 APEX-Agents 上略降（-0.5）；Shared-Workflow 则稳定压缩长程交互轮数（APEX-Agents -2.6 轮，AutomationBench -2.4 轮）。两者合并后在 AutomationBench 上实现超线性放大（+14.8 且减少 7.0 轮）。
- **剔除相关领域后增益依然稳健**：在严格前缀过滤移除软件工程、金融商业与 IT Web 服务三类最相关领域（剩余 3,634 条轨迹）后，Strict-OOD MetaExp 在 SpreadsheetBench 上仍取得 +9.8（$k=20$）和 +9.3（$k=40$）的净提升，有力排除了「靠领域内容泄露记忆」的可能。
- **行为机制分析揭示双侧转变**：在 SpreadsheetBench 上，MetaExp 虽然维护的技能库更小（$k=40$ 累计 14 条 vs 底座 30 条），但调用率高达 79.6%（底座 14.1%），且 67.1% 的任务把技能作为首个工具调用（底座 4.8%）；配对分析表明调用技能的任务相对空库平均提升 +9.5%，而底座调用技能反而掉 4.2%。同时 MetaExp 写出的技能更长更凝练（2,225 vs 989 tokens/条），包含近 4 倍的失败诊断词（5.42 vs 1.42 /1K tokens）、更多验证词且不含任何不透明实例 ID（0.00 vs 2.26）。

## 亮点与洞察
- **用「跨任务家族」而非「孤立任务」提供经验学习监督**：把「可迁移但不可直接复用旧解」落到 Shared-Tool 与 Shared-Workflow 两种可自动扩展的合成范式上，精准解决了为什么普通 agent SFT 只能教解题却教不会总结经验的根本原因。
- **解耦零经验能力与测试时进化能力的评测协议**：SeqEvo 强制冻结参数、从空库出发、单次顺序流过且不相交评估，并同时报告 $S(0)$ 与 $\Delta(k)$，干净地把「预训练见过目标领域」和「真正学会从经验进化」区分开来。
- **从「局部操作手册」到「诊断—修复—验证规范」的技能抽象**：行为分析显示模型并未学成堆砌零散脚本，而是自发把反馈整合成带触发条件、失败归因与细胞级验证规则的紧凑技能库，这种经验组织范式可直接迁移到代码修复、运维排障与科研实验代理中。

## 局限与展望
- **零经验基线出现轻微回退**：MetaExp 在 SpreadsheetBench 上 $k=0$ 时的成绩从底座的 68.9% 降至 65.0%（Strict-OOD 进一步降至 62.7%），虽然在 $k=5$ 后即反超底座，但表明纯 SFT 微调对无经验时的原生解题分布存在一定扰动，未来可通过混合通用解题数据或轻量正则缓解。
- **监督目标未直接对齐下游复用收益**：当前采用局部任务验证过滤的 SFT，无法保证每次技能更新都在后续任务上带来正迁移（例如 APEX-Agents 投行子域出现 -2.5 退化，部分原因正是案例专属技能过度泛化干扰了原本正确的解）。
- **迈向下游效用过滤与跨回合强化学习**：正如作者在附录 C 中提出的，可利用家族内预留验证任务计算更新前后的效用差 $\Delta_i^{\mathrm{exp}}=S_{\mathrm{val}}(B_i)-S_{\mathrm{val}}(B_{i-1})$ 作为更强的拒绝采样标准，并进一步探索带跨回合信用分配的 RL 训练；此外，当前仅在一个 122B MoE 底座上验证，不同参数量级模型的扩展规律仍有待考察。

## 相关工作与启发
- **vs EvoSkill / SkillGrad（系统级经验进化）**：它们固定模型参数、在外部设计复杂的技能搜索或类梯度优化脚手架，通常依赖较多验证轨迹；MetaExp 则把经验诊断、整合与调用能力内化进模型参数，用极简顺序反思循环就能在冷启动下超越底座，两者在部署时天然正交可叠加。
- **vs SkillRL / EvolveR / Skill0（同分布模型级训练）**：现有模型级方法多在相同或相近任务分布上联合训练和评测，容易混淆领域知识与元能力；MetaExp 借助跨任务家族和 Strict-OOD 评测证明了经验学习本身可作为跨领域能力被迁移。
- **vs Connect the Dots (CoD)**：CoD 同样关注经验学习的跨领域泛化，但采用跨回合 RL 并在受控游戏与模拟科工环境评测；MetaExp 以低成本的可验证跨任务家族 SFT 切入，并在电子表格、专业文档和跨应用 API 等真实办公型 Agent 基准上验证了冷启动技能进化。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 清晰提出可迁移的元经验学习问题，并用 Shared-Tool / Shared-Workflow 跨任务家族给出了简洁优雅的监督解法。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖三个异构办公基准、SkillsBench 与严格去领域 OOD 评测，附带详尽的调用与技能库结构分析；唯独仅验证了单一底座模型且未直接对比跨回合 RL。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义、符号体系与实验拆解非常克制清晰，附录的行为与方法论讨论信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 为部署后无需调参的持续自我进化 Agent 提供了一条可规模化的数据合成与训练范式，对工业界 Agent 技能生态极具启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?](servelearnbench_how_well_can_agents_self-improve_from_serving_experience.md)
- [\[ICLR 2026\] Scaling Agent Learning via Experience Synthesis](../../ICLR2026/llm_agent/scaling_agent_learning_via_experience_synthesis.md)
- [\[ICLR 2027\] My Fault: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning](my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem.md)
- [\[ICML 2026\] EvolveR: Self-Evolving LLM Agents through an Experience-Driven Lifecycle](../../ICML2026/llm_agent/evolver_self-evolving_llm_agents_through_an_experience-driven_lifecycle.md)
- [\[ICLR 2027\] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline](clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable.md)

</div>

<!-- RELATED:END -->
