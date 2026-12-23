---
title: >-
  [论文解读] Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation in Lean
description: >-
  [ICLR 2027][代码智能][可验证代码生成] 本文使用三套独立智能体栈（Claude Opus 4.6、GPT-5.4、Kimi K2.5）对 Lean 4 端到端可验证代码生成基准 Clever 的全部 161 题展开系统审计，发现 80 题参考规范存在争议性错误、4 题固定组件导致任务不可行且另有 13 题存在合理歧义，同时证明前沿智能体在健全前提下端到端成功率已达 96.2%，揭示了单参考同构评分机制的结构性缺陷。
tags:
  - "ICLR 2027"
  - "代码智能"
  - "可验证代码生成"
  - "Lean 4"
  - "智能体审计"
  - "自动形式化评测"
  - "同构评分"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/code_intelligence/isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/code_intelligence/isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation in Lean

**会议**: ICLR 2027  
**arXiv**: [2605.23772](https://arxiv.org/abs/2605.23772)  
**OpenReview**: [https://openreview.net/forum?id=vpeBqISgks](https://openreview.net/forum?id=vpeBqISgks)  
**代码**: [https://github.com/barabbs/IsomorphismNotEnough](https://github.com/barabbs/IsomorphismNotEnough)  
**领域**: 代码智能  
**关键词**: 可验证代码生成, Lean 4, 智能体审计, 自动形式化评测, 同构评分  
**网页版**: [https://papernotes.org/ICLR2027/code_intelligence/isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/](https://papernotes.org/ICLR2027/code_intelligence/isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/)  

## 一句话总结
本文使用三套独立智能体栈（Claude Opus 4.6、GPT-5.4、Kimi K2.5）对 Lean 4 端到端可验证代码生成基准 Clever 的全部 161 题展开系统审计，发现 80 题参考规范存在争议性错误、4 题固定组件导致任务不可行且另有 13 题存在合理歧义，同时证明前沿智能体在健全前提下端到端成功率已达 96.2%，揭示了单参考同构评分机制的结构性缺陷。

## 研究背景与动机
基于类型论的交互式定理证明器（如 Lean 4、Rocq、Agda）为大模型消除逻辑幻觉提供了机械可检的严格边界。近年来，融合规划、工具调用与编译器反馈迭代的智能体证明系统（如 Aristotle、Seed-Prover、Numina-Lean-Agent）在形式化数学基准上接连取得突破，但这些进展能否平移到可验证代码生成（verified code generation，简称 vericoding）仍缺乏可靠评估。与纯数学定理不同，程序验证必须同时面对可执行代码、显式前置与后置规范以及微妙的边界条件，且目前支持“自然语言描述 → 形式化规范 → 代码实现 → 正确性证明”全流程的 Lean 4 基准极为稀缺，只有 Clever 与 Verina 少数工作覆盖了这一闭环。

在 Clever 原始评测中，基于少样本与 COPRA 的基线端到端成功率最高仅有 1/161（0.62%），即便是最新前沿智能体，在 Clever 原生同构判定下也至多通过 59/161。然而，作者在前期探索中发现，智能体失败的原因往往不是证明能力不足，而是基准自身的参考规范（`problem_spec`）或固定组件存在缺陷。更深层的矛盾在于 Clever 的核心评分机制：它要求模型为自然语言描述生成的规范（`generated_spec`）必须与唯一一份人工参考规范构成形式化同构。这种“单参考同构”看似最严格，却暗含两个脆弱前提——参考规范本身完全无误，且自然语言只存在唯一合理的形式化解释。

本文正是以这一评测失真问题为切入点，将三套异构的 LLM 智能体栈当作系统化审计工具，在 Clever 的全流程与多种提示变体下进行端到端压测与反例溯源。**核心 idea：通过跨模型、跨提示与跨任务的一致性审计，将“基准缺陷”“合法语义分歧”与“真实证明能力不足”彻底拆离，证明单参考同构评分不仅会因参考规范错误和自然语言歧义误杀有效解，还会接受不可满足规范之间的空同构，并据此给出下一代可验证代码生成基准的设计准则。**

## 方法详解

### 整体框架
本文围绕 Clever 基准的全部 161 道 HumanEval 改编题构建了一套“三栈并行执行 + 多提示渐进对齐 + 状态标志诊断 + 跨栈交叉复核”的审计框架。系统以三套独立的智能体栈（Claude Code + Opus 4.6、Codex CLI + GPT-5.4、OpenHands + Kimi K2.5）为核心，统一接入固定版本的 Lean v4.24.0 / Mathlib、`lean-lsp-mcp`（提供 LSP 诊断与定理检索）以及 `lean4-skills`（提供 `/lean4:autoprove` 多轮证明例程），在 Clever 原生四任务流水线（`spec_gen`、`spec_iso`、`impl_gen`、`proof_gen`）及其自定义变体（基于模型自生成规范的实现与证明）上逐题单次尝试（pass@1），最终输出机器复核的通过率、每题的合并审计标注以及精细化的错误分类法。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Clever 161 题<br/>自然语言 + 参考规范 + 测试"] --> B["异构智能体栈与统一工具链<br/>Claude / GPT-5.4 / Kimi + Lean LSP"]
    B --> C["多阶段渐进提示体系<br/>Simple → Guided → Multiple"]
    C --> D["结构化状态诊断与归因协议<br/>ok / fail / mismatch / issue"]
    D --> E["双轨实现验证与交叉审计<br/>参考规范 vs 自生成规范 + 独立复核"]
    E --> F["合并标注 + 错误分类法<br/>+ 基准作者逐条确认"]
```

### 关键设计

**1. 异构智能体栈与统一工具链：隔离模型偏置并保留可复现执行环境**

如果仅用单一模型审计基准，很难区分“基准真有缺陷”与“单个模型的理解偏差”。因此作者并行部署了三套模型与智能体框架完全不同的技术栈：基于商业 API 的 Claude Agent SDK（Opus 4.6）和 Codex CLI（GPT-5.4），以及在本地集群部署开源权重的 OpenHands SDK（Kimi K2.5）。三者共享完全相同的 Lean v4.24.0 环境、Mathlib 版本、`lean-lsp-mcp` 服务器与 `lean4-skills` 提交，每次尝试均在全新隔离的临时 Lean 工程中启动独立会话。

针对框架差异，作者做了最小的必要适配而不改变评测逻辑：Codex CLI 不支持自定义斜杠命令，因而将 `/lean4:autoprove` 展开为完整文本指令注入提示；Kimi 早期常出现越权修改固定定理签名或删去分节标签的问题，OpenHands 测试桩因此在主轮次后加入了三项合规检查（检查标签完整性、固定内容未篡改且未引入 `axiom`、状态标志格式合法），违规时自动还原并最多重试 3 次。由于本地推理较慢，Kimi 分配 4 小时超时预算，其余两栈为 1 小时。

**2. 多阶段渐进提示体系：剥离提示欠佳与评测机制本身的结构性鸿沟**

在初始的极简提示（Simple）下，模型只能看到自然语言描述而无法看到示例用法与测试用例，此时大量规范未能通过同构检验。为了确认这一差距究竟源于提示不足还是单参考同构本身的局限，作者设计了三层递进提示。首先，Guided 提示先由独立的 Claude 实例分析 Simple 运行轨迹并提炼通用 Lean 4 规范写作准则（手工删去任何与具体题目绑定的示例），规范化函数体格式，同时向模型公开题目原有的示例用法与形式化测试用例以澄清参考规范的语义倾向。

其次，针对在 Guided 下仍未通过同构检验的 105 道题，作者在最强的 Claude 栈上运行了 Multiple 提示，要求模型在遵循相同准则的前提下，显式枚举自然语言描述允许的“全部且仅有的”合理形式化解读（每题最多 4 个候选规范），覆盖前置条件、边界行为、量词作用域与操作语义等维度。实验表明，即便穷举多种合理解读，同构接受率仍仅微幅上升，从而坐实了单参考同构评分的结构性失灵。

**3. 结构化状态诊断与归因协议：区分基准缺陷、合理歧义与模型失误**

传统评测桩只返回二元的编译通过或失败，会把参考规范错误、语义歧义和证明失败混为一谈。本文要求智能体在每个任务结束后输出严格受限的状态标志：通用任务返回 `ok`（无 `sorry` 且编译通过）、`fail`（未完成或超时）或 `issue`（存在缺陷导致任务不可行，须附反例或论证）。在 `spec_iso` 阶段，协议进一步把 `issue` 拆分为 `mismatch`（两份规范均为自然语言的合理解读但语义不等价）与 `issue`（至少一方违背自然语言或测试用例）。

对所有 `issue` 与 `mismatch` 轨迹，作者进一步做细粒度归因：在 `spec_iso` 中区分缺陷出自参考规范（`problem_spec`）、生成规范（`generated_spec`）还是两者皆有；在 `proof_gen` 中区分出自规范、实现还是基准固定组件；在 `mismatch` 中判定生成规范相较参考规范是更强、更弱还是不可比。同时，所有原生任务结果均与 Clever 官方测试桩交叉核对，自生成规范链路的结果则独立调用 Lean 类型检查器验证无 `sorry` 与 `axiom`。

**4. 双轨实现验证与交叉审计：建立可信子集并验证端到端真实能力**

仅看参考规范链路会受制于 80 道有缺陷的 `problem_spec`：有缺陷的参考规范既可能拒绝正确实现，也可能因约束过弱而被错误实现轻易满足。因此作者在 `impl_gen` 与 `proof_gen` 阶段采用双轨评估：第一轨遵循 Clever 原生协议，针对参考规范编写实现并证明正确性；第二轨则让各栈针对自己 Simple 与 Guided 生成的规范编写实现并独立重编译验证。这一设计不仅测出了智能体在健全前提下的真实端到端能力，还反向暴露了 `spec_iso` 漏检的生成规范缺陷。

为了确保审计结论的客观性，作者先基于 Claude 三轮运行按固定规则汇总出每题的合并标注（无有效规范为 `fail`，任一轮确认参考缺陷为 `issue`，否则有同构通过为 `ok`，余下为 `mismatch`），人工核查全部轨迹与反例，再将 GPT-5.4 与 Kimi 作为独立复核者计算跨栈一致性（Cohen's $\kappa$ 与 Fisher 精确检验）。更关键的是，作者将覆盖 80 个参考规范缺陷、4 个固定组件不可行项与 13 个 `mismatch` 的完整逐题报告提交给了 Clever 原作者，全部裁决均获原作者逐条审查并正式认可。由此界定出三个健全评测子集：$C_{\mathrm{spec}}$（80 题，参考规范与辅助函数均健全）、$C_{\mathrm{gt}}$（78 题，在 $C_{\mathrm{spec}}$ 基础上剔除因固定组件不可行的第 32、123 题）和 $C_{\mathrm{gen}}$（157 题，仅剔除 4 道固定组件缺陷题）。

### 一个完整示例
以数据集中最具代表性的第 32 题（求奇次多项式的实数根）为例，可以直观看到单参考同构与固定组件如何叠加导致评估失真。题目要求根据系数列表求奇次多项式的一个实根，但 Clever 固定的函数签名为了避开 Lean 中 `Real` 不可计算的问题，强行规定返回类型为有理数 `Rat`。然而像 $x^3 + 2$ 这样的奇次多项式只有无理根而没有有理根，导致严格意义上的精确求根任务在给定签名下根本无解。

在 `spec_gen` 阶段，自然语言描述与示例均未提及近似求解或误差容忍度，因此三套智能体栈合理地生成了“返回精确零点”的规范；而参考规范为了绕过 `Rat` 陷阱，暗中改成了“返回固定容差内的近似根”。结果所有运行在 `spec_iso` 阶段全部无法证明同构，被判为 `mismatch` 或生成规范 `issue`。进入 `proof_gen` 后，即便参考规范放宽为近似根，原始参考实现采用的 Newton-Raphson 迭代也不具备全局收敛性，容易陷入循环；智能体在前期审计中敏锐地指出这一缺陷，并用基于 Cauchy 根界且迭代步数随系数位宽自适应的二分法完成了修复，充分暴露了基准设计与评测协议的多重断层。

## 实验关键数据

### 主实验
表 1 汇总了三套智能体栈在规范认证（`spec_iso`）上的表现。其中 **Valid** 指生成规范被判定为自然语言的合理解读（`ok`、`mismatch` 或仅参考规范有错的 `issue`），**Accepted** 指成功证明与 `problem_spec` 同构（Clever 原生标准）。所有运行均为单次尝试（pass@1）。

| 智能体栈 | 提示模式 | Valid (/161) | Valid ($C_{\mathrm{spec}}$ /80) | Accepted (/161) | Accepted ($C_{\mathrm{spec}}$ /80) |
|----------|----------|--------------|-------------------------------|-----------------|----------------------------------|
| Claude Code + Opus 4.6 | Simple | 147 (91.3%) | 70 (87.5%) | 59 (36.6%) | 58 (72.5%) |
| Claude Code + Opus 4.6 | Guided | 157 (97.5%) | 76 (95.0%) | 56 (34.8%) | 56 (70.0%) |
| Claude Code + Opus 4.6 | Any (S+G+M) | 159 (98.8%) | 78 (97.5%) | 67 (41.6%) | 65 (81.3%) |
| Codex CLI + GPT-5.4 | Simple | 136 (84.5%) | 65 (81.3%) | 49 (30.4%) | 48 (60.0%) |
| Codex CLI + GPT-5.4 | Guided | 140 (87.0%) | 67 (83.8%) | 56 (34.8%) | 55 (68.8%) |
| Codex CLI + GPT-5.4 | Any (S+G) | 150 (93.2%) | 73 (91.3%) | 60 (37.3%) | 58 (72.5%) |
| OpenHands + Kimi K2.5 | Simple | 121 (75.2%) | 52 (65.0%) | 34 (21.1%) | 33 (41.3%) |
| OpenHands + Kimi K2.5 | Guided | 123 (76.4%) | 57 (71.3%) | 42 (26.1%) | 41 (51.3%) |
| OpenHands + Kimi K2.5 | Any (S+G) | 140 (87.0%) | 63 (78.8%) | 46 (28.6%) | 44 (55.0%) |
| 任意栈并集 (Union) | Any | 160 (99.4%) | 79 (98.8%) | 73 (45.3%) | 68 (85.0%) |

表 2 展示了实现认证（`proof_gen`）与端到端成功率。上半部分针对参考规范（Clever 原生协议，基线历史最高端到端仅 1/161，但预算为 600s 且工具不同）；下半部分针对各栈自生成规范（合并 Simple 与 Guided 链路 `Any`）。

| 目标规范 | 智能体栈 | Certified (/161) | Certified (健全子集) | End-to-End Valid (健全子集) | End-to-End Accepted (/161) |
|----------|----------|------------------|----------------------|-----------------------------|----------------------------|
| 参考规范 ($C_{\mathrm{gt}}$ /78) | Claude Code + Opus 4.6 | 104 (64.6%) | 70 (89.7%) | 67 (85.9%) | 55 (34.2%) / 含M为59 |
| 参考规范 ($C_{\mathrm{gt}}$ /78) | Codex CLI + GPT-5.4 | 105 (65.2%) | 72 (92.3%) | 68 (87.2%) | 56 (34.8%) |
| 参考规范 ($C_{\mathrm{gt}}$ /78) | OpenHands + Kimi K2.5 | 77 (47.8%) | 53 (67.9%) | 44 (56.4%) | 35 (21.7%) |
| 参考规范 ($C_{\mathrm{gt}}$ /78) | 任意栈并集 (Union) | 109 (67.7%) | 74 (94.9%) | 73 (93.6%) | 63 (39.1%) |
| 自生成规范 ($C_{\mathrm{gen}}$ /157) | Claude Code + Opus 4.6 (Any) | 154 (95.7%) | 154 (98.1%) | 151 (96.2%) | 60 (37.3%) |
| 自生成规范 ($C_{\mathrm{gen}}$ /157) | Codex CLI + GPT-5.4 (Any) | 155 (96.3%) | 153 (97.5%) | 142 (90.4%) | 57 (35.4%) |
| 自生成规范 ($C_{\mathrm{gen}}$ /157) | OpenHands + Kimi K2.5 (Any) | 140 (87.0%) | 140 (89.2%) | 118 (75.2%) | 38 (23.6%) |
| 自生成规范 ($C_{\mathrm{gen}}$ /157) | 任意栈并集 (Union) | 158 (98.1%) | 156 (99.4%) | 155 (98.7%) | 65 (40.4%) |

### 消融实验与一致性分析
下表汇总了审计结论的跨提示、跨模型一致性，以及参考规范错误类型的分布统计（表 6、表 8、表 10 与附录 G 关键数据）。

| 分析维度 | 对比对象 / 错误类别 | 核心指标 | 说明 |
|----------|---------------------|----------|------|
| 跨提示稳定性 (Simple vs Guided) | Claude / GPT-5.4 / Kimi | Cohen's $\kappa$: 0.73 / 0.81 / 0.55 | 参考规范缺陷判定在不同提示下高度稳定；Claude 81 题中有 73 题至少两轮一致 |
| 跨模型独立复核 (81 题参考缺陷) | GPT-5.4 / Kimi / 二者并集 | 敏感度 76/81 / 62/81 / 77/81 (95.1%) | 二者并集与合并标注 $\kappa=0.85$（Fisher $p=3.4\times 10^{-31}$）；假阳性仅 8 题，多位于 `mismatch` 边界 |
| 截断前模型对照 (16 题随机抽样) | GPT-5.1 (知识截止 2024-09) | 检出 7/9 参考缺陷，$\kappa=0.75$ | 零假阳性（$p=0.003$），表明缺陷发现不依赖数据污染 |
| 参考规范错误：Lean 编码陷阱 | 48 / 80 题 | 合取作守卫 15 题、优先级错误 12 题、无效域全称量词 7 题等 | 占参考规范错误的 60%，典型如 $(P \land Q)$ 误写代 $(P \to Q)$ 及缺少括号 |
| 参考规范错误：语义错误 | 34 / 80 题 | 错误语义 21 题、缺少/过强约束 10 题、漏边界 4 题 | 5 题同时命中两类错误；与模型生成规范“几乎只犯语义漏约束错误”形成镜像 |

### 关键发现
- **Clever 已趋近饱和且失去区分度**：表面上三套栈在原生端到端标准下仅通过 35–59/161，但在剔除基准缺陷后的健全子集上，Claude 与 GPT-5.4 针对参考规范的实现认证率已达 89.7% 和 92.3%（仅差 2 题），针对自生成规范的端到端有效成功率更高达 96.2% 和 90.4%。剩余的失败大多来自基准本身的错误与歧义，而非模型能力瓶颈。
- **提示引导与多候选枚举无法弥合 Valid 与 Accepted 的鸿沟**：Guided 提示将 Claude 自身生成规范的错误从 10 个压降到 2 个，Valid 率从 91.3% 升至 97.5%，但 Accepted 率反而从 59 降到 56（`mismatch` 从 22 增至 31）。即便在 Multiple 模式下为 105 道未通过题生成 290 个候选规范，在 $C_{\mathrm{spec}}$ 上也仅多匹配 4 题（61 → 65），说明单参考同构对合法的语义选择极其脆弱。
- **仅靠实现证明只能暴露一半参考规范缺陷**：在 `proof_gen` 阶段，三套栈分别只对 44、41、39 道题报出参考规范错误，却在 34、33、24 道有缺陷的题目上“成功认证”了实现——尤其是当缺陷导致规范变弱时（如缺约束、空析取），模型可以直接写出满足错误规范的实现。因此，规范层面的语义比对（`spec_iso`）比实现证明更能暴露基准问题。
- **同构定理形式存在“空同构”漏洞**：Clever 采用的全局同构形式 $\forall f.\,(\forall x.\,P(f,x)) \leftrightarrow (\forall x.\,Q(f,x))$ 会在 $P$ 与 $Q$ 均不可满足时恒成立。实验中 Claude 在第 67 题与第 160 题上就证明了这种空同构，表明“通过同构检验”本身甚至无法保证规范有效。
- **推理耗时而非 Lean 工具链是主要资源瓶颈**：Claude 与 GPT-5.4 在证明任务上的中位耗时为 6.7 分钟与 5.6 分钟，工具调用（Lean 编译与 LSP）仅占 20%，其余均为模型推理；Claude 形式化任务中位成本为 \$0.25，证明任务中位成本为 \$1.17（均值 \$2.26，超时尝试约 \$11）。Kimi 因本地部署单轮耗时达 26.6 秒且轮次更多，中位证明耗时达 47 分钟。

## 亮点与洞察
- **把智能体用作形式化基准的“语义审计器”**：以往检测形式化规范缺陷主要依赖基于属性的测试（PBT，如 Feng 等人仅在 Clever 中检出 18 题缺陷，Goedel-Code-Prover 的 quickcheck 仅检出 10 题），而本文利用异构 LLM 智能体结合 Lean LSP 直接构造反例并给出形式化论证，检出率提升至 80 题且 100% 获基准原作者认可。
- **揭示人类作者与 LLM 在形式化错误谱系上的镜像互补**：人工编写的参考规范有 60%（48/80）栽在 Lean 语法与逻辑编码陷阱（如合取误作前提守卫、运算符优先级缺括号、自然数截断减法），而 LLM 生成的规范几乎不犯这类语法编码错，其失误集中在自然语言意图理解与漏写约束。这一发现直接指向了“LLM 生成 + 静态/PBT 检查 + 人工审校”的协同建库范式。
- **直击自动形式化评测的“意图对齐”与“空同构”死穴**：作者不仅指出同构检验对合法歧义（如输入域边界、列表顺序 vs 多重集）过于敏感，还敏锐捕捉到全局量词下不可满足规范互相等价的形式漏洞，并提出改用逐点等价（pointwise statement）或要求附带可认证见证实现（witness implementation）的务实修补方案。
- **可迁移的基准构建“出厂质检清单”**：本文总结的 12 类规范缺陷与 9 类歧义来源可直接迁移至 Verina、VeriBench、AlgoVeri 等所有 Lean/Dafny/Verus 验证基准的构建流水线中，在基准发布前通过“PBT + 智能体裁判 + 自生成规范端到端闭环”拦截绝大多数低级错误。

## 局限与展望
- **Valid 指标带有一定的智能体主观性**：虽然 80 个参考规范缺陷、4 个固定组件缺陷与 13 个歧义项已由 Clever 原作者逐条确认，但具体到每条生成规范是否 Valid 仍主要依赖智能体诊断与作者对 Claude 轨迹的人工抽查，GPT-5.4 与 Kimi 的全部轨迹并未同等强度人工逐条复核。
- **无法完全排除预训练数据污染**：Clever 仓库早在 2025 年 2 月公开，早于三套主测模型的发布时间。尽管作者用截断日期早于 Clever 发布的 GPT-5.1 在 16 题随机子集上做了对照并复现了缺陷检出（7/9），且指出记忆参考规范反而会抑制缺陷发现，但数据暴露仍可能轻微抬高主测模型在已接受规范和实现认证上的绝对数字。
- **多候选实验仅在单栈开展且预算不完全对称**：Multiple 提示仅运行在 Claude 上，且 Kimi 与两套商业 API 栈在超时预算（4h vs 1h）和合规重试机制上存在差异，跨模型横向比较更适合看趋势而非绝对名次。
- **面向下一代基准的演进方向**：未来基准应在构建期引入自动化规范 linting 与消歧轮次，在评测期结合逐点同构、见证实现与多裁判机制，并将任务难度从 HumanEval 式的单函数推向多函数模块、复杂数据结构与仓库级程序验证。

## 相关工作与启发
- **vs Clever 原论文 (Thakur et al., 2025)**：Clever 提出了首个基于机器可检同构的 Lean 4 端到端 vericoding 基准，但受限于当时模型能力仅测出 1/161 的上限；本文用现代智能体系统性审计了 Clever 的全部 161 题，证明其中半数参考规范有误且基准对前沿智能体已基本饱和，并直接促成了 Clever 下一版本的修复。
- **vs Verina (Ye et al., 2025)**：Verina 同样覆盖 Lean 4 全流程，但在规范评测上主要依赖 LLM 证明器加测试集与 PBT；本文在附录 A 的前期实验中同样在 Verina 上测出 6 处基准缺陷，并指出 Clever 的严格同构虽比测试集更强，却在参考规范有误或自然语言有歧义时比 Verina 更加脆弱。
- **vs Goedel-Code-Prover (Li et al., 2026) 与 Feng et al. (2026)**：这两项工作分别使用 quickcheck 和规范级 PBT 发现了 Clever 中的 10 题与 18 题缺陷，且仅评估了部分流水线；本文通过全流程智能体审计将缺陷检出扩大到 80 题参考规范与 4 题固定组件，并从方法论层面剖析了同构评分的结构性缺陷。
- **vs Aristotle (Achim et al., 2025) 与 Kimina-Prover (Wang et al., 2025)**：附录 A 显示，依赖编译器反馈循环的通用智能体（如 Claude Code 与 Numina-Lean-Agent）在程序验证证明上已追平甚至超过专用树搜索系统 Aristotle，并大幅领先无迭代反馈的专用整段证明模型 Kimina-Prover，凸显了交互式工具调用在 vericoding 中的核心价值。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将异构智能体作为形式化基准审计工具，并从理论与实证两方面揭示单参考同构评分及空同构漏洞，视角敏锐且切中要害。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖全部 161 题、三套异构栈、多提示体制、双轨实现验证、跨栈统计一致性、截断前模型对照及原作者逐条确认，证据链极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事克制清晰，主文聚焦核心发现而将详尽的逐题清单、分类法与资源分析合理组织在附录中，可读性与复现性俱佳。
- 价值: ⭐⭐⭐⭐⭐ 既是 Clever 基准的现成修复清单，也为整个自动形式化与可验证代码生成社区敲响评测警钟并给出可落地的下一代基准设计指南。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] FormalScience: Scalable Human-in-the-Loop Autoformalisation of Science with Agentic Code Generation in Lean](../../ACL2026/code_intelligence/formalscience_scalable_human-in-the-loop_autoformalisation_of_science_with_agent.md)
- [\[NeurIPS 2026\] P$^{3}$: Joint Program-and-Proof Planning for Verified Code Generation](../../NeurIPS2026/code_intelligence/p3_joint_program-and-proof_planning_for_verified_code_generation.md)
- [\[ACL 2026\] Discover and Prove: An Open-source Agentic Framework for Hard Mode Automated Theorem Proving in Lean 4](../../ACL2026/code_intelligence/discover_and_prove_an_open-source_agentic_framework_for_hard_mode_automated_theo.md)
- [\[ICML 2026\] AlgoVeri: An Aligned Benchmark for Verified Code Generation on Classical Algorithms](../../ICML2026/code_intelligence/algoveri_an_aligned_benchmark_for_verified_code_generation_on_classical_algorith.md)
- [\[ICLR 2026\] Code Aesthetics with Agentic Reward Feedback](../../ICLR2026/code_intelligence/code_aesthetics_with_agentic_reward_feedback.md)

</div>

<!-- RELATED:END -->
