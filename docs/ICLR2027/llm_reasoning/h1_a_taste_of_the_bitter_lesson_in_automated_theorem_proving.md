---
title: >-
  [论文解读] h1: A Taste of the Bitter Lesson in Automated Theorem Proving
description: >-
  [ICLR 2027][Reasoning][形式化定理证明] 本文提出不预设证明分解与搜索流程的极简 Lean 4 智能体脚手架 `h1`，仅凭高效工具接口、强制验证与反思压缩即可通过扩展测试时计算在 PutnamBench、FATE-X、FC100-solved 等基准上达到 SOTA 并攻克 8 道开放猜想，在同模型同等预算下追平乃至帕累托超越复杂专用工作流。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "形式化定理证明"
  - "Lean 4"
  - "测试时扩展"
  - "智能体脚手架"
  - "上下文反思"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# h1: A Taste of the Bitter Lesson in Automated Theorem Proving

**会议**: ICLR 2027  
**arXiv**: [2610.35962](https://arxiv.org/abs/2610.35962)  
**OpenReview**: [https://openreview.net/forum?id=XPRucpRJls](https://openreview.net/forum?id=XPRucpRJls)  
**领域**: Reasoning  
**关键词**: 形式化定理证明, Lean 4, 测试时扩展, 智能体脚手架, 上下文反思  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/](https://papernotes.org/ICLR2027/llm_reasoning/h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/)  

## 一句话总结
本文提出不预设证明分解与搜索流程的极简 Lean 4 智能体脚手架 `h1`，仅凭高效工具接口、强制验证与反思压缩即可通过扩展测试时计算在 PutnamBench、FATE-X、FC100-solved 等基准上达到 SOTA 并攻克 8 道开放猜想，在同模型同等预算下追平乃至帕累托超越复杂专用工作流。

## 研究背景与动机
在非形式化数学领域，近年的突破主要来自直接扩展前沿大语言模型的思维链与智能体测试时推理；然而在形式化定理证明（如 Lean 4）中，主流系统却越来越依赖人工设计的复杂工作流，例如用多智能体编排蓝图规划、引理依赖图分解、子目标分派或调用专用证明器（如 Goedel-Architect、AlphaProof Nexus、MerLean、OpenGauss）。形式化证明器天然能对中间步骤进行机械检查，这看似为人工编码结构化搜索提供了绝佳土壤，但也引出了一个经典的「苦涩的教训」（Bitter Lesson）问题：当前沿模型本身已经具备强大的推理与工具使用能力时，人工预设的工作流究竟是必需品，还是会被简单的测试时计算扩展所超越？

现有文献很难回答这一问题，因为新提出的工作流往往与更强的底层模型、更高的推理算力绑定在一起，或者只与扩展性较差的弱基线对比。更棘手的是，形式化证明领域长期沿用不计推理成本的 `pass@k` 汇报习惯，导致不同系统「一次尝试」背后消耗的算力悬殊（例如 Goedel-Architect 的一次尝试允许 16 轮蓝图修订，而 AxProverBase 允许 50 轮迭代），根本无法在控制模型与美元预算的前提下判断复杂工作流是否真有性价比优势。

本文的目标是在严格控制模型与 API 等价推理成本的前提下，系统检验「极简智能体循环 + 测试时扩展」与「人工编排工作流」的真实边界，并剖析一个简单脚手架究竟需要提供哪些基础设施才能把算力高效转化为证明进展。**核心 idea：放弃在脚手架中硬编码规划、分解或搜索结构，转而构建 `h1`——一个只负责提供持久化增量编辑与高效 Lean 4 检索接口、强制独立形式验证以及防放弃反思上下文压缩的极简循环，让前沿模型自主决定如何推进证明并持续扩展单次尝试的测试时计算。**

## 方法详解

### 整体框架
`h1` 的目标是让单个前沿语言模型在没有任何预设搜索树或分解模板的情况下，围绕一个持久化的 Lean 4 工作文件持续推进证明，直到通过外部形式化验证或触及预算上限。整体流程由外层迭代循环驱动：每一轮迭代中，模型先在多轮 ReAct 循环内自主查阅文档、检索 Mathlib、运行片段测试并增量编辑工作文件；主动提交或达到 $T$ 轮上限后，外部验证器对独立源码进行严格编译与 `SafeVerify` 校验；若验证未通过，反思模型将本轮交互轨迹与验证反馈压缩为精简摘要，连同当前工作文件一起送入下一轮迭代，从而不断延展单次尝试（`pass@1`）的有效计算深度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["形式化命题与<br/>初始编译反馈"] --> B["持久化增量编辑与多源 Lean 检索接口<br/>ReAct 最多 T 轮：局部编辑 / 检索 / REPL / LSP"]
    B --> C["强制独立验证与异常恢复闭环<br/>错误与未完成目标检查 + 沙盒 SafeVerify"]
    C -->|验证通过| D["经验证的 Lean 4 证明或反证"]
    C -->|验证失败且未超预算| E["防放弃反思压缩与上下文周期重置<br/>保留已验证进展、引理名与待解障碍"]
    E -->|新上下文 + 当前工作文件| B
```

### 关键设计

**1. 持久化增量编辑与多源 Lean 检索接口：消除整篇重写开销与低级导入报错**

已有简单循环（如 AxProverBase）通常在每轮反馈后重新生成整份证明文件，不仅浪费大量昂贵的输出 token，还几乎无法复用提示词缓存；同时，模型频繁写错 Mathlib 导入路径会导致大量无效编译（AxProverBase 配合 Gemini 3 Flash 时有 42.2% 的失败编译卡在无效 `import`）。`h1` 从根源上重构了模型与 Lean 4 的交互方式：工作文件在初始化时即预置 `import Mathlib` 并持久化保存，模型在单轮迭代的最多 $T$ 个 ReAct 回合内通过 `edit_working_file` 进行容忍空白字符的局部替换，每次编辑后立即返回 Lean 编译错误与剩余未证明目标，必要时可用 `undo_edit_working_file` 回滚。

在此基础上，`h1` 向模型暴露了三类可选只读/试验工具，但完全不规定调用顺序：一是面向 Mathlib 的多源检索（自然语言语义搜索 `LeanExplore`、按类型或名称模式搜索的 `Loogle` 以及源码文本搜索 `grep_mathlib`），二是独立于工作文件的 `Lean REPL` 片段试错工具，三是暴露目标状态、诊断信息、悬停类型签名、定义源码与引用位置的语言服务器（LSP）工具。由于所有局部编辑和查询都在同一不断增长的迭代上下文中连续完成，提示词缓存命中率可稳定在 74%–94%（AxProverBase 仅 $\le 0.5\%$），输出 token 在总花费中的占比也从 89% 降至 34%。

**2. 强制独立验证与异常恢复闭环：把停止权与容错权牢牢留在脚手架侧**

通用编程智能体（如原生 Claude Code）在形式化证明中常出现「模型自认为证明完成而提前终止」「未调用验证器就退出」或因单次 API/Lean 超时而直接中断的问题。`h1` 明确规定由循环而非模型决定何时停止：模型必须显式调用 `submit_working_file`（或在到达 $T$ 轮上限时被强制提交），系统先检查工作文件是否仍有编译错误或未闭合目标，随后仅将指定源码文件送入隔离沙盒，由 `SafeVerify` 对照不可变的原始命题进行独立校验，严格拒绝 `sorry` 占位符、篡改命题或私自引入公理，同时在基准允许时接受经验证的反证（从而能够发现原基准中的错误形式化）。

对于执行过程中的异常，`h1` 严格区分「证明错误」与「基础设施故障」：Lean 证明报错直接反馈给模型用于当轮修正；REPL 连接中断会重启 Lean 并原样重试同一指令，不消耗额外模型采样；编辑导致的超时或进程崩溃则自动回滚至上一次可编译的工作文件并通知模型编辑已撤销。这种显式容错策略避免了无效尝试污染 `pass@k` 统计，也解释了为何即便给 Claude Code 接入完全相同的 MCP Lean 工具，其表现仍显著落后于 `h1`。

**3. 防放弃反思压缩与上下文周期重置：在缓存复用与上下文退化之间取得最优折中**

单靠拉长单个对话上下文并不足以支撑数十小时的困难证明：实验表明，虽然把反思间隔拉长到 $T=200$ 轮可将缓存读取占比推高到 86%，但上下文腐化（context rot）会导致解题率明显下滑；反之，若每轮都重启（$T=1$），缓存命中率跌至 0.2%，单题成本翻倍。`h1` 通过每隔中等轮数（如 $T=10$ 或 $50$ 轮）触发一次由独立反思 LLM 执行的上下文压缩来解决这一矛盾：反思模型读取本轮交互轨迹、最新工作文件与验证器反馈，提炼出「已通过验证的进展、失败路径的教训、有用的 Mathlib 引理名以及具体未解决的障碍」，并以此开启全新上下文。

在开放数学猜想上，通用简短提示词很容易让模型因「题目尚未被人类解决」而过早放弃，或让反思模型把主模型未经验证的猜测当成事实传给下一轮。为此，`h1` 的详细提示词加入了四项针对性防护：禁止模型把 REPL 当 shell 在沙盒中搜寻答案、通过提交理由区分「到达轮次上限的阶段性检查点」与「声称完成的提交」、要求反思模型把未验证的数学判断明确归因于主模型而非写为事实、以及禁止反思模型附和「题目不可能证明」之类的放弃结论。

### 一个完整示例
以 PutnamBench 中的 `putnam_1972_b4` 为例，在相同模型 Gemini 3 Flash 与 $20 预算上限下，两种简单循环的执行轨迹截然不同：AxProverBase 每轮反馈后都整篇重写证明文件，累计耗费 $20.01 并触发 287 次构建，其中 175 次直接倒在无效导入报错、84 次倒在语法错误，最终仍未解出；而 `h1` 从预置 `import Mathlib` 的持久化文件出发，在单次迭代内复用提示词缓存，仅执行 20 次局部编辑、3 次 `Lean REPL` 片段测试与 1 次提交便通过 `SafeVerify` 验证，API 等价总成本仅为 $0.15（相差逾 130 倍）。

## 实验关键数据

### 主实验
论文在 PutnamBench（672 题）、Putnam 2025（12 题）、IMO 2026（6 题）、FATE-X（100 题）、FormalQualBench（23 题）和 FC100-solved（100 题）上以 API 等价美元成本为横轴系统对比了专用工作流与其他简单循环（截至 2026 年 8 月 27 日的公开 SOTA）：

| 基准与规模 | 本文配置 (`h1`) | 本文解题数 / 成本 | 代表基线配置 | 基线解题数 / 成本 |
|------------|-----------------|-------------------|--------------|-------------------|
| PutnamBench (672) | `h1` + DeepSeek V4 Flash (`pass@1`) | 598 (89.0%) / $1.08/题 | Goedel-Architect + DeepSeek V4 Flash/Pro (`pass@4`) | 597 (88.8%) / $1.47/题 |
| PutnamBench (672) | `h1` + GPT-5.5 (`pass@1` / +8 次补跑) | 670 (99.7%) / $9.17/题；672 (100%) / $17.86/题 | Humanfia + GPT-5.5 / Aleph Prover | 670 / $44.60/题；672 / $74.00/题 |
| Putnam 2025 (12) | `h1` + GPT-5.2 (`pass@1`) | 12/12 / $565 总计（A5 仅 $81.52） | Numina 完整多模型工作流 | 12/12 / $1,800 上限（A5 预算 $1,000） |
| IMO 2026 (6) | `h1` + GPT-5.6 Sol (`T200`) | 6/6 / $8.07/题 | Humanfia + GPT-5.6 Sol | 6/6 / $21.23/题 |
| FATE-X (100) | `h1` + GPT-5.6 Sol (`pass@1`) | 90/100 / $38/题（SOTA） | `h1` + Gemini 3.1 Pro / Leanstral 1.5 | 81/100 ($113/题) / 34/100 |
| FC100-solved (100) | `h1` + GPT-5.6 Sol (`pass@1`) | 78/100（<$9 上限即追平 66 题，SOTA） | DM prover agent / AlphaProof | 66/100 ($100 上限) / 50/100 |
| FormalQualBench (23) | `h1` + Opus 4.8 / GPT-5.6 Sol（无时限） | 13/23 ($49.46) / 14/23 ($26.38) | MerLean + Opus 4.7（无时限） | 10/23 / $118.35 |
| 5 道开放 Erdős 题 | `h1` + Gemini 3.1 Pro (`pass@1`) | 82.5% / $121 条件均价（含失败 $138） | APN basic (`pass@3`) / 完整 APN | 75.4% ($191) / 76.0% ($317) |

此外，在从 Formal Conjectures 选取的 236 个开放目标上，`h1` + GPT-5.6 Sol 独立攻克了 8 道被标为开放的猜想（包括 Erdős 138 与 337 变体、OEIS A108081/A211417/A022030、Open Quantum Problem 35 的 $\text{AME}(9,10)$ 态存在性以及 Written on the Wall II 的第 100 与 314 号猜想），并通过生成短反证暴露了多处基准误形式化（例如庞加莱猜想缺失 Hausdorff 假设）。

### 消融实验
下表汇总了论文第 4 节与附录 E/F 中围绕脚手架接口、控制循环、反思机制、轮次间隔与推理强度的关键受控消融：

| 消融维度 | 对比配置 | 关键指标（解题数 / 成本） | 说明 |
|----------|----------|---------------------------|------|
| 简单循环接口 (Putnam100, Gemini 3 Flash, $20) | `h1` vs. AxProverBase | 69/100 ($9.00) vs. 18/100 ($17.39) | `h1` 缓存复用 78.8%（输出占 34%）；AxProverBase 仅 0.04%（输出占 89%） |
| 停止权与容错 (Putnam100 / FATE-X, Opus 4.8) | 原生 Claude Code → +MCP 工具 → `h1` | 81/63 → 95/73 → 99/83 | 接入验证工具解决提前误停，强制重试循环避免原地重复提交 |
| 工具集 (Putnam100 / FATE-X) | 仅编辑文件 vs. 完整工具集 | 49/49 vs. 69/63 | 任意单个检索工具或 REPL 均可收回大部分增益；删任一工具最多掉 4 题 |
| 反思机制 (PutnamBench, DeepSeek V4 Flash) | 有反思 vs. 无反思 | 598 (89.0%, $1.08) vs. 554 (82.4%, $1.96) | 反思同时提升解题率 6.6 个百分点并将单题均价近乎减半 |
| 反思间隔 $T$ (Putnam100 / FATE-X) | $T=1$ vs. $T=10$ vs. $T=200$ | 50/39 → 72/65 → 60/52 | $T=1$ 失去缓存复用；$T=200$ 缓存达 86% 但受上下文腐化拖累 |
| 推理强度 (Putnam100, Gemini 3.1 Pro) | Low vs. High reasoning effort | 89/100 ($20.63) vs. 99/100 ($5.34) | 单轮多思考显著减少无效编译次数，解出更多题且总成本不到 1/4 |
| 反思输入 (Putnam100 / FATE-X) | 完整轨迹 vs. 精简终稿 | 69/63 ($9.00/$26.02) vs. 67/64 ($9.17/$25.96) | 省下 90%–95% 反思输入费，但主模型调用费反升 7.3%–9.6%，总价基本持平 |

### 关键发现
- **单次长尝试可击败重复采样**：在 5 道开放 Erdős 题上，将预算集中于单次 `h1` 尝试（`pass@1`）以 $138 含失败均价达到 82.5% 成功率，不仅帕累托超越完整 AlphaProof Nexus 和 APN basic `pass@3`，甚至比 `h1` 自身的 `pass@3`（需 $202）更省钱。
- **极简不等于随意，接口决定数倍效率差**：在所有消融项中，从「整篇重写」改为「持久化局部编辑 + 预置全量 Mathlib 导入 + 缓存复用」以及「由脚手架强制验证并续跑」带来的收益最大；单个具体搜索工具反而是可替代的，只要模型具备「检索或试错」的能力即可。
- **单轮深度思考是最具性价比的算力用法**：提高模型单轮 reasoning effort 既提高了 Putnam100 解题率（89 → 99），又把单题均价从 $20.63 压低到 $5.34，说明减少盲目编译试错比增加轮次更划算。
- **模型代际升级直接被极简循环无损吸收**：在 FormalQualBench 上，`h1` + Opus 4.7 虽略逊于专用递归系统 MerLean + Opus 4.7（9 vs. 10 题），但仅将底层模型换为直接继任者 Opus 4.8，未改一行脚手架代码便反超至 13/23 且单题成本减半（$49.46 vs. $118.35）。

## 亮点与洞察
- **用「成本-成功率帕累托曲线」重塑形式化证明评测标准**：论文指出将不同算力规模的系统都笼统汇报为 `pass@1` 会严重扭曲结论，并率先在同模型、含失败尝试的 API 等价美元成本下画出连续扩展曲线，这一评测范式对所有测试时扩展与智能体研究都极具借鉴意义。
- **精准区分「环境接口工程」与「搜索策略硬编码」**：论文并没有教条式地否定一切人工设计，而是清晰划出一条边界——人类精力应投入到可靠、低摩擦、高缓存命中的环境交互接口和容错机制上，而把规划、引理分解与回溯策略留给随训练算力持续进化的前沿模型。
- **揭示长程智能体的「缓存-腐化」倒 U 型曲线**：通过 $T=1 \to 10 \to 200$ 的受控实验，论文定量证明高提示词缓存命中率（86%）并不等价于高产出，必须在上下文退化前定期做保真反思压缩；这一原则可直接迁移到大型代码库修复、软件形式化验证等长程可验证智能体任务。
- **反思提示词防失真设计**：将「区分检查点与终稿」「区分模型猜想与验证器事实」「禁止附和放弃」写入反思协议，在 6 道开放 Erdős 题上让单次详细提示词尝试击败了 6 次简短提示词尝试，是一种低成本且高度可复用的长程代理工程技巧。

## 局限与展望
- **单文件规模瓶颈**：作者明确指出 `h1` 目前仅面向单个 Lean 文件，面对超出上下文窗口的超大规模形式化工程（如费马大定理或整本教材形式化），仍需跨文件依赖管理、代码库级验证以及无固定层级的多智能体自由协作机制。
- **工具生态局限于 Lean 内部**：当前工具仅覆盖 Lean 编译、检索与 LSP，尚未集成数值计算、符号模拟、可视化或网页文献检索，在探索需要启发式猜想构造的开放研究问题时能力受限。
- **模型闭源与潜在数据暴露风险**：多数评测对象为闭源前沿模型，无法精确量化训练期是否见过旧基准题面或非形式化解答；尽管作者特意纳入了早于 Putnam 2025 与 IMO 2026 发布的模型以缓解污染担忧，但更严格的持续动态基准仍不可或缺。
- **极少数长耗时/超时难题的顽固短板**：在对比的 707 道基准题中仍有 2 个例外（如 Erdős 125 上 `h1` 的 16 次尝试全部因 Lean 超时失败，而完整 APN 成功解出），如何在不硬编码复杂工作流的前提下动态管理超时策略或自适应分配深度（`pass@1`）与广度（`pass@k`）是值得深入的方向。

## 相关工作与启发
- **vs Goedel-Architect / MerLean / OpenGauss**：这些系统通过代码或技能指令显式规定蓝图生成、引理依赖图分解、审查与重规划流程；`h1` 证明在同等模型和预算下，无预设流程的简单循环就能在大多数基准上追平甚至帕累托超越它们，且能无痛享受下一代模型的红利，但 MerLean 在单题极难情形（如 Opus 4.7 下的 FormalQualBench）仍曾保有 1 题的微小优势。
- **vs AlphaProof Nexus (APN)**：完整 APN 结合了 LLM 评分器演化证明草图、并行证明器与专用 RL 模型 AlphaProof，其单智能体基线 APN basic 此前需要靠高 `pass@k` 重复采样才能抗衡完整系统；`h1` 补足了高效检索与局部编辑接口后，仅凭单次长尝试（`pass@1`）就在 5 道 Erdős 题上同时超越了 APN basic `pass@3` 与完整 APN，不过在易触发 Lean 超时的 Erdős 125 上仍不及完整 APN。
- **vs AxProverBase / Humanfia / Claude Code**：它们都属于不预设分解流程的简单循环，但 AxProverBase 的整篇重写破坏了缓存复用且饱受无效导入困扰，Humanfia 依赖 shell 重启会话导致花费高出 5 倍，原生 Claude Code 则容易在未通过严格验证时提前停机；`h1` 通过受控消融精确定位了这些性能与成本差距的工程根源。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 核心循环本身简洁朴素，但将「苦涩的教训」系统落地到形式化证明脚手架设计并用成本帕累托曲线证伪复杂工作流必要性的视角非常犀利。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 6 个主流竞赛/研究生/研究级基准与 236 道开放猜想，覆盖多款闭源与开源模型，且消融与成本核算极为严谨透明。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事主线清晰克制，图表信息密度高，对失败案例、基准误形式化和自身局限的交代非常坦诚。
- 价值: ⭐⭐⭐⭐⭐ 为形式化定理证明乃至所有带验证器的长程智能体系统确立了强基线与评测规范，对后续研究方向具有很强的纠偏意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] EvolProver: Advancing Automated Theorem Proving by Evolving Formalized Problems via Symmetry and Difficulty](../../ICLR2026/llm_reasoning/evolprover_advancing_automated_theorem_proving_by_evolving_formalized_problems_v.md)
- [\[ICLR 2026\] Mathesis: Towards Formal Theorem Proving from Natural Languages](../../ICLR2026/llm_reasoning/mathesis_towards_formal_theorem_proving_from_natural_languages.md)
- [\[ACL 2025\] Local Look-Ahead Guidance via Verifier-in-the-Loop for Automated Theorem Proving](../../ACL2025/llm_reasoning/local_look-ahead_guidance_via_verifier-in-the-loop_for_automated_theorem_proving.md)
- [\[ICLR 2026\] Process-Verified Reinforcement Learning for Theorem Proving via Lean](../../ICLR2026/llm_reasoning/process-verified_reinforcement_learning_for_theorem_proving_via_lean.md)
- [\[ICLR 2026\] Neural Theorem Proving for Verification Conditions: A Real-World Benchmark](../../ICLR2026/llm_reasoning/neural_theorem_proving_for_verification_conditions_a_real-world_benchmark.md)

</div>

<!-- RELATED:END -->
