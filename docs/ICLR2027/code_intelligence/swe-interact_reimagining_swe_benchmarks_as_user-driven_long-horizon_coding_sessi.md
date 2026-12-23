---
title: >-
  [论文解读] SWE-Interact: Reimagining SWE Benchmarks as User-Driven Long-Horizon Coding Sessions
description: >-
  [ICLR 2027][代码智能][软件工程基准] SWE-Interact 将 75 个前沿单轮软件工程基准任务重构为由真实开发者画像驱动、可检索工作区的智能体用户模拟器主导的多轮交互编程会话，揭示了最强编程模型在渐进需求下的解决率从约 50% 骤降至约 25% 的显著能力断层。 当前前沿软件工程（SWE）基准（如 SWE…
tags:
  - "ICLR 2027"
  - "代码智能"
  - "软件工程基准"
  - "编程智能体"
  - "多轮交互"
  - "用户模拟器"
  - "长程编程"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/code_intelligence/swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/code_intelligence/swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SWE-Interact: Reimagining SWE Benchmarks as User-Driven Long-Horizon Coding Sessions

**会议**: ICLR 2027  
**arXiv**: [2606.30573](https://arxiv.org/abs/2606.30573)  
**代码**: [https://github.com/scaleapi/SWE-Interact](https://github.com/scaleapi/SWE-Interact)  
**领域**: 代码智能  
**关键词**: 软件工程基准, 编程智能体, 多轮交互, 用户模拟器, 长程编程  
**网页版**: [https://papernotes.org/ICLR2027/code_intelligence/swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/](https://papernotes.org/ICLR2027/code_intelligence/swe-interact_reimagining_swe_benchmarks_as_user-driven_long-horizon_coding_sessi/)  

## 一句话总结
SWE-Interact 将 75 个前沿单轮软件工程基准任务重构为由真实开发者画像驱动、可检索工作区的智能体用户模拟器主导的多轮交互编程会话，揭示了最强编程模型在渐进需求下的解决率从约 50% 骤降至约 25% 的显著能力断层。

## 研究背景与动机
当前前沿软件工程（SWE）基准（如 SWE-bench Pro、SWE Atlas、DeepSWE 和 SWE-marathon）正不断拉长任务跨度，试图通过更复杂的功能规格和更大的代码改动范围来检验编程智能体长达数小时甚至数天的自主开发能力。然而，这种设定默认所有需求和接口细节都在初始提示中一次性完整给出。针对真实编程智能体会话的大规模研究（SWE-chat）表明，现实开发几乎不是“一次给全规格、全程自主交付”的模式：开发者往往先给出简短模糊的高层想法，随后在审查智能体方案和代码改动的过程中不断提出批评、精确 API 约束与新增需求，形成“目标发现 → 规划 → 批准 → 实现 → 修改 → 提交”的反复迭代闭环。

尽管此前已有引入人在回路（user-in-the-loop）的编程基准（如 Ambig-SWE、HiL-bench、LHAW），但它们大多仍从相对清晰的任务描述出发，仅留出局部缺口等待智能体提问，且用户模拟器通常只是静态 API 调用，无法像真实工程师一样查看仓库代码或审查改动；另一类多轮基准（如 SlopCodeBench、CodeClash）则采用预先写死的确定性回合脚本，剥离了真实人机协作中的模糊性与动态博弈。之所以一直缺乏高保真的交互式长程 SWE 评测，既在于难以忠实复现真实开发者的沟通节奏，也在于难以在不污染评测客观性的前提下让模拟用户深度介入代码工作区。

依托 SWE-chat 沉淀的真实用户交互模式与 Harbor/Modal 容器化沙箱能力，本文绕开静态问答式模拟与确定性多轮脚本，构建了端到端的用户驱动长程编程测试床。**核心 idea：保持原前沿 SWE 基准的代码仓库与客观验证器不变，通过一个基于真实数据建模且拥有工作区只读 shell 权限的智能体用户模拟器，将单轮完整规格转化为多轮渐进披露与代码审查会话，从而独立度量编程智能体在真实协作中的意图发现与迭代演进能力。**

## 方法详解

### 整体框架
SWE-Interact 从 SWE-bench Pro、SWE Atlas（Refactoring）和 DeepSWE 三个前沿单轮基准中各人工精选 25 个包含多层需求和复杂约束的任务（共 75 题），保留各自原有的 Docker 环境、代码仓库和单元测试/评分细则验证器，将任务重构为由 Harbor 编排的多轮人机协作会话。智能体启动时仅收到用户的模糊高层概述，通过 MCP 提供的 `ask_user` 工具与运行在独立容器中的用户模拟器持续沟通、提交规划与中间代码修订；用户模拟器则基于隐藏的完整任务规格和真实开发者画像，利用只读 shell 工具审查智能体工作区并逐轮释放细化要求，最终由原始验证器对智能体提交的最终代码打分，并结合配套诊断体系量化轨迹中的目标发现、失败模式与代码演进质量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["75 个单轮 SWE 基准任务<br/>原始仓库 + 完整规格 + 客观验证器"] --> B["真实会话画像与渐进披露<br/>Expert Nitpicker + Vibecoding"]
    B --> C["双容器隔离与工作区工具框架<br/>智能体 ask_user ↔ 用户 git/grep/sed/find"]
    C -->|多轮审查与追加约束| D["检查点驱动交付与盲评协议<br/>PLAN.md + 逐轮 Commit → 原验证器"]
    D -->|未满足全部需求| C
    D -->|需求移交完毕并提交| E["多维度轨迹诊断体系<br/>目标发现 + 失败审计 + 代码演化"]
```

### 关键设计

**1. 真实会话画像与渐进披露：把静态问答机变成像资深工程师一样挑剔的真实用户**

传统多轮基准的模拟用户往往过于配合、语言冗长，或一经询问就一次性倾倒全部规格，导致评测结果虚高。本文直接基于 SWE-chat 上数千条真实编程会话的统计分布，将用户画像作为基准的一等公民进行建模，选取现实中出现频率最高的交互模式与角色组合：在交互模式上采用 **vibecoding**（智能体编写超过 99% 的代码，用户不直接改代码），在用户角色上采用 **Expert Nitpicker**（资深开发者画像）。

该画像下的模拟用户开场只给出简短、口语化、欠规格的总体意图，要求智能体先探索仓库并给出计划；在后续轮次中，它不会一次性抛出所有接口约束，而是严格关注对外可见的 API 签名、边界行为与命名细节，每次只围绕当前审查发现的问题给出直接、挑剔的修改意见并逐步引入新需求，直到完整任务目标全部移交且达到满意标准。

**2. 双容器隔离与工作区工具框架：让模拟用户能像真人一样查代码、看 diff 再给反馈**

静态 LLM 用户无法看到代码库实际改动，只能依据智能体的口头汇报做判断，容易被智能体“报喜不报忧”或细节遗漏误导。SWE-Interact 在 Harbor 框架和 Modal 沙箱上采用严格的双容器隔离架构：求解智能体运行在工作区容器内，使用各模型原生脚手架（OpenAI 用 Codex CLI，Anthropic 用 Claude Code，Kimi 用 Kimi CLI，Gemini 用 OpenCode），并且只能通过 MCP 托管的 `ask_user` 工具向用户发消息；用户模拟器则运行在独立容器中，持有完整任务目标与画像提示，防止求解智能体窥探隐藏规格。

每当求解智能体调用 `ask_user` 汇报进展或请求反馈时，用户工具框架会自动向用户模拟器推送一份工作区改动快照，并向其开放面向智能体工作区的受限只读 shell 工具（支持 `git`、`grep`、`sed`、`find` 等命令）。这使模拟用户升级为真正具备工作区上下文的智能体审查者，能够主动搜索仓库、核对符号定义与实现差异，给出精准定位到具体 API 和文件的批判性反馈。

**3. 检查点驱动交付与盲评协议：隔离“交互难度”并防止模拟器迎合导致评分失真**

如果由模拟用户的主观“满意”作为任务成功标准，极易受到模拟器偏差和过度宽容的干扰。SWE-Interact 坚持 **verifier-blind（验证器盲评）** 原则：用户模拟器既看不到测试用例也不决定最终得分，只负责按照原任务规范把需求逐步交付完毕；一旦求解智能体完成提交，Harbor 直接调用原基准的单元测试与评分细则验证器给出客观通过率。由于任务本身、代码环境与验证器均与单轮基线完全一致，单轮与多轮之间的得分差能够干净地分离出“多轮交互与需求发现”带来的真实难度增量。

同时，执行协议要求求解智能体在规划阶段将初始方案保存为 `PLAN.md` 并提交，之后每响应一轮用户反馈都提交一次中间代码 revision，并在结束前提交最终测试补丁。这种检查点机制为下游细粒度轨迹分析保留了完整的状态快照。

**4. 多维度轨迹诊断体系：拆解模型究竟是没问出需求、写出了 Bug 还是反复返工**

仅有最终的 Resolve Rate 无法区分模型失败的根因。本文构建了三套互补的轨迹诊断工具：其一是**目标发现评分（Goal Discovery）**，先用 GPT 5.5 high 将完整任务说明拆解为原子级子目标评分细则，再用 Sonnet 4.6 high 对同一套细则分别给初始 `PLAN.md`（规划覆盖率）和每次中间提交（累计实现覆盖率）打分，刻画模型从模糊开场到逐轮收敛的全生命周期；其二是**语义失败模式审计**，由 GPT 5.5 对 287 条失败轨迹按五类非互斥标签（技术实现 Bug、遗忘先前需求、误解或错误假设、回归破坏旧功能、用户模拟器遗漏需求）进行独立归因。

其三是**代码演化与返工度量**（Appendix A.7），利用逐轮提交记录衡量前期规划质量与修改克制程度。记第 $t$ 轮修订补丁的增删总行数为 $c_t = a_t + d_t$，最终提交相对初始仓库的总改动行数为 $f$，定义返工开销（ChurnOverhead）与后期改动占比（LateChangeShare）：

$$\mathrm{ChurnOverhead} = \frac{\sum_{t=1}^{T} c_t - f}{f}, \qquad \mathrm{LateChangeShare} = \frac{\sum_{t=2}^{T} c_t}{\sum_{t=1}^{T} c_t}$$

前者衡量超出最终净改动的额外无效编辑量，越低说明跨轮返工越少；后者衡量首次实现之后发生的改动比例，越低说明智能体在首版实现中就抓住了更多核心方向，减轻用户的代码审查负担。

### 一个完整示例
以 DeepSWE 中的 `kcp-go` 流多路复用任务（`deepswe_kcp-go-multiplexed-kcp-s`）为例：在中性基线用户下，模拟器开场便一次性给出几乎完整的流控与优先级规格，智能体仅经 1 次计划确认、提交 1 个实现 commit（`51cf58a`）后用户便直接放行“Looks good, ship it”。

而在 SWE-Interact 的 Expert Nitpicker 画像下，模拟器开场只描述“需要在 `kcp-go` 上加一层多路复用，让单连接承载多个独立有序流”，并让智能体先看仓库风格再出计划。随后模拟器在多轮审查中逐层收紧对外接口约束：先在计划阶段要求构造函数 `NewMuxSession` 必须返回 error；待智能体提交首版实现（`c4570b5`）后，审查发现配置面不对，要求重写 `MuxConfig` 字段（提交 `ca60025`）；接着指出 SNMP 计数器多写了未要求的字段且字节口径需限定为 payload（提交 `6bc5422`）；再依次纠正流打开方法签名（要求单一带优先级参数的方法而非拆成两个方法，提交 `90a4c32`）以及补全 `MuxStream` 上缺失的对等流 ID 查询方法（提交 `414f8fa`）。整个交互节奏与 SWE-chat 真实资深开发者重构 SQLite Schema 的多轮对话高度一致。

## 实验关键数据

### 主实验
所有模型均在适用时开启 high reasoning effort，单轮基线运行 1 次（75 题），多轮结果取 Opus 4.7 与 GPT 5.5 两版用户模拟器的均值（每模型共 150 次试验；括号内为相对单轮基线的变化）。

| 模型 | 单轮 Resolve | 多轮 Resolve（变化） | 多轮 95% CI | 单轮→多轮 Steps | 单轮→多轮 Tokens（非缓存） | 单轮→多轮 Cost |
|------|--------------|----------------------|-------------|-----------------|----------------------------|----------------|
| Opus 4.8 | 50.7% | 26.7% (-24.0 pp) | [20.2, 34.3] | 56.1 → 180.9 (3.2×) | 0.17M → 0.35M (2.1×) | $5.09 → $11.80 (2.3×) |
| GPT 5.5 | 48.0% | 24.7% (-23.3 pp) | [18.5, 32.1] | 108.6 → 424.8 (3.9×) | 0.14M → 0.36M (2.6×) | $2.78 → $9.84 (3.5×) |
| Sonnet 4.6 | 21.3% | 18.8% (-2.5 pp) | [13.2, 25.7] | 53.6 → 174.6 (3.3×) | 0.15M → 0.24M (1.6×) | $2.96 → $6.10 (2.1×) |
| Gemini 3.5 Flash | 29.3% | 17.3% (-12.0 pp) | [12.1, 24.2] | 72.4 → 217.2 (3.0×) | 0.55M → 1.53M (2.8×) | $2.55 → $7.40 (2.9×) |
| Kimi K2.6 | 25.3% | 14.7% (-10.7 pp) | [9.9, 21.2] | 85.5 → 144.4 (1.7×) | 1.19M → 5.37M (4.5×) | n/a |

（注：表 1 报告 Sonnet 4.6 多轮解决率为 18.8%，附录表 4 汇总 28/150 为 18.7%，属四舍五入差异。）

### 消融实验

**用户画像消融（Opus 4.7 模拟器下，中性基线 Neutral vs. 本文 Expert Nitpicker）**：

| 模型 | Resolve（Neutral → Ours） | Avg. Steps（Neutral → Ours） | Avg. Turns（Neutral → Ours） |
|------|---------------------------|------------------------------|------------------------------|
| GPT 5.5 | 29.3% → 25.3% (-4.0 pp) | 265.0 → 339.7 (+28.2%) | 3.67 → 6.99 (+90.5%) |
| Opus 4.8 | 29.3% → 22.7% (-6.7 pp) | 108.7 → 161.4 (+48.5%) | 3.60 → 6.88 (+91.1%) |
| Sonnet 4.6 | 25.3% → 20.0% (-5.3 pp) | 113.9 → 155.8 (+36.8%) | 3.97 → 7.81 (+96.7%) |
| Gemini 3.5 Flash | 17.3% → 14.7% (-2.7 pp) | 148.7 → 202.1 (+35.9%) | 3.32 → 6.47 (+94.9%) |
| Kimi K2.6 | 13.3% → 14.7% (+1.3 pp) | 164.9 → 144.8 (-12.2%) | 2.39 → 2.97 (+24.3%) |

**用户模拟器骨干模型消融（Opus 4.7 vs. GPT 5.5 作为模拟用户）**：

| 求解模型 | Resolve（Opus 4.7 / GPT 5.5） | Steps（Opus 4.7 / GPT 5.5） | 交互轮数（Opus 4.7 / GPT 5.5） | 用户工具调用（Opus 4.7 / GPT 5.5） |
|----------|-------------------------------|-----------------------------|--------------------------------|------------------------------------|
| Opus 4.8 | 22.7% / 30.7% | 161.40 / 200.32 | 6.88 / 11.81 | 19.45 / 90.33 |
| GPT 5.5 | 25.3% / 24.0% | 339.73 / 509.91 | 6.99 / 12.93 | 23.79 / 120.35 |
| Gemini 3.5 Flash | 14.7% / 20.0% | 202.11 / 232.21 | 6.47 / 9.92 | 18.43 / 61.25 |
| Sonnet 4.6 | 20.0% / 17.6% | 155.84 / 193.39 | 7.81 / 14.70 | 22.77 / 115.57 |
| Kimi K2.6 | 14.7% / 14.7% | 144.77 / 144.09 | 2.97 / 3.73 | 4.95 / 12.43 |

### 关键发现
- **单轮强不等于多轮强，且资源开销剧增**：最强的 Opus 4.8 和 GPT 5.5 在单轮下解决率达 50.7% 与 48.0%，切到多轮交互后腰斩至 26.7% 与 24.7%，同时步数暴涨 3.2×–3.9×、成本增加 2.3×–3.5×。平均每次试验约有 7 轮用户消息，最长轨迹高达 27 轮消息、332 次用户工具调用和超 1,000 步智能体操作。
- **“问出需求”远不足以“写对代码”**：目标发现曲线显示，强模型面对模糊开场也能通过探索仓库在 `PLAN.md` 覆盖超 80% 潜在目标，并在多轮反馈后收敛至 >90% 目标覆盖率（如 OpenLibrary 作者导入任务中 GPT 5.5 规划得 96/100，而 Gemini 3.5 Flash 仅 19/100）；但几乎所有模型在首版实现时都会较计划分数明显下滑，且即便最终目标覆盖率超过 90%，仍大量未通过验证器。
- **主要失败源于技术失误与遗忘旧约束**：对 287 条失败轨迹的语义审计表明，**技术实现 Bug** 与 **遗忘先前需求** 各占全部失败标签约三分之一，**误解/错误假设** 占约 14%，**用户模拟器遗漏需求** 占约 12%（提示基准存在一定比例的假阴性）。强模型如 Opus 4.8 具有显著更低的 ChurnOverhead 与 LateChangeShare，返工更少；而弱模型如 Kimi K2.6 常在首次用户纠偏后便草率提交，轮均交互仅 2.97–3.73 次。
- **用户画像与模拟器能力直接左右评测保真度**：相比中性提示，Expert Nitpicker 画像使交互轮数几乎翻倍（+90% 以上）、4/5 模型解决率下降 2.7–6.7 pp；而 GPT 5.5 作为模拟用户时遵循画像更好，工作区工具调用量是 Opus 4.7 的 4–5 倍（如面对 GPT 5.5 求解器达 120.35 次 vs. 23.79 次），能给出更细致的代码级审查，进而把 Opus 4.8 和 Gemini 3.5 Flash 的最终解决率分别推高了 8.0 pp 和 5.3 pp。

## 亮点与洞察
- **验证器盲评 + 单多轮同源对照**：直接复用现有高难 SWE 基准的 Docker 环境与原验证器，让模拟用户只管渐进交付需求不管打分，既消除了 LLM-as-a-judge 的迎合偏差，又精准隔离了“交互协作”这一独立能力维度。
- **将用户模拟器升级为工作区智能体**：通过双容器隔离与只读 shell 权限，使模拟用户能够像真实资深工程师一样跑 `git`/`grep` 检查代码细节，打破了过往交互评测中“用户盲听智能体汇报”的失真瓶颈。
- **多维度过程诊断优于单一通过率**：将 `PLAN.md` 与逐轮 commit 纳入目标发现曲线、失败归因和 ChurnOverhead/LateChangeShare 返工指标，清晰揭示了“过早放弃”“遗忘早期约束”“过度返工”等真实开发痛点，这一诊断范式可直接迁移到数据科学、系统运维等其他多轮交互智能体基准中。

## 局限与展望
- **用户画像单一且权限受限**：当前版本仅覆盖了 SWE-chat 中最常见的 `Expert Nitpicker + vibecoding` 组合，且模拟用户仅能执行只读搜索命令，尚未涵盖初级开发者、需求摇摆型用户，以及用户亲自改代码、跑测试的双向协作场景。
- **模拟器自身仍存在约 12% 的漏述误差**：失败审计中“Missing user requirement”占约 12%，说明即便强模型做模拟器也偶发未披露必要规格的情况，造成基准假阴性；且不同模拟器骨干（Opus 4.7 vs. GPT 5.5）对同一求解器的分数影响可达 8 pp，评测结果对模拟器模型存在明显敏感性。
- **评估成本高与单轮样本方差**：单次多轮试验成本高达 $6–$12，作者因此仅对单轮基线跑了 1 次、多轮也仅基于 75 题跑了 2 轮（Wilson 95% CI 宽度约 12–14 pp）；未来可探索专用轻量级用户模拟器（User LM）以降低评测成本并提高跨次运行的一致性。

## 相关工作与启发
- **vs Ambig-SWE / HiL-bench / LHAW**：这些基准同样关注软件工程中的欠规格与澄清，但初始提示往往较完整且用户模拟器是无法检视工作区的静态问答接口；SWE-Interact 从高度模糊的开场出发，引入数据驱动画像和工作区只读工具，把测试重心从“知道该提问”推进到“多轮意图发现 + 迭代代码演进”。
- **vs SlopCodeBench / SWE-EVO / CodeClash**：这类基准通过预设的多回合任务序列评测长程状态保持与代码退化，但回合是确定性且与智能体行为无关的；SWE-Interact 的每轮反馈动态取决于智能体当前工作区的真实改动，更贴近真实人机闭环。
- **vs $\tau$-bench / $\tau^2$-Bench**：$\tau$-bench 系列率先在通用工具调用领域建立了潜目标 + 模拟用户 + 终态验证的评测范式；SWE-Interact 将该范式成功迁移至高复杂度、长程代码仓库场景，并通过双容器只读工具和代码演化指标补齐了软件工程特有的审查与返工维度。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 巧妙将现有单轮高难 SWE 基准重构为由真实画像和工作区工具驱动的多轮协作测试床，切中真实开发与基准评测脱节的核心痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 5 个前沿/开源模型、单多轮对照、画像消融、模拟器骨干消融以及 287 条失败轨迹深度审计，唯一遗憾是任务总量 75 题导致置信区间偏宽。
- 写作质量: ⭐⭐⭐⭐☆ 叙事清晰克制，架构与轨迹对比直观，附录详实补充了置信区间、真实会话对照与代码演化公式。
- 价值: ⭐⭐⭐⭐⭐ 为下一代编程智能体确立了独立于单轮自主编码的“人机协作与迭代精炼”评测坐标，对工业界编程助手研发极具指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SaaSBench: Exploring the Boundaries of Coding Agents in Long-Horizon Enterprise SaaS Engineering](../../NeurIPS2026/code_intelligence/saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s.md)
- [\[NeurIPS 2026\] SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks](../../NeurIPS2026/code_intelligence/slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative.md)
- [\[ACL 2025\] UTBoost: Rigorous Evaluation of Coding Agents on SWE-Bench](../../ACL2025/code_intelligence/utboost_rigorous_evaluation_of_coding_agents_on_swe-bench.md)
- [\[NeurIPS 2026\] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](../../NeurIPS2026/code_intelligence/swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)
- [\[ICML 2026\] SWE-rebench V2: Language-Agnostic SWE Task Collection at Scale](../../ICML2026/code_intelligence/swe-rebench_v2_language-agnostic_swe_task_collection_at_scale.md)

</div>

<!-- RELATED:END -->
