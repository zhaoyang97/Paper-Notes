---
title: >-
  [论文解读] LongHarness: Advancing Agentic Reasoning over 100M-Token Corpora via Stateful Evidence Management
description: >-
  [ICLR 2027][LLM Agent][长上下文推理] 本文提出免训练、模型无关的智能体运行框架 LongHarness，通过将可溯源的持久证据库与动态演化的结论状态显式解耦并双向耦合，在 100M 词元级超长语料推理任务 OfficeQA Pro V1/V2 上分别领先最强竞品框架 Claude Code 12.0 个百分点和 Codex 18.9 个百分点。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "长上下文推理"
  - "智能体运行框架"
  - "证据生命周期管理"
  - "状态化推理"
  - "语料级问答"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LongHarness: Advancing Agentic Reasoning over 100M-Token Corpora via Stateful Evidence Management

**会议**: ICLR 2027  
**arXiv**: [2610.13075](https://arxiv.org/abs/2610.13075)  
**OpenReview**: [https://openreview.net/forum?id=6BgHc3SjtG](https://openreview.net/forum?id=6BgHc3SjtG)  
**领域**: LLM Agent  
**关键词**: 长上下文推理, 智能体运行框架, 证据生命周期管理, 状态化推理, 语料级问答  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi/](https://papernotes.org/ICLR2027/llm_agent/longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi/)  

## 一句话总结
本文提出免训练、模型无关的智能体运行框架 LongHarness，通过将可溯源的持久证据库与动态演化的结论状态显式解耦并双向耦合，在 100M 词元级超长语料推理任务 OfficeQA Pro V1/V2 上分别领先最强竞品框架 Claude Code 12.0 个百分点和 Codex 18.9 个百分点。

## 研究背景与动机
真实世界的文档问答往往需要跨越多份不断演化的文档集合搜集并整合分散证据，其总规模远超单个大语言模型的上下文窗口。即便长窗口模型能把更多文本塞进单次调用，模型对证据位置和干扰项依然高度敏感；因此，主流方案转向让智能体通过多轮搜索、局部阅读与外部存储来渐进式获取信息。作者将这一语料级长上下文推理过程拆解为三个层级：证据检索（L1，定位相关片段并过滤干扰）、证据编辑（L2，筛选、调和并修正已读证据）以及证据转化（L3，基于采纳的证据计算并生成最终答案）。

现有长上下文后训练方法（如 LongRLVR、MAVEN）和通用智能体框架（如 Claude Code、Codex、RLM、MemGPT）虽然增强了文档访问与记忆保存能力，但「已获取证据」和「演化中的结论」大多仍然混杂在不断膨胀的交互历史、自由文本笔记或瞬时推理链中。在 100M 词元级别的语料上，这种隐式状态管理会诱发两种相互强化的失效模式：一是无界探索（unbounded exploration），即智能体不断发起检索并拉长历史，却始终没有填补决定答案的关键信息缺口，最终耗尽轮次预算；二是证据状态漂移（evidence-state drift），即早期读到的约束或后期发现的数据更正未能同步回后续推理，导致最终决策建立在过时或残缺的证据之上。更糟的是，状态漂移会掩盖哪些缺口其实已经解决，反过来迫使智能体重复检索，使历史进一步膨胀、有效证据更难找回。

针对这一症结，作者认为语料级长上下文推理的核心不应只是把检索工具交给模型，而是显式管理支撑最终决策的证据生命周期。**核心 idea：将可溯源的证据存储（EvidenceBank）与动态结论状态（Conclusion State）分离为两个耦合的持久运行时状态，用未解决的结论缺口定向驱动下一轮检索，并用经过校验和生命周期管理的新证据反向修正结论，从而在免训练的运行时框架内打通检索、编辑与转化三阶段。**

## 方法详解

### 整体框架
LongHarness 面向外部大规模文档集合构建了一个受控的智能体交互环境。给定问题、文档地图以及剩余预算，单智能体策略在每轮同时输出一个环境动作和可选的结论更新；环境执行检索、受限阅读、证据库变更、确定性计算或最终提交，并在严格校验动作格式、来源引用和预算约束后返回观测结果。整个闭环由「证据–结论协同演化」和「证据生命周期管理」两大机制驱动，前者负责让缺口引导搜索、证据修正结论，后者保证进入证据库的每条陈述都可溯源且版本清晰。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["问题 + 外部文档地图"] --> B["证据–结论协同演化<br/>未解缺口驱动搜索与阅读"]
    B --> C["证据生命周期管理<br/>溯源入库、替代修订与撤回"]
    C --> D["受控交互与延迟更新协议<br/>引用校验并在观测后更新结论"]
    D -->|仍有未解缺口| B
    D -->|缺口收敛且引用有效| E["确定性计算与最终答案提交"]
```

### 关键设计

**1. 证据–结论协同演化：用显式缺口遏制无界探索**

通用智能体框架容易陷入盲目翻找，根本原因在于「已经读到的事实」和「当前推断出的假设及缺口」都埋在长对话历史里，模型很难看清下一步到底还缺什么。LongHarness 将这两种状态彻底拆开：`EvidenceBank` 只保存从已读原文中抽取、绑定字符偏移量的客观陈述；`Conclusion State` 则专门记录模型基于现有证据形成的已确立论断（`established`）、待验证假设（`hypotheses`）以及未解决的信息缺口（`open`），每条论断都显式指向支撑它的证据编号。在推理循环中，两种状态按如下依赖关系交替演进：

$$E^{+} = \mathcal{A}_{\theta}(q, D, E, C), \qquad C^{+} = \mathcal{R}_{\theta}(q, E^{+}, C)$$

其中 $\mathcal{A}_{\theta}$ 表示由当前结论状态引导的探索与证据入库，$\mathcal{R}_{\theta}$ 表示依据最新活跃证据修订结论状态。具体到动作层面，当 `Conclusion State` 中存在竞争假设或未解缺口时，策略会据此构造更有针对性的检索词与阅读范围；而一旦新证据入库，模型会重新审视受影响的论断，决定是保留、补充限定条件还是推翻重写。相比自由文本工作笔记，这种结构化的双向反馈把「还差什么才能定案」始终摆在当前状态栏里，避免了漫无目的的重复搜索。

**2. 证据生命周期管理：用可溯源修订消除状态漂移**

多源文档常出现不同版本报表、勘误说明或口径差异，如果只是把检索结果不断追加进记忆，旧错数和修正数会同时留在上下文中干扰最终计算。LongHarness 在 `EvidenceBank` 中为每条证据建立完整的生命周期：任何候选陈述在通过 `upsert` 入库前，控制器都会强制校验它引用的原文片段是否已由之前的 `read` 操作注册，确保每条活跃证据都能回溯到确切的文档与字符位置，且持久保留在运行时状态中供后续轮次直接复用，无需再从冗长历史中重新拼接。

当新读到的文本推翻或修正了已有事实时，智能体不能原地覆盖旧记录，而必须调用 `revise`：传入替换陈述会生成一条带新不可变编号的活跃证据，同时把旧条目明确标记为「已替代（superseded）」；传入空值则直接将其「撤回（retracted）」。已替代和已撤回的条目仍保留在修订日志中以便审计，但控制器会严格禁止 `compute` 和 `final` 引用任何非活跃证据。这样一来，后期发现的更正能硬性阻断过时数值流入最终计算，从机制上抑制了证据状态漂移。

**3. 受控交互与延迟更新协议：保证状态同步与预算可控**

为了在超长语料上稳定运行而不爆上下文或引用悬空，LongHarness 定义了包含 `search`、`read`、`upsert`、`revise`、`compute`、`final` 六类操作的统一接口，并对单次交互与全局资源施加明确边界（最多 200 轮、60 次检索、100 万词元累计阅读预算、单次阅读上限 16,384 词元）。其中 `search` 只返回基于 BM25 或正则的候选位置与摘要片段，`read` 负责返回受限原文并注册来源片段 ID，从而把「定位」与「精读」解耦；`compute` 执行确定性数值计算并校验声明的证据引用，`final` 只有在答案格式合规且所有引用都解析到活跃证据和原文时才会被接受。

在状态同步时机上，框架采用了一套巧妙的延迟更新与局部合并协议：当动作不是证据库变更时，模型附带的结论更新会在执行前通过局部覆盖合并（只替换提供的列表字段，省略字段保持不变）；而当动作是 `upsert` 或 `revise` 时，结论更新会被推迟到模型观测到证据库变更结果之后再进行，且证据失效时只记录提醒而不自动删改依赖结论。这样做避免了模型在尚不知道证据是否通过校验前就提前改写结论，同时保留了完整交互历史与紧凑运行时状态的互补视图。

### 一个完整示例
以 OfficeQA Pro V1 中一道「计算 80 个月美国财政部月度支出的几何平均值」的题目（标准答案 4962.46 百万美元）为例，可以直观看到两种框架在轨迹上的分水岭。使用相同底座 GLM-5.3-Flash 时，Codex 在 22 次命令调用内就找到了目标表格，但由于没有显式记录缺失值缺口，随后触发了多达 103 次连续向后翻读（典型无界探索）；之后它先用 1942 年 5 月的旧值 4100 算出了 4958.09，虽然很快又识别出更正后的数值 4400，但在最终作答时仍沿用了先前算出的 4958.09（典型证据状态漂移，相对误差 0.088%，未通过精确匹配）。

相比之下，LongHarness 在将 4400 写入 `EvidenceBank` 后，把「跨期报表口径一致性」登记为 `Conclusion State` 中的未解缺口，驱动后续阅读不仅核实了 4400，还顺带发现了另外两处需要更正的条目；在所有证据完成修订并同步到结论状态后，模型再调用确定性计算，仅用 10 次策略动作就准确返回了 4962.46。

## 实验关键数据

### 主实验
实验在四个基准上展开：OfficeQA Pro V1（697 篇文档，约 100M 词元，133 题）和 V2（1,435 篇文档，语料翻倍且侧重多源复合统计，90 题）考察无预设文档的外部语料级推理；AA-LCR 1.1（100 题，平均 99K 词元上下文）和 LongBench v2 Long 子集（108 题，132K–1.38M 词）考察给定超长上下文的推理。所有框架均严格固定底座模型（GLM-5.3-Flash 与 Qwen3.8-Flash）进行受控对比。

| 底座模型 | 系统 / 框架 | OfficeQA Pro V1 (Exact) | OfficeQA Pro V2 (Exact) | AA-LCR 1.1 (Exact) | LongBench v2 Long (Exact) | 四基准均值 (Avg.) |
|---|---|---|---|---|---|---|
| 多模型直接推理（最高） | BM25 + 256K 窗口 | 23.2% | 5.6% | — | — | — |
| GLM-5.3-Flash | 直接推理（无框架） | 15.8% | 4.4% | — | — | — |
| GLM-5.3-Flash | 最强竞品框架（单轮主表） | 48.2% (Claude Code) | 42.2% (Codex) | 79.0% | 69.4% | — |
| GLM-5.3-Flash | **LongHarness（本文）** | **60.2%** (+12.0) | **61.1%** (+18.9) | **84.0%** (+5.0) | **75.9%** (+6.5) | **70.3%** |
| Qwen3.8-Flash | 最强竞品框架（单轮主表） | 53.4% (Claude Code) | 50.0% (Codex) | 83.0% | 69.5% | — |
| Qwen3.8-Flash | **LongHarness（本文）** | **61.7%** (+8.3) | **51.1%** (+1.1) | **87.0%** (+4.0) | **76.9%** (+7.4) | **69.2%** |

为评估单次运行的随机波动，附录还报告了 GLM-5.3-Flash 在各框架下的 3 次独立运行均值与标准差（%）：

| 框架（GLM-5.3-Flash，3 次运行均值 ± 标准差） | OfficeQA Pro V1 | OfficeQA Pro V2 | AA-LCR 1.1 | LongBench v2 Long |
|---|---|---|---|---|
| RLM | 45.36 ± 2.64 | 36.30 ± 4.49 | 55.33 ± 3.06 | 60.80 ± 1.92 |
| Claude Code | 49.37 ± 1.57 | 32.59 ± 4.21 | 80.33 ± 2.31 | 63.27 ± 1.41 |
| Codex | 46.62 ± 0.76 | 41.11 ± 4.00 | 76.33 ± 4.04 | 69.13 ± 0.53 |
| **LongHarness（本文）** | **59.90 ± 0.43** | **59.63 ± 1.28** | **84.00 ± 2.00** | **75.31 ± 1.93** |

### 消融实验
作者在 OfficeQA Pro V1/V2 上使用 GLM-5.3-Flash 对五个核心组件做了系统消融（$\Delta$ 为相对完整版下降的百分点，按舍入前计算）：

| 变体配置 | OfficeQA Pro V1 (Exact) | V1 $\Delta$ | OfficeQA Pro V2 (Exact) | V2 $\Delta$ | 说明 |
|---|---|---|---|---|---|
| **LongHarness（完整版）** | **60.2%** | — | **61.1%** | — | 完整证据库 + 结构化结论双向演化 |
| w/o Persistent States | 55.6% | -4.5 | 53.3% | -7.8 | 移除证据库与结论状态，仅保留交互历史 |
| w/o Evidence–Conclusion Coevolution | 54.9% | -5.3 | 51.7% | -9.4 | 保留证据库，移除结论状态及检索反馈 |
| Naive Evidence Accumulation | 56.4% | -3.8 | 51.1% | -10.0 | 保留结论反馈，但证据库仅允许只增不改 |
| w/o Explicit Conclusion-Guided Exploration | 55.6% | -4.5 | 53.3% | -7.8 | 保留双状态，但移除用缺口指导检索的指令 |
| Generic Working Notes | 53.4% | -6.8 | 53.3% | -7.8 | 保留证据库，用自由文本笔记替代结构化结论 |

此外，作者用 GPT-5.6-Luna（temperature=0）对错误轨迹做了三阶段条件成功率审计，其中 $r_1 = P(E_1)$ 为证据检索覆盖率，$r_2 = P(E_2 \mid E_1)$ 为条件证据采纳/编辑成功率，$r_3 = P(E_3 \mid E_1, E_2)$ 为条件答案转化率：

| 证据层级（GLM-5.3-Flash） | V1: Claude Code | V1: Codex | V1: **LongHarness** | V2: Claude Code | V2: Codex | V2: **LongHarness** |
|---|---|---|---|---|---|---|
| L1 检索覆盖率 ($r_1$) | 85.0% | 72.2% | **85.0%** | 72.2% | 76.7% | **87.8%** |
| L2 证据编辑 ($r_2$) | 85.8% | 83.3% | **87.6%** | 84.6% | 78.3% | **87.3%** |
| L3 答案转化 ($r_3$) | 66.0% | 77.5% | **80.8%** | 58.2% | 70.4% | **79.7%** |

### 关键发现
- **证据修订在多源冲突场景下贡献最大**：当语料翻倍且需要跨文档拼装数据时（OfficeQA Pro V2），把证据库退化为「只增不改」（Naive Evidence Accumulation）会暴跌 10.0 个百分点，是所有消融中 V2 掉点最惨重的一项；移除结论状态协同演化则掉点 9.4 个百分点，说明「能改旧证据」与「靠缺口导向搜」缺一不可。
- **结构化结论显著优于自由文本笔记**：即便是同样可以写下结论、未解问题和证据编号的可编辑自由文本笔记（Generic Working Notes），在 V1 和 V2 上也分别比完整版低 6.8 和 7.8 个百分点，印证了显式区分 `established`、`hypotheses` 和 `open` 字段对模型注意力的约束价值。
- **交互轮次随任务难度扩展更平缓，且方差更低**：从 V1 到 V2，中位交互轮次在 Claude Code 上从 21 轮飙升至 116 轮，Codex 从 19 轮增至 43 轮（且 21.1% 的 V2 题目耗尽了 200 轮上限），而 LongHarness 仅从 22 轮温和增至 30 轮。同时，3 次重复运行的标准差在 OfficeQA Pro V1/V2 上仅为 0.43 和 1.28 个百分点，远低于 Claude Code（1.57 / 4.21）和 Codex（0.76 / 4.00）。
- **跨底座增益幅度存在差异**：在 Qwen3.8-Flash 上，LongHarness 在 V1 上领先最强竞品 8.3 个百分点，但在 V2 上对 Codex 的优势收窄到 1.1 个百分点（51.1% vs 50.0%），说明框架收益仍受底座模型指令遵循与多源推理能力的影响。

## 亮点与洞察
- **把长上下文问答抽象为「证据生命周期管理」**：作者跳出了「把上下文窗口撑大」或「把检索器做强」的常规视角，通过 L1 检索、L2 编辑、L3 转化的三阶段条件概率审计，精确定位出强框架在 V2 上失分的核心在于检索后的证据维护与转化断层。
- **「证据只存原文陈述、结论只存推理缺口」的强解耦设计**：许多记忆增强智能体会把摘要和推测揉进同一个记忆块，导致错误假设自我强化。LongHarness 用不可变 ID + 替代/撤回机制管证据，用局部合并的缺口列表管结论，并在 `compute`/`final` 阶段硬校验活跃引用，这一模式完全可以迁移到金融尽调、法律合同审查、代码库排错和深度研究（Deep Research）智能体中。
- **以极低方差换取高上限的工程克制**：不依赖额外 RL/SFT 训练，也不引入多智能体通信开销，单智能体配合受控状态契约就大幅压缩了长程探索的轮次膨胀与运行方差。

## 局限与展望
- **历史不做截断压缩，受限于模型单次请求上下文上限**：LongHarness 虽然把累计阅读量控制在 100 万词元以内，但每次请求都会把完整交互历史原样拼入 prompt；一旦多轮推理本身触发接口上下文超限，整条轨迹就会因 `model_request_failed` 直接判错。未来可探索在保留 `EvidenceBank` 与 `Conclusion State` 的前提下安全折叠早期原始观测。
- **控制器只查引用合法性，不核验语义忠实度与算式操作数**：框架能验证引用的证据 ID 是否仍处于活跃状态，但无法自动校验入库陈述是否忠实原文，也不校验 `compute` 里的字面数字是否与所引证据的数值一致；这两环仍依赖底座模型自身判断，若引入轻量级数值对齐校验器有望进一步提升 L3 转化率。
- **实验覆盖面与成本统计仍有限**：主实验仅在两个 Flash 级底座模型上验证，且未系统对比不同框架的实际 token 消耗与端到端延迟；同时在 Qwen3.8-Flash 的 V2 任务上优势明显缩小，框架与不同能力层级模型（如旗舰推理模型）的耦合效应值得进一步剖析。

## 相关工作与启发
- **vs 通用编程智能体框架（Claude Code / Codex / RLM）**：这些框架通过文件搜索、Shell 命令或持久化 Python REPL 处理超长文档，但证据与阶段性结论隐式埋在会话历史里，在跨文档修订场景下易出现轮次暴涨与状态漂移；LongHarness 通过显式双状态和生命周期约束显著降低了轮次膨胀并提升准确率，但牺牲了任意编写脚本处理非文本文件的灵活性。
- **vs 记忆管理与证据账本框架（MemGPT / LedgerMind / ReContext）**：MemGPT 侧重分层记忆换入换出，ReContext 侧重重放已找到但未使用的证据，LedgerMind 用溯源检查和事件触发修复来修正无依据或冲突的论断，但仍可能出现「现有论断都有依据、却漏掉关键前提」的盲区；LongHarness 进一步引入未解缺口驱动的双向协同演化，把证据审计前置为下一步搜索的指南针。
- **vs 长上下文强化学习后训练（LongRLVR / MAVEN / Memory-R2）**：后训练方法通过奖励正确证据块或记忆编辑操作来内化能力，但需要昂贵的轨迹采样与模型重训；LongHarness 完全工作在免训练的推理运行时层，且两者天然正交——未来可将 LongHarness 的结构化状态轨迹用于训练更强的原生证据管理策略。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 问题诊断精准，将证据库生命周期管理与未解结论缺口双向耦合的思路简洁且直击要害。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 100M 级外部语料与超长给定上下文四项基准，并配有完整消融、3 次重复运行方差分析与三阶段轨迹审计，唯独缺少 token 成本对比与更多旗舰底座测试。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑层层递进，从失效模式抽象到状态契约、算法伪代码与具体案例均清晰克制，读完即可复现核心机制。
- 价值: ⭐⭐⭐⭐⭐ 对所有长程信息检索与深度研究类 Agent 的运行时架构设计都具有直接的工程参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Rethinking Reasoning-Intensive Retrieval: Evaluating and Advancing Retrievers in Agentic Search Systems](../../ACL2026/llm_agent/rethinking_reasoning-intensive_retrieval_evaluating_and_advancing_retrievers_in_.md)
- [\[ICLR 2027\] Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents](memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents.md)
- [\[ICLR 2026\] MedAgent-Pro: Towards Evidence-based Multi-modal Medical Diagnosis via Reasoning Agentic Workflow](../../ICLR2026/llm_agent/medagent-pro_towards_evidence-based_multi-modal_medical_diagnosis_via_reasoning_.md)
- [\[ACL 2025\] Agentic Reasoning: A Streamlined Framework for Enhancing LLM Reasoning with Agentic Tools](../../ACL2025/llm_agent/agentic_reasoning_tools.md)
- [\[ACL 2026\] ZARA: Training-Free Motion Time-Series Reasoning via Evidence-Grounded LLM Agents](../../ACL2026/llm_agent/zara_training-free_motion_time-series_reasoning_via_evidence-grounded_llm_agents.md)

</div>

<!-- RELATED:END -->
