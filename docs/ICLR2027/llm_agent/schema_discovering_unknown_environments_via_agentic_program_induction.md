---
title: >-
  [论文解读] Schema: Discovering Unknown Environments via Agentic Program Induction
description: >-
  [ICLR 2027][LLM Agent][交互式程序归纳] 本文提出基于交互式程序归纳（Interactive Program Induction）的智能体框架 Schema，让冻结的大语言模型在持久化工作区中将未知环境机制编码为可执行程序，并通过全历史回测认证、程序内搜索规划与逐步行前验证的闭环，在 ARC-AGI-3、DiG-bench 与 MazeBench 上达到人类水平的环境机制发现与长程探索能力。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "交互式程序归纳"
  - "智能体框架"
  - "可执行世界模型"
  - "未知环境探索"
  - "模型预测验证"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/schema_discovering_unknown_environments_via_agentic_program_induction/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/schema_discovering_unknown_environments_via_agentic_program_induction/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Schema: Discovering Unknown Environments via Agentic Program Induction

**会议**: ICLR 2027  
**arXiv**: [2609.39140](https://arxiv.org/abs/2609.39140)  
**OpenReview**: [https://openreview.net/forum?id=3IWnGo30Hq](https://openreview.net/forum?id=3IWnGo30Hq)  
**论文**: [Project Page](https://schema-harness.github.io/)  
**领域**: LLM Agent  
**关键词**: 交互式程序归纳, 智能体框架, 可执行世界模型, 未知环境探索, 模型预测验证  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/schema_discovering_unknown_environments_via_agentic_program_induction/](https://papernotes.org/ICLR2027/llm_agent/schema_discovering_unknown_environments_via_agentic_program_induction/)  

## 一句话总结
本文提出基于交互式程序归纳（Interactive Program Induction）的智能体框架 Schema，让冻结的大语言模型在持久化工作区中将未知环境机制编码为可执行程序，并通过全历史回测认证、程序内搜索规划与逐步行前验证的闭环，在 ARC-AGI-3、DiG-bench 与 MazeBench 上达到人类水平的环境机制发现与长程探索能力。

## 研究背景与动机
前沿大语言模型智能体（LLM Agent）在规则明确、流程熟悉的场景（如软件工程 SWE-bench、命令行任务 Terminal-bench、工具调用 τ-bench）中已表现出色，但在规则与目标完全未知的全新环境中仍显著落后于人类。在 ARC-AGI-3、DiG-bench 与 MazeBench 等从零探索未知机制的基准上，即便是顶尖模型在官方基础框架或通用编程框架（如 Claude Code、Codex）下，动作效率、通关率与长程探索广度依然与人类存在明显差距。

这一差距的根源在于知识表示与演化方式的根本不同。人类面对未知环境时，会像科学家一样通过观察、主动实验和推理，将零散经验抽象为显式、可检验、可复用的理论模型；而现有 LLM 智能体大多把学到的规律以自然语言笔记的形式保存在上下文窗口或外部记忆中。随着交互步数增长、上下文不断压缩和记忆被反复重写，自然语言描述极易退化、丢失细节或前后矛盾，导致智能体无法对新假设做严格回测，也难以在数万步交互之后稳定复用早期学到的机制。与此同时，WorldCoder、CWM 等早期的代码世界模型方法虽然尝试用 Python 代码建模环境动力学，但通常把 LLM 限制在预定义搜索流程（如 REx 或 MCTS）内充当代码改写算子，且依赖预设的状态表示，缺乏由智能体自主统筹状态抽象、主动实验与规划的能力。

本文的切入角度是将程序归纳与动作决策统一到同一个自主智能体框架之中，让程序本身成为智能体跨轮次、跨关卡、跨上下文压缩持久化演化的“可执行环境理论”。**核心 idea：提出交互式程序归纳（Interactive Program Induction, IPI）范式及其框架 Schema，让冻结的 LLM 自主通过“假设编码（Hypothesize）—全历史认证（Certify）—程序内规划（Plan）—逐步行前验证执行（Act with Verification）”四步闭环，持续构建、检验并复用可执行环境模型。**

## 方法详解

### 整体框架
Schema 不微调底层大语言模型，而是为冻结的 LLM 提供一个跨轮次、跨关卡、跨上下文压缩持久存在的程序工作区（存放环境程序 $P$、辅助脚本、笔记以及持续追加的完整交互历史 $\mathcal{H}_t$），并暴露一组精简的工具接口来支持四类基本操作：假设编码、全历史认证、程序内规划和带验证的执行。整个流程由 LLM 自主调度：智能体先基于交互观察编写或修订程序 $P$ 来刻画状态表示与转移规则，再通过回测工具对完整历史做一致性认证以暴露反例；模型通过检验后，智能体在程序内部零环境交互成本地搜索目标或实验方案，最后提交动作序列并在真实环境中逐步行前预测验证，一旦真实结果偏离预测立即中断并带回新证据驱动下一轮归纳。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Env["未知环境观测与历史记录"] --> Hyp["假设编码<br/>状态落地与转移规则程序 P"]
    Hyp --> Cert["全历史认证<br/>回放历史 H_t 暴露反例"]
    Cert -->|存在预测偏差| Hyp
    Cert -->|历史一致| Plan["程序内规划<br/>在 P 中零成本搜索方案"]
    Plan --> Act["逐步行前验证执行<br/>提交序列并实时比对预测"]
    Act -->|预测与观测一致| Done["推进任务并追加历史"]
    Act -->|首次失配即中断| Hyp
```

### 关键设计

**1. 假设编码：将未知环境机制形式化为统一接口的可执行程序**

自然语言笔记在长程交互中容易含糊失真，且无法直接运行校验。Schema 要求智能体将对环境的理解编写为持久化工作区中的可执行程序 $P$，涵盖两个核心部分：一是状态落地（state grounding），把原始观测解析为结构化的对象、属性、关系，并维护跨步隐含状态；二是转移规则（transition rules），刻画动作与对象交互如何改变状态及触发通关/失败反馈。框架通过统一的预测接口调用该程序：

$$(\hat{o}_{t+1}, z_{t+1}) = P(z_t, o_t, a_t)$$

其中 $z_t$ 为程序维护的内部状态（包含由历史推断的隐含信息，可在新关卡或重置时按历史重放重建），$\hat{o}_{t+1}$ 为对下一观测及任务反馈的预测。智能体借助文件管理工具与 `read_history` 工具自由查阅特定关卡或事件的历史转移、编写分析脚本并迭代修改程序代码。与依赖预设状态表示的传统代码世界模型不同，Schema 让智能体自己定义和演化状态抽象，从而能适配网格视觉游戏、文本规则推理和 3D ASCII 迷宫等截然不同的观测形态。

**2. 全历史认证：基于反例驱动的完整交互历史回测**

仅针对当前关卡局部修补规则很容易破坏早期已经解释清楚的机制（即回归错误）。受反例引导归纳综合（CEGIS）启发，Schema 提供了 `backtest` 与 `model_predict` 认证工具：每当程序修订后，框架会用当前程序从头重放已记录的完整交互历史 $\mathcal{H}_t$，检查每一步的预测观测与任务反馈是否与真实记录一致（记作 $\hat{o}_{i+1}^P \simeq o_{i+1}$），并定义失配集合与认证条件：

$$\mathcal{M}(P, \mathcal{H}_t) = \{i < t : \hat{o}_{i+1}^P \not\simeq o_{i+1}\}, \qquad \mathrm{Cert}(P, \mathcal{H}_t) \Longleftrightarrow \mathcal{M}(P, \mathcal{H}_t) = \emptyset$$

当存在失配时，回测工具直接返回失配索引、预测结果与真实观测的对比详情，为 LLM 提供精准反例；智能体也可先对候选文件跑回测确认无回归后再采纳。通过反复用全历史约束新修订，零散的局部观察被迫整合为全局自洽的紧凑规则库，避免在复杂环境中“修东墙拆西墙”。

**3. 程序内规划：以同一程序作为零交互成本仿真器服务通关与主动实验**

即使程序已经准确拟合历史数据，若靠 LLM 凭空心算多步动作序列，在复杂状态空间下依然极易走弯路。由于预测接口具有闭环可迭代性，Schema 直接将程序 $P$ 用作本地仿真器：智能体定义任意目标谓词 $g$，选择搜索算法 $\sigma$（既可调用内置的 BFS、DFS、A*、贪心搜索，也可自行编写定制搜索与启发式函数）并设定节点数、深度或时间预算 $b$，在程序内执行搜索：

$$\pi \leftarrow \textsc{Search}_{\sigma}(P, z_t, o_t, g; b), \qquad \pi = (a_t, \ldots, a_{t+k-1})$$

这一搜索完全不消耗真实环境的动作预算。更关键的是，目标谓词 $g$ 不仅可以是通关条件或中间路点，还可以是“进入某个能够检验未明机制的特定局面”——规划由此同时服务于任务推进与主动实验设计。若搜索耗尽预算或空间无解，反馈信息也能提示智能体调整启发式或回头排查世界模型缺陷。

**4. 逐步行前验证执行：类模型预测控制的即时中断与证据回流**

将多步计划一次性盲目执行到终点，一旦早期某条假设出错就会白白浪费大量动作甚至耗尽生命值。借鉴事件触发的模型预测控制（MPC）思想，当智能体通过 `commit_actions` 提交计划或探索动作序列后，Schema 在执行每一步真实动作 $a_t$ 之前都会先调用程序 $P$ 生成预测，随后执行动作并将真实转移追加到历史 $\mathcal{H}_t$。只要真实观测与预测一致，框架就无需再次调用 LLM 而直接继续执行下一步，大幅节省推理开销；一旦出现首次预测失配（或触发通关/失败事件），框架立即丢弃剩余未执行动作，将失配步的详细信息返回给智能体。这使得每一次意外都第一时间转化为新的反例证据，既止损又加速规则发现。

### 一个完整示例
以 ARC-AGI-3 的 `LS20` 第 3 关和 MazeBench 的冰面机制复用为例，可以直观看到 Schema 的闭环运转方式：

在 `LS20` 第 3 关中，智能体提交了一段计划动作。执行到第 139 步（动作 2）时，程序预测钥匙保持橙色，但真实环境中的颜色旋转器将其变成了蓝色。逐步行前验证在失配瞬间中断了后续计划并返回反例；智能体调用 `backtest` 确认当前模型在 139 条历史中 `138/139` 正确、仅 `#139` 观测失配，于是修订程序补充颜色旋转器规则，再次回测达到 `139/139` 全通过；随后在程序内运行 BFS 扩展 2,496 个节点（795 个去重状态），找到 15 步直达通关的动作序列并一次验证通过。

而在长达数万步的 MazeBench 中，智能体在约第 2,629 步于 `IxG` 房间首次碰到冰面滑行机制（一步滑行至撞墙或进入普通地面），仅用 9 次探针就写出通用滑行规则并通过全部 2,638 条历史认证。约 25,000 步之后（期间经历了超过 35 次上下文压缩），智能体在第 27,486 步进入全新的冰面迷宫房间 `NxE`：此时原有 58 个顶层函数与类完全无需改动，智能体仅录入新房间几何布局，随即调用 A* 在第 27,490 步搜出一条 38 步取宝石路线，全部 38 步在真实环境中零失配执行并于第 27,528 步拿到宝石。

## 实验关键数据

### 主实验
论文在三个不同模态与时间跨度的未知环境基准上全面评估了 Schema：视觉网格推理基准 **ARC-AGI-3**（25 个公开游戏、183 关，核心指标为相对人类动作效率 RHAE，人类基线为 100%）、文本规则发现基准 **DiG-bench**（21 个公开游戏、7 个难度等级、193 关，考察通关数与失命数），以及 3D 开放世界长程探索基准 **MazeBench**（ASCII 轨道，256 房间、100 颗宝石，对照排行榜前 50 人类玩家中位数 29.0% 宝石与 137 房间 / 53.5% 覆盖率）。所有对比均使用相同的冻结基座模型。

| 基准与基座模型 | 指标 | 官方基础框架 | 通用编程框架 (Claude Code / Codex) | Schema (本文) | 提升（相对强基线） |
|---|---|---|---|---|---|
| ARC-AGI-3 (Claude Fable 5) | RHAE / 通关数 / 满分游戏数 | 20.2% / — / — | 58.7% / 14/25 / 7 | **99.2%** / **25/25** / **19** | +40.5% RHAE |
| ARC-AGI-3 (GPT-5.6 Sol max) | RHAE / 通关数 / 满分游戏数 | — | 62.3% / 15/25 / 7 | **96.7%** / **25/25** / **21** | +34.4% RHAE |
| ARC-AGI-3 (GPT-5.6 Sol xhigh) | RHAE / 通关数 | — | 57.4% / — | **91.8%** / **24/25** | +34.4% RHAE |
| ARC-AGI-3 (Claude Opus 4.8) | RHAE / 通关数 | 1.2% / 0/25 | 45.4% / — | **86.1%** / **22/25** | +40.7% RHAE |
| DiG-bench (GPT-6 Astra, medium) | 通关游戏数 / 失命数 | 11/21 / 96 | — | **19/21** / **34** | +8 游戏，失命 -64.6% |
| DiG-bench (GPT-6 Astra, max) | 通关游戏数 / Tier 6-7 胜率 | 19/21 / 66.7% | — | **21/21** / **100%** | +33.3% 难题胜率 |
| MazeBench (GPT-6 Astra, 20,673 步) | 收集宝石 / 访问房间 | — | 23 / 113 | **30** / **133** | +7 宝石，+20 房间 |
| MazeBench (GPT-6 Astra, 36h 全程) | 收集宝石 / 访问房间 | — | — | **33** / **139** (27,819 步) | 超越人类 Top-50 中位数 (29 / 137) |

注：ARC-AGI-3 上，Fable 5 搭配 Schema 在全部 25 个游戏上的动作数均低于人类基线，183 关总动作数仅占人类基线的 57%（9,835 vs 17,135 步）；DiG-bench 三次重复实验（Table 9）同样稳定：medium / high / max 推理强度下 Schema 平均通关 19.3 / 19.7 / 20.3 局（基础框架仅 8.7 / 15.0 / 18.0 局），且单关平均 Token 成本为 $3.40，比基础框架的 $4.00 低约 15%。

### 消融实验
在 ARC-AGI-3 人类基线动作数最多的 10 个最难游戏（共 75 关，每游戏预算 2,000 步）上，使用 Claude Opus 4.8 逐一替换或移除 Schema 的四个核心组件：

| 配置 | RHAE (%) | 相对完整版变化 | 典型行为与机制退化说明 |
|---|---|---|---|
| Schema (完整模型) | **72.9** | — | 四步闭环协同，AR25 最终模型历史一致率达 99.6% (267/268) |
| w/o certification（无全历史认证） | 62.3 | -10.6 | 局部修补引入回归，AR25 历史一致率由 97.7% 骤降至 65.2% |
| w/o planning（无程序内规划） | 59.2 | -13.7 | 虽通过全部 252 条历史检验，但 LS20 第 5 关手动规划耗 233 步（Schema 仅 65 步） |
| prose model（自然语言笔记替代程序） | 58.8 | -14.1 | 规则难以精确复用，CN04 第 5 关反复试错耗 1,219 步（Schema 仅 279 步） |
| w/o verification（无逐步行前验证） | 52.4 | -20.5 | 掉点最大；LS20 第 2 关失配后盲目继续 42 步，10 游戏平均 58% 动作属于失配后无效延续 |

### 关键发现
- **逐步行前验证贡献最大，四组件缺一不可**：在消融实验中，移除运行时验证导致 RHAE 暴跌 20.5 个百分点（至 52.4%），因为未经验证的批量计划在首次失配后平均有 58% 的后续动作沦为无效消耗；用自然语言替代可执行程序（-14.1%）和移除程序内规划（-13.7%）紧随其后，而移除全历史认证（-10.6%）则会引发显著的模型回归。
- **前沿模型并不缺乏推理潜力，瓶颈在框架设计**：同一基座模型从官方基础框架切换到 Schema 后，ARC-AGI-3 的 RHAE 从 1.2–20.2% 跃升至 86.1–99.2%，即便相对已经配备代码执行和持久笔记能力的 Claude Code / Codex，仍能再涨 34.4–40.7 个百分点。
- **前期建造成本可在后期关卡摊薄为净收益**：在 DiG-bench 上，Schema 在早期关卡的 Token 消耗高于基础框架，但在第 9–14 关每一关的平均开销均显著更低，总体每通关成本反而低 15%（$3.40 vs $4.00），并且 medium 推理强度就能追平基础框架 max 强度的通关数。
- **程序化知识在长程探索中高度紧凑且抗上下文压缩**：在 MazeBench 约 20,000 步时，Schema 的非注释程序仅 2,012 行，不到自然语言笔记版（6,133 行）的三分之一；随着交互推进，单行代码解释的历史转移数和函数平均调用点持续上升，前向预测准确率保持高位。10,000 步之后，Schema 的状态新颖度维持在 54%（Codex 为 40%），后 10,000 步新增 38 个房间和 13 颗宝石（Codex 仅 18 房间、5 宝石）。

## 亮点与洞察
- **把“世界模型”从算法外挂升级为智能体原生工作流**：以往代码世界模型把 LLM 关在固定的 REx / MCTS 脚手架里被动改代码，而 Schema 把状态抽象、假设修订、回测认证、搜索算法选择和实验设计全部交还给 LLM 自主调度，使冻结模型能够按需调用自身先验知识应对完全陌生的规则。
- **用 CEGIS 式的全历史回测根治长程记忆退化与规则回归**：与文本反思（Reflexion/ACE）不同，可执行程序配全历史 `backtest` 给智能体提供了确定性、无歧义的“单元测试”反馈，迫使模型把新发现整合进共享规则库，从而在经历数十次上下文压缩后依然保持 100% 精确复用。
- **“规划即实验设计”的统一接口**：通过允许智能体在程序内指定任意目标谓词 $g$，同一套搜索接口既能规划通关最短路径，又能规划“抵达某个可区分竞争假设的测试局面”，把探索与利用自然地统一在同一个可执行理论之上。
- **低成本迁移思路**：Schema 的“持久化可执行状态机 + 历史回放回归测试 + 步进预测中断”模式高度通用，可直接迁移至陌生 API / CLI 工具探索、网页与桌面 GUI 自动化操作、自动化科学实验（如仿真物理/化学环境）以及软件逆向调试等需要边试探边建模的长程交互任务。

## 局限与展望
- **强依赖确定性或近似确定性的可符号化环境**：当前 `Cert` 判据要求预测观测与真实历史完全一致（$\mathcal{M}(P, \mathcal{H}_t)=\emptyset$），在 ARC-AGI-3、DiG-bench、MazeBench 这类确定性离散规则环境中非常奏效；但面对高随机性、连续物理噪声、部分不可观测严重或视觉像素难以符号化解析的真实世界环境时，精确匹配与程序化状态落地都会面临挑战。
- **基准公开集覆盖与算力/时长开销**：ARC-AGI-3 和 DiG-bench 均在公开子集上评测（受限于私有集未对外开放），且 MazeBench 单次长程运行耗时 36 小时；此外，框架能力高度依赖基座模型的代码编写与抽象建模水平，较弱小模型可能难以写出高质量状态落地与转移代码。
- **未来改进方向**：可将确定性匹配放宽为概率/统计一致性认证（类似 PoE-World 的概率程序世界模型），引入视觉基础模型辅助连续像素环境的对象抽取，并探索在多任务间沉淀可跨环境复用的抽象程序库（如 DreamCoder 式的库学习）。

## 相关工作与启发
- **vs 通用智能体与记忆框架（ReAct / CodeAct / Reflexion / ACE / Claude Code / Codex）**: 这些框架要么停留在单轮工具调用循环，要么用自然语言反思/手册累积经验；Schema 证明了仅靠“能写代码 + 写文本笔记”远不足以突破未知环境，必须将核心知识强制约束为可全历史回测、可仿真规划、可步进验证的可执行环境程序（在 ARC-AGI-3 上比 Claude Code / Codex 高出 34–41 个百分点）。
- **vs 传统代码世界模型（WorldCoder / CWM / TheoryCoder / PoE-World）**: 它们同样用 LLM 合成 Python 环境模型，但依赖预设的状态表示和固定的外层搜索算法（如 REx 或 MCTS），LLM 只是局部代码生成算子；Schema 将状态接地、模型修正、实验设计与规划控制权全面交由 LLM 智能体自主统筹，适应规则、表示与目标全未知的环境。
- **vs 同期 ARC-AGI-3 探索工作（EWM / OPINE-World / NOOA / Tycho / Twin）**: 同期工作也在探索将可执行世界模型与交互规划结合于 ARC-AGI-3；Schema 的独特价值在于将其提炼为通用的交互式程序归纳（IPI）智能体设计范式，并在视觉网格、纯文本规则和 3D 长程迷宫三类差异巨大的基准上系统验证了各组件的因果贡献。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将程序归纳、全历史 CEGIS 认证与 MPC 式步进验证有机整合为智能体原生框架，范式清晰且直击 LLM 未知环境探索痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨视觉网格、文本规则与 3D 长程探索三大高难度基准，覆盖多基座模型、重复运行、Token 成本曲线与详尽组件消融及案例剖析。
- 写作质量: ⭐⭐⭐⭐⭐ 动机直白深刻，形式化定义简洁克制，正文与附录的案例追踪（如 LS20、AR25、P-3、MazeBench 冰面复用）极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 仅靠框架设计就让冻结前沿模型在未知环境基准上实现跨越式提升并达到人类水平，对下一代通用自主智能体架构具有很强的启发与工程借鉴意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments](caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments.md)
- [\[ACL 2026\] How Adversarial Environments Mislead Agentic AI](../../ACL2026/llm_agent/how_adversarial_environments_mislead_agentic_ai.md)
- [\[ICLR 2027\] OpenMobile-2: Building Versatile Mobile Agents with Scalable Environments and App-Native Tools](openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app.md)
- [\[EMNLP 2026\] Dockerless: Environment-Free Program Verifier for Coding Agents](../../EMNLP2026/llm_agent/dockerless_environment_free_program_verifier_for_coding_agents.md)
- [\[ICML 2026\] Lifting Traces to Logic: Programmatic Skill Induction with Neuro-Symbolic Learning for Long-Horizon Agentic Tasks](../../ICML2026/llm_agent/lifting_traces_to_logic_programmatic_skill_induction_with_neuro-symbolic_learnin.md)

</div>

<!-- RELATED:END -->
