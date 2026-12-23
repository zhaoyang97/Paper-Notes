---
title: >-
  [论文解读] LongPuzzleBench: Evaluating GUI Agents on Long-Horizon Visual Puzzles
description: >-
  [ICLR 2027][LLM Agent][GUI 智能体] 本文提出包含 6 款视觉解谜游戏、114 个关卡的原生 GUI 基准 LongPuzzleBench，并在 14 个智能体与四组受控状态干预中揭示了当前模型的核心短板：它们依据眼前的可见进展而非未来保留的可行空间来决策，导致在长程强耦合任务上频繁陷入静默死局且难以自我恢复。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "GUI 智能体"
  - "长程视觉推理"
  - "视觉解谜基准"
  - "死局恢复"
  - "因果诊断"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LongPuzzleBench: Evaluating GUI Agents on Long-Horizon Visual Puzzles

**会议**: ICLR 2027  
**arXiv**: [2609.34769](https://arxiv.org/abs/2609.34769)  
**OpenReview**: [https://openreview.net/forum?id=V83SUr7fnZ](https://openreview.net/forum?id=V83SUr7fnZ)  
**代码**: [https://github.com/AzureStarz/LongPuzzleBench](https://github.com/AzureStarz/LongPuzzleBench)  
**领域**: LLM Agent  
**关键词**: GUI 智能体, 长程视觉推理, 视觉解谜基准, 死局恢复, 因果诊断  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles/](https://papernotes.org/ICLR2027/llm_agent/longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles/)  

## 一句话总结
本文提出包含 6 款视觉解谜游戏、114 个关卡的原生 GUI 基准 LongPuzzleBench，并在 14 个智能体与四组受控状态干预中揭示了当前模型的核心短板：它们依据眼前的可见进展而非未来保留的可行空间来决策，导致在长程强耦合任务上频繁陷入静默死局且难以自我恢复。

## 研究背景与动机
GUI 智能体通过读取屏幕像素并输出键鼠操作来完成任务，但现有评测体系很难把「长程视觉推理」这项核心能力单独剥离出来。主流计算机使用基准（如 VisualWebArena、OSWorld、AndroidWorld）虽然步骤多，但每一步往往能立刻对照指令验证对错，合法操作几乎不会让后续目标静默失效；静态视觉解谜基准（如 PuzzleVQA、PuzzleBench）只考单张静态画面，不存在跨步状态演化；而交互式游戏基准（如 BALROG、VideoGameBench、GameWorld、ARC-AGI-3）要么采用抽象指令而非原生像素坐标，要么在实时动作中混杂了反应速度与操作时序，且失败后常由外部评测框架自动重置，掩盖了智能体自主察觉死局并修正计划的能力。

真正决定任务「长程」程度的并不是步数或耗时，而是决策之间的强因果耦合：前期看似推进了局面的合法一步，可能暗中耗尽后续必需的空间或资源，直到数步之后才暴露出关卡无解的后果。此前鲜有基准系统评测这种能力，一方面是因为真实软件环境难以构造可精确复现且支持无解认证的持久化状态，另一方面则是代码执行型计算机使用智能体（Code Execution CUA）容易通过写脚本搜索绕过视觉规划，导致「视觉推理」与「离线算法搜索」混为一谈。借助编码模型从视觉参考复现确定性浏览器游戏、并由评测端私密维护进度势能与死局认证器，现在得以构建一套既贴近原生 GUI 交互、又能随时回放任意中间状态做受控实验的评测平台。

**核心 idea：以 6 款持久化棋盘解谜游戏构建双尺度长程原生 GUI 基准 LongPuzzleBench，将「纯原生 GUI 交互」与「代码执行 CUA」对照评测，并在可精确复现的棋盘检查点上通过四组受控因果干预，定位智能体在规划、死局归因、失败记忆与规则运用上的真实瓶颈。**

## 方法详解

### 整体框架
LongPuzzleBench 的整体设计由「基准环境构建」「自主博弈双通道评测」和「可复现检查点因果诊断」三部分组成。基准包含 6 款浏览器端视觉解谜游戏共 114 个关卡，按游戏与难度打包为 16 个目标任务（Objective）；每个目标在单一 60 分钟时间预算内串联最多 10 个连续关卡，且所有操作在持久化棋盘上累积生效。评测时，智能体从游戏合集主界面出发，不提供规则手册、导航步骤或解题提示，完全依靠观察 1280×900 截图并通过坐标点击、拖拽、滑动与按键完成选关、解谜、撤销/重开与推进。为了区分视觉推理与程序搜索，作者并行设置 Native GUI Actions 与 Code Execution CUA 两条动作通道；随后利用评测器可无损恢复任意历史棋盘状态的能力，在固定起点上开展 RQ1–RQ4 四组受控干预实验，将宏观掉点拆解为可验证的微观失败机制。

### 关键设计

**1. 强耦合持久化棋盘与双尺度长程任务设计：把「长程」锚定在不可逆决策依赖而非单纯步数**

六款游戏涵盖点击、拖拽与滑动三类基础 GUI 手势，且每款游戏的规则都让早期合法操作直接压缩后续可行空间：Bolt Unscrew 消耗空闲暂存孔位，Nut and Bolt 消耗空螺杆存储位，Rush Hour 挤占通行车道，Color Connect 抢占共享网格路径，Truck Escape 锁定车辆驶离顺序，Maze Paint 则在滑动涂色机制下要求末段必须走「不产生新涂色」的过渡步才能触达死角。其中 Bolt Unscrew 与 Nut and Bolt（共占 16 个目标中的 7 个）存在静默死局——走错一步后关卡已客观无解，但界面绝不弹窗报错，只是后续操作逐渐全部失效。评测器在后台为 Bolt Unscrew 认证无可用孔位的死锁状态（`no_available_hole`），并对 Nut and Bolt 的每个稳定盘面做穷举搜索判定可解性。任务同时在两个尺度上施压：单关内部存在深层因果依赖（人类通关 Nut and Bolt Nightmare 单关即需 1,106 次指针按压），跨关层面有 15 个目标串联 3–10 个关卡且必须按顺序通关，任意一关受阻都会截断后续全部得分（人类完成 16 个目标的中位按压数为 204 次）。所有关卡经编码模型复现、智能体试玩排错、求解器检验（如 Maze Paint 全部 30 关验证精确最短步数）及人工通关验证，并支持版本间滚动扩充新关卡以缓解数据污染。

**2. 自主博弈协议与双动作通道对照：分离原生视觉规划与离线算法搜索**

在统一评测协议下，智能体仅收到一句目标指令与动作接口说明，必须在 3,600 秒的单一总时钟内自主完成进入游戏、选定难度、解谜、判断是否重开以及声明完成，严禁读取游戏源码、DOM/无障碍树、隐藏变量或外部检索。为了防止代码搜索掩盖模型的真实视觉推理能力，基准设立两种严格对照的动作设置：Native GUI Actions 仅开放单个坐标级 GUI 工具（点击、双击、拖拽、按键、输入、滚动、等待与固定坐标批处理），每次调用返回最新截图，直接衡量无程序辅助的视觉解谜能力；Code Execution CUA 则额外提供持久化 JavaScript 运行时，允许智能体对截图做像素解析或离线搜索，但对游戏状态的每一次改动仍必须通过坐标 GUI 输入完成。评测同时覆盖 10 个通用多模态模型（运行于 Codex 框架）与 4 个 GUI 专用模型（UI-TARS-1.5-7B 及三个 Qwen3-VL-Thinking 变体），并以同一协议下的人类玩家全通关轨迹作为参考基线。

**3. 多维完成度、视界与行为指标体系：刻画长程衰减、过早放弃与代码依赖度**

由于不同游戏包含的难度档位数量不同，所有核心完成指标均先在每个游戏内部对目标取均值，再对 6 款游戏等权宏平均。除主指标目标成功率 OSR（整个目标的所有关卡全部通关才计分）和关卡完成率 LC 外，作者引入细粒度进度 FGP，在停滞关卡上依据私密进度势能 $P_g(s)\in[0,1]$ 给予部分分数（如已移除木板比例、已涂色格比例等），并用 $\mathrm{LC}_{\mathrm{hard}}$ 专门衡量高于各游戏最低难度的关卡完成率。为量化长程维持能力，基准报告已触达关卡的通过率 LPR，以及在 8 个十关目标上至少一半回合能连续通过的最大关卡数 $\mathrm{H}_{50}$：

$$S(k)=\frac{1}{|O_{10}|}\sum_{o\in O_{10}}\frac{1}{|E_o|}\sum_{e\in E_o}\mathbf{1}[d_e\ge k],\qquad \mathrm{H}_{50}=\max\{k\in\{0,\dots,10\}:S(k)\ge 0.5\}$$

行为层面则统计过早退出率 PER（在时间充足且界面可用时，模型自行放弃或误报完成的比例），并在 Code Execution CUA 设置下定义原生 GUI 动作比例 NGAR $=100\,N_{\mathrm{native}}/(N_{\mathrm{native}}+N_{\mathrm{other}})$，用于区分「真正看图操作」与「转写盘面后离线搜索回放」。

**4. 可复现状态检查点上的四组受控因果诊断（RQ1–RQ4）：逐层剥离失败根因**

仅看端到端分数无法分辨模型究竟是看不懂界面、不知道规则，还是规划能力不足。作者利用确定性前缀回放精准复原历史盘面，在固定模型、任务与起始画面下逐一改变单个因素开展四项诊断：RQ1 追踪 Bolt Unscrew 剩余空孔与 Maze Paint 覆盖率区间下的有效步/状态重访比例，并在同一状态替换单步最优动作检验损失是否来自单点失误；RQ2 在 24 个经认证的 Bolt Unscrew 死局检查点（及 12 个可解对照点）上比较无提示（A）、告知「当前盘面无法正常通关需恢复」（B）与追加重开按钮名称（C）对及时重开与通关率的影响；RQ3 从同一已重开盘面出发，对比清空历史（M0）、保留原生历史（M1）与替换为结构化失败总结（M2）三种记忆条件下的重试表现；RQ4 在全部 16 个目标上做 $2\times 2$ 因子实验，交叉检验显式规则卡片（K1 vs K0）与确定性进关/切关流程控制器（P1 vs P0）的作用，并配合独立规则探针分离「能说出规则」与「能用规则规划」。

## 实验关键数据

### 主实验
下表汇总人类参考、主要通用模型（Native GUI Actions 与 Code Execution CUA 双设置）及 GUI 专用模型在 16 个目标（共 384 个有效回合）上的核心结果（数值为 %，$\mathrm{H}_{50}$ 单位为关）。

| 智能体 | 设置 | OSR ↑ | LC ↑ | FGP ↑ | $\mathrm{LC}_{\mathrm{hard}}$ ↑ | $\mathrm{H}_{50}$ ↑ | PER ↓ | NGAR ↑ |
|--------|------|-------|------|-------|------|------|-------|--------|
| Human reference | Native GUI | 100.0 | 100.0 | 100.0 | 100.0 | 10+ | 0.0 | – |
| **GPT-6-Astra** | Native GUI | **91.7** | **94.8** | **94.8** | **87.5** | **10+** | **0.0** | – |
| GPT-6-Sol | Native GUI | 82.8 | 91.0 | 92.2 | 80.3 | 10+ | 0.0 | – |
| GPT-5.6-Sol | Native GUI | 71.1 | 84.3 | 86.0 | 64.7 | 10+ | 6.2 | – |
| Kimi-k3 (开源) | Native GUI | 56.7 | 64.4 | 67.2 | 30.7 | 10+ | 0.0 | – |
| DeepSeek 4.1 Flash (开源) | Native GUI | 53.9 | 72.0 | 74.9 | 48.0 | 10+ | 12.5 | – |
| Qwen3.8 Flash (开源) | Native GUI | 53.9 | 67.2 | 71.5 | 37.0 | 10+ | 0.0 | – |
| GPT-5.6-Terra | Native GUI | 48.3 | 61.3 | 64.7 | 32.5 | 5 | 56.2 | – |
| GPT-6-Luna | Native GUI | 33.9 | 40.0 | 43.8 | 9.0 | 2 | 68.8 | – |
| UI-TARS-1.5-7B (GUI专用) | Native GUI | 0.0 | 5.5 | 6.6 | 0.0 | 0 | 87.5 | – |
| Qwen3-VL-32B-Thinking (GUI专用) | Native GUI | 0.0 | 1.1 | 6.4 | 0.0 | 0 | 0.0 | – |
| **GPT-6-Astra** | Code Exec CUA | **91.7** | **95.8** | **96.7** | **90.0** | **10+** | **0.0** | 65.7 |
| GPT-5.6-Sol | Code Exec CUA | 88.3 | 91.6 | 91.9 | 80.8 | 10+ | 0.0 | 8.5 |
| GPT-6-Sol | Code Exec CUA | 80.0 | 82.2 | 83.6 | 58.3 | 10+ | 18.8 | 41.1 |
| Qwen3.8 Flash (开源) | Code Exec CUA | 76.1 | 81.0 | 82.6 | 64.2 | 10+ | 0.0 | 17.5 |
| Kimi-k3 (开源) | Code Exec CUA | 70.6 | 77.6 | 78.7 | 59.0 | 10+ | 0.0 | 59.3 |
| DeepSeek 4.1 Flash (开源) | Code Exec CUA | 67.2 | 76.6 | 79.2 | 56.8 | 10+ | 6.2 | 11.7 |

### 消融实验
下表汇总 RQ2–RQ4 受控干预实验的核心结果，展示状态提示、失败记忆与规则卡片对「目标行为」和「最终通关」之间的巨大落差。

| 诊断实验与配置 | 评测对象 | 目标行为指标 | 最终完成结果 | 说明 |
|----------------|----------|--------------|--------------|------|
| RQ2-A：无提示死局接管 | GPT-5.6-Sol (24 死局) | 及时重开 4.2% / 有效恢复 33.3% | 同关通关 0/24 (0.0%) | 16/24 将操作被拒归咎于点偏 |
| RQ2-B：告知盘面已无解 | GPT-5.6-Sol (24 死局) | 及时重开 91.7% / 有效恢复 95.8% | 同关通关 0/24 (0.0%) | 仅 3/24 再归咎点击；可解对照 0/12 误重开 |
| RQ2-C：告知无解 + 重开按钮名 | GPT-5.6-Sol (24 死局) | 及时重开 91.7% / 有效恢复 91.7% | 同关通关 0/24 (0.0%) | 按钮提示无增益；B/C 恢复后 34/45 再次死锁 |
| RQ3-M0 / M1 / M2：重试记忆对照 | Sol/Terra/Luna (126 次重试) | M2 失败总结 24/24 归因执行误差 | 全部条件通关 0/126 (0.0%) | 79% 重试重演同一死局，无一指出空孔耗尽 |
| RQ4-K0P0 → K1P0：加入规则卡片 | GPT-5.6-Sol (16 目标) | 规则探针正确率 43% → 88% | LC 50% → 60% | 规则知识翻倍，但 7/16 全对会话仍未通关 |
| RQ4 跨模型 K1–K0 (P0 / P1) | Sol/Terra/Luna (18 配对单元) | 通关数 5→8 (P0) / 6→8 (P1) | $\Delta$LC +8.6 / +9.6 个百分点 | 规则卡片有温和增益但方差极大 |
| RQ4 跨模型 P1–P0 (K0 / K1) | Sol/Terra/Luna (18 配对单元) | 模型动作数减少 29.4 / 19.1 步 | $\Delta$LC -2.5 / -1.5 个百分点 | 自动化进关/切关不能稳定提升解谜完成率 |

### 关键发现
- **高难度分层彻底拉开差距，GUI 专用模型几乎全军覆没**：在 Native GUI Actions 下，10 个通用模型中有 7 个在高于 Medium 的目标上零通关（高难层 LC 仅 9.0–48.0%），且无一智能体通关 Bolt Unscrew Hard（最高仅 37.5% LC）；4 个 GUI 专用模型在 64 个回合中仅过 8 关、OSR 全为 0.0%，说明单纯的屏幕定位训练无法迁移到长程多步解谜。
- **代码执行并未弥合视觉规划短板，且混杂了离线搜索**：Code Execution CUA 仅提升了 6/10 模型的 OSR，且增幅与代码使用率不成正比。GPT-5.6-Sol、DeepSeek 4.1 Flash 与 Qwen3.8 Flash 的 NGAR 低至 8.5%–17.5%，大量步骤用于转写棋盘并运行 BFS/DFS 求解器再单次批量回放（同关卡耗时降至原生 GUI 的 60%）；而 GPT-6-Sol、GPT-5.6-Terra、GPT-5.6-Luna 在带代码设置下反而因更高的过早退出率（PER）得分下降。
- **人机优势在「状态记账」与「容量保全」上出现反转**：在 Nut and Bolt Nightmare 上，GPT-6-Astra 仅用 65 次盘面变化且零次拆毁已排好螺杆即通关，远胜人类（431 次变化、17 次重开）；但在 Bolt Unscrew Hard 上人类全通关而所有智能体折戟。前者靠追踪显式盘面与累积可见进度即可推进，后者则要求克制眼前动作以保留不可见的空闲孔位。
- **眼前进展偏好与执行归因偏差形成闭环**：Bolt Unscrew 重试中，当仅剩 1 个空孔时，75% 的模型动作（55/73）会直接填满它导致瞬间死锁，其中 28 次模型在思考中误判该步能释放木板；Maze Paint 最后 20% 覆盖区间内，未通关尝试的步数仅有 15% 涂出新格、高达 30% 回到精确历史状态（已通关尝试为 50% 与 6%）。面对静默死局，模型习惯归咎于「没点中」，导致失败总结也只记录点击异常而不反思容量耗尽，重开后大概率重蹈覆辙。

## 亮点与洞察
- **把「长程」严格定义为不可逆因果依赖，并用静默死局逼出自主恢复能力**：不同于常见基准只堆叠操作步数或由外部脚本重置失败回合，本文让早期合法步骤静默锁死后续空间且界面不给任何提示。这种设计迫使智能体同时具备前瞻性约束推理与世界状态归因能力，精准暴露了当前模型只会「看当前帧做局部贪心」的盲区。
- **引入 NGAR 与双动作通道对照，戳破 CUA 评测中的「算法外挂」幻觉**：很多计算机使用基准允许智能体自由写代码，导致视觉推理得分被像素解析加搜索求解器严重稀释。作者将 Native GUI Actions 设为纯视觉基准，并要求把 Code Execution CUA 分数与 NGAR 联合解读，为后续多模态 Agent 评测建立了一套可直接复用的方法论规范。
- **基于确定性检查点的四段式因果干预（RQ1–RQ4）极具诊断价值**：与其停留在排行榜对比，论文通过回放精确历史状态，逐一验证状态提示、重开记忆、规则卡片和流程接管的边际效应。其中「所有干预都能大幅改善被针对的局部行为，却几乎无法提升最终通关率」这一反差，清晰指明了仅靠提示工程或 Reflexion 式文本总结无法补齐前瞻规划的根本缺陷。

## 局限与展望
- **单人参考基线与游戏覆盖局限**：人类基线仅来自一名玩家在各目标上的单次通关轨迹，难以刻画人类群体的策略方差；同时，6 款游戏中有 4 款不存在严格无解死局，导致死局认证与 RQ2/RQ3 因果诊断高度集中在 Bolt Unscrew 与 Nut and Bolt 两款游戏上，结论向更广义交互软件任务的泛化仍需验证。
- **跨设置与跨框架的可比性干扰**：作者也指出，Native GUI Actions 与 Code Execution CUA 除了动作通道不同外，工具调用延迟存在差异；4 个 GUI 专用模型运行在独立的自主框架中（仅保留最近两张截图），且未接入 Codex 框架与完整历史压缩机制，因此不同阵营之间的差距反映的是整个智能体系统的综合表现，而非纯模型权重差异。
- **评测界面语言与污染风险**：游戏界面与 Codex 提示词均为中文，而 GUI 专用模型使用英文指令，语言与界面交互习惯可能引入额外偏差；此外，尽管支持关卡滚动刷新，但由于游戏由常见休闲益智品类复现而来，未来仍需结合模型训练截止日期做更严格的防污染审计。
- **后续改进方向**：模型侧亟需引入面向隐式约束（如剩余自由度、历史访问状态）的内部世界模型或显式前瞻搜索机制，以及能区分「执行失误」与「状态不可达」的因果归因模块，才能真正打破局部可见进展的贪心陷阱。

## 相关工作与启发
- **vs OSWorld / VisualWebArena / AndroidWorld**：这些主流 GUI 基准评测真实桌面、网页与移动端多步应用操作，但每步结果可即时核验，合法操作通常不会导致数步后静默无解。本文以持久化视觉解谜补齐了「强耦合延迟后果」和「自主死局恢复」两个缺失维度，不过代价是脱离了真实办公软件的语义复杂度。
- **vs BALROG / VideoGameBench / GameWorld / ARC-AGI-3**：既有游戏与交互谜题基准也包含延迟后果和死局，但 BALROG 与 ARC-AGI-3 依赖抽象游戏动作而非原生像素坐标，VideoGameBench 与 GameWorld 在实时游玩中混入控制时序且多由评测框架负责重置。LongPuzzleBench 同时集齐可视化棋盘、延迟后果、静默死局、自主恢复与原生 GUI 动作五项属性，更纯粹地聚焦慢思考长程视觉规划。
- **vs Reflexion / PlanBench / 自我纠错研究**：前人发现文本规划中即便给出完整规则模型仍会生成非法计划，且语言反思能改进多轮试错。本文在视觉 GUI 场景下进一步证明，当失败必须从累积视觉后果中推断时，错误的执行归因会直接污染反思记忆，使 Reflexion 式摘要失效，从而把问题收敛到「保留未来选项」的前瞻建模上。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 精准切中 GUI 智能体评测中「延迟不可逆后果」与「原生视觉 vs 代码搜索混淆」两大盲区，基准定位与问题提炼非常清晰。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 14 个主流闭源/开源/GUI 专用模型、384 个完整回合及四组精密设计的受控状态干预，统计严谨且证据链完整。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事紧凑克制，从宏观现象层层推进到微观因果机制，图表与附录细节极其规范透明。
- 价值: ⭐⭐⭐⭐⭐ 不仅提供了具有高区分度的长程 GUI 基准，更通过实证否定了仅靠规则提示、死局提醒或文本记忆即可解决长程视觉规划的常见直觉，对社区研究方向启发很大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Emergent Collusion in Long-Horizon LLM Agent Interaction](emergent_collusion_in_long-horizon_llm_agent_interaction.md)
- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICLR 2027\] Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents](pack_light_carryon_building_object-oriented_context_for_long-horizon_agents.md)
- [\[ICLR 2027\] Long-Horizon Analog Design Bench: Benchmarking Agents on Hours-Long Analog and Mixed-Signal Circuit Design Tasks](long-horizon_analog_design_bench_benchmarking_agents_on_hours-long_analog_and_mi.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)

</div>

<!-- RELATED:END -->
