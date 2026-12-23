---
title: >-
  [论文解读] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?
description: >-
  [ICLR 2027][LLM Agent][Harness 演化] 本文提出 EvoHarnessBench，首次将非平稳性置于外部供给的智能体 Harness（工具、技能、专家智能体三轴）本身，通过 17 条确定性多阶段演化流系统揭示了前沿智能体在 Harness 扩张下的遗忘现象、自演化收益不稳定以及保持与适应之间的张力。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "Harness 演化"
  - "持续学习基准"
  - "自演化智能体"
  - "工具与技能调用"
  - "多智能体协作"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?

**会议**: ICLR 2027  
**arXiv**: [2609.04280](https://arxiv.org/abs/2609.04280)  
**OpenReview**: [https://openreview.net/forum?id=tNNCBiSaC9](https://openreview.net/forum?id=tNNCBiSaC9)  
**论文**: [Project Page](https://mas-orchestra.salesforceresearch.ai/evoharness/)  
**领域**: LLM Agent  
**关键词**: Harness 演化, 持续学习基准, 自演化智能体, 工具与技能调用, 多智能体协作  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness/](https://papernotes.org/ICLR2027/llm_agent/evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness/)  

## 一句话总结
本文提出 EvoHarnessBench，首次将非平稳性置于外部供给的智能体 Harness（工具、技能、专家智能体三轴）本身，通过 17 条确定性多阶段演化流系统揭示了前沿智能体在 Harness 扩张下的遗忘现象、自演化收益不稳定以及保持与适应之间的张力。

## 研究背景与动机
现代基于大语言模型的智能体系统远不止「模型 + 提示词」，而是依托由可执行工具、可复用程序性技能以及可协作专家智能体组成的外部 Harness 来感知环境并采取行动。在真实生产环境中，Harness 从来不是静态的：Salesforce Agentforce 生态与 OpenAI 公开技能库都在持续新增、更新和淘汰能力。然而，现有的智能体评测基准大多假设 Harness 固定不变——静态基准（如 $\tau$-bench、SkillsBench、MultiAgentBench）只在固定能力集上测任务表现；自演化基准（如 PaperBench、MLE-Bench、SkillLearnBench）虽然允许智能体自身积累经验或生成技能，但外部供给的能力面并不随时间扩张；持续学习基准（如 AgentCL、ContinualLearningBench）则把非平稳性放在任务流而非 Harness 上，唯独 CMRBench 涉及外部模型池扩张，却仅评测模型路由而非端到端智能体执行。

这种评测空白掩盖了外部 Harness 演化带来的两类独特挑战。其一是能力保持问题：即使底层模型参数和原有能力都未被删除，当所需能力被淹没在不断膨胀的候选工具、技能或专家池中时，智能体仍可能在原本已解决的任务上退化，产生所谓的「Harness 诱导遗忘」。其二是历史经验在新 Harness 下的适应问题：在具备记忆、提示词演化或代码改写等自演化机制的系统中，早期在窄 Harness 下积累的持久化状态很容易过时，甚至在引入新能力后主动误导执行。

为了在不引入主观人工构造的前提下系统暴露这两类问题，作者选择从已有的确定性验证器基准（EnterpriseOps-Gym 与 Agents' Last Exam）出发，保持原始任务和验证器不变，仅对外部能力池做受控的分阶段释放。**核心 idea：将外层 Harness 演化（工具、技能、专家智能体按使用频次从核心到长尾单调扩张）与可选的内层自演化适应解耦，构建覆盖 17 条多阶段演化流的 EvoHarnessBench，并以阶段×任务群的下三角性能矩阵定量刻画保持、适应与迁移代价。**

## 方法详解

### 整体框架
EvoHarnessBench 的目标是将静态的、带确定性验证器的智能体基准无损转化为受控的 Harness 演化流，同时提供配套的双模式评测协议。整个框架从源基准的任务集合与原始接口出发，首先按工具、技能、专家智能体三条轴分别完成确定性的能力标注；接着依据能力在任务中的出现频次划分核心到长尾的发布阶段，生成单调递增的累计 Harness 序列 $\mathcal{H}_1 \subseteq \dots \subseteq \mathcal{H}_T$，并将每个任务分配到其所需能力恰好全部就绪的最早阶段；最后在「部署评测」与「自演化适应评测」两种模式下逐阶段运行智能体，通过下三角性能矩阵统计任务通过率、前向迁移、后向迁移与运行开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["源基准 EOG / ALE<br/>任务、验证器与原始接口"] --> B["三轴确定性能力标注<br/>工具继承 / 技能挖掘 / 专家分组"]
    B --> C["频次排序渐进发布与任务对齐<br/>核心到长尾构造累计 Harness 序列"]
    C --> D["双模式评估与下三角迁移度量<br/>部署评测 vs 自演化适应评测"]
    D --> E["输出诊断<br/>Pass / Score / FWT / BWT / 开销"]
```

### 关键设计

**1. 三轴确定性能力标注：在不依赖 LLM 生成的前提下为工具、技能与专家建立任务级真值映射**

要把静态基准改造成跨能力轴的演化流，最大障碍在于源基准通常只标注了任务所需的真值工具，而缺少程序性技能和专家智能体的任务级标注。EvoHarnessBench 对三条轴采用完全确定性、无 LLM 参与的标注流程，以保证构造可复现且不引入生成噪声。在工具轴上，直接继承 EOG 与 ALE 提供的真值工具集作为能力标注。

在技能轴上，由于程序性流程往往混杂在系统提示词或重复工作流中，构造分为两步：先用规则解析把通用角色/格式指令与可复用操作步骤剥离（EOG 从共享系统提示词切分，ALE 从高频工作流和软件依赖抽象出程序原子），将前者保留在可见提示词中，后者移入隐藏参考技能库；再通过验证器状态匹配把技能关联到任务（EOG 解析 SQL 验证器的表、列与取值约束，ALE 匹配词法模式与软件锚点）。评测时，被抽离的步骤不再硬编码在提示词里，迫使智能体从不断扩张的技能池中主动检索并调用。在专家智能体轴上，则定义一个所有权映射将每个工具唯一归属到它所操作的实体（如 EOG 中的用户、工单、邮件等状态实体，或 ALE 中的软件家族），同一实体下的工具及其关联流程打包为一个互不相交的专家智能体；凡是所需工具跨越多个实体的任务，便天然要求无直接工具权限的主控智能体进行跨专家委派与协同（其中 85.2% 的专家轴任务需要多专家协作）。

**2. 频次排序渐进发布与任务对齐：模拟真实生态从核心到长尾的扩张并确保每阶段有效施压**

如果随机划分能力发布顺序，或者在早期就暴露全部能力，就无法刻画真实系统中「高频核心能力先行、长尾专用能力逐步接入」的演化规律，也难以区分任务是因为能力缺失还是因为 Harness 膨胀而失败。为此，EvoHarnessBench 统计能力全集中每个能力在任务中的出现频次 $f(c)=|\{i : c \in \mathcal{C}_i\}|$，按频次降序切分为 $T$ 个发布桶，赋予每个能力发布阶段 $r(c)$，由此构造出单调递增的累计 Harness $\mathcal{H}_t = \{c \in \mathcal{U} : r(c) \le t\}$，且已发布的能力永不删除或篡改。

随后，每个任务被精确分配到其全部所需能力首次齐备的阶段：

$$t_i \coloneqq \min\{t : \mathcal{C}_i \subseteq \mathcal{H}_t\} = \max_{c \in \mathcal{C}_i} r(c)$$

这一规则同时锁定了两个关键性质：一是可行性，任务引入时所需能力必然已在 $\mathcal{H}_{t_i}$ 中全部就绪；二是新能力压力，每个任务至少依赖一个在阶段 $t_i$ 刚刚新增的能力，不会退化成纯粹的旧能力重复测试。基于 EOG 与 ALE，该流水线共生成 17 条独立演化流（每条 3–6 个阶段、共 70 个快照），覆盖 802 个唯一任务、1,510 个轴特定评测样本、520 个唯一工具、42 个参考技能和 62 个专家智能体。到最终阶段，任务平均要面对 89.0% 的干扰工具或 76.8% 的干扰专家。

**3. 双模式评估与下三角迁移度量：解耦外层扩张效应与内层经验干扰并分离保持与适应**

仅看最终阶段的汇总通过率会掩盖演化过程中的退化与权衡，例如某方法可能在新任务上略有提升，却在旧任务上严重遗忘。EvoHarnessBench 将每个阶段的任务划分为互不相交的适应集 $\mathcal{D}_{t,\mathrm{adapt}}$ 与留出评测集 $\mathcal{D}_{t,\mathrm{eval}}$，并在同一外层演化流上设置两种互补模式：部署评测不跨阶段保留任何状态，每阶段用全新实例在累计测试集上运行，纯粹隔离外部 Harness 扩张的直接冲击；自演化适应评测则允许系统维护并跨阶段传递持久化适应状态 $z_t$（如记忆库、优化后的提示词或改写后的 Harness 代码），在测试前利用累计适应集更新 $z_t$，检验历史经验在能力扩张后究竟是助力还是负担。此外，所有实验均配有「任务专属 Harness」作为对照基线（仅暴露单任务真值能力）。

评测的核心对象是下三角性能矩阵 $P \in \mathbb{R}^{T \times T}$，其中 $P_{t,\tau}$ ($\tau \le t$) 表示在 Harness 阶段 $t$ 下测试任务群 $\tau$ 的验证器准确率。对角线 $P_{t,t}$ 反映新任务适应，非对角线 $P_{t,\tau}$ ($\tau < t$) 反映旧任务保持，并由此派生出后向迁移（BWT）与前向迁移（FWT）两项轨迹级指标：

$$\mathrm{BWT}=\frac{\sum_{i=1}^{T-1}n_{i}(P_{T,i}-P_{i,i})}{\sum_{i=1}^{T-1}n_{i}}, \qquad \mathrm{FWT}=\frac{\sum_{i=2}^{T}n_{i}(P_{i,i}-P_{i,i}^{\mathrm{before}})}{\sum_{i=2}^{T}n_{i}}$$

其中 $n_i = |\mathcal{D}_{i,\mathrm{eval}}|$，$P_{i,i}^{\mathrm{before}}$ 为引入阶段 $i$ 新能力后、执行阶段 $i$ 适应更新前（仍用 $z_{i-1}$）的表现。负 BWT 直接对应遗忘，负 FWT 则意味着内层适应反而损害了系统利用新能力的效果。同时，基准记录 Token 消耗与耗时等运行成本。

## 实验关键数据

### 主实验
所有受控主实验统一采用 GPT-5 作为底层模型（工具轴在 EOG 用 ReAct、ALE 用 Codex；技能与专家轴用 Codex 及对应 MAS 框架）。下表汇总三轴在 EOG 与 ALE 上的核心通过率（Pass %）与综合表现（表 2、表 4、表 6）：

| 演化轴 | 系统 / 适应方法 | 类别 | EOG Pass (%) | ALE Pass (%) | Overall Pass (%) |
|---|---|---|---|---|---|
| **工具** | ReAct / Codex（任务专属对照） | 部署对照 | 26.0±0.6 | 11.6±1.5 | 24.2 |
| 工具 | ReAct / Codex（累计 Harness） | 部署基线 | 30.2±0.8 | 12.2±0.7 | 28.1 |
| 工具 | AutoGen（MAS） | 部署基线 | 30.8±0.1 | 11.3±2.3 | 28.6 |
| 工具 | ReasoningBank | 记忆适应 | 36.9±1.3 | 11.1±1.3 | 33.8 |
| 工具 | **MemToolAgent** | 记忆适应 | **38.6±1.0** | 10.1±2.0 | **35.1** |
| 工具 | G-Memory（MAS） | 记忆适应 | 32.2±1.2 | **13.9±0.1** | 30.1 |
| 工具 | Meta-Harness | 代码适应 | 35.2±0.7 | 11.1±1.3 | 32.3 |
| **技能** | Codex（任务专属对照） | 部署对照 | 18.9±1.1 | 7.4±2.1 | 15.3 |
| 技能 | Codex（累计 Harness） | 部署基线 | 18.9±0.6 | 8.3±0.7 | 15.6 |
| 技能 | Raw Memory | 记忆适应 | 21.6±1.0 | 7.4±0.0 | 17.1 |
| 技能 | **GEPA** | 提示词适应 | **24.1±1.4** | 7.4±2.1 | **18.8** |
| 技能 | Meta-Harness | 代码适应 | 19.4±1.9 | 7.8±1.8 | 15.7 |
| **专家** | Codex（任务专属对照） | 部署对照 | 6.5±1.8 | 5.3±3.0 | 6.2 |
| 专家 | Codex（累计 Harness） | 部署基线 | 8.8±4.5 | 4.2±2.0 | 7.4 |
| 专家 | G-Memory（MAS） | 记忆适应 | 18.2±1.1 | – | – |
| 专家 | GEPA | 提示词适应 | 14.9±0.6 | **6.3±1.3** | 12.3 |
| 专家 | **Meta-Harness** | 代码适应 | **18.5±2.5** | 3.2±0.0 | **13.9** |

### 消融实验
为厘清适应困难究竟源自「测试时能力池过大」还是「适应期间暴露的 Harness 形态」，作者在 EOG 上保持测试均使用累计 Harness，仅改变各轴最优方法的适应期上下文（表 3、表 5、表 7），并结合跨轴汇总（表 8）对比：

| 演化轴（代表方法） | 适应期 Harness | EOG Pass (%) | EOG Score | 耗时 (h) | 关键结论 |
|---|---|---|---|---|---|
| 工具（MemToolAgent） | 累计演化 | 38.6 | 68.9 | 23.9 | 基线演化设置 |
| 工具（MemToolAgent） | 任务专属（去宽暴露） | **39.1** | **69.0** | **17.9** | 提效且精度略升，宽工具池主要拖累搜索 |
| 工具（MemToolAgent） | 全量固定（去演化） | 37.9 | 68.8 | 28.6 | 提前暴露全量池无益且更慢 |
| 技能（GEPA） | 累计演化 | **24.1** | 61.0 | 4.1 | 通过率最高 |
| 技能（GEPA） | 任务专属（去宽暴露） | 23.0 | **63.1** | **2.9** | 得分更高且更省时，宽技能库稀释适应信号 |
| 技能（GEPA） | 全量固定（去演化） | 23.0 | 59.8 | 7.5 | 表现更差且耗时近翻倍 |
| 专家（Meta-Harness） | 累计演化 | 18.5 | 57.6 | 17.9 | 阶段变动本身干扰协调策略学习 |
| 专家（Meta-Harness） | 任务专属（去宽暴露） | 19.4 | 58.3 | **15.0** | 优于逐步演化 |
| 专家（Meta-Harness） | 全量固定（去演化） | **20.3** | **60.2** | 17.4 | 稳定大池最利于学习持久化专家协调 |

### 关键发现
- **单纯 Harness 扩张即可引发显著遗忘，且三轴机制迥异**：部署评测下最大后向遗忘（BWT）在工具、技能、专家三轴分别为 $-5.3\%$、$-4.0\%$ 与 $-34.7\%$（图 1B 统计的最差降幅达 $12.1\%$、$13.8\%$ 与 $46.4\%$）。工具扩张意外提升了整体通过率，但代价是 Token 开销剧增（EOG 从 27.2M 升至 75.8M）；技能扩张在部署期几乎无聚合影响，因为技能需显式检索调用；专家池扩张则在 ALE 上导致最剧烈的遗忘（Codex BWT 达 $-34.7\%$）。
- **自演化收益高度依赖环境与轴类型，且保持与适应存在明显张力**：在 EOG 上，MemToolAgent（工具，相对提升 $+27.8\%$）、GEPA（技能，$+27.5\%$）和 Meta-Harness（专家，$+110.2\%$）均带来大幅收益，但在 ALE 上多数方法接近甚至低于部署基线。更关键的是，改善保持往往以牺牲新任务适应为代价——例如工具轴 ALE 上 GEPA 与 Meta-Harness 均取得正 BWT，但 FWT 骤降至 $-28.5\%$ 和 $-11.1\%$；技能轴 ALE 上 GEPA 取得 $+14.9\%$ BWT，FWT 却为 $-4.0\%$。
- **各轴瓶颈完全不同**：工具轴的关键在于从经验中提炼可缩窄搜索空间的紧凑反思（结构化记忆优于原始轨迹，往 ReasoningBank 硬塞显式工具 Schema 反而把 EOG 通过率从 36.9% 拉低到 30.3%）；技能轴的核心瓶颈是「模型根本不主动调技能」——默认 GPT-5 在最终阶段几乎不读技能（0%），而 GPT-5.5 Codex 调用 82%、任务专属 GEPA 可将 GPT-5 提升至 31%，且直接复用工具记忆（MemToolAgent）会在技能轴产生严重负迁移（附录表 J.1 跌至 4.4%）；专家轴的路由精度其实已达约 90%，自演化主要把必需专家召回率从 79% 提到 83%–89%，但即便找齐全部专家仍有 78%–86% 失败，且遗忘任务呈现更明显的委派漂移（13% 升至 25%），本质是漏掉了原本会调用的关键专家而非误调新干扰专家。

## 亮点与洞察
- **把非平稳性从「任务流」转向「外部 Harness」的视角转换**：过去持续学习默认环境能力不变、只是题目在变，而本文抓住真实智能体工程中工具/技能/子智能体频繁迭代的痛点，正式定义了「Harness 诱导遗忘」，这一概念极具解释力和复用价值。
- **零 LLM 成本的确定性基准转换流水线**：无需重写题目或引入裁判模型，仅靠频次桶排序、规则化技能剥离与实体所有权归并，就能把任意带验证器的静态基准升级为多轴演化基准，这一范式可直接迁移到 SWE-bench、OSWorld 等其他验证器型基准。
- **跨轴机理诊断极具工程指导意义**：实验证明「任务专属适应」适合工具和技能，而「从头暴露稳定全量池」反而更适合多专家协调；同时发现「选对专家只是门槛，跨专家协同执行才是深水区」，为后续设计双层优化（bi-level adaptation）和陈旧经验淘汰机制指明了清晰方向。

## 局限与展望
- **仅建模单调扩张，未覆盖能力更新与下线**：本文假设已发布能力永不删除或修改（$\mathcal{H}_t \subseteq \mathcal{H}_{t+1}$），但真实系统还会频繁发生 API 变更、技能弃用和专家替换，后续需要引入非单调的迁移与淘汰场景。
- **技能标注属于启发式近似且仅覆盖部分任务**：技能轴依赖 SQL 约束或词法锚点与验证器匹配，仅覆盖 76.6% 的符合条件种子任务，且匹配到的技能不保证唯一或充分必要；此外技能轴未评测多智能体系统，部分 MAS 方法（如 G-Memory、DeLM）在专家轴 ALE 上因算力预算限制未能跑完。
- **控制实验主力模型单一**：主表对比基本固定在 GPT-5 上（Claude Code 仅放附录做组内对比），而论文自身也发现技能调用率高度依赖底层模型（GPT-5 vs GPT-5.5 vs Claude Code 差异巨大），未来值得在更多异构基座模型上验证结论的普适性。
- **改进方向**：结合本文提出的双层适应思路，可以在内层学习记忆/提示词/路由策略的同时，引入外层元目标检测过时或有害的持久化产物，在 Harness 变化时执行选择性修订或遗忘。

## 相关工作与启发
- **vs 静态 Harness 基准（$\tau$-bench、SkillsBench、MultiAgentBench）**：它们在固定工具、技能或协作角色下评测单点任务表现；EvoHarnessBench 在相同底层任务上引入跨阶段能力扩张，揭示了固定快照下完全看不到的遗忘与委派漂移。
- **vs 自演化智能体基准（PaperBench、MLE-Bench、SkillLearnBench、SkillFlow）**：这类工作允许内层适应，或由智能体自己生成新技能，但外部供给的能力面固定且只看最终成绩；EvoHarnessBench 将演化源放在外部 Harness 并逐阶段追踪 FWT/BWT，专门衡量旧经验在新能力接入后的有效性。
- **vs 持续学习基准（AgentCL、ContinualLearningBench、CMRBench）**：AgentCL 与 ContinualLearningBench 改变的是任务分布而非 Harness；最接近的 CMRBench 虽引入外部扩张的模型池，却仅做模型路由选择，而 EvoHarnessBench 覆盖工具、技能、专家三轴并评测端到端执行与协作。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次清晰提出并形式化「外部 Harness 演化」与「Harness 诱导遗忘」，切中真实智能体系统的核心痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 3 大能力轴、17 条演化流、单/多智能体及记忆/提示词/代码三大类适应方法，并配有深入的迁移、调用率与委派漂移归因分析。
- 写作质量: ⭐⭐⭐⭐⭐ 问题形式化严谨，主线结构清晰，表格与观察结论层层递进、高度自洽。
- 价值: ⭐⭐⭐⭐⭐ 既提供了可复用的确定性基准构造方法，也给出了针对工具、技能、专家三轴截然不同的工程适配洞见。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution](jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution.md)
- [\[ICLR 2027\] Learning from Research: Toward Lifelong Agent Harness Evolution](learning_from_research_toward_lifelong_agent_harness_evolution.md)
- [\[ICLR 2026\] Your Agent May Misevolve: Emergent Risks in Self-evolving LLM Agents](../../ICLR2026/llm_agent/your_agent_may_misevolve_emergent_risks_in_self-evolving_llm_agents.md)
- [\[ICLR 2027\] AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?](agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks.md)
- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)

</div>

<!-- RELATED:END -->
