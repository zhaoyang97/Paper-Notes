---
title: >-
  [论文解读] Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents
description: >-
  [ICLR 2027][LLM Agent][智能体记忆] 本文提出后端无关的在线记忆控制框架 MemCon，将大语言模型智能体的记忆访问与维护建模为马尔可夫决策过程，在不增加任何额外 LLM 调用的前提下，通过轻量级表格型 UCB 策略动态决定检索深度、成功计划注入与记忆剪枝，在 GPT-4.1-mini 上相比底层 G-Memory 提升六基准平均成功率 2.6–4.2 个百分点，同时降低平均输入 token 消耗 10.9–24.1%。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "智能体记忆"
  - "自适应检索"
  - "上下文赌博机"
  - "记忆控制"
  - "在线学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents

**会议**: ICLR 2027  
**arXiv**: [2607.13591](https://arxiv.org/abs/2607.13591)  
**OpenReview**: [https://openreview.net/forum?id=ADB8Hdq0Q6](https://openreview.net/forum?id=ADB8Hdq0Q6)  
**代码**: [https://github.com/ericjiang18/MemCon/](https://github.com/ericjiang18/MemCon/)  
**领域**: LLM Agent  
**关键词**: 智能体记忆、自适应检索、上下文赌博机、记忆控制、在线学习  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents/](https://papernotes.org/ICLR2027/llm_agent/memory_as_a_controlled_process_learned_adaptive_memory_management_for_llm_agents/)  

## 一句话总结
本文提出后端无关的在线记忆控制框架 MemCon，将大语言模型智能体的记忆访问与维护建模为马尔可夫决策过程，在不增加任何额外 LLM 调用的前提下，通过轻量级表格型 UCB 策略动态决定检索深度、成功计划注入与记忆剪枝，在 GPT-4.1-mini 上相比底层 G-Memory 提升六基准平均成功率 2.6–4.2 个百分点，同时降低平均输入 token 消耗 10.9–24.1%。

## 研究背景与动机
大语言模型（LLM）智能体在长程交互规划与工具使用中高度依赖外部记忆来沉淀跨任务经验，近年来关于“存什么”的研究已发展出轨迹向量库（MetaGPT、MemoryBank）、技能库（Voyager）、反思洞察库（ExpeL）以及层次化图记忆（G-Memory）和潜空间记忆（LatentMem）等多种存储形态。然而，绝大多数系统在“怎么用”上仍然依赖静态写死的流水线：无论当前记忆库是空还是存满数千条历史，无论任务是首次遇见还是重复目标，无论智能体正在顺利推进还是已经连续卡死，系统每步都按固定查询模板、固定 `top_k` 与固定图跳数发起检索。

这一静态假设在真实任务流中制造了明显的失配矛盾：检索过浅会漏掉可复用的成功路径与关键规则，检索过深又会在记忆稀疏的冷启动阶段或简单问答任务里引入大量噪声、白白推高上下文 token 成本；当智能体反复执行相同无效动作陷入死循环时，继续用原查询重读同一批 `top_k` 更是无济于事；而在长达数百个任务的持续流中，如果不对膨胀且含噪的记忆做合并与遗忘，检索精度会不断下滑。虽然 MemGPT 等工作通过让 LLM 自己充当记忆控制器实现了自适应，但每步额外的推理开销和延迟代价高昂；而 Memory-R1 等微调路线又要求改动或专门训练模型参数，难以即插即用。

本文选择在存储后端之上插入一层轻量、冻结主干模型且零额外 LLM 调用的自适应控制层，把记忆操作从“静态读取管道”转变为“随任务与记忆状态演化的受控过程”。**核心 idea：将记忆检索、成功计划复用、换词重检与库维护统一形式化为 Memory MDP，并利用带先验热启动和反向折扣归因的在线表格型 UCB 上下文赌博机，在部署过程中根据二值任务成败持续学习最优记忆控制策略。**

## 方法详解

### 整体框架
MemCon 本身不发明新的记忆存储结构，而是作为一层薄封装挂载在任意兼容的记忆后端（如 G-Memory、MemoryBank、Voyager 等）外侧，将“存什么”与“怎么调”彻底解耦。每当智能体在交互步骤中需要访问记忆时，控制器先从当前任务进度和记忆库状态中抽取紧凑离散状态键，再通过查表式 UCB 策略选出一条具体的记忆操作及参数，交由后端无关封装层执行检索或维护，并在需要时拼接泛化成功计划或目标分解提示送入冻结的 LLM；任务结束后，环境返回的成败与步数效率奖励通过反向折扣回传给本轮所有访问过的状态-动作对，实时更新并持久化 Q 表。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务步进与记忆库状态"] --> B["状态离散化与 Memory MDP 建模<br/>8 维离散键 + 9 类动作"]
    B --> C["在线 UCB 策略与反向折扣归因<br/>先验热启动查表决策"]
    C --> D["后端无关封装层与增强记忆操作<br/>调用底层 retrieve / maintain + 计划注入"]
    D --> E["冻结 LLM 执行动作并完成任务"]
    E -->|任务结束奖励回传| C
```

### 关键设计

**1. 状态离散化与 Memory MDP 建模：把任务进度与记忆状态统一编码为可查表的决策空间**

静态记忆系统之所以在不同阶段顾此失彼，是因为它看不到“此刻任务进展到哪一步、记忆库里到底有没有靠谱经验”。MemCon 将记忆控制抽象为马尔可夫决策过程 $\mathcal{M}_{\text{mem}}=(\mathcal{S},\mathcal{A},\mathcal{T},\mathcal{R},\gamma)$，其状态由任务侧与记忆侧两部分拼接并离散化为 8 维可哈希键：任务侧包含目标类型、步数阶段（早 `<8` / 中 `8–17` / 晚 `>=18`）、卡死标记（连续两步发出相同物理动作即置真）、手持物体数（封顶为 2）与已访问位置分桶（每 3 个新地点一桶、封顶为 4）；记忆侧包含记忆规模分桶（每 10 条一桶、封顶为 5）、当前目标是否存在可复用计划，以及学习阶段（前 15 个任务为冷启动，之后为热阶段）。这种粗粒度分桶刻意压低了状态空间规模，使表格策略能在几十个任务内充分重访并快速收敛；在原始 QA 评测中，交互侧特征保持恒定，状态自动退化为记忆规模、计划可用性与学习阶段 3 维。

动作空间 $\mathcal{A}$ 将操作类型与超参数打包为 9 个代表性离散配置，覆盖 4 种不同深度的检索（浅层 `top_k=1, insight_k=3, hop=1`、中层 `2/5/1`、深层 `3/8/2`、仅规则 `1/2/0`）、成功计划注入（`PlanInject`）、针对卡死状态的换思路重检（`Re-Retrieve`，附带替代方案查询后缀）、记忆合并（`Consolidate`）、遗忘剪枝（`Forget`）以及跳过检索（`NoOp`）。奖励仅在任务结束时由环境反馈给出，同时鼓励成功与少步数高效完成，并对失败施加负惩罚以抑制无效检索：

$$r(\tau_i) = r_{\text{succ}} \cdot \mathbf{1}[\text{success}] + \lambda \cdot \max\!\left(0,\, 1 - T_i / T_{\max}\right) - r_{\text{fail}} \cdot \mathbf{1}[\text{failure}]$$

其中 $T_i$ 为本轮实际步数，$T_{\max}$ 为最大步数上限，$r_{\text{succ}}=1.0$、$r_{\text{fail}}=0.5$、$\lambda=0.3$，使得单轮回报有界地落在 $[-0.5, 1.3]$ 之间。

**2. 在线 UCB 策略与反向折扣归因：零额外 LLM 调用的部署期自适应学习**

由于环境状态转移由不透明的 LLM 主干驱动，且不能为选记忆动作再额外花钱调用 LLM，MemCon 采用上下文赌博机近似，在部署期间直接在线学习表格型动作价值函数 $Q(\phi(s), a)$。每次记忆决策时，控制器仅凭一次查表完成 UCB 选臂：

$$a_t = \arg\max_{a \in \mathcal{A}} \left[\, Q(\phi(s_t), a) + c \sqrt{\frac{\ln N(\phi(s_t))}{N_a(\phi(s_t))}} \,\right]$$

其中探索项使用当前状态键的局部访问次数 $N(\phi(s_t))$ 与动作计数 $N_a(\phi(s_t))$。未访问动作拥有无穷大探索奖励，并通过人工可读的温和先验打破平局：`Retrieve` 设为 `+0.5`、`PlanInject` 为 `+0.3`、`Re-Retrieve` 为 `+0.1`、`Consolidate` 为 `0.0`、`Forget` 为 `-0.1`、`NoOp` 为 `-0.2`。这样系统在冷启动前几十个任务里不会盲目乱试有害动作，随着反馈积累又能迅速覆盖初始先验。

一轮任务包含多次记忆调用，但环境只在终局给出单一成败信号。为了把终局功过合理分配给沿途决策，MemCon 在任务结束后对本轮访问过的第 $j$ 次状态-动作对（共 $|\text{ep}|$ 次决策）做反向折扣蒙特卡洛更新：

$$Q(\phi_j, a_j) \leftarrow Q(\phi_j, a_j) + \alpha \left[\, \gamma^{|\text{ep}| - j - 1} \cdot r_i - Q(\phi_j, a_j) \,\right]$$

越靠近任务终局的记忆操作获得越接近无折扣的回报权重，而早期操作按 $\gamma$ 几何衰减；采用固定步长 $\alpha$ 而非算术样本均值，使控制器能够持续追踪记忆库内容动态演化带来的非平稳分布。Q 表每 5 次更新落盘一次（`./memcon/policy_q.json`），支持跨会话持续积累。

**3. 后端无关封装层与增强记忆操作：解耦存储与控制并补齐长程任务短板**

为了让上述策略不绑定到单一记忆实现，MemCon 通过极简双方法接口（`retrieve` 与 `store`）外加可选的 `maintain` 维护钩子包裹任意底层存储：当策略选出的参数（如 `hop` 或 `insight_k`）不被某个平面向量库支持时，封装层静默丢弃不支持参数；若底层不支持维护钩子，`Consolidate` 与 `Forget` 则静默降级为无操作。这种设计在接口层实现了对向量库、技能库、摘要记忆、潜空间记忆与图记忆的通用适配。

在此基础上，封装层还提供两项面向长程交互任务失败模式的文本拼接增强。其一是作为可学习 MDP 动作的**泛化计划注入（`PlanInject`）**：当某类目标任务成功完成后，系统提取其动作序列，通过正则改写器把具体实例编号替换为类别槽位（如 `shelf 3` $\to$ `[shelf]`、`mug 1` $\to$ `[mug]`，并支持不依赖词表的去尾号泛化变体），存入轻量 JSON 计划索引；后续再遇同类目标且策略选中 `PlanInject` 时，直接把这份模板前置拼入检索上下文，避免从原始轨迹做最近邻检索带来的细节干扰。其二是作为确定性启发式规则的**目标分解（Goal Decomposition）**：针对需要用两个物体重复执行同一原语的复合任务（如 ALFWorld 的 `puttwo`），自动注入“先完成物体 1 的全部步骤，再重复物体 2”的提示，并顺带检索对应的单物体计划模板。

### 一个完整示例
以 ALFWorld 连续任务流为例，展示 MemCon 的动态自适应过程：在前 15 个任务（冷启动阶段、记忆库少于 10 条）里，策略倾向选择浅层检索或 `NoOp`（冷启动阶段二者合计占比 41.0%，显著高于热阶段的 20.3%），避免空库或稀疏库稀释提示词。执行某次任务中途，若智能体连续两步发出相同无效动作，状态里的 `is_stuck` 翻转为真，控制器随即以 51.3% 的高概率切换至 `Re-Retrieve`，附加替代思路后缀重新检索不同经验以跳出死循环（未卡死时仅 4.3%）。一旦某类家务目标跑通并沉淀出如 `go to [shelf] -> take [mug] ...` 的泛化模板，后续再遇同类目标时 `plan_available` 为真，策略以 59.4% 的概率直接触发 `PlanInject` 复用计划。待任务流推进到数百轮、记忆规模超过 30 条后，`Consolidate` 与 `Forget` 的触发率从最初的 1.4% 升至 11.9%，定期压缩冗余规则，保持检索精炼。

### 损失函数 / 训练策略
MemCon 不更新 LLM 主干参数，也无任何控制器预训练阶段。不同主干模型的策略超参数 $(\alpha, \gamma, c)$ 在留出的 30 条 ALFWorld（Lobster）子集上经小规模网格搜索确定后，直接原封不动复用到全部 6 个基准和 3 个智能体框架：GPT-4.1-mini 为 $(0.15, 0.90, 1.4)$，Claude Sonnet-4 为 $(0.12, 0.92, 1.2)$，DeepSeek-V3.2 为 $(0.18, 0.88, 1.6)$。奖励常数（$r_{\text{succ}}=1.0, r_{\text{fail}}=0.5, \lambda=0.3$）、先验值与状态分桶阈值在所有主干间共享；交互任务采样温度设为 0、步数上限 30，QA 任务沿用基准默认预算，且主表均按真实在线部署方式单流顺序评测（不冻结记忆库）。

## 实验关键数据

### 主实验
实验覆盖 3 个长程交互基准（ALFWorld、PDDL、ScienceWorld）与 3 个知识/网页/工具问答基准（TriviaQA、WebWalkerQA、GAIA），横跨 3 个智能体框架（Lobster、LangGraph、Microsoft Agent-Framework）与 3 个主干模型（GPT-4.1-mini、Claude Sonnet-4、DeepSeek-V3.2），并在附录补充了 GPT-6-Luna、Qwen-3.8-27B 与 WorkBuddy Bench。主评测中 MemCon 封装 G-Memory 作为底层存储，与 G-Memory 构成控制变量对比。下表汇总 GPT-4.1-mini 上各框架的关键对比（成功率/准确率 S/A % 与平均每任务输入 token 数）：

| 框架 | 记忆方案 | ALFWorld | PDDL | SciWorld | TriviaQA | WebQA | GAIA | 平均 S/A | 平均输入 Token |
|------|----------|----------|------|----------|----------|-------|------|----------|----------------|
| Lobster | Empty（无记忆） | 43.3 | 33.3 | 28.0 | 69.5 | 17.9 | 20.6 | 35.4 | 29K |
| Lobster | G-Memory（底层静态） | 59.7 | 31.7 | 34.0 | 66.5 | 19.0 | 21.2 | 38.7 | 41K |
| Lobster | ExpBank（次优基线） | 59.0 | 33.3 | 30.0 | 69.0 | 17.8 | 20.0 | 38.2 | 40K |
| Lobster | **MemCon（本文）** | **67.9** | **35.0** | **38.0** | **71.5** | **20.6** | **22.4** | **42.6** | 36K (-10.9%) |
| LangGraph | Empty（无记忆） | 31.3 | 30.0 | 39.0 | 67.5 | 18.6 | 19.4 | 34.3 | 31K |
| LangGraph | G-Memory（底层静态） | **68.7** | 28.3 | 38.0 | 69.0 | **20.9** | 20.0 | 40.8 | 40K |
| LangGraph | Voyager | 59.7 | 33.3 | **40.0** | 67.5 | 17.5 | 20.0 | 39.7 | 38K |
| LangGraph | **MemCon（本文）** | **68.7** | **40.0** | **40.0** | 69.0 | 20.2 | **22.4** | **43.4** | 36K (-11.0%) |
| Agent-FW | Empty（无记忆） | 38.1 | 33.3 | 26.0 | **69.0** | 18.1 | 16.4 | 33.5 | 30K |
| Agent-FW | G-Memory（底层静态） | 70.2 | 33.3 | 28.0 | 66.0 | 19.4 | 20.0 | 39.5 | 40K |
| Agent-FW | OAgent | 63.4 | 30.0 | 37.0 | **69.0** | 18.1 | 18.2 | 39.3 | 40K |
| Agent-FW | **MemCon（本文）** | **71.0** | **40.0** | **38.0** | **69.0** | **20.9** | **23.0** | **43.7** | 30K (-24.1%) |

在跨主干扩展上，MemCon 在 GPT-4.1-mini（14/18）、Claude Sonnet-4（15/18）和 DeepSeek-V3.2（15/18）合计 54 个单元格中取得 44 次第一或并列第一：Sonnet-4 上三框架六基准均值达 52.4 / 53.0 / 54.8（显著高于 G-Memory 的 38.9 / 39.1 / 32.5 与 LatentMem 的 49.1 / 51.0 / 51.2）；DeepSeek-V3.2 上拿下全部 9 个交互式单元格第一（均值 65.0 / 66.5 / 65.2 vs G-Memory 57.1 / 60.6 / 55.7）；在更新的 GPT-6-Luna 与 Qwen-3.8-27B 上更是拿下全部 18/18 单元格最高分（超出 G-Memory 5.8–9.9 分）。在 Tencent WorkBuddy Bench（DeepSeek-V4.1-Flash-1017）上，MemCon 也将 Web 和 Code 赛道分别提升 +2.8 和 +3.8 个百分点。此外，在 GPT-4.1-mini 全部 18 个配置中，MemCon 的输入 token 均低于静态 G-Memory（例如 Lobster–TriviaQA 从 288 降至 58，反超无记忆基线）。

### 消融实验
下表分别展示 GPT-4.1-mini（Lobster）的组件消融结果（表 2）与 400 任务长流下的记忆维护诊断（表 3 & 附录表 13–14）：

| 组件配置 | ALFWorld (%) | GAIA (%) | 说明 |
|----------|--------------|----------|------|
| Static backend（静态 G-Memory） | 59.7 | 21.2 | 无控制器、固定检索参数 |
| + learned UCB（仅在线控制器） | 64.9 | 22.4 | 单靠控制器即贡献 5.2/8.2 分（约 63%）涨幅 |
| + plan injection（加入计划注入） | 66.4 | 22.4 | 交互任务再涨 +1.5 分 |
| + goal decomposition（加入目标分解） | 67.2 | 22.4 | 复合任务 `puttwo` 受益 |
| Full MemCon（完整系统） | **67.9** | **22.4** | 交互任务累计 +8.2 分，GAIA 全部涨幅来自控制器 |

| 400 任务长流配置 | 保留洞察数 / 均分 | 检索 Precision@3 | 每任务输入 Token | 末段 301–400 成功率 | 全程平均成功率 |
|------------------|-------------------|------------------|------------------|---------------------|----------------|
| Static（静态后端） | 412 / 1.87 | 41.2% | 68K | 45.0% | 46.0% |
| No maintenance（禁用合并与遗忘） | 398 / 1.92 | 43.8% | 61K | 56.0% | 53.8% |
| Full MemCon（完整维护） | **176 / 3.41** | **62.5%** | **44K** | **64.0%** | **56.8%** |

### 关键发现
- **核心增益来自在线控制策略本身**：在 ALFWorld 上，仅加入 UCB 控制器就拿下总提升的约 63%（59.7% $\to$ 64.9%），GAIA 上的 +1.2 分提升则 100% 来自控制器而非增强文本操作；在同底座、同框架下对比其他自适应策略，MemCon 零额外 LLM 调用即可领先 SimpleMem 风格（+5.2 ALF）、xMemory 风格（+3.7 ALF）与 MemGPT 风格 LLM 控制器（+4.5 ALF），且输入 token 更省（39K vs 47K–58K）。
- **后端无关性在五类存储上均有正向收益**：固定封装层与超参后，MemCon 包裹 MetaGPT（平面向量）、ChatDev（摘要）、Voyager（技能）、MemoryBank（衰减）和 G-Memory（图）在 ALFWorld 上分别带来 +4.5 至 +8.2 分（均值 +5.7）的提升，在 GAIA 上均带来 +1.2 分提升，但最终上限仍受限于底层存储本身的质量。
- **状态紧凑度决定在线收敛效率**：把状态历史扩成完整动作直方图会让访问状态数从 312 暴涨至 5,930，导致 134 任务内无法收敛且 ALFWorld 暴跌至 62.7%；而只追加“上一步操作”使状态增至 704 时，ALFWorld 和 ScienceWorld 反而可进一步微升至 68.7% 和 39.0%。同样，过于细密的分桶（3,420 状态）会破坏在线收敛。
- **先验热启动加速前期但不绑定上限，跨领域迁移有效**：冷启动（$Q_0=0$）和对抗反转先验在前 30 个任务明显落后（33.3% / 26.7% vs 热启动 46.7%），但在后 104 个任务中迅速追近（73.1% / 71.2% vs 74.0%），全程仍优于静态 G-Memory。将 ALFWorld 学到的 Q 表去掉 `goal_type` 后迁移到 ScienceWorld、PDDL 和 GAIA 并继续在线微调，收敛所需任务数减半且成功率再略微提升。
- **长流维护的价值随规模放大，统计显著性因基准而异**：400 任务流中，完整维护在末段 100 任务领先禁用维护版达 8 个百分点，且洞察数压缩一半以上、Precision@3 提升近 19 个百分点；三轮随机顺序/采样实验显示 ALFWorld（$p=0.004$）与 ScienceWorld（$p=0.011$）提升显著，而 GAIA（$p=0.087$）仅呈弱正向趋势；UCB 相比 $\epsilon$-greedy（$\epsilon=0.1$）仅多解 2 题，探索规则本身优势温和。

## 亮点与洞察
- **“存储 vs 控制”正交解耦的工程范式**：把记忆访问封装为类似操作系统调度的薄控制层，不要求重写向量库或微调主干 LLM，也不增加 LLM 推理步数。这种设计对现有各类 agent 框架（LangGraph、Agent-Framework 等）具备直接落地价值。
- **极简表格型赌博机在低样本在线部署中的反直觉胜出**：面对仅百余条任务的部署流，论文没有盲目上深度 RL 或神经网络价值估计，而是用 8 维粗离散状态 + 先验热启动 + 常数步长反向折扣更新，用极低的样本复杂度换取了真实可观测的在线适应速度，这一点非常值得工具路由、RAG 深度自适应等低样本在线决策问题借鉴。
- **诚实严谨的理论与实验边界交代**：作者在附录中明确区分了理想平稳 UCB1 界与实际非平稳常数步长实现之间的鸿沟，坦诚指出当前归因机制无法把维护动作对后续任务的长期收益回传，也不夸大 QA 小幅领先的统计显著性，行文非常克制。

## 局限与展望
- **维护动作的跨任务信用分配缺失**：默认更新式（Eq. 7）仅用当前任务的终局奖励更新本轮决策，而 `Consolidate` 和 `Forget` 的主要红利往往体现在几十个任务之后；虽然附录尝试了长度 5、衰减 0.8 的跨任务资格迹（全程 56.8% $\to$ 57.3%），但更系统的长程维护归因仍待研究。
- **状态特征与增强规则存在领域适配成本**：原始 QA 评测中交互侧 5 维特征全为常量，直到附录手动改用工具调用次数、重复调用、唯一 URL 等特征后 GAIA 才从 22.4% 升至 23.6%；同样，正则槽位改写与 `puttwo` 目标分解带有明显的交互基准先验，迁往开放域复杂工作流仍需任务侧特征工程。
- **超参调优规模小且不支持动作别名合并**：每主干超参仅在 30 条 ALFWorld 任务上网格搜索，跨子集稳定性未验证；此外，当底层存储不支持某些参数导致多个离散动作退化为相同行为时，表格 UCB 仍会分别探索这些冗余臂造成样本浪费，未来可通过后端能力声明动态裁剪动作空间或引入轻量上下文特征共享（如线性/神经赌博机）加以改进。

## 相关工作与启发
- **vs MemGPT / 简单自适应检索（SimpleMem、xMemory）**：MemGPT 将 LLM 本身作为记忆操作系统来翻页和发查询，SimpleMem/xMemory 依据查询复杂度或阅读不确定度动态扩检，均需额外 LLM 调用；MemCon 用零额外 LLM 调用的查表式在线赌博机实现多操作联合控制，在共享存储对比中延迟、token 成本和准确率全面占优，但缺乏 LLM 控制器那种自由改写语义查询的表达力。
- **vs G-Memory / Voyager / MemoryBank / LatentMem**：这些工作主要创新记忆的底层表征与组织形式（层次图、技能代码库、时间衰减向量、潜向量），而 MemCon 与它们处于正交层次，可直接套在它们外部控制检索深度与维护时机，二者是互补而非替代关系。
- **vs Memory-R1 / MemAct**：这两类工作通过结果驱动的强化学习端到端微调记忆管理模型或上下文编辑策略，表达能力更强但需要离线训练数据与权重更新；MemCon 保持主干 LLM 完全冻结，零预训练即可在闭源 API 上在线冷启动，适合无法微调或算力受限的生产部署场景。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将智能体记忆访问与维护清晰抽象为后端无关的 Memory MDP，并证明轻量无预训练在线赌博机即可显著超越静态与 LLM 驱动策略，切入角度精准实用。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 6 大基准、3 个主流框架、5 个主干模型与 5 种底层存储，并补齐了 400 任务长流、先验敏感性、状态粒度、跨领域迁移与三轮显著性检验，验证极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机直击痛点、公式与实现细节透明，尤其在理论适用范围与统计显著性边界上不夸大其词，读来非常清爽可信。
- 价值: ⭐⭐⭐⭐⭐ 零额外 LLM 调用且可直接封装任意现有记忆库，对当前工业界与学术界正在大量落地的长程 LLM Agent 具有很高的直接复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2027\] Controlled Memory Interference in Continual LLM Agents](../../AAAI2027/llm_agent/controlled_memory_interference_in_continual_llm_agents.md)
- [\[ICLR 2027\] RPMem: Learning Long-Term Recurrent Parametric Memory Across Sessions for LLM Agents](rpmem_learning_long-term_recurrent_parametric_memory_across_sessions_for_llm_age.md)
- [\[ICML 2026\] AdaMEM: Test-Time Adaptive Memory for Language Agents](../../ICML2026/llm_agent/adamem_test-time_adaptive_memory_for_language_agents.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)
- [\[ICLR 2027\] LongHarness: Advancing Agentic Reasoning over 100M-Token Corpora via Stateful Evidence Management](longharness_advancing_agentic_reasoning_over_100m-token_corpora_via_stateful_evi.md)

</div>

<!-- RELATED:END -->
