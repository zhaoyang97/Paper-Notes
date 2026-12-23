---
title: >-
  [论文解读] Learning to Continually Learn via Meta-learning Agentic Memory Designs
description: >-
  [NeurIPS 2026][LLM Agent][智能体记忆] 提出 ALMA 框架，通过以可执行 Python 代码为搜索空间的元智能体与基于性能-访问平衡的开正向探索机制，全自动演化出超越人工精心设计的领域专精智能体记忆系统。 基于基础模型（FMs）驱动的自主智能体系统在复杂序列决策与工具使用任务中取得了显著进展…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "智能体记忆"
  - "终身学习"
  - "元学习"
  - "开正向探索"
  - "自动化架构设计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta-learning_agentic_memory_designs/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta-learning_agentic_memory_designs/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning to Continually Learn via Meta-learning Agentic Memory Designs

**会议**: NeurIPS 2026  
**arXiv**: [2602.07755](https://arxiv.org/abs/2602.07755)  
**代码**: [https://github.com/zksha/alma](https://github.com/zksha/alma)  
**领域**: LLM Agent  
**关键词**: 智能体记忆, 终身学习, 元学习, 开正向探索, 自动化架构设计  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta-learning_agentic_memory_designs/](https://papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta-learning_agentic_memory_designs/)  

## 一句话总结
提出 ALMA 框架，通过以可执行 Python 代码为搜索空间的元智能体与基于性能-访问平衡的开正向探索机制，全自动演化出超越人工精心设计的领域专精智能体记忆系统。

## 研究背景与动机
基于基础模型（FMs）驱动的自主智能体系统在复杂序列决策与工具使用任务中取得了显著进展，但大语言模型在推理阶段天然具备无状态特性（statelessness）。面对跨任务的长程探索或动态环境时，智能体无法直接沿权重累积经验，每次部署往往不得不从零开始试错，缺乏像人类一样的终身持续学习能力。为了打破这一瓶颈，学术界普遍引入外置记忆机制，通过持久化存储历史交互轨迹与策略心得，并在遇到新任务时检索上下文，辅助智能体进行经验复用。

然而，现存的智能体外置记忆架构绝大多数高度依赖人类专家的手工设计与经验硬编码。不同任务领域对记忆模式的需求差异巨大：对话交互需要捕捉用户画像与长期偏好，实体机器人或家政操作需要维护物体空间拓扑与容器属性，而战略解谜或迷宫冒险则需要抽象提炼高阶规则解耦机制与技能库。人工针对每个领域逐一定制数据库 Schema、更新与检索逻辑不仅耗时耗力，而且容易局限在人类思维盲区中，难以应对更加复杂非平稳的环境演化。

回顾机器学习发展史，从手工特征工程到表征学习、从手工调参到神经架构搜索，人工组件最终被自动化学习算法替代是一条被反复验证的技术规律。本文正是顺应这一脉络探索“学习如何持续学习（learning to continually learn）”的底层架构。**核心 idea：将智能体记忆的设计空间抽象为图灵完备的可执行 Python 代码，通过元智能体结合开正向档案演化（open-ended exploration），端到端自动化发现超越人类手工设计、自适应不同任务领域的专精记忆结构。**

## 方法详解

### 整体框架
ALMA（Automated meta-Learning of Memory designs for Agentic systems）的核心流程建立在一个循环迭代的演化系统之上。系统维护一个记忆设计档案库（Memory Design Archive），在每一轮元学习步骤中，元智能体（Meta Agent）通过非贪婪的概率采样挑选历史有潜力的记忆方案作为垫脚石，结合其评估日志与失败轨迹进行反思和规划，编写出全新的可执行代码候选。新生成的记忆模块在沙盒环境中通过自省机制调试运行后，挂载至固定基座智能体进行多阶段测试，最终将性能指标与轨迹子集沉淀回档案库以引导后续演化。

整个方法的自动化流水线与数据流转如下图所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["记忆设计档案库<br/>历史代码+评估日志+访问频次"] --> B["档案采样机制<br/>平衡增益与访问频度惩罚"]
    B --> C["元规划与代码实现<br/>Meta Agent 反思规划并生成代码"]
    C --> D["自省调试与沙盒试跑<br/>捕获运行时错误最多重试3轮"]
    subgraph E["两阶段持续学习评估"]
        direction TB
        E1["记忆收集阶段<br/>无记忆探索积累轨迹并执行 general_update"] --> E2["部署评估阶段<br/>调用 general_retrieve 注入提示词测试成功率"]
    end
    D --> E
    E --> F["结果沉淀与归档<br/>分层采样代表性日志并更新采样分"]
    F --> A
```

### 关键设计

**1. 代码化记忆抽象接口：以图灵完备空间释放记忆拓扑与流转机制**

为使元智能体既不受制于僵化的预设超参数网格，又不至于陷入低级语法混乱，ALMA 在 Python 抽象基类中定义了两级核心抽象：外层的全局流转控制器 `MemoStructure` 与内层的模块化子记忆层 `Sub_memo_layer`。每个子记忆层独立封装 `update()`、`retrieve()` 及其专属数据库（如向量库 Chroma、关系拓扑图 NetworkX 等）；而 `MemoStructure` 则通过 `general_update()` 与 `general_retrieve()` 统一编排各子模块的执行序列与数据流路由。这种设计将搜索空间拓宽为图灵完备的 Python 代码，允许元智能体自发探索出层次化图结构、规则符号库、反射式动作掩码乃至多阶段动态检索链。

**2. 开正向档案采样机制：规避局部最优与发现潜在垫脚石**

搜索高维度代码架构极易陷入局部最优或贪婪早熟收敛。ALMA 拒绝单纯选择历史表现最高的设计（即贪婪搜索），而是借鉴新型探索算法与 DGM 思想构建概率档案采样机制。对档案库 $\mathcal{A}_l$ 中的候选记忆 $\mathcal{M}_i$，先将其相较于无记忆基线的绝对增益通过 Sigmoid 映射：
$$\hat{f}_{\mathcal{M}_i} = \sigma\big(\lambda (f_{\mathcal{M}_i} - f_0)\big) = \frac{1}{1 + \exp\big(-\lambda(f_{\mathcal{M}_i} - f_0)\big)}$$
再引入对访问次数 $t_{\mathcal{M}_i}$ 的对数惩罚项计算综合适应度评分 $J_i$：
$$J_i = \hat{f}_{\mathcal{M}_i} - \alpha \log(1 + t_{\mathcal{M}_i})$$
最终通过带温度系数 $T$ 的 Softmax 概率分布采样候选设计：
$$p_i = \frac{\exp(J_i / T - \max_j J_j / T)}{\sum_{k=1}^{|\mathcal{A}_l|} \exp(J_k / T - \max_j J_j / T)}$$
该公式确保了表现优异但探索不充分的方案获得更高优先级，同时所有设计都保留非零采样概率，使得诸如“空间归一化”、“属性校验”等短期提升不明显但为后续重大突破铺垫的“垫脚石（stepping stones）”机制能够被保留并持续突变。

**3. 反思闭环与沙盒自省调试：确保自主编写代码的健壮执行**

元智能体生成复杂代码时不可避免会出现命名不规范、依赖缺失或运行时异常。ALMA 在正式将代码接入下游大评估前，专门设置了“规划-生成-试跑-调试”闭环。在每个元学习步骤中，系统先提取被采样设计的代码片段与分层采样出的典型成功/失败轨迹，调用规划器生成结构化改进建议；实现器据此产出 Python 源码后，先在仅含少许任务（如 2 个收集任务与 3 个部署任务）的小规模沙盒环境中进行试跑。若抛出运行时异常，调试器（Debugger）接收 Traceback 错误回溯与上下文并启动自省重构，循环最多 3 轮直至代码零错误通过。

**4. 收集-部署双阶段严谨评测：解耦经验累积与泛化利用能力**

为了客观衡量记忆模块“收集经验”与“利用经验”的双向能力，ALMA 将环境数据集严谨对半切分：
- **记忆收集阶段（Memory Collection Phase）**：固定策略在没有外部记忆辅助下与环境独立交互，纯粹依靠任务固有难度生成原始轨迹与真值反馈，并调用被测记忆的 `general_update` 顺序写入内部数据库 $D_N$；
- **部署评估阶段（Deployment Phase）**：在全新的测试任务集合中，智能体以当前任务的初始目标与观测为输入，调用 `general_retrieve` 从 $D_N$ 提取针对性知识片段 $e$，将其动态拼接至基座模型 Prompt 中辅助决策。该阶段支持静态评估（评估对既有经验的利用）与动态评估（持续增量吸收部署期遭遇的新反馈），全面检验智能体在分布偏移下的持续自适应能力。

### 一个完整示例
在 MiniHack 迷宫环境中，ALMA 经过多次迭代演化出了包含 5 个异构子层的复合记忆架构：
1. **任务 Schema 层（TaskSchemaLayer）**：接收初始观测与文字描述，用正则规范化提取角色、阵营、初始背包与地图四周 8 邻域符号特征，生成紧凑的任务签名与向量检索 Query；
2. **空间先验图层（SpatialPriorLayer）**：内部维护一个 NetworkX 加权关系图，自动解析历史失败日志中“cannot move through bars”等报错，动态更新实体与属性边（如 `wall -> blocks_movement (support=280.5)`、`boulder -> pushable`）；
3. **策略提炼层（StrategyLibraryLayer）**：从过往成功或部分完成的片段中总结高维行动规范（如“避免推石入死角”、“优先探索未踩格子”）；
4. **风险交互层（RiskAndInteractionLayer）**：监控 HP 低谷期与负面状态消耗品的使用规律；
5. **反射式微观建议层（ReflexRulesLayer）**：基于当前 8 邻域阻挡状态动态计算动作掩码（Action Mask），直接将碰壁概率最高的非法动作（如向实心墙移动）打上 blocked 标签，并向前置规划器输出优先级移动建议。

### 损失函数 / 训练策略
ALMA 属于无梯度的黑盒元搜索框架。元智能体（Meta Agent）采用 GPT-5，在搜索阶段评估代码所用的基座模型为轻量级的 GPT-5-nano，从而在有限算力开销下快速完成大量候选架构的性能筛选。搜索历经 11 个全局步骤，总计探索演化出 43 种全新代码记忆系统。测试阶段为了检验迁移泛化性，不仅在原模型 GPT-5-nano 上测试，还跨模型零样本迁移至更强模型 GPT-5-mini，验证发现的记忆架构的通用鲁棒性。

## 实验关键数据

### 主实验
主实验在 BALROG 评估套件中的四大高难度序贯决策基准上进行评测：包含具身指令理解的 ALFWorld、文本文字冒险游戏 TextWorld、可动态篡改规则的逻辑推箱子 Baba Is AI，以及基于 NetHack 改编的开放随机地牢 MiniHack。测试分为基座模型与元学习时一致的 GPT-5-nano 设定，以及迁移至更强模型 GPT-5-mini 的零样本迁移设定。

| 基准环境 | 评估模型 | 无记忆 (No Memory) | 轨迹检索 (Trajectory) | ReasoningBank | Dynamic Cheatsheet | G-Memory | ALMA (本文发现) | 相对无记忆提升 |
|---|---|---|---|---|---|---|---|---|
| ALFWorld | GPT-5-nano | 2.9 ± 0.8% | 5.2 ± 1.9% | 5.2 ± 1.3% | 5.7 ± 0.8% | 7.6 ± 0.5% | **12.4 ± 0.5%** | +9.5% |
| TextWorld | GPT-5-nano | 5.4 ± 1.0% | 2.7 ± 0.9% | 5.3 ± 0.8% | 4.3 ± 1.0% | 2.1 ± 0.8% | **6.2 ± 1.7%** | +0.8% |
| Baba Is AI | GPT-5-nano | 9.5 ± 2.4% | 19.0 ± 6.3% | 9.5 ± 2.4% | 9.5 ± 4.8% | 14.3 ± 4.1% | **19.0 ± 2.4%** | +9.5% |
| MiniHack | GPT-5-nano | 6.7 ± 1.7% | 7.5 ± 1.4% | 9.8 ± 1.7% | 9.2 ± 0.8% | 6.8 ± 2.3% | **11.7 ± 2.2%** | +5.0% |
| **四项总平均** | **GPT-5-nano** | 6.1% | 8.6% | 7.5% | 7.2% | 7.7% | **12.3%** | **+6.2%** |
| ALFWorld | GPT-5-mini | 67.6 ± 1.0% | 80.0 ± 1.4% | 67.1 ± 2.9% | 78.6 ± 3.3% | 74.8 ± 0.5% | **87.1 ± 1.4%** | +19.5% |
| TextWorld | GPT-5-mini | 60.5 ± 4.4% | 67.0 ± 1.3% | 56.1 ± 3.4% | 57.8 ± 7.9% | 68.8 ± 4.7% | **75.0 ± 2.3%** | +14.5% |
| Baba Is AI | GPT-5-mini | 21.4 ± 0.0% | 30.9 ± 2.4% | 21.4 ± 4.1% | 38.0 ± 6.3% | 26.2 ± 6.3% | **33.3 ± 2.4%** | +11.9% |
| MiniHack | GPT-5-mini | 15.0 ± 1.4% | 16.7 ± 0.8% | 15.8 ± 3.0% | 11.7 ± 3.3% | 14.2 ± 2.2% | **20.0 ± 2.9%** | +5.0% |
| **四项总平均** | **GPT-5-mini** | 41.1% | 48.6% | 40.1% | 46.5% | 46.0% | **53.9%** | **+12.8%** |

### 消融实验
为验证 ALMA 所倡导的“开正向探索（Open-ended Exploration）”相对于传统“贪心局部精炼（Greedy Search）”的优越性，作者在相同探索候选预算（43 轮）下在 ALFWorld 上进行了搜索策略对比：

| 搜索策略 | GPT-5-nano 成功率 | GPT-5-mini 迁移成功率 | 机制说明 |
|---|---|---|---|
| 贪婪搜索 (Greedy Search) | 11.9 ± 0.5% | 77.1 ± 0.8% | 永远只选当前历史得分最高的设计进行单线派生 |
| **ALMA (开正向探索)** | **12.4 ± 0.5%** | **87.1 ± 1.4%** | 引入增益平滑与访问频次对数惩罚，保留低分潜质分支 |

### 关键发现
- **开正向探索是跳出局部极值的核心动力**：在贪婪搜索下，系统过早锁死在局部架构的细微参数改动中；而 ALMA 的树状演化图清晰显示，通向最优解的关键路径上往往存在诸如初版加入时并没有明显涨点甚至微跌的“中间机制”（如空间属性标准化、方向阻挡掩码等），贪婪算法会将其直接抛弃，而开正向探索使得这些垫脚石得以保留并与后续策略突变结合爆发质变。
- **跨基座模型正向增益反超**：在更强智能体 GPT-5-mini 下，ALMA 发现的记忆模块实现了比在 GPT-5-nano 上更加显著的增益（平均提升 12.8% 对比 6.2%，净拉开差距 6.6%），表明自动发现的记忆架构提取并传递的是高信息纯度的决策先验，模型推理能力越强，对这类结构化知识的利用效率越高。
- **卓越的数据扩展与分布偏移适应能力**：在 ALFWorld 的轨迹扩展实验中，ALMA 在小样本下即能达到人工记忆的大样本水平，且随着收集轨迹增加展现出更好的单调可扩展性；在跨房型、跨未见物品的 `valid_unseen` 分布偏移测试中，结合动态记忆更新模式的 ALMA 斩获 84.1% 胜率，远超所有基线。
- **极致的成本与上下文能效比**：端到端记忆构建与检索花费（End-to-End Memory Cost）仅为 0.09 美元，同时在注入提示词的 Token 开销上精准精炼，避免了像全量轨迹检索那样直接撑爆智能体 Context Window 引起的注意力稀释。

## 亮点与洞察
- **从“手工调 Schema”到“代码自编程演化”**：跳出了人类预设检索算子组合的狭窄圈子，把记忆设计全面映射为可执行 Python 代码，真正兑现了 AI 终身自主进化的“Bitter Lesson”。
- **领域专精架构的自然涌现**：演化展现出令人惊叹的自适应多样性——在强调物理拓扑的家政/探险类游戏（ALFWorld/TextWorld）中，记忆系统自动进化出房间拓扑与实体容器属性表；在重推理与符号规则的游戏（Baba Is AI/MiniHack）中，系统则演化出高阶策略库、反思闭环与动态动作掩码。
- **高鲁棒的跨模型迁移性**：用低成本模型搜索架构，成果直接平移到更高端的大模型上反而表现出更大的性能收益，这证明自动化演化出的并非针对特定模型的 Prompt 偶然过拟合，而是通用的记忆交互与知识表征算法。

## 局限与展望
- **离线分阶段学习与测试**：受限于多轮 Rollout 的推断成本，当前演化流程仍划分了专门的元学习阶段与下游测试阶段，尚未做到面对任意全新未知场景时的边推理边即时自重构代码（Online Meta-Learning）。
- **执行安全与越狱沙盒依赖**：代码生成具有通用表达力的同时也带来了潜在安全隐患，目前必须严密依赖隔离 Docker/容器沙盒防止意外的系统外部交互，且依赖人工抽检过滤潜在 Prompt Injection 攻击。
- **基础 FMs 本身权重的无状态性未变**：研究聚焦于 Token-level 外部显式记忆，模型的内部隐空间与底层参数仍旧是静态固定的，未来可探索将代码搜索范式进一步与模型自身潜空间状态刷新机制结合。

## 相关工作与启发
- **vs 手工设计智能体记忆 (ReasoningBank, Dynamic Cheatsheet, G-Memory)**: 传统工作依赖人类手工规定图层级、摘要格式或向量检索逻辑，在面对不同领域时泛化乏力；ALMA 将其整体下沉为搜索空间的一员，在性能、Token 开销和领域适应度上全面超越人工基线。
- **vs 通用智能体系统架构自动化 (ADAS, AgentSquare, DGM)**: ADAS 等工作主要聚焦于一次性单任务（One-shot execution）的 Multi-Agent 通信拓扑优化；ALMA 是首个将开正向代码演化引入外置记忆与终身学习（Continual Learning）维度的系统，明确定义了双阶段持续学习评估准则。
- **vs 纯演化/贪婪记忆学习 (MemEvolve)**: 并发工作 MemEvolve 依赖现有手工设计的启发式种子初始化并采用贪婪淘汰；ALMA 从空基类纯自主编写冷启动，依托非贪婪加权采样挖掘非直观的架构组合。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次将代码空间开正向元学习应用于智能体终身记忆架构发现]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 4 个序贯决策基准、多基座模型迁移、动态分布偏移及端到端能耗分析]
- 写作质量: ⭐⭐⭐⭐⭐ [问题提出切中痛点，架构演化脉络清晰，附录代码实现详尽完备]
- 价值: ⭐⭐⭐⭐⭐ [为实现自我改进、自适应进化的通用终身学习智能体指明了全新的技术路径]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents.md)
- [\[NeurIPS 2026\] AutoMem: Automated Learning of Memory as a Cognitive Skill](automem_automated_learning_of_memory_as_a_cognitive_skill.md)
- [\[NeurIPS 2026\] GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations](groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations.md)
- [\[NeurIPS 2026\] Learning Agentic Policy from Action Guidance](https://papernotes.org/NeurIPS2026/llm_agent/learning_agentic_policy_from_action_guidance/)

</div>

<!-- RELATED:END -->
