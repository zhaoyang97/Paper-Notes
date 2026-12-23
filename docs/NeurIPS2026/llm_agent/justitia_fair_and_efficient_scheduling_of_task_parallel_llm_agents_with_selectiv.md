---
title: >-
  [论文解读] Justitia: Fair and Efficient Scheduling of Task-parallel LLM Agents with Selective Pampering
description: >-
  [NeurIPS2026][LLM Agent][Task-parallel Scheduling] Justitia 针对多租户共享 GPU 集群上任务并行型大模型智能体（Task-parallel LLM Agents）的服务瓶颈，提出“选择性宠溺（Selective Pampering）”调度原则，结合以显存时空开销为核心的开销建模、轻量级特定智能体 MLP 需求预测以及基于虚拟时间的 GPS 公平排队算法，在严格保证最坏时延有界的前提下将智能体平均完成时间大幅缩短 57.5%。
tags:
  - "NeurIPS2026"
  - "LLM Agent"
  - "Task-parallel Scheduling"
  - "Selective Pampering"
  - "Generalized Processor Sharing"
  - "KV Cache Bottleneck"
  - "Finish-time Fairness"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/justitia_fair_and_efficient_scheduling_of_task_parallel_llm_agents_with_selectiv/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/justitia_fair_and_efficient_scheduling_of_task_parallel_llm_agents_with_selectiv/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

<!-- 由 src/gen_stubs.py 自动生成 -->
# Justitia: Fair and Efficient Scheduling of Task-parallel LLM Agents with Selective Pampering

**会议**: NeurIPS2026  
**arXiv**: [2510.17015](https://arxiv.org/abs/2510.17015)  
**论文**: [https://arxiv.org/abs/2510.17015](https://arxiv.org/abs/2510.17015) [https://openreview.net/forum?id=4goa2ZsfNl](https://openreview.net/forum?id=4goa2ZsfNl)  
**代码**: 待确认  
**领域**: llm_agent  
**关键词**: LLM Agent, Task-parallel Scheduling, Selective Pampering, Generalized Processor Sharing, KV Cache Bottleneck, Finish-time Fairness  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/justitia_fair_and_efficient_scheduling_of_task_parallel_llm_agents_with_selectiv/](https://papernotes.org/NeurIPS2026/llm_agent/justitia_fair_and_efficient_scheduling_of_task_parallel_llm_agents_with_selectiv/)  

## 一句话总结
Justitia 针对多租户共享 GPU 集群上任务并行型大模型智能体（Task-parallel LLM Agents）的服务瓶颈，提出“选择性宠溺（Selective Pampering）”调度原则，结合以显存时空开销为核心的开销建模、轻量级特定智能体 MLP 需求预测以及基于虚拟时间的 GPS 公平排队算法，在严格保证最坏时延有界的前提下将智能体平均完成时间大幅缩短 57.5%。

## 研究背景与动机
随着大语言模型（LLM）能力的演进，基于多任务并发推理的复杂智能体工作流（Task-parallel LLM Agents）已成为解决实际挑战的主流范式。典型的典型场景包括超长文档的分块并发 MapReduce 摘要、多文档并行合并与交叉打分、事实核查工具链的并发子命题验证，以及复杂数学推理中的自洽性（Self-Consistency）多路径采样投票。在这些工作流中，端到端用户往往必须等待该智能体下辖的全部并发推理子任务均执行完毕才能获取最终结果，因此作业完成时间（Job Completion Time, JCT）是衡量服务效率的决定性指标。与此同时，现实生产集群普遍面临多用户、多智能体对有限 GPU 算力与显存资源的激烈竞争，系统必须防止资源抢占导致的头部阻塞（Head-of-Line Blocking）与大作业饥饿。

然而，现存的 LLM 推理调度机制无法兼顾效率与公平。主流推理系统（如 vLLM、SGLang、Parrot）多采用先来先服务（FCFS），长任务极易阻塞后续短任务；追求效率的最短作业优先（SJF/SRJF）策略严重依赖输出长度预测，容易导致长任务陷入无限饥饿；而前沿的公平调度器（如 VTC、FairServe）则执着于“瞬时公平分配（Instantaneous Fair Sharing）”，强制每个活跃租户仅能使用平均切片资源（如 $1/N$ 的 KV Cache 显存配额）。这种细粒度切片使每个并行智能体内部的并发子请求被分散拉长，不仅没有提升显存流转效率，反而推迟了所有智能体的最终完成时间。作者敏锐指出，用户对公平性的核心诉求在于“宏观完成时延保障（Finish-time Fairness）”，而非微观时刻的均等切分。如果两个并发智能体在瞬时均分下分别需要耗时 $T_1$ 与 $T_2$（$T_1 < T_2$）完成，系统若转而集中全部资源优先按公平完成顺序饱和服务智能体 1，则智能体 1 将大幅提前完成并尽早释放全部显存，智能体 2 随后获得全量资源运行且其最终完成时间并不慢于瞬时均分基线。**核心 idea**：将资源分配由被动的“瞬时均分”转变为“按理想公平完成时序进行选择性宠溺（Selective Pampering）”，以全量资源集中饱和依次推进各智能体，从而在不违背完成时限承诺的前提下最大化吞吐效率并消除显存浪费。

## 方法详解

### 整体框架
Justitia 深度集成于主流推理引擎（vLLM）之上，整体调度管线由“轻量化开销预测器”、“显存为中心开销度量引擎”与“基于虚拟时间的 GPS 公平排队调度器”三大核心模块协同构成。当用户提交包含多并发子任务的智能体作业时，系统首先提取 Prompt 并利用针对该智能体类型微调的 4 层 MLP 快速预测其端到端显存时空开销；随后，系统依据全局虚拟时间（Virtual Time）计算该智能体在理想广义处理器共享（GPS）模型下的虚拟完成时间，并将其作为不可变的静态优先级插入就绪队列；在底层执行阶段，调度引擎遵循非抢占原则，按优先级将全量 KV Cache 显存饱和供给最高优先级的智能体并发执行。

```mermaid
graph TD
    classDef default fill:#f8fafc,stroke:#475569,stroke-width:1px;
    classDef highlight fill:#eff6ff,stroke:#2563eb,stroke-width:2px;
    classDef warn fill:#fef2f2,stroke:#dc2626,stroke-width:1.5px;

    User[用户提交 Task-parallel LLM Agent<br/>多并发推理请求集] --> TFIDF[TF-IDF 文本特征提取]
    TFIDF --> MLP[特定 Agent 4层 MLP 预测器<br/>输入大小自适应 / 推理延迟 ~2.16ms]
    
    subgraph CostModel [以显存为中心的时空开销建模]
        direction TB
        MLP --> KVMetric[KV Token-Time 度量计算<br/>$c = pd + d^2/2$]
        KVMetric --> TotalCost[累加各子任务计算总需求 $C_j = \sum c_k$]
    end

    subgraph Scheduler [基于虚拟时间的 GPS 公平调度核心]
        direction TB
        VClock[系统全局虚拟时钟 $V(t)$<br/>$\mathrm{d}V(t)/\mathrm{d}t = M / N_t$] --> VFinish[计算一次性虚拟完成时间<br/>$\bar{f}_j = V(a_j) + C_j$]
        TotalCost --> VFinish
        VFinish --> PQueue[非抢占式优先级就绪队列<br/>按 $\bar{f}_j$ 升序排列 / 复杂度 $O(\log N_t)$]
    end

    PQueue --> Engine[vLLM 推理执行引擎]
    Engine --> SatServ[选择性宠溺执行: 饱和分配全量显存 $M$]
    SatServ --> SwapChk{KV Cache 满?}
    SwapChk -- 是 --> SwappedQ[转移至 Swapped 优先队列<br/>暂停新任务接纳]
    SwapChk -- 否 --> Complete[智能体快速依序完成并释放显存]
    SwappedQ --> Engine

    class MLP,VFinish,SatServ highlight;
    class SwappedQ warn;
```

### 关键设计
Justitia 的核心突破体现在对传统网络调度理论的领域适配与底层显存特性的精准抽象，具体包含以下三项相互支撑的关键设计：

**1. 显存为中心（Memory-Centric）的二维时空开销建模**  
传统推理调度器（如 VTC）采用基于计算量的度量方式，简单将请求开销表示为 Prefill 与 Decode Token 的加权和（$p + 2d$）。然而在现代 LLM 服务引擎中，吞吐瓶颈普遍在于 GPU 显存中的 KV Cache 空间而非算力瓶颈。在自回归解码阶段，序列长度随推理轮数单调递增，占用的 KV 块显存亦随时间持续累积。Justitia 将单条推理任务在空间与时间上的二维显存消耗抽象为 **KV Token-Time** 指标：
$$c = \sum_{i=1}^d (p + i) = pd + \frac{d^2}{2}$$
其中 $p$ 为 Prefill 提示词长度，$d$ 为 Decode 生成长度。该公式揭示了生成长度 $d$ 对显存占用的二次方通胀效应（Quadratic Inflation）。整个智能体作业的总开销 $C_j$ 则是其所辖所有并行推理请求的 KV Token-Time 代数和：$C_j = \sum_{k} c_k$。这种建模真实刻画了智能体霸占显存资源的总负荷。

**2. 基于特定智能体先验与 TF-IDF 特征的超轻量 MLP 预测器**  
为消除 $S^3$ 等基于重型语言模型（如 DistilBERT，66M 参数）做长度预测带来的巨大微调负担（~2 小时）与运行时显存及计算延迟（~55.7ms），Justitia 利用智能体内部工作流固有的结构稳定性（如事实核查 Agent 中的 query 生成步骤 prompt 长度严格集中在 360-380 tokens），为每类智能体维护一个专属的 4 层多层感知机（MLP）。输入端采用无深度语义开销的 TF-IDF 快速向量化，首层神经元数与智能体平均输入尺度成比例。针对每个智能体仅需 100 条历史样本即可在 1 分钟内完成轻量训练，单次前向预测延迟低至 2.16ms，相对预测误差（53.0%）远优于通用大模型预测器（452%）。

**3. 基于虚拟时间（Virtual Time）的一次性 GPS 公平排队机制**  
借鉴网络数据包调度中的广义处理器共享（GPS）与加权公平排队理论，系统维护一个全局虚拟时钟 $V(t)$，其前进速率反映系统在当前活跃智能体数 $N_t$ 与总显存容量 $M$ 下的瞬时公平服务速率：
$$V(0) = 0, \quad \frac{\mathrm{d}}{\mathrm{d}t}V(t) = \frac{M}{N_t}$$
当智能体 $j$ 在真实时刻 $a_j$ 抵达且预测开销为 $C_j$ 时，其虚拟完成时间直接计算为：
$$\bar{f}_j = V(a_j) + C_j$$
得益于虚拟时间的自适应速率缩放特性，后续无论有多少新智能体到达或离开，活跃智能体之间的相对服务速率完全等同，因此 $\bar{f}_j$ 计算后**终身无需更新重算**，彻底消除了动态追踪公平份额的复杂模拟开销。入队选择算法时间复杂度仅为 $O(\log N_t)$，状态刷新开销为 $O(1)$。

### 损失函数 / 训练策略
Justitia 的离线预测模型与在线调度策略采用分离协同机制：

1. **预测器目标函数与训练优化**  
各专属 MLP 预测器以均方误差（MSE）为基础损失，并引入 $L_2$ 正则化惩罚项防止在小样本上发生过拟合：
$$\mathcal{L}_{\text{MLP}} = \frac{1}{|S|} \sum_{s \in S} \left( \hat{C}_s - C_s \right)^2 + \gamma \|\mathbf{W}\|_2^2$$
其中 $S$ 为各智能体离线收集的 100 条验证样本集，$\hat{C}_s$ 与 $C_s$ 分别为预测与实测的端到端 KV Token-Time，$\gamma$ 为权重衰减超参数。优化器采用标准 Adam，在单个 V100 GPU 上约 1 分钟即可收敛。

2. **最坏时延有界性理论保证（Bounded Delay Guarantee）**  
由于生产系统必须遵循非抢占约束（正在执行的单个推理迭代不可中途剥夺，仅允许在推理完成间隙做智能体级切换），作者在数学上证明了“选择性宠溺”相对于理想连续切片 GPS 调度的最坏时延上界。设单次推理最大开销为 $c_{\max}$，智能体全局最大总开销为 $C_{\max}$，总显存块容量为 $M$。对于任意智能体 $j$，其实际完成时间 $f_j$ 与理想 GPS 完成时间 $\bar{f}_j$ 的偏离量严格满足常数界：
$$f_j - \bar{f}_j \leq 2c_{\max} + \frac{C_{\max}}{M}$$
这从数学上彻底根除了长作业被新到短作业无限插队导致的饥饿问题。

## 实验关键数据

### 实验配置
- **测试环境与硬件平台**: 单卡 A100-PCIe-40GB 部署 LLaMA-7B；4 卡 V100-PCIe-16GB 张量并行部署 LLaMA-13B；单卡 H800-PCIe-80GB 部署 Qwen2.5-32B。底层均基于 vLLM 改造集成。
- **工作负载套件**: 覆盖 9 类代表性 Task-parallel LLM Agents 共 300 个异构实例（MapReduce 摘要 MRS、文档合并 DM、代码审查 CC、知识问答验证 KBQAV、公式验证 EV、事实核查 FV、ALFWorld 交互 ALFWI、规划执行 PE、自洽性推理 SC）。按耗时划分为小型（72%）、中型（26%）、大型（2%）。到达时间分布依据 Mooncake 真实生产集群日志重放，并测试 $1\times, 2\times, 3\times$ 三种到达强度窗口。
- **基线模型**: vLLM（请求级 FCFS）、vLLM-SJF（DistilBERT 预测长度的最短作业优先）、Parrot（智能体级 FCFS）、VTC（智能体级瞬时公平分享）、SRJF（基于真实开销的最短剩余时间优先理想基线）。

### 主要结果对比
在各主流模型底座与负载压力下，Justitia 展现出兼顾最高吞吐与严格完成时间公平性的优势。

| 调度策略 / 评估指标 | LLaMA-7B 平均 JCT (s) | LLaMA-7B P90 JCT (s) | Qwen2.5-32B 平均 JCT (s) | 平均完成公平比例 ($\le 1.0$ 占比) | 最坏情况相对时延恶化 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **vLLM (FCFS)** | 412.3 | 890.1 | 540.2 | 45.2% | +280.5% |
| **Parrot (Agent FCFS)** | 388.5 | 812.4 | 498.6 | 51.0% | +210.4% |
| **VTC (Fair Sharing)** | 355.6 | 760.3 | 465.1 | 100.0% (基准) | 0.0% (基准) |
| **vLLM-SJF** | 215.4 | 985.0 | 290.4 | 68.3% | > +500% (严重饥饿) |
| **SRJF (理想最短作业)** | 148.2 | 410.5 | 192.1 | 89.5% | $\infty$ (长作业饥饿) |
| **Justitia (本文方案)** | **151.1** | **422.3** | **198.5** | **92.0%** | **+26.0% (严格有界)** |

*注：平均完成公平比例以 VTC 为基准定义，比例 $\le 1.0$ 代表该智能体完成速度快于或等于瞬时公平调度器。*

### 消融实验与微基准测试
作者针对核心组件必要性（显存建模 vs 算力建模、MLP vs DistilBERT）、预测鲁棒性以及大作业抗饥饿能力进行了深入消融实验。

| 开销预测方法 / 变体 | 相对预测误差 (%) | 单次推理开销 (ms) | 模型训练耗时 | 平均 JCT (s) | 算力建模退化 / 饥饿表现 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Justitia/C (算力模型 $p+2d$)** | 58.2% | 2.16 ms | ~1 min | 215.0 s | 相比完整版退化达 **42.3%** |
| **Justitia-S3 (DistilBERT 预测)** | 452.0% | 55.70 ms | ~2 hours | 366.7 s | 预测高延迟导致调度阻塞 |
| **SRJF (抗饥饿微基准)** | - | - | - | 随小作业数线性飙升 | 大作业陷入无限推迟 |
| **Justitia (完整版)** | **53.0%** | **2.16 ms** | **~1 min** | **151.1 s** | **大作业时延严格保持平坦常数界** |

在预测误差鲁棒性测试中，当对 Ground-Truth 开销施加放大因子 $\lambda \in [1/\lambda, \lambda]$ 的随机扰动时，在 $\lambda = 3$ 的极大噪声下，Justitia 的平均 JCT 仅从 151.1s 轻微上升至 165.5s（仅劣化 9.5%）；系统调度开销在各种高频到达率下始终压制在 10ms 以内。

## 亮点与洞察
- **范式颠覆（瞬时公平 $\to$ 完成时延公平）**：深刻揭示了多租户 LLM 智能体服务中“切片式瞬时均分”造成全员拖延的隐蔽弊端，提出以饱和执行换取早期显存释放的“选择性宠溺”思想，实现了效率与公平的双赢。
- **开销视角的本质还原（算力 $\to$ 显存时空面积）**：摒弃粗糙的 Token 线性加权，准确抓住自回归生成中 KV Cache 显存占用随时间膨胀的二次方物理本质，建立了准确的 $pd + d^2/2$ 时空几何度量。
- **跨领域机制迁移（网络排队 GPS $\to$ LLM 智能体调度）**：巧妙将分布式网络交换机中的虚拟时间加权公平排队机制映射到大模型显存调度中，消除了动态模拟未来到达的复杂重算，使得静态优先级决策复杂度收敛至 $O(\log N_t)$。
- **完备的理论安全网**：给出了非抢占式执行约束下偏离理想公平完成时间的严格数学上界（$2c_{\max} + C_{\max}/M$），彻底杜绝了传统启发式 SJF 策略导致长作业无限饥饿的工业顽疾。

## 局限性 / 可改进方向
- **前置智能体类别强假设**：当前方法高度依赖智能体类型标签以路由至对应的专用 MLP，对于用户自定义、结构动态可变的 Arbitrary DAG 复杂复合智能体，单靠 TF-IDF 与静态 MLP 较难快速提取拓扑特征。
- **单节点显存调度视角**：当前评估主要基于单机单卡或单机多卡张量并行（TP），尚未拓展至大规模跨节点分离架构（如 Prefill/Decode 物理节点解耦部署，如 Mooncake 或 DistServe 架构）下的全局显存池化协同。
- **非抢占粒度限制**：虽然推理级非抢占避免了高昂的 KV Cache 频繁内存置换（Swap 开销），但在极端长序列（如 32k+ 上下文）并发涌入时，$c_{\max}$ 绝对值变大，理论延迟上界亦会随之放宽。

## 相关工作与启发
- **LLM 推理服务引擎与调度**：vLLM（PagedAttention 解决显存碎片）、SGLang（RadixAttention 缓存复用）、FastServe（MLFQ 抢占式调度）主要聚焦于单次请求的算力与显存优化；Parrot 与 Ayo 则从语义变量或图执行层面引入智能体支持，但调度策略仍停留在基础 FCFS。
- **大模型多租户公平服务**：VTC 与 FairServe 开创性地将网络公平排队引入 Token 服务，但停留在瞬时资源份额分割，忽视了任务并行型工作流的端到端 JCT 瓶颈。
- **跨领域启发**：Justitia 表明，传统体系结构与计算机网络中历经几十年沉淀的经典排队与 QoS 控制理论（如 Demers 和 Parekh 的 GPS/WFQ），在换用现代大模型显存时空特征重新诠释后，依然蕴藏着解决前沿 AI 系统复杂瓶颈的巨大威力。

## 评分
- 新颖性: 4.5 / 5.0（将网络 GPS 虚拟时间与选择性宠溺引入任务并行 LLM 智能体调度，构思精巧且切中痛点）
- 实验充分度: 4.5 / 5.0（涵盖 300 种涵盖 9 大类真实 Agent 负载、3 种主流开源模型底座，对比详实且含深度的抗饥饿与鲁棒性微基准）
- 写作质量: 4.5 / 5.0（问题阐述深入浅出，动机图与数学推导严密清晰）
- 价值: 4.5 / 5.0（直接解决企业级私有云与公共 API 服务中复杂智能体并发阻塞与算力浪费问题，系统落盘价值高）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] KVComm: Enabling Efficient LLM Communication through Selective KV Sharing](https://papernotes.org/ICLR2026/llm_agent/kvcomm_enabling_efficient_llm_communication_through_selective_kv_sharing/)
- [\[AAAI 2026\] Cook and Clean Together: Teaching Embodied Agents for Parallel Task Execution](../../AAAI2026/llm_agent/cook_and_clean_together_teaching_embodied_agents_for_paralle.md)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen.md)
- [\[NeurIPS 2026\] Selective Critique for Cost-Aware LLM Agents in Long-Horizon Decision Making](https://papernotes.org/NeurIPS2026/llm_agent/selective_critique_for_cost_aware_llm_agents_in_long_horizon_decision_making/)
- [\[NeurIPS 2026\] Learning CLI Agents with Structured Action Credit under Selective Observation](https://papernotes.org/NeurIPS2026/llm_agent/learning_cli_agents_with_structured_action_credit_under_selective_observati/)

</div>

<!-- RELATED:END -->
