---
title: >-
  [论文解读] Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management
description: >-
  [NeurIPS 2026][LLM效率][KV-Cache 管理] 针对动态多智能体工作流中请求序列不确定导致传统 LRU 与静态图缓存策略失效的问题，本文提出了预测式 KV-Cache 管理系统 PBKV，通过融合全局调用拓扑、工作流执行历史与 Prefill 语义向量联合预测多步智能体调用概率，并配合分层驱逐与保守预取策略，在动态工作流上实现了最高 1.85× 的端到端加速与 2.55× 的缓存命中率提升。
tags:
  - "NeurIPS 2026"
  - "LLM效率"
  - "KV-Cache 管理"
  - "多智能体工作流"
  - "预测式驱逐"
  - "动态工作流推理"
  - "预取机制"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_efficiency/efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_efficiency/efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management

**会议**: NeurIPS 2026  
**arXiv**: [2605.06472](https://arxiv.org/abs/2605.06472)  
**领域**: LLM效率  
**关键词**: KV-Cache 管理, 多智能体工作流, 预测式驱逐, 动态工作流推理, 预取机制  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_efficiency/efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/](https://papernotes.org/NeurIPS2026/llm_efficiency/efficient_serving_for_dynamic_agent_workflows_with_prediction_based_kv_cache_man/)  

## 一句话总结
针对动态多智能体工作流中请求序列不确定导致传统 LRU 与静态图缓存策略失效的问题，本文提出了预测式 KV-Cache 管理系统 PBKV，通过融合全局调用拓扑、工作流执行历史与 Prefill 语义向量联合预测多步智能体调用概率，并配合分层驱逐与保守预取策略，在动态工作流上实现了最高 1.85× 的端到端加速与 2.55× 的缓存命中率提升。

## 研究背景与动机
基于大语言模型（LLM）的多智能体系统已成为解决复杂规划、代码生成与多跳推理任务的主流范式。在 LangChain、AutoGen 和 MetaGPT 等框架中，复杂任务被拆解为多个专职智能体协作完成。这些智能体在同一个工作流内自然共享大量上下文，包括系统提示词、工具与环境描述以及上游智能体累积的执行轨迹与交互历史。从底层推理引擎（如 vLLM、SGLang）的角度看，若能将上游智能体生成的 Key/Value 缓存（KV-Cache）有效保留供下游智能体复用，即可将极其昂贵的长上下文 Prefill 计算转换为高效的内存查找，理论上面向工作流的缓存命中率可突破 90%。

然而，现实场景中受限的 GPU 显存使得高效的缓存置换与管理成为服务系统的核心瓶颈。现行推理引擎普遍采用的最近最少使用（LRU）策略仅依据时间局部性淘汰缓存，但在多智能体系统中，缓存复用完全取决于工作流的拓扑与执行逻辑而非闲置时长：某个关键节点的缓存可能在中间经过工具调用或多轮分支后才被重新访问，LRU 会在此期间将其过早驱逐；而前沿工作 KVFlow 尝试基于预定义的静态智能体执行 DAG 计算“距离下次执行步数”以逼近最优 Belady 算法，却严格依赖于调用顺序先验已知的强假设。在实际动态工作流中，由于 LLM 解码的随机性，智能体流向高度依赖中间运行状态（例如代码测试失败触发修复循环、检索未命中触发子查询生成），这种运行时的条件回环使得静态拓扑假设彻底崩溃。

面对动态多智能体工作流的高不确定性以及缓存未命中引发数万 Token 重新 Prefill 的严重惩罚，服务系统必须从“假设静态未来”转向“准确预测未来”，同时必须构建具备容错能力的置换与调度机制。**核心 idea：通过融合全局调用图拓扑、前序调用注意力汇总与当前请求 Prefill 语义实现轻量级多步智能体调用预测，并以此构建“优先回收已终结工作流废弃缓存、主动保护活跃共享前缀”的分层驱逐机制与“仅利用空闲显存和 PCIe 气泡”的保守预取策略，在保障理论 Lipschitz 误差平滑界限的同时最大化端到端 Serving 效率。**

## 方法详解

### 整体框架
PBKV 构建在 SGLang 与双层存储架构 HiCache 之上，将 GPU 显存内的前缀共享缓存组织为 Radix Tree，并将主机内存作为二级缓存以支持跨层换入换出。整个系统的核心运行闭环包含三大核心组件：多信号融合的多步工作流预测器、分层驱逐策略以及保守预取策略。当客户端发起工作流或触发新的智能体调用时，预测器首先结合全局先验与实时语义输出未来 $K$ 步的调用概率分布；随后，缓存管理引擎基于该多步概率评估显存内所有 Radix 节点的未来复用潜力，在面临显存压力时精准驱逐低价值节点，并在 GPU 纯解码阶段择机自主机内存预取高价值节点。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["工作流请求与运行时状态<br/>全局调用图 G + 历史前缀 + Prefill 隐状态"] --> B["多步工作流预测器<br/>GraphSAGE 拓扑 + 注意力前缀 + Prefill 语义"]
    B --> C["跨工作流多步复用价值评估<br/>Score 计算：存活概率衰减 + 访问向量投影"]
    C --> D{"GPU 显存压力检测"}
    D -->|需要释放空间| E["分层驱逐策略<br/>优先清空已终结退休缓存，后排活跃分数"]
    D -->|存在空闲空间与带宽| F["保守预取策略<br/>纯 Decode 批次调度，贪心换入单步高价值节点"]
    E --> G["GPU Radix Tree 显存释放"]
    F --> H["GPU-主机内存双层换入 (HiCache)"]
    G --> I["下发高效 LLM 执行批次"]
    H --> I
```

### 关键设计

**1. 多信号融合的多步工作流预测器：兼顾图结构归纳先验与动态运行时语义**

静态图匹配无法适应动态多分支分支与循环，而自回归逐步推演又会产生误差累积并引入高昂推理开销。针对这一矛盾，PBKV 设计了一个参数量仅 350K 的轻量级非自回归预测器，单次前向传播直接输出未来 $K$ 步的智能体调用概率分布。其核心在于将三路互补信息进行特征拼接融合：
- **拓扑感知智能体嵌入 $\mathbf{h}_{\mathrm{cur}}$**：将离线轨迹统计得到的行归一化转移矩阵 $A \in \mathbb{R}^{|V| \times |V|}$ 与各智能体初始嵌入输入两层 GraphSAGE 卷积，显式编码智能体身份与其邻域拓扑结构：
  $$\mathbf{H}^{(\ell)} = \mathrm{ReLU}\left(\left[\mathbf{H}^{(\ell-1)} \,\|\, A\mathbf{H}^{(\ell-1)}\right](\mathbf{W}^{(\ell)})^{\top}\right), \quad \ell = 1, 2$$
  当前智能体 $v_t$ 对应的向量即为 $\mathbf{h}_{\mathrm{cur}} = \mathbf{H}^{(2)}_{v_t}$。
- **注意力机制历史前缀汇总 $\mathbf{h}_{\mathrm{path}}$**：考虑到不同工作流到达同一智能体时的前置上下文存在显著差异，采用以 $\mathbf{h}_{\mathrm{cur}}$ 为 Query、前序智能体表示为 Key 和 Value 的缩放点积注意力，自适应增强对预测后续分支最关键的历史节点权重：
  $$\alpha_i = \frac{\exp((\mathbf{W}_q \mathbf{h}_{\mathrm{cur}})^{\top}\mathbf{H}^{(2)}_{v_i} / \sqrt{d})}{\sum_{j<t} \exp((\mathbf{W}_q \mathbf{h}_{\mathrm{cur}})^{\top}\mathbf{H}^{(2)}_{v_j} / \sqrt{d})}, \qquad \mathbf{h}_{\mathrm{path}} = \sum_{i<t} \alpha_i \mathbf{H}^{(2)}_{v_i}$$
- **Prefill 瞬时语义投影 $\mathbf{h}_{\mathrm{txt}}$**：为了区分具有完全相同调用历史但用户输入意图不同的请求，系统直接复用当前请求在 LLM Prefill 阶段最后一个 Token 的 Post-Norm 隐藏状态 $\mathbf{x}$，经单层线性投影得到 $\mathbf{h}_{\mathrm{txt}} = \mathrm{ReLU}(\mathbf{W}_t \mathbf{x})$。该特征无需额外模型前向计算，实现零额外推理成本的语义感知。

拼接后的向量经由双层 MLP 直接输出未来 $K$ 步的概率矩阵。在训练阶段将工作流结束符 $\langle\mathrm{END}\rangle$ 作为显式目标，确保准确捕获工作流的生命周期边界。

**2. 跨工作流多步前瞻评分机制：量化 Radix Tree 节点的全局复用价值**

针对传统策略无法衡量前缀共享热度与多步调用概率的问题，PBKV 将预测概率映射为缓存节点的连续复用价值得分。系统为每个缓存节点 $c$ 维护一个针对活跃工作流 $w$ 的访问指示向量 $A_w(c) \in \{0, 1\}^{|V|}$（若工作流 $w$ 中的智能体 $a$ 访问过节点 $c$ 对应的前缀，则对应维度置 1）。
由于预测越深入未来其不确定性越高，且一旦工作流在某一步终止，后续步骤便失去意义，PBKV 引入置信度衰减因子 $\gamma < 1$ 与累积存活概率 $s_w^{(k)} = \prod_{j=1}^{k-1}(1 - p_{w,\langle\mathrm{END}\rangle}^{(j)})$。综合所有正在访问该节点的活跃工作流集合 $\mathcal{W}^{\mathrm{act}}(c)$，节点 $c$ 的 $K$ 步前瞻综合复用得分为：
$$\mathrm{Score}(c) = \sum_{k=1}^{K}\gamma^{k-1}\sum_{w \in \mathcal{W}^{\mathrm{act}}(c)} s_w^{(k)} \cdot A_w(c)^{\top} P_w^{(k)}$$
该评分机制不仅能通过内积 $A_w(c)^{\top} P_w^{(k)}$ 精准捕捉多步回环中重新调用特定智能体的概率，还能通过外层对多工作流的求和天然提升高并发共享前缀（如系统提示词、热门工具说明）的驻留权重。

**3. 分层驱逐与确定性防线：解耦退休生命周期并提供 Lipschitz 平滑降级保证**

尽管多步预测器精度较高，但在高动态负载下预测误差不可避免。为防止预测失误导致关键活跃缓存被误删，PBKV 提出了“确定性防线与概率决策相结合”的分层驱逐机制。
当客户端通知某个工作流终止时，该工作流特有的私有缓存节点立即被标记为“已退休缓存”（Retired Cache）。由于已终结工作流绝无复用可能，其得分在数学上严格恒等于 0，属于确定性无价值数据。因此，PBKV 强制规定：**显存面临压力时，必须优先彻底驱逐所有已退休缓存；只有当退休缓存完全耗尽后，才对活跃缓存按 $\mathrm{Score}(c)$ 升序执行打分驱逐**。
更重要的是，论文给出了理论鲁棒性证明：在单元大小与仅驱逐抽象下，设 $\widehat{E}_B$ 为 PBKV 选取的容量为 $B$ 的驱逐节点集，$E_B^{\star}$ 为基于真实分布的最优驱逐集，则驱逐遗憾值满足：
$$\mathcal{R}(B) := \mathcal{L}(\widehat{E}_B) - \mathcal{L}(E_B^{\star}) \leq \frac{1 - \gamma^K}{2(1 - \gamma)} \sum_{c \in \widehat{E}_B \triangle E_B^{\star}} \epsilon_c^{\gamma}$$
其中 $\epsilon_c^{\gamma}$ 为节点上工作流预测分布的 $\ell_1$ 偏差贴现和。该界限严格证明了 PBKV 的性能损失随预测误差呈线性平滑降级（Lipschitz 连续），不存在灾难性骤降阈值。

**4. 保守异步预取策略：消除推测性换入对临界路径的显存与带宽争用**

利用二级缓存 HiCache 进行预取是一把双刃剑：预取的开销（PCIe 带宽、调度延迟与潜在的显存换出）是确定发生的，而预取带来的命中收益却是概率性的。如果激进地驱逐活跃显存来为预取腾挪空间，一旦预测偏离就会造成昂贵活跃缓存被误驱逐，引发反复换入甚至全量重新 Prefill。
为此，PBKV 确立了严格的保守预取准则：
- **空间约束**：预取空间严格限制在当前显存的空闲区域与已退休缓存空间之和 $S_a$，**严禁为了预取而驱逐任何处于活跃状态的显存缓存**。
- **带宽与时机约束**：预取仅在处于纯解码阶段（Pure-Decode Batch，实测占总批次 90% 以上）激活，避开与 Prefill 请求的 PCIe 传输争用；单批次传输上限设定为 $S_{bw} = \mathrm{Bandwidth} \times \mathrm{StepDuration}$，将传输时延完全隐藏在单次 Token 解码的计算时间后。
- **贪心单步选择**：针对候选主机缓存节点，以单步价值 $A_w(c)^{\top} P_w^{(1)}$ 进行降序排序并在预算 $S = \min\{S_a, S_{bw}\}$ 内贪心换入。多步候选可通过后续步骤增量拉取，从而将预取调度开销严格限制在毫秒级以内。

### 损失函数 / 训练策略
预测器采用标准交叉熵损失在离线工作流追踪日志上进行端到端监督训练。对于每个工作流序列中的时间步 $t$，将历史前缀序列 $(v_1, \dots, v_t)$ 与当前 Prefill 隐状态作为输入，未来 $K$ 步实际调用的智能体标签 $(v_{t+1}, \dots, v_{t+K})$ 作为监督信号。当未来步数超出工作流终点时，首个终结位置标记为 $\langle\mathrm{END}\rangle$，后续填充位置在计算交叉熵时显式进行 Mask 忽略。在 8× NVIDIA A6000 节点上，使用 1K 条工作流轨迹微调该 350K 参数的 GraphSAGE 预测器仅耗时数分钟，1024 批大小下的推理时间仅 1.56 ms。

## 实验关键数据

### 主实验
评估硬件平台为配置 8× NVIDIA A6000 (48GB) GPU、128 核 vCPU、512GB 内存与 20GB/s PCIe 带宽的服务器，推理后端基于 SGLang+HiCache，基座模型评测了 Qwen3-32B（TP=2）与 Qwen3-14B。测试涵盖三大真实工作流：带有迭代优化回环的 HoVer + LangChain（事实核查）、带有重试修复回环的 SWE-bench + AutoGen（代码生成），以及用于与前沿基线 KVFlow 对比的静态工作流 FinanceBench + CrewAI（文档分析）。下表展示了主要配置下的端到端执行延迟、每个智能体的首字延迟（PA. TTFT）以及显存 KV-Cache 命中率对比。

| 工作流基准与模型 | 策略配置 | 端到端延迟 (s) ↓ | 单智能体 TTFT (s) ↓ | 缓存命中率 (%) ↑ | 相对 LRU 延迟加速 |
|---|---|---|---|---|---|
| **HoVer + LangChain**<br/>(Qwen3-32B, 并发72) | LRU<br/>PBKV-LAE<br/>PBKV-HE<br/>**Full PBKV** | 189.66 ± 4.70<br/>146.67 ± 6.73<br/>108.86 ± 6.93<br/>**102.60 ± 7.28** | 16.65 ± 0.78<br/>11.83 ± 0.74<br/>8.95 ± 0.74<br/>**8.22 ± 0.71** | 27.09 ± 1.16<br/>44.91 ± 2.20<br/>66.01 ± 2.79<br/>**69.10 ± 2.23** | 1.00× (基准)<br/>1.29×<br/>1.74×<br/>**1.85×** |
| **SWE-bench + AutoGen**<br/>(Qwen3-32B, 并发24) | LRU<br/>PBKV-LAE<br/>PBKV-HE<br/>**Full PBKV** | 271.90 ± 9.14<br/>233.86 ± 12.70<br/>177.22 ± 10.36<br/>**160.18 ± 10.89** | 5.04 ± 0.26<br/>3.73 ± 0.44<br/>2.46 ± 0.37<br/>**2.27 ± 0.35** | 46.34 ± 2.01<br/>59.51 ± 2.92<br/>75.31 ± 2.57<br/>**79.94 ± 3.26** | 1.00× (基准)<br/>1.16×<br/>1.53×<br/>**1.70×** |
| **FinanceBench + CrewAI**<br/>(静态对比, Qwen3-32B, 并发48) | LRU<br/>KVFlow<br/>**Full PBKV** | 130.34 ± 5.37<br/>101.57 ± 5.27<br/>**80.53 ± 5.06** | 12.93 ± 0.51<br/>9.91 ± 0.57<br/>**8.00 ± 0.48** | 27.95 ± 0.82<br/>39.87 ± 1.43<br/>**53.44 ± 2.07** | 1.00× (基准)<br/>1.28×<br/>**1.62× (vs KVFlow 1.26×)** |
| **HoVer + LangChain**<br/>(Qwen3-14B, 并发72) | LRU<br/>PBKV-LAE<br/>PBKV-HE<br/>**Full PBKV** | 139.59 ± 3.13<br/>119.13 ± 6.04<br/>80.62 ± 5.13<br/>**76.15 ± 5.95** | 10.90 ± 0.35<br/>9.57 ± 0.58<br/>6.53 ± 0.34<br/>**5.50 ± 0.42** | 28.79 ± 1.04<br/>41.18 ± 3.17<br/>64.15 ± 1.99<br/>**68.29 ± 2.32** | 1.00× (基准)<br/>1.17×<br/>1.73×<br/>**1.83×** |
| **SWE-bench + AutoGen**<br/>(Qwen3-14B, 并发24) | LRU<br/>PBKV-LAE<br/>PBKV-HE<br/>**Full PBKV** | 214.74 ± 6.98<br/>177.50 ± 9.05<br/>141.53 ± 7.57<br/>**118.61 ± 8.06** | 4.18 ± 0.28<br/>3.26 ± 0.51<br/>2.19 ± 0.43<br/>**2.05 ± 0.47** | 48.53 ± 3.02<br/>60.41 ± 4.62<br/>73.36 ± 3.95<br/>**77.07 ± 3.71** | 1.00× (基准)<br/>1.21×<br/>1.52×<br/>**1.81×** |
| **FinanceBench + CrewAI**<br/>(静态对比, Qwen3-14B, 并发48) | LRU<br/>KVFlow<br/>**Full PBKV** | 96.11 ± 4.88<br/>80.13 ± 4.16<br/>**65.01 ± 4.12** | 9.02 ± 0.44<br/>7.42 ± 0.41<br/>**6.06 ± 0.40** | 26.58 ± 0.86<br/>39.65 ± 1.84<br/>**55.07 ± 2.39** | 1.00× (基准)<br/>1.20×<br/>**1.48× (vs KVFlow 1.23×)** |

### 消融实验
针对组件有效性与预测器架构设计的消融分析如下：

| 变体 / 架构设计 | 关键指标 (命中率 / 预测精度) | 机制说明与性能表现 |
|---|---|---|
| **PBKV-LAE (仅生命周期驱逐)** | 命中率 44.91% (+17.82% vs LRU) | 仅识别并优先驱逐已终结工作流私有缓存，实现确定性收益 |
| **PBKV-HE (加入多步评分驱逐)** | 命中率 66.01% (+21.10% vs LAE) | 在退休缓存耗尽后通过前瞻评分保护高价值活跃缓存，贡献最显著的增量跃升 |
| **Full PBKV (加入保守预取)** | 命中率 69.10% (+3.09% vs HE) | 利用解码期空闲带宽安全换入单步高潜力缓存，收益稳定且无负效应 |
| **GraphSAGE 预测器 (本文)** | $s_1: 0.935, s_2: 0.848, s_3: 0.771$ | 融合拓扑、注意力路径与 Prefill 语义，三步预测精度在所有架构中最高 |
| **R-GCN 预测器** | $s_1: 0.896, s_2: 0.823, s_3: 0.710$ | 关系图卷积在远距离预测上因泛化能力不足导致精度明显下滑 |
| **Transformer 序列模型 (2L)** | $s_1: 0.896, s_2: 0.810, s_3: 0.688$ | 缺乏显式拓扑先验引导，长距离步数预测退化严重 |
| **Markov 模型 ($n=3$)** | $s_1: 0.786, s_2: 0.656, s_3: 0.490$ | 查表概率无法利用语义与长历史，在 100 条轨迹后即迅速过拟合饱和 |

### 关键发现
- **分阶段缓存动态剖析**：运行时跟踪表明，在显存饱和后的稳态服务期（115-245s），LRU 的命中率持续崩塌至仅约 10%，而 Full PBKV 能够持续维持在 50% 以上的高水平；且 PBKV 最早进入尾部排水阶段，大幅降低作业完成时间（JCT）。
- **前瞻步数 $K$ 与衰减因子 $\gamma$ 的最优平衡**：实验表明前瞻步数 $K=3$ 达到峰值性能。$K<3$ 会因视野短浅误判回环下游节点的复用价值，而 $K>3$ 会引入长程预测噪声；置信度衰减因子在 $\gamma=0.7$ 时最佳，既维持了未来步数的前瞻性，又对不确定性进行了合理折现。
- **保守预取 vs 激进预取**：消融表明，允许驱逐活跃显存的激进预取仅在预测误差极低（$\lambda < 20\%$）且空间比例 $\rho=20\%$ 时略微领先；当噪声水平升至 $30\%$ 以上时，激进预取由于误删高价值活跃显存导致性能反而倒退至低于无预取的 PBKV-HE，而 PBKV 的保守预取在任意噪声水平下均稳定超越无预取基准。
- **超低调度开销**：调度器全链路测量显示，显存驱逐决策平均耗时 0.44 ms，预取决策平均耗时 0.64 ms，预测前向推断平均耗时 1.18 ms，基于小根堆的分数更新仅需 1.53 $\mu$s，与平均 12.34 ms 的 Decode 步相比占比极微，完全不构成系统瓶颈。

## 亮点与洞察
- **多步前瞻打破回环盲区**：单步预测只能看到紧随其后的智能体，在面对“Analyzer → Coder → Tester”这类带校验回环的复杂结构时，单步模型会因暂时看不到两步后的 Tester 而将其关键缓存误删；$K$ 步前瞻联合建模从本质上攻克了多智能体长程依赖的缓存误判难题。
- **确定性防线与概率系统协同**：将完全不可复用的“已终结工作流缓存”与“活跃工作流概率打分”分层处理，优先拿确定性无价值的数据开刀，把不确定性限制在活跃缓存的精细排序上，赋予了系统极强的工程容错能力。
- **无本万利的 Prefill 语义复用**：直接抓取 LLM Prefill 阶段原生输出的 Post-Norm 隐藏状态作为智能体分支预测的语义表征，无需前置专门的文本分类小模型，巧妙实现了零冗余推理开销的动态意图感知。

## 局限与展望
- **工作流定制化训练门槛**：GraphSAGE 预测器需预先采集目标工作流的离线执行轨迹进行微调训练，面对全新的未见工作流框架时，需要经历冷启动数据收集阶段。
- **智能体间信息传递协议的假设**：当前访问指示向量 $A_w(c)$ 默认智能体直接复用同一前缀，若某些多智能体框架采用复杂的信息重组、重写或非前缀拼接通信协议，则需要定制扩展缓存依赖传递映射。
- **未来方向**：探索无监督或测试期自适应的工作流意图推断网络，将非前缀级（如 LoRA、非连续 Token 片段）的缓存交换机制与多步预测框架进一步结合。

## 相关工作与启发
- **vs LRU (vLLM / SGLang 默认)**：LRU 完全依赖时间局部性，在存在长时间工具等待或跨智能体轮转的场景下必定引发过早驱逐；PBKV 转向结构化与语义化的多步复用价值评估，将动态命中率从不足 30% 提升至近 70%。
- **vs KVFlow**：KVFlow 仅支持静态、先验已知的智能体调用 DAG，遇到运行时回环与动态跳转即无法计算执行距离；PBKV 基于图神经网络与动态语义实现端到端概率推断，在动态工作流中完全通用，且在静态工作流中通过更细粒度的多工作流求和累积机制超越了 KVFlow（提升 1.26× 速度与 1.39× 命中率）。
- **vs Continuum**：Continuum 针对单智能体工具调用设置基于执行时长的动态 TTL，但无法刻画多智能体协作网络中复杂的跨节点拓扑依赖；PBKV 提供了系统级的多步拓扑与生命周期感知。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次针对动态多智能体工作流的非静态回环特性，构建了融合拓扑先验与实时语义的多步预测式 KV-Cache 管理架构。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖三类典型动态/静态多智能体基准、双基座模型、完整的消融对比、敏感性分析及实际运行时调度器微秒级开销剖析。
- 写作质量: ⭐⭐⭐⭐⭐ 理论严谨（提供基于 Lipschitz 连续性的 Regret 理论上界），设计动机清晰，系统级权衡与实验印证极其扎实。
- 价值: ⭐⭐⭐⭐⭐ 针对长上下文多智能体协作中 GPU 显存成为严重瓶颈的工业痛点，提供了即插即用、超低调度开销的高效落地解决方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] GraphFlow: A Graph-Based Workflow Management for Efficient LLM-Agent Serving](../../ICML2026/llm_efficiency/graphflow_a_graph-based_workflow_management_for_efficient_llm-agent_serving.md)
- [\[ICLR 2026\] IceCache: Memory-Efficient KV-cache Management for Long-Sequence LLMs](../../ICLR2026/llm_efficiency/icecache_memory-efficient_kv-cache_management_for_long-sequence_llms.md)
- [\[NeurIPS 2026\] PatchKV: Weight-Space Compensation of KV Cache](https://papernotes.org/NeurIPS2026/llm_efficiency/patchkv_weight_space_compensation_of_kv_cache/)
- [\[NeurIPS 2026\] Multi-Token Residual Prediction](https://papernotes.org/NeurIPS2026/llm_efficiency/multi_token_residual_prediction/)
- [\[NeurIPS 2026\] Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://papernotes.org/NeurIPS2026/llm_efficiency/reformulating_kv_cache_eviction_problem_for_long-context_llm_inference/)

</div>

<!-- RELATED:END -->
