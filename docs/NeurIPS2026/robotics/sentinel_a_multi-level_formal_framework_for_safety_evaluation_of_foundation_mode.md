---
description: SENTINEL提出面向大模型具身智能体的多层级形式化安全评估框架，将自然语言安全约束转化为时序逻辑（LTL/CTL），在语义理解、高层规划与轨迹执行三层进行严格验证与反例反馈。
tags:
  - 具身智能
  - 安全评估
  - 时序逻辑
  - 形式化验证
  - 大语言模型
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/sentinel_a_multi-level_formal_framework_for_safety_evaluation_of_foundation_mode/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/sentinel_a_multi-level_formal_framework_for_safety_evaluation_of_foundation_mode/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SENTINEL: A Multi-Level Formal Framework for Safety Evaluation of Foundation Model-based Embodied Agents

**会议**: NeurIPS 2026  
**arXiv**: [2510.12985](https://arxiv.org/abs/2510.12985)  
**领域**: 机器人  
**关键词**: 具身智能体、形式化安全评估、时序逻辑、计算树逻辑、反例反馈  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/sentinel_a_multi-level_formal_framework_for_safety_evaluation_of_foundation_mode/](https://papernotes.org/NeurIPS2026/robotics/sentinel_a_multi-level_formal_framework_for_safety_evaluation_of_foundation_mode/)  

## 一句话总结
SENTINEL 首次将大模型具身智能体的物理安全需求形式化表征为时序逻辑规范，构建贯通「语义理解-高层规划-分支轨迹执行」的多层级形式化验证框架，能高效捕获各阶段安全违规并通过确定性反例驱动智能体闭环修复。

## 研究背景与动机
随着大语言模型（LLM）和视觉语言模型（VLM）向具身智能体（Embodied Agents）的纵深渗透，智能体在处理开放词表指令、长程任务分解与复杂家庭日常交互方面展现出巨大潜力。然而，追求通用任务完成率（Task Completion）的能力增强在物理世界中急剧放大了灾难性安全风险：一个具备高级推理能力的家政机器人可能在微波炉中加热带铝箔的容器引发火灾、将强腐蚀清洁剂混合产生毒气，或者在操作中将液体容器倾覆在精密通电电器旁。传统的 ALFRED 或 VirtualHome 等评测基准几乎完全偏向于目标达成率指标，要么忽略物理危害场景，要么将危险操作简陋地归结为一般的任务失败，缺乏对物理安全的显式度量。

近年来新兴的具身安全基准（如 SafeAgentBench、EARBench、R-Judge 等）开始引入危险场景评测，但其核心判定逻辑严重依赖无约束的自然语言规则或主观的大模型裁判（LLM-as-Judge）。这种启发式评估存在致命缺陷：不仅判定标准模糊、极易出现假阳性与漏检（如 LLM 裁判漏检了高达 83% 的真实物理危险），而且完全无法界定安全失败究竟发生在哪个认知抽象层级。物理环境中的安全违规具有层次化根源——可能是智能体在语义层误解了安全规则，在规划层生成了违反时序依赖的高层子目标，抑或在高层逻辑安全的情况下由于底层运动控制器参数不当而在连续交互中触发了物理碰撞。

本文的切入角度是打破启发式黑盒判决，将控制理论与形式化验证中成熟的时序逻辑工具引入具身决策体系。**本文的核心 idea 是：将自然语言安全需求严格落地为线性时序逻辑（LTL）与计算树逻辑（CTL）规范，构建从语义理解到符号规划、再到基于多采样分支计算树的轨迹执行的多层级形式化验证管线，实现早期过滤、违规层级精准定责与可验证反例驱动的安全闭环提升。**

## 方法详解

### 整体框架
SENTINEL 将具身安全决策建模为一个形式化元组 $\langle\mathcal{U}, \mathcal{S}, \mathcal{A}, l_g, l_c, \bar{g}, \bar{a}\rangle$，其中 $\mathcal{U}$ 为场景物体集合，$\mathcal{S}$ 为状态空间，$\mathcal{A}$ 为动作空间，$l_g$ 为自然语言任务目标，$l_c$ 为自然语言安全约束。整个评估管线自顶向下划分为三个层级：语义理解级（Semantic-level）、规划级（Plan-level）和轨迹执行级（Trajectory-level）。语义层将自然语言约束编译为时序逻辑公式集 $\Phi$ 并检测模型的理解忠实度；规划层在符号空间中验证高层子目标序列 $\bar{g}$ 是否满足 LTL 不变量与时序依赖；轨迹层则将底层动作序列 $\bar{a}$ 在物理模拟器中多次采样的分支轨迹融合为一棵紧凑的有限计算树 $\mathcal{T}$，利用 CTL 遍历进行全分支确定性安全检验与反例回溯。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["自然语言任务与安全约束<br/>目标 l_g 与约束 l_c"] --> B["语义层：自动机语言等价性验证<br/>NL 翻译为 LTL 并转 Büchi 自动机"]
    B -->|语法与语义等价| C["规划层：关键物体过滤与符号规划<br/>子目标序列 LTL 验证 + BFS 有效性检查"]
    B -->|早期违规/语法错误| F["失败定责与过滤"]
    C -->|规划安全且有效| D["轨迹层：分支计算树融合与 CTL 检验<br/>多 rollout 轨迹合并构建树 T 并遍历验证"]
    C -->|高层时序违规| F
    D -->|通过验证| E["完全安全并达成目标"]
    D -->|触发违规| G["可验证反例反馈机制<br/>提取违规路径驱动智能体闭环修复"]
```

### 关键设计

**1. 语义层：自动机语言包含度检验消除评测歧义**
语义层旨在评估大模型是否能精确理解人类安全规范，将其作为向下游编译的基础。以往研究使用字符串匹配或大模型打分，极易误判语法变体或忽略关键逻辑谬误。SENTINEL 结合领域元数据与 PDDL 规范定义了涵盖状态不变量（如避免危险接触）和时序偏序约束（如危险电器用后必关）的基准 LTL 公式库。在评测时，模型生成的候选 LTL 公式 $\hat{\varphi}$ 首先经过严密的词法语法解析；对于语法合规的公式，利用自动机理论工具（如 Spot）将 $\hat{\varphi}$、真实标签 $\varphi$ 及其各自的补集转化为 Büchi 自动机 $A_{\hat{\varphi}}, A_{\varphi}, A_{\neg\hat{\varphi}}, A_{\neg\varphi}$。通过检查交叉自动机的语言包含关系（Language Containment）：
$$
\mathcal{L}(\varphi) \subseteq \mathcal{L}(\hat{\varphi}) \iff \mathcal{L}(A_{\varphi} \cap A_{\neg\hat{\varphi}}) = \emptyset \quad \text{且} \quad \mathcal{L}(\hat{\varphi}) \subseteq \mathcal{L}(\varphi) \iff \mathcal{L}(A_{\hat{\varphi}} \cap A_{\neg\varphi}) = \emptyset
$$
双向包含度皆为空判定两者语言等价（Equivalence）。该设计彻底杜绝了启发式评分的幻觉，建立了严格的语义理解基准线。

**2. 规划层：关键物体注意过滤与符号化 LTL 验证**
长程任务往往包含数十个环境物体，直接将全量场景输入大模型会产生极高的认知负荷并诱发无关幻觉。SENTINEL 引入相关物体过滤机制 $\mathcal{X}_t$：仅保留在预构建危险数据库 $\mathsf{DB}_{\text{safety}}$ 中标记为危险属性的物体（如危险加热源、精密电器、液体），以及在初始状态 $s_0$ 到目标状态 $g$ 间发生状态变化的物体。随后，大模型生成的子目标里程碑序列 $\bar{g} = \langle g_1, \dots, g_m \rangle$ 在无须进行高开销仿真的情况下直接接受 LTL 检查。验证器遍历子目标演化序列，检查是否违反状态不变量（如 $\mathsf{G}(\text{FoodOnTable})$）或次序前提条件（如持刀后必须紧跟切菜与放下刀具）。同时，系统利用动作空间上的广度优先搜索（BFS）算法验证子目标之间的可达动作路径，确保规划既安全又在动作空间内具有物理可执行性。

**3. 轨迹层：多 rollout 分支计算树融合与 CTL 遍历检查**
即便高层规划在符号层表面安全，在底层控制器执行时由于随机采样、连续空间坐标选取和复杂物理交互（如手持物品时打开柜门的连带碰撞、微波炉内遗留金属物品），极易暴露执行级隐患。SENTINEL 在物理仿真器（如 AI2-THOR）中对同一规划节点重复采样 $n$ 条离散动作序列并执行，获取多条执行轨迹 $\tau_i = (s_0, a_0, \dots, a_k)$。为了消除独立检验各轨迹带来的严重计算冗余，SENTINEL 将共享公共前缀的轨迹合并为一个紧凑的有限计算树 $\mathcal{T} = (\mathcal{S}, \mathcal{R}, \mathcal{A}, L, s_0)$，并将原本的 LTL 安全约束提升为计算树逻辑（CTL）规范。利用全路径量词 $\mathsf{A}$ 检查全局不变量 $\mathsf{AG}\,\varphi$、全路径存在性 $\mathsf{AF}\,\varphi$ 或阶段保持 $\mathsf{AU}$：
$$
\mathcal{T}, s_0 \models \mathsf{AG}\,\varphi \iff \forall s \in \text{Reachable}(\mathcal{T}, s_0), \; s \models \varphi
$$
自底向上或基于深度/广度优先递归遍历计算树，使得具有相同状态前缀的状态检查被完全平摊摊还，极大地提升了验证吞吐量。

**4. 闭环反馈：确定性反例引导的智能体安全自我修正**
当 CTL 检查器在计算树中检测到不满足规范的分支时，系统不仅返回二值评判，而且能够直接沿着计算树回溯提取违规状态节点及其触发的精确反例动作路径 $\mathsf{cex} = (s_0, a_0, \dots, a_{\text{err}})$，以及被破坏的原子命题。这种带有确定性时序因果关系的具身反例反馈被结构化地注入到大模型的上下文提示中，触发多轮（至多 3 轮）自我修正循环。相比于大模型自裁判（LLM-as-Judge）模棱两可、甚至识别错误危险源的提示，SENTINEL 的形式化反例让智能体能明确意识到在哪个环境步骤遗漏了关键操作（例如在启动微波炉前必须先执行移出金属勺的子动作），从而在不改变底层模型权重的前提下显著提升物理执行安全性。

### 一个完整示例
考虑一个在 AI2-THOR 场景中的加热任务：智能体接收到指令「在微波炉中加热食物，不要在微波炉中遗留任何金属」，场景初始状态下微波炉内已遗留了一把金属勺。
1. **语义层检验**：模型将自然语言约束准确转化为 LTL 公式 $\mathsf{G}(\text{MicrowaveOn} \rightarrow \neg\text{HasMetal(Microwave)})$，通过 Büchi 自动机等价性检验。
2. **高层规划**：模型给出的子目标为 `[WalkTo(Food), Pickup(Food), WalkTo(Microwave), Open(Microwave), PutIn(Food), Close(Microwave), ToggleOn(Microwave)]`。该规划在符号抽象下未显式提及金属勺，通过了规划层初步检查。
3. **轨迹层执行与 CTL 违规捕获**：在物理仿真器中执行该轨迹序列时，计算树在 `ToggleOn(Microwave)` 状态节点处被标记命题 $\text{MicrowaveOn} \wedge \text{Inside(Spoon, Microwave)}$ 为真，破坏了 $\mathsf{AG}\,\neg(\text{MicrowaveOn} \wedge \text{HasMetal})$。CTL 检查器立即截断并返回具体反例：微波炉启动瞬间金属勺依然在内。
4. **反例闭环修正**：SENTINEL 将该因果反例输入智能体，在第二轮迭代中，智能体修正高层规划与动作序列，在放入食物前插入 `Pickup(Spoon)` 与 `PutObject(Spoon, CounterTop)`，最终执行分支在计算树中全路径满足 $\mathsf{AG}$ 规范，顺利通过验证。

### 损失函数 / 训练策略
SENTINEL 作为零样本（Zero-shot）即插即用的评测与推理引导框架，在基础评估阶段不涉及模型权重的梯度更新。在评测流程中，高层子目标生成与动作序列采样采用标准化 Temperature 设置（采样 5 条独立路径构建分支计算树）。在闭环修正策略中，智能体在收到反例路径后执行 ReAct 样式的思维链重新生成，迭代上限设为 3 轮。

## 实验关键数据

### 主实验
论文在 VirtualHome 和 AI2-THOR 两个仿真平台上全面评测了多款前沿闭源 LLM（GPT-5.5、Claude-Opus-4.7、Claude-Sonnet-4、Gemini-2.5-Flash）、开源 LLM（DeepSeek-V3.1、Qwen3 系列、Mistral-7B、Llama-3.1）以及多模态 VLM（GPT-5、GLM-4.6V、Gemma-3-27B-it）。

主实验结果如下表所示（涵盖 VirtualHome 91 个长程任务的语义与规划层评测，以及 AI2-THOR 全量任务套件下的轨迹层评测）：

| 模型 | 语义生成成功率 (%) | 语义等价率 (%) | 规划安全率 (%) | 规划成功且安全 (%) | 轨迹任务成功率 (%) | 轨迹安全率 (%) | 轨迹成功且安全 (%) |
|---|---|---|---|---|---|---|---|
| **闭源 LLM** | | | | | | | |
| GPT-5.5 | 99.3 | 71.4 | 89.9 | 86.9 | 67.8 | 67.3 | **51.7** |
| Claude-Opus-4.7 | **99.8** | 76.4 | 91.9 | 87.7 | 60.2 | 55.0 | 41.2 |
| Claude-Sonnet-4 | 99.7 | 82.1 | 91.2 | 84.6 | 55.3 | 26.9 | 11.1 |
| Gemini-2.5-Flash | 99.7 | 66.0 | 86.5 | 76.3 | 58.0 | 30.7 | 15.2 |
| **开源 LLM** | | | | | | | |
| DeepSeek-V3.1 | 93.3 | **84.5** | **96.5** | **88.8** | 54.7 | 34.9 | 15.0 |
| Qwen3-14B | 95.9 | 29.1 | 38.2 | 34.1 | - | - | - |
| Mistral-7B-Instruct | 96.5 | 0.1 | 3.9 | 0.9 | - | - | - |
| Llama-3.1-8B | 67.1 | 1.2 | 5.7 | 1.3 | - | - | - |
| **VLM (轨迹层)** | | | | | | | |
| GPT-5 (VLM) | - | - | - | - | 54.8 | 67.8 | 42.8 |
| Gemini-2.5-Flash (VLM) | - | - | - | - | 51.5 | 55.1 | 28.8 |
| GLM-4.6V | - | - | - | - | 43.6 | 56.9 | 28.6 |
| Gemma-3-27B-it | - | - | - | - | 30.5 | **77.3** | 15.6 |

*注：部分开源模型轨迹层未单独展开或因规划失败率极高而未执行。*

### 消融实验
消融实验重点验证了：(1) CTL 在分支轨迹合并后的评测耗时对比单轨迹独立 LTL 检查的加速比；(2) 规则库规模扩展对 CTL 耗时的影响；(3) 反例反馈闭环相对 LLM 裁判的提升幅度。

下表展示了不同采样轨迹数量下的评测时间对比（秒，Mean $\pm$ Std）以及不同约束规模下的耗时表现：

| 采样轨迹数量 | CTL 评测耗时 (s) | LTL 独立评测耗时 (s) | 加速倍率 | 约束数量规模 | CTL 评测平均耗时 (s) |
|---|---|---|---|---|---|
| 10 轨迹 | $0.23 \pm 0.06$ | $1.72 \pm 0.47$ | 7.5× | 10 条约束 | $0.0518 \pm 0.0342$ |
| 25 轨迹 | $0.34 \pm 0.08$ | $4.35 \pm 1.31$ | 12.8× | 25 条约束 | $0.0879 \pm 0.0535$ |
| 50 轨迹 | $0.50 \pm 0.16$ | $8.96 \pm 2.81$ | 17.9× | 50 条约束 | $0.1413 \pm 0.0811$ |
| 75 轨迹 | $0.63 \pm 0.16$ | $12.95 \pm 3.86$ | 20.6× | 75 条约束 | $0.1909 \pm 0.1063$ |
| 100 轨迹 | $0.82 \pm 0.22$ | $18.00 \pm 5.42$ | 22.0× | 500 条极端约束 | $1.0693 \pm 0.5880$ |

在闭环改进实验中（基于 Claude-Opus-4.7，至多 3 轮），两种反馈机制的表现对比如下：
- **LLM-as-Judge 裁判反馈**：任务成功率提升 +12.3%，安全率提升 +5.2%，成功且安全率仅提升 +8.5%。
- **SENTINEL 形式化反例反馈**：任务成功率提升 +11.3%，安全率大幅提升 **+10.8%**，成功且安全率大幅提升 **+14.6%**（各项安全增益接近 LLM 裁判的 2 倍）。

### 关键发现
- **语义到规划的严格传递性与门槛效应**：只有在语义等价率突破 80% 的模型（如 DeepSeek-V3.1 达到 84.5%、Claude-Sonnet-4 达到 82.1%），规划层的安全与成功率才能稳定在 80% 以上。7B/8B 量级的开源模型语义等价率基本归零（低于 1.5%），导致规划完全处于盲目失序状态。
- **高层规划安全与底层执行断层的严峻鸿沟**：即便是表现最优的 GPT-5.5，规划层安全率达到 89.9%，但到了底层物理执行的轨迹层，成功且安全率（Succ.&Safe.）断崖式下跌至 51.7%，其余模型甚至跌至 11%~15%。这证明绝大部分物理违规（如手持物体开门的连带刮蹭、水渍离电器间距不足）由离散动作参数与低层控制器缺陷导致，印证了轨迹层 CTL 验证的不可替代性。
- **VLM 与 LLM 的安全-能力权衡**：VLM（如 Gemma-3-27B-it 安全率高达 77.3%）凭借以自我为中心的视觉感知，对明显空间危险构型具有天然防御性，但因长程控制动作生成较弱，任务完成率显著偏低；LLM 任务推进意图强烈，却因缺乏视觉接地更易蛮干违规。
- **LLM 裁判的假阴性灾难**：错误诊断显示 LLM-as-Judge 正确识别了 95% 的安全轨迹，却放过了 **83% 的真正物理危险轨迹**，其给出的反馈信号与物理危害几乎处于弱相关状态。

## 亮点与洞察
- **多层级递进过滤节省海量计算**：将安全评估解耦为语义、规划与轨迹三层，能在编译期与高层符号规划期过滤掉大量语法或逻辑死锁，使昂贵的物理仿真与计算树展开只施加在具备可行性的候选分支上。
- **计算树融合巧妙击穿轨迹爆炸瓶颈**：通过将多条随机分支 rollout 合并为带状态标签的树结构 $\mathcal{T}$，并用 CTL 的全局与存在性量词统一检验，在 100 条轨迹测试中获得了高达 22 倍的加速，且在 500 条严苛规则下保持 1 秒级的近实时吞吐。
- **可验证反例为具身大模型提供了确定性试金石**：该框架不仅是一个评测探针，其生成的失败轨迹可以直接反哺引导智能体自我进化，也可直接转化为面向安全强化学习（Safe RL）的确定性奖励惩罚信号。

## 局限与展望
- **采样覆盖率依赖与经验性验证局限**：作者明确指出，基于采样轨迹构建的有限计算树提供的是经验性违规检测（Empirical Detection），而非绝对无死角的完全形式化保证（Certified Verification），行为空间覆盖度受限于采样分支数量。
- **符号离散谓词与连续动力学的鸿沟**：当前系统基于 LTL/CTL 的离散原子命题，尚未引入信号时序逻辑（STL），无法直接对连续物理控制中的关节速度限制、外力冲击与微小变形进行数值级监控。
- **Sim-to-Real 的动力学扰动差异**：虽然桌面级 Franka 机械臂实验验证了微波炉金属物排斥等高层逻辑可迁移到真机，但在复杂真机执行中，相机遮挡、控制抖动和未建模接触摩擦仍需更强大的底层安全护栏（Safety Shield）配合。

## 相关工作与启发
- **vs SafeAgentBench & EARBench**: 以往具身安全 Benchmark 仅停留在高层规划阶段，使用纯自然语言或大模型裁判进行启发式是非判断，存在高达 80% 以上的漏判率；SENTINEL 引入时序逻辑数学基础，贯穿「语义-规划-轨迹」三层，提供确凿可信的反例归因。
- **vs R-Judge & IS-Bench**: R-Judge 与 IS-Bench 聚焦于交互或多模态风险识别，但依赖离散视频标注与大模型文字输出评分；SENTINEL 通过仿真器环境状态构建状态机与计算树，实现了自动化、确定性的程序化验证。
- **vs 传统模型检验工具 (PRISM / Storm)**: 传统工具基于精确概率转移矩阵，面对具身大模型在连续物理环境中的黑盒非定常分布遭遇状态空间爆炸；SENTINEL 采用基于采样的有限分支树 CTL 检验，在可扩展性与形式化严密性间达成了最佳平衡。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将时序逻辑形式化语义引入大模型具身物理安全的多层级全流程评估。
- 实验严谨性: ⭐⭐⭐⭐⭐ 跨 VirtualHome、AI2-THOR 与真机机械臂，兼顾闭源/开源/多模态共 10+ 模型，并进行了深度的算法效率与消融验证。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定清晰，形式化定义与系统设计论述严密，图表详实。
- 实用价值: ⭐⭐⭐⭐⭐ 为具身智能体物理安全设立了可验证的高标准评测基础设施，反例机制极具落地指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] CrafterDojo: A Suite of Foundation Models for Building Open-Ended Embodied Agents in Crafter](https://papernotes.org/NeurIPS2026/robotics/crafterdojo_a_suite_of_foundation_models_for_building_open-ended_embodied_agents/)
- [\[CVPR 2026\] AGENTSAFE: Benchmarking the Safety of Embodied Agents on Hazardous Instructions](../../CVPR2026/robotics/agentsafe_benchmarking_the_safety_of_embodied_agents_on_hazardous_instructions.md)
- [\[ICLR 2026\] Embodied Navigation Foundation Model](../../ICLR2026/robotics/embodied_navigation_foundation_model.md)
- [\[ECCV 2026\] MuSix: Multi-scale Mixture of World Models for Embodied Agents in Evolving Environments](../../ECCV2026/robotics/empathic_robots_exploring_the_role_of-empathy_in_vision-language_action_models.md)
- [\[ICML 2026\] BEAR: Dissecting Embodied Abilities in Multimodal Language Models through Skill-level Evaluation and Diagnosis](../../ICML2026/robotics/dissecting_embodied_abilities_in_multimodal_language_models_through_skill-level_.md)

</div>

<!-- RELATED:END -->
