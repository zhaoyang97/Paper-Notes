---
title: >-
  [论文解读] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents
description: >-
  [NeurIPS 2026][LLM Agent][智能体记忆] 提出将大模型智能体的静态记忆操作抽象为可学习、可进化的记忆技能库 MemSkill，通过强化学习控制器动态挑选技能子集并驱动执行器单次生成记忆，再由设计器闭环挖掘困难案例提炼新技能，显著提升了长程对话与具身交互任务的表现。 随着大语言模型（LLM）智能体与环境…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "智能体记忆"
  - "记忆技能"
  - "自进化智能体"
  - "强化学习"
  - "技能进化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/memskill_learning_and_evolving_memory_skills_for_self_evolving_agents/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/memskill_learning_and_evolving_memory_skills_for_self_evolving_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents

**会议**: NeurIPS 2026  
**arXiv**: [2602.02474](https://arxiv.org/abs/2602.02474)  
**OpenReview**: [https://openreview.net/forum?id=3R1dZaZmxU](https://openreview.net/forum?id=3R1dZaZmxU)  
**代码**: [https://github.com/ViktorAxelsen/MemSkill](https://github.com/ViktorAxelsen/MemSkill)  
**领域**: LLM Agent  
**关键词**: 智能体记忆, 记忆技能, 自进化智能体, 强化学习, 技能进化  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/memskill_learning_and_evolving_memory_skills_for_self_evolving_agents/](https://papernotes.org/NeurIPS2026/llm_agent/memskill_learning_and_evolving_memory_skills_for_self_evolving_agents/)  

## 一句话总结

提出将大模型智能体的静态记忆操作抽象为可学习、可进化的记忆技能库 MemSkill，通过强化学习控制器动态挑选技能子集并驱动执行器单次生成记忆，再由设计器闭环挖掘困难案例提炼新技能，显著提升了长程对话与具身交互任务的表现。

## 研究背景与动机

随着大语言模型（LLM）智能体与环境及人类的交互跨度不断增长，如何有效维护长程交互历史并构建高效持久的外部记忆系统，成为智能体保持上下文连贯性与长期反思能力的核心前提。现有的智能体记忆系统通常依赖人工预设的静态规则或固定的原子操作集合（如简单的添加、更新、删除或跳过），并配合特定的人工启发式流程决定何时存储与修改。这种设计不仅深度绑定了人类先验假设，难以灵活适应多变的交互模式，而且在面对极长历史时往往面临扩展瓶颈与高昂的计算代价。

这种静态机制的根本矛盾在于：真实的智能体交互环境高度动态且复杂，单一固定的记忆操作范式在面对分布偏移或多样化的任务需求时极易失效。例如，对话场景需要精细的时序与事件细节锚定，而具身导航或工具调用场景则需要精确的状态约束与实体位置追踪。现有方法强行采用固定的单轮（turn-level）逐轮提取与修改机制，不仅使 LLM 产生大量的重复调用开销，还割裂了长程上下文间的跨跨度语义关联。因此，迫切需要一种脱离死板人工预设、能够从交互反馈中自主习得并持续进化记忆管理行为的自适应系统。

本文的切入视角是将记忆构建与维护操作本身抽象为可复用、可组合的“记忆技能”（Memory Skills），让记忆管理像工具库一样具备按需调度与持续扩充能力。**核心 idea：将记忆操作解构为全局共享的可进化记忆技能库，由 RL 策略控制器为长跨度交互自适应挑选 Top-K 技能并单次驱动执行器生成结构化记忆更新，同时利用设计器从难例反馈中周期性反思并提炼扩充技能库，形成策略与技能双重自进化的闭环。**

## 方法详解

### 整体框架

MemSkill 的整体架构旨在将传统的端到端固化记忆流水线解耦为两大核心过程：一是“掌握并使用技能”，即依据给定的技能库选择并执行记忆更新；二是“进化并拓展技能”，即基于交互任务的真实失败案例反思并优化技能库本身。为了实现交互具体内容与可迁移元知识的彻底解耦，系统维护了两个独立的存储中心：针对单次交互轨迹维护的**特定轨迹记忆库（Trace-specific Memory Bank）**，以及跨任务、跨轨迹通用的**全局共享技能库（Shared Skill Bank）**。

在运行流程上，系统将长文本轨迹按固定词元切分为连续的文本块（Span）。针对当前文本块，轻量级控制器（Controller）结合当前输入与已检索的历史记忆，从技能库中动态挑选出最匹配的 Top-$K$ 项记忆技能；随后，固定的 LLM 执行器（Executor）以选定技能为约束，单次前向推理完成记忆提取、合并或修剪并写入轨迹记忆库。在训练阶段，智能体通过下游任务奖励借助强化学习（PPO）优化控制器策略；同时，查询失败的高价值案例汇入困难样本缓冲区，由 LLM 设计器（Designer）周期性触发分析，对技能库进行结构化编辑与新技能扩充。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长程交互轨迹切分<br/>固定词元跨度 Span xt"] --> B["自适应控制器 Top-K 技能选择<br/>结合检索记忆与跨度特征动态打分"]
    B --> C["技能约束执行器单次记忆生成<br/>LLM 结合选定技能一次性更新轨迹记忆库"]
    C --> D["下游任务评测与奖励反馈<br/>无放回 Top-K 策略联合概率 PPO 优化"]
    D --> E["困难案例挖掘与双阶段技能进化<br/>聚类采样难例并由设计器增删修剪技能库"]
    E -->|持续扩充演化更新| B
```

### 关键设计

**1. 自适应控制器 Top-K 技能选择：支持可变技能库的轻量打分策略**  
传统强化学习动作空间通常绑定固定维度的离散动作头，一旦技能库动态扩增或修改，原有策略网络将无法兼容。为此，控制器摒弃了固定动作维度设计，采用基于共享语义表征的双塔打分架构。在每个处理步 $t$，针对当前跨度 $x_t$ 与检索到的历史记忆集合 $M_t$，通过固定的轻量语义编码模型与映射网络得到上下文综合表征 $h_t = f_{\theta}^{\mathrm{ctx}}([e(x_t); \bar{m}_t])$；针对技能库中每个候选技能 $s_i$，仅取其简短描述计算技能向量 $u_i = f_{\theta}^{\mathrm{skill}}(e(\mathrm{desc}(s_i)))$。打分器对每一对状态-技能特征拼接后计算标量偏好 $z_{t,i} = f_{\theta}^{\mathrm{score}}([h_t; u_i])$ 并进行归一化。在决策时，控制器采用无放回 Gumbel-Top-$K$ 采样抽取有序技能子集 $A_t = (a_{t,1}, \dots, a_{t,K})$，使得控制器能平滑兼容任意规模与动态增删的技能集合。

**2. 技能约束执行器单次记忆生成：跨度级上下文高效压缩**  
以往方法依赖单轮反复交替的启发式 LLM 调用，极易引入误差累积与高额推理开销。MemSkill 将执行器设计为遵循特定格式约束的单次生成器。执行器以系统 Prompt 形式同时接收：当前跨度文本 $x_t$、检索得到的相关记忆条目 $M_t$ 以及由控制器选出的 Top-$K$ 技能具体规范内容。执行器在单次大模型调用中将这些异构技能指令进行逻辑组合，统一完成信息抽取、旧记忆冲突消解或无关事实剪枝，将结构化产物直接增量同步进轨迹记忆库。这种跨度级（Span-level）的单次聚合处理彻底打破了逐轮处理的调用瓶颈，兼顾了计算成本与跨轮次长效关联。

**3. 无放回 Top-K 策略联合概率 PPO 优化：下游任务驱动强化学习**  
在控制器优化阶段，由于动作是由无放回顺序采样构成的有序集合而非单一离散标签，直接使用标准策略梯度会导致梯度估计有偏。本文严格推导了有序 Top-$K$ 动作集合在无放回条件下的联合概率分布：
$$
\pi_{\theta}(A_t \mid h_t) = \prod_{j=1}^{K} \frac{p_{\theta}(a_{t,j} \mid h_t)}{1 - \sum_{\ell < j} p_{\theta}(a_{t,\ell} \mid h_t)}
$$
将该联合对数概率代入近端策略优化（PPO）的目标函数中，构建重要性采样比率进行截断裁剪。轨迹处理全部完成后，系统利用下游记忆依赖型查询（如问答的 F1 值或交互任务的完成率）计算整体任务奖励，并通过广义优势估计（GAE）将终端奖励回传分配给控制器在各跨度做出的技能选择决策，配合技能分布的熵正则项，实现策略对高价值技能组合的高效寻优。

**4. 困难案例挖掘与双阶段技能进化：基于反馈的闭环自演化**  
为了让技能库脱离初始设定的 4 类基线操作（Insert、Update、Delete、Skip）并持续适应新场景，设计器在后台维持一个容量受限的滑动难例窗口。系统为每个查询定义由失败率与连续报错次数加权的难度分 $d(q) = (1 - r(q)) \cdot c(q)$，并在语义空间对难例聚类，确保抽样出的代表性案例兼具典型性与错误多样性。随后，设计器分两阶段运行：首先由分析器全面诊断导致记忆缺失或混淆的具体机制盲区；接着由 LLM 提出对现有技能的语义修补方案或合成全新的细分技能规范。为了保障演化稳定性，系统设置了基于稳定化尾部收益评估的快照回滚（Rollback）与早停机制；并在引入新技能后，在对数概率层面施加为期 50 步的探索激励偏移量 $\delta_q$，引导控制器优先试用新技能，避免其陷入旧技能的局部最优。

## 实验关键数据

### 主实验

论文在长程对话交互基准（LoCoMo、LongMemEval）、多跳文档问答（HotpotQA，分布偏移评测）以及具身决策交互（ALFWorld）上开展了全面评测。在对话基准上汇报 F1 分数与 LLM 评判分（L-J），在具身任务上汇报成功率（SR）与平均环境交互步数（#Stps）。以 LLaMA-3.3-70B-Instruct 为骨干模型的核心主实验结果如下表所示：

| 数据集 / 评测基准 | 指标 | MemSkill (本文) | 强基线最佳 (MemoryOS / A-MEM / CoN) | 相对优势 / 变化 |
|---|---|---|---|---|
| LoCoMo (长对话) | F1 / L-J | **44.21** / **53.82** | 41.39 / 49.71 (A-MEM) | +2.82 F1 / +4.11 L-J |
| LongMemEval (长记忆迁移) | F1 / L-J | **31.12** / **60.89** | 30.78 / 56.44 (CoN) | +0.34 F1 / +4.45 L-J |
| 对话综合平均 | L-J Avg. | **57.36** | 49.08 (CoN) | **+8.28** |
| ALFWorld Seen (具身已见) | SR / #Stps $\downarrow$ | **77.14%** / **18.91** | 75.00% / 19.15 (CoN) | +2.14% SR / -0.24 步 |
| ALFWorld Unseen (具身未见) | SR / #Stps $\downarrow$ | **83.58%** / **16.63** | 81.34% / 17.15 (Mem0) | +2.24% SR / -0.52 步 |
| ALFWorld 综合平均 | SR Avg. | **80.36%** | 77.82% (Mem0) | **+2.54%** |

在直接将 LoCoMo 习得技能迁移至 Qwen3-Next-80B-A3B-Instruct 的免微调跨模型迁移实验中，MemSkill 在 LoCoMo 上取得 54.14 L-J，在 LongMemEval 取得 60.40 L-J（对比此前最佳 47.51 提升 9.76 分），并在 ALFWorld Unseen 上以 81.29% 平均成功率大幅超越 baseline。在更长上下文的 HotpotQA 分布偏移评估中，MemSkill 随文档数增加展现出更显著的容错优势。

### 消融实验

为了拆解控制器学习机制与设计器进化机制的具体贡献，论文在 LoCoMo 数据集上对不同骨干模型开展了系统消融分析（汇报指标为 LLM-Judge 评分 L-J）：

| 实验配置变体 | LLaMA-3.3 (L-J) | Qwen3-Next (L-J) | 机制说明与性能变化 |
|---|---|---|---|
| **MemSkill (完整模型)** | **53.82** | **54.14** | 结合 RL 控制器与设计器双阶段持续进化 |
| **w/o Ctrl (去除控制器)** | 48.43 | 42.84 | 替换为随机技能挑选，验证了自适应策略选择的有效性（下降 5.39 / 11.30） |
| **w/o Des (去除设计器)** | 46.50 | 36.15 | 冻结为初始 4 种静态基础操作，导致性能大幅受挫（下降 7.32 / 17.99） |
| **Refine-only (仅精炼技能)** | 47.45 | 48.88 | 允许润色现有技能但禁止生成新技能，表现居中，验证了新技能扩充的不可替代性 |

此外，在推理运行时成本分析（以 LoCoMo 上的 Span Size 为变量）中，跨度大小为 512 时取得了最佳平衡点：仅产生 249K 输入词元、18K 输出词元和 215 次 LLM 调用，在全面超越 MemoryOS（1288 次调用）和 A-MEM（1548 次调用）效率的同时，保持了 53.82 的最高判分。

### 关键发现

- **设计器演化是抵抗模型容量与分布偏移的最关键支柱**：在消融实验中，去掉设计器（w/o Des）在 Qwen 模型上的性能骤降达 17.99 分；而单纯精炼已有技能（Refine-only）无法替代新技能的探索，说明静态规则在复杂长程推理中存在天然表达上限。
- **跨任务涌现领域专属技能特化**：对最终演化出的技能库进行个案剖析发现，LoCoMo 演化出的技能高度侧重时间戳相对关联与动态活动细节抽取，而 ALFWorld 演化出的技能则强烈偏向动作前置约束与物体空间位置变更追踪。
- **跨度级并行建模兼顾效能边界**：相比逐轮操作，512 词元的 Span 切分能够在显著降低 70% 以上模型调用频次的同时，捕捉到跨轮次的复合信息，避免了碎片化提取带来的记忆膨胀。

## 亮点与洞察

- **将记忆原子操作升级为开放可生长的技能抽象**：跳出了过往将 Add/Update/Delete 等静态规则硬编码进执行流水线的思维定式，将记忆抽取升格为可描述、可打分、可扩展的技能单元，使智能体拥有了自我改进记忆管理策略的元能力。
- **无放回 Top-K 强化学习与探索偏置机制**：严格推导了 Gumbel-Top-$K$ 无放回采样的序列联合概率并融入 PPO 训练，同时在设计器注入新技能后通过自适应 logit 增强解决了强化学习策略“冷启动”不愿尝试新技能的经典难题。
- **高度稳健的跨域与跨模型通用性**：无需在目标模型与目标数据集上重新微调，仅依靠在单一语料上凝练出的技能文本规范，便能在 Qwen、HotpotQA 及多步具身环境中直接泛化生效，证实了自然语言技能表征在不同推理引擎间的强迁移价值。

## 局限与展望

- **作者指出的局限**：当前工作主要立足于学术基准评估，尚未系统集成端到端实际生产部署中所需的隐私合规保护、敏感信息擦除、用户权限动态访问控制以及遗忘权机制。
- **深入分析发现的局限**：设计器目前依赖较重的大模型离线聚类与周期性批处理诊断，在需要真正毫秒级在线流式持续交互的极端场景下，周期性演化容易引入阶段性的计算延迟或技能漂移波动。
- **未来改进方向**：探索与底层 KV Cache 或潜在向量空间记忆（Latent Memory）的紧密结合，将高层技能文本驱动与低层参数化记忆检索融合；同时探究多智能体协同场景下的记忆技能分工与共享机制。

## 相关工作与启发

- **对比 MemoryBank / A-MEM / MemoryOS 等传统记忆系统**：此类方法依靠人工预先定义的层级工作流和固化操作，虽然能够通过规则增强长程记忆，但面对从未见过的领域任务时缺乏自主修正能力；MemSkill 将规则释放为开放技能库，赋予了智能体依据具体失败模式反思重构自身操作机制的自愈能力。
- **对比 Memory-R1 / Mem-$\alpha$ 等强化学习记忆构建方案**：现有 RL 方案大多在固定的预设动作集合上优化调用策略，属于“在封闭空间学决策”；而 MemSkill 构造了“策略选择-难例挖掘-技能演化-探索激励”闭环，实现了动作空间与调度策略的双重迭代。
- **对比 ExpeL / SkillWeaver 等经验沉淀类智能体**：ExpeL 等侧重于积累环境决策层面的 Action 规范或工作流经验，而 MemSkill 则聚焦于下层的内部认知与状态维护，将技能机制成功迁移至智能体自我认知（Memory Management）这一基础底座。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次将记忆系统底层操作重构为可自主进化的技能空间，构思巧妙且闭环严谨。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖对话、超长文本、跨分布问答及具身环境，跨模型与消融实验详实可信。
- 写作质量: ⭐⭐⭐⭐⭐ 架构逻辑严密，数学推导清晰完备，消融与开销分析极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 为长程自进化智能体及自适应记忆架构的落地提供了极富启发性的全新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[ICLR 2026\] MemGen: Weaving Generative Latent Memory for Self-Evolving Agents](../../ICLR2026/llm_agent/memgen_weaving_generative_latent_memory_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)

</div>

<!-- RELATED:END -->
