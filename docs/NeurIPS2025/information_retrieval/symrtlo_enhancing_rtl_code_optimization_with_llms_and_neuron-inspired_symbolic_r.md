---
title: >-
  [论文解读] SymRTLO: Enhancing RTL Code Optimization with LLMs and Neuron-Inspired Symbolic Reasoning
description: >-
  [NeurIPS 2025][信息检索/RAG][RTL代码优化] 提出 SymRTLO，首个将LLM与符号推理集成的神经符号框架用于RTL代码优化，通过检索增强优化规则、AST模板引导代码生成和FSM符号系统，在功耗、性能和面积(PPA)上分别获得最高43.9%、62.5%和51.1%的提升。 Register Trans…
tags:
  - "NeurIPS 2025"
  - "信息检索/RAG"
  - "RTL代码优化"
  - "神经符号推理"
  - "LLM"
  - "有限状态机"
  - "硬件设计自动化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/information_retrieval/symrtlo_enhancing_rtl_code_optimization_with_llms_and_neuron-inspired_symbolic_r/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/information_retrieval/symrtlo_enhancing_rtl_code_optimization_with_llms_and_neuron-inspired_symbolic_r/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SymRTLO: Enhancing RTL Code Optimization with LLMs and Neuron-Inspired Symbolic Reasoning

**会议**: NeurIPS 2025  
**arXiv**: [2504.10369](https://arxiv.org/abs/2504.10369)  
**代码**: 暂无  
**领域**: 信息检索  
**关键词**: RTL代码优化, 神经符号推理, LLM, 有限状态机, 硬件设计自动化  
**网页版**: [https://papernotes.org/NeurIPS2025/information_retrieval/symrtlo_enhancing_rtl_code_optimization_with_llms_and_neuron-inspired_symbolic_r/](https://papernotes.org/NeurIPS2025/information_retrieval/symrtlo_enhancing_rtl_code_optimization_with_llms_and_neuron-inspired_symbolic_r/)  

## 一句话总结

提出 SymRTLO，首个将LLM与符号推理集成的神经符号框架用于RTL代码优化，通过检索增强优化规则、AST模板引导代码生成和FSM符号系统，在功耗、性能和面积(PPA)上分别获得最高43.9%、62.5%和51.1%的提升。

## 研究背景与动机

Register Transfer Level (RTL) 优化是现代芯片设计流程的基石，RTL阶段的决策直接影响综合(synthesis)、布局布线等后续环节。然而RTL优化仍高度依赖人工——工程师需经历多轮综合和布局反馈来迭代优化，单次综合可能耗时数小时甚至数天。

现有方案的局限：
- **编译器方法**（如Synopsys DC）：依赖预定义启发式规则，难以处理非常规设计模式和复杂约束，且不同优化目标（功耗vs延迟vs面积）之间存在冲突。
- **LLM方法**（如RTLRewriter）：利用LLM自动重写RTL代码，但存在**对齐问题**——生成代码常偏离优化目标，产生不完整或不正确结果。且仍依赖多轮综合反馈，未解决长设计周期问题。

作者通过动机实验证实了LLM的局限：用GPT-O1优化一个11状态的FSM设计（提供了详细的状态缩减算法），GPT-O1仅减少到10个状态且PPA几乎无改善，而算法驱动的优化可缩减到4个状态并大幅改善PPA。这表明LLM在复杂逻辑推理和代码对齐上能力不足。

## 方法详解

### 整体框架

SymRTLO 接收Verilog RTL模块和用户指定的优化目标（如低功耗）作为输入。**LLM调度器**分析电路特征，决定走数据流优化、控制流优化或两者结合。数据流优化通过搜索引擎+RAG提取优化规则并构建AST模板；控制流优化用LLM驱动的符号系统处理FSM变换。最终结合两路优化结果，经验证系统确保正确性。

### 关键设计

1. **优化规则搜索引擎与RAG系统**

   将分散在教材、讲义、设计手册中的RTL优化知识汇聚为统一知识库。LLM将原始数据结构化为优化规则库，每条规则包含描述、适用目标（面积/功耗/时序）、类别和AST模板构建指令。

   **冲突解决**：不同优化模式可能存在目标冲突（如流水线降延迟但增面积、资源共享降面积但增延迟）。用肘部法则(Elbow Method)分析查询与候选规则的相似度分数，找到自然截断点：

    $i^* = \arg\max_{1\leq i < M} (s_i - s_{i+1})$

   仅选择相似度超过阈值 $\tau_{\text{elbow}}$ 的规则，基于余弦相似度判定：

    $\text{sim}(\mathbf{e}_{\text{query}}, \mathbf{e}_{\text{rule}}) = \frac{\mathbf{e}_{\text{query}} \cdot \mathbf{e}_{\text{rule}}}{|\mathbf{e}_{\text{query}}||\mathbf{e}_{\text{rule}}|} \geq \tau_{\text{elbow}}$

   以此自动平衡全面性与精确性，避免引入冲突规则。

2. **AST模板构建与应用**

   对有详细模板指令的规则，让LLM生成AST-based模板，将优化操作形式化为AST节点匹配+变换：
    - 匹配条件 $\Phi: \mathcal{A} \rightarrow \{\text{true}, \text{false}\}$ 判断节点是否需优化
    - 变换规则 $\tau: \{a \in \mathcal{A} | \Phi(a) = \text{true}\} \rightarrow \mathcal{A}$ 替换为优化后的AST子树

   AST模板的优势：(1) 精确的结构化表示；(2) 单模板单目标、简洁易生成；(3) 模块化选择以平衡冲突。LLM根据设计需求选择模板的应用顺序（非固定序列），失败时反馈循环允许重新选择。

3. **FSM控制流优化（符号系统）**

   有限状态机 $M = (Q, \Sigma, \delta, q_0, F)$ 的优化因部分规约(partial specification)使最小化成为NP完全问题（$O(2^{|Q|})$）。通用AST脚本无法处理所有情况，因此：
    - LLM将电路转换为仅聚焦FSM组件的符号表示（隔离状态、转移、输出）
    - LLM动态生成针对特定FSM结构和约束定制的最小化脚本（而非一刀切）
    - 处理数据路径约束 $\phi: Q \times D \rightarrow B$，避免纯FSM优化忽略数据路径副作用

### 损失函数 / 训练策略

非端到端训练系统。核心使用GPT-4o作为推理引擎，Pyverilog做AST提取，Yosys+ABC做逻辑等价检查，Synopsys Formality做时序等价验证。验证流水线采用两步策略：LLM生成测试台做功能正确性快速筛选 → 通过后做形式化等价检验。

## 实验关键数据

### 主实验

FSM设计PPA对比（5个测试用例，Synopsys DC）：

| 方法 | Power↓ | Time↓ | Area↓ |
|------|:---:|:---:|:---:|
| Original | 基线 | 基线 | 基线 |
| GPT-O1 | 几乎无改善 | 几乎无改善 | 部分恶化 |
| GPT-4o | 几乎无改善 | 几乎无改善 | 部分改善 |
| RTLRewriter | 部分改善 | 部分恶化 | 部分改善 |
| **SymRTLO** | **↓30.95~57.14%** | **0~48.00%** | **↓50.67~54.46%** |

功能正确性 (Pass Rate)：

| 方法 | Pass@1 | Pass@5 | Pass@10 |
|------|:---:|:---:|:---:|
| **SymRTLO** | **97.5** | **100.0** | **100.0** |
| GPT-4o | 45.9 | 60.0 | 72.7 |
| GPT-4-Turbo | 42.9 | 62.7 | 81.8 |
| RTL-Coder DeepSeek | 8.8 | 18.2 | 27.3 |
| Verigen-16B | 0.0 | 0.0 | 0.0 |

### 消融实验

Wire/Cell对比（11个基准，Yosys）：

| 方法 | Wire比率 | Cell比率 | 说明 |
|------|:---:|:---:|------|
| Yosys基线 | 1.00 | 1.00 | 参考 |
| GPT-4-Turbo | 0.87 | 1.10 | 不稳定 |
| RTLRewriter† | 0.69 | 0.77 | 已发表SOTA |
| **SymRTLO** | **0.63** | **0.67** | 新SOTA |

组件消融：

| 配置 | 效果 |
|------|------|
| 完整SymRTLO | 最优PPA |
| 去除AST模块 | 性能显著下降 |
| 去除FSM符号系统 | 性能显著下降 |
| 去除目标导向搜索引擎 | 性能显著下降 |
| 仅GPT-4o | 改善微乎其微 |

### 关键发现

- SymRTLO在Pass@1上达97.5%，远超GPT-4o的45.9%，说明符号约束大幅提升功能正确性
- FSM优化中，GPT-O1即使被给予详细算法也难以正确执行——符号执行是必需的
- 三个组件（AST模板、FSM符号系统、目标搜索引擎）缺一不可，各自都有显著贡献
- 与编译器优化结合后仍能在功耗和面积上带来36.2%和35.66%的额外改善
- 整体平均PPA提升：功耗40.96%、延迟17.02%、面积38.05%

## 亮点与洞察

- 首个神经符号RTL优化框架，体现了"LLM做推理决策、符号系统做精确执行"的分工哲学
- 解决了LLM在硬件代码生成中最关键的对齐问题——AST模板提供结构性保证
- 目标导向的冲突解决机制有实际工程价值（功耗vs延迟vs面积的权衡是芯片设计的核心难题）
- 97.5%的首次通过率大幅减少了综合迭代次数，直接缩短设计周期

## 局限与展望

- 依赖GPT-4o API，成本和延迟较高
- 验证流水线在异步复位、CDC路径等复杂场景中可能需要更强的工具支持
- 优化规则库的泛化性受限于收集的知识源
- 在超大规模芯片设计上的可扩展性尚需验证
- 可探索与强化学习结合来自动发现新的优化模式

## 相关工作与启发

- 对比ChipNeMo、VeriGen等LLM代码生成方法——它们缺乏验证、规则对齐和冲突解决能力
- 对比RTLRewriter——虽用RAG但仍依赖多轮综合反馈且无法解决对齐问题
- 神经符号整合思路可推广到其他需要精确逻辑推理的代码生成场景（如形式化验证、FPGA综合）
- AST模板作为"结构化笼子"约束LLM输出的理念具有通用参考价值

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首创神经符号RTL优化框架，问题洞察深刻、设计有创意
- 实验充分度: ⭐⭐⭐⭐ 涵盖功能正确性和PPA两类评估、消融完整，但部分与RTLRewriter不可直接对比
- 写作质量: ⭐⭐⭐⭐ 结构合理，方法描述详尽
- 价值: ⭐⭐⭐⭐⭐ 解决了EDA领域的实际痛点，对芯片设计自动化有直接工程价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Retrieval is Not Enough: Enhancing RAG Reasoning through Test-Time Critique and Optimization](retrieval_is_not_enough_enhancing_rag_reasoning_through_test-time_critique_and_o.md)
- [\[ACL 2026\] An Iterative Utility Judgment Framework Inspired by Philosophical Relevance via LLMs](../../ACL2026/information_retrieval/an_iterative_utility_judgment_framework_inspired_by_philosophical_relevance_via_.md)
- [\[NeurIPS 2025\] Is PRM Necessary? Problem-Solving RL Implicitly Induces PRM Capability in LLMs](is_prm_necessary_problem-solving_rl_implicitly_induces_prm_capability_in_llms.md)
- [\[ACL 2026\] Enhancing LLM-based Search Agents via Contribution Weighted Group Relative Policy Optimization](../../ACL2026/information_retrieval/enhancing_llm-based_search_agents_via_contribution_weighted_group_relative_polic.md)
- [\[AAAI 2026\] ComoRAG: A Cognitive-Inspired Memory-Organized RAG for Stateful Long Narrative Reasoning](../../AAAI2026/information_retrieval/comorag_a_cognitive-inspired_memory-organized_rag_for_stateful_long_narrative_re.md)

</div>

<!-- RELATED:END -->
