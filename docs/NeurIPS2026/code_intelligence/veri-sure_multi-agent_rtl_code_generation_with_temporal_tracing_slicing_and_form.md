---
title: >-
  [论文解读] Veri-Sure: Multi-Agent RTL Code Generation with Temporal Tracing, Slicing and Formal Verification
description: >-
  [NeurIPS 2026][代码智能][RTL代码生成] 针对大模型在硬件RTL生成中仿真反馈稀疏、全文件重写易引入回归以及跨轮次语义漂移等痛点，Veri-Sure提出了包含设计契约、基于波形的时序追踪、静态依赖切片局部补丁与形式化验证的多智能体闭环框架，并在工业级基准VerilogEval-v2-EXT上取得了93.30%的最高功能正确率。
tags:
  - "NeurIPS 2026"
  - "代码智能"
  - "RTL代码生成"
  - "多智能体系统"
  - "时序波形追踪"
  - "静态程序切片"
  - "形式化验证"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/code_intelligence/veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/code_intelligence/veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Veri-Sure: Multi-Agent RTL Code Generation with Temporal Tracing, Slicing and Formal Verification

**会议**: NeurIPS 2026  
**arXiv**: [2601.19747](https://arxiv.org/abs/2601.19747)  
**OpenReview**: [https://openreview.net/forum?id=b570WrnLlN](https://openreview.net/forum?id=b570WrnLlN)  
**代码**: [https://github.com/Veri-Sure/Veri-Sure](https://github.com/Veri-Sure/Veri-Sure)  
**领域**: 代码智能  
**关键词**: RTL代码生成, 多智能体系统, 时序波形追踪, 静态程序切片, 形式化验证  
**网页版**: [https://papernotes.org/NeurIPS2026/code_intelligence/veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/](https://papernotes.org/NeurIPS2026/code_intelligence/veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form/)  

## 一句话总结
针对大模型在硬件RTL生成中仿真反馈稀疏、全文件重写易引入回归以及跨轮次语义漂移等痛点，Veri-Sure提出了包含设计契约、基于波形的时序追踪、静态依赖切片局部补丁与形式化验证的多智能体闭环框架，并在工业级基准VerilogEval-v2-EXT上取得了93.30%的最高功能正确率。

## 研究背景与动机
在电子设计自动化（EDA）与现代芯片设计流程中，寄存器传输级（RTL）硬件描述语言（如Verilog/SystemVerilog）是贯通逻辑综合与物理实现的核心基石。随着大语言模型在软件代码生成领域的飞速突破，利用LLM直接从自然语言规格合成RTL代码成为极具潜力的研究方向。然而，硬件代码本质上描述的是严格具备时钟周期约束、并发执行行为与精确握手协议的物理电路，与追求顺序执行语义的传统软件程序存在根本差异。由于高质量HDL开源语料相对匮乏，通用大模型往往仅能生成表面语法合规的代码，而在严格的周期级时序、状态机跳转或跨时钟域等深层硬件属性上频出差错。

当前基于工具反馈与智能体自反思的RTL生成流程面临三项核心瓶颈。其一，传统的仿真验证通常仅提供粗粒度的通过/失败标量信号或稀疏日志，测试激励对罕见时序边角用例的覆盖极其有限；其二，现有调试机制普遍采用全文件重新生成（whole-file regeneration）策略，极易导致原本正确的逻辑发生灾难性回归，并引入幻觉式修复；其三，在多轮迭代修复和跨智能体协作传递中，复杂的周期精确规格意图经常被反复重写或歪曲，发生严重的语义漂移。

针对上述挑战，Veri-Sure摒弃了单轮翻译或纯自然语言流转的脆弱范式，转而构建契约约束与软硬件协同的闭环调试体系。**核心 idea：通过结构化设计契约锚定跨智能体规范意图，结合波形时序追踪与静态依赖切片实现精准局部代码补丁，并引入断言检查与布尔等价证明的双分支形式化验证，构建无回归的工业级RTL生成闭环。**

## 方法详解

### 整体框架
Veri-Sure将芯片设计与验证流程形式化为一个多智能体协同流水线。系统由Architect（架构师）、Verifier（验证器）、Coder（编码器）、Debugger（调试器）、Asserter（断言生成器）与Boolean Proofer（布尔等价证明器）六个专用智能体构成。整个工作流不依赖松散的自由对话，而是通过结构化的类型化工件（Typed Artifacts）在智能体间严格传递。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["自然语言规格输入"] --> B["设计契约制定与校验<br/>Architect 提取 JSON 契约并执行 Linter"]
    B --> C["代码与测试用例并行生成<br/>Coder 生成 RTL / Verifier 生成自检测试平台"]
    C --> D["Verilator 编译与仿真执行"]
    D -->|仿真全部通过| E["最终验收交付 RTL"]
    D -->|编译或仿真失败| F["时序追踪与静态切片定位<br/>提取首错波形 + BFS 静态依赖切片"]
    F --> G["形式化诊断信号注入<br/>Asserter 时序断言 + Boolean Proofer SMT 等价证明"]
    G --> H["局部补丁与回滚控制<br/>Debugger 局部替换可疑块并比对失效签名"]
    H -->|迭代更新| D
```

整个执行过程首先由Architect将自然语言规范解析为包含顶层接口、时钟复位极性、输出周期延迟与行为规约的JSON格式设计契约，经由契约Linter静态排错后分发；接着Verifier生成自检测试平台（Testbench），Coder生成首版可综合RTL，交由Verilator进行编译仿真。一旦出现仿真失配，系统提取波形VCD文件计算首个失配周期，结合AST静态依赖切片将嫌疑范围收敛至数个代码块，并并行调用Asserter与Boolean Proofer生成形式化诊断线索；Debugger仅对嫌疑代码块应用局部替换补丁，若新补丁未能改善失配特征签名则立即自动回滚，直至通过全部验证或耗尽修复预算。

### 关键设计

**1. 结构化设计契约与模式校验：消除跨智能体语义漂移**
自然语言硬件描述往往在复位有效电平（高有效/低有效）、时钟采样边沿以及流水线延迟节拍上存在含糊性，导致不同角色智能体各行其是。Architect智能体将自然语言规范强行编译为包含`io`、`clocking`（时序模式、主频边沿与同步/异步复位属性）、`timing`（每个输出信号严格标注非负周期延迟`latency_cycles`）及`functional_summary`的规范化JSON契约，作为系统内唯一的“真理之源”。在进入代码生成前，轻量级Linter强制执行模式有效性检查、信号端口唯一性与时钟引脚闭包检查；若存在结构性错误，架构师智能体至多执行两轮针对性重审修正，彻底杜绝歧义输入污染后续流程。

**2. 波形驱动的时序追踪与静态依赖切片：实现精准局部补丁与防回归回滚**
传统单智能体通过全文件重写修复代码时平均改动数十行，极易破坏无辜逻辑。Veri-Sure在仿真失败时，首先在VCD波形文件中搜索首个输出失配时刻 $t_f = \min\{t \mid \mathbf{O}_{\mathrm{DUT}}(t) \neq \mathbf{O}_{\mathrm{exp}}(t)\}$，并回溯截取前5个时钟周期（10个时钟边沿）的局部波形窗口，通过滑动偏移量 $\delta \in \{-1, 0, +1\}$ 进行边缘对齐度量，敏锐捕捉由于差一周期或时钟边沿采样错误导致的系统性偏差。随后，Trace Slicer基于`tree-sitter-verilog`解析RTL抽象语法树，提取过程块与赋值语句的读写集合 $R(B)$ 与 $W(B)$，构建全局信号驱动图：
$$\mathcal{D}(s) = \{B \mid s \in W(B)\}, \quad B_j \leftarrow B_i \iff W(B_i) \cap R(B_j) \neq \emptyset$$
以失配信号集合 $\mathcal{Y}_{\mathrm{fail}}$ 为种子执行最大深度为2的反向广度优先搜索，得到紧凑的可疑代码块集合 $\mathcal{B}_{\mathrm{sus}}$。Debugger仅被允许对 $\mathcal{B}_{\mathrm{sus}}$ 内的代码块实施块级替换，其余代码保持原样。每次打补丁后评估失效特征签名 $\sigma(\text{RTL}) = (t_f, m)$（其中 $m$ 为总失配次数），仅当 $t_f$ 推迟或相同 $t_f$ 下 $m$ 显著减少时才保留改动，否则立即回滚，彻底阻断了修复幻觉与逻辑回归。

**3. 双分支形式化验证辅助调试：分离时序与纯组合逻辑故障**
纯仿真测试用例覆盖度有限，难以覆盖复杂时序交互的极端边界条件。Veri-Sure在调试循环中并行引入断言监视与布尔证明两套形式化分支。Asserter根据契约中的时钟、复位协议与延迟声明生成非侵入式SystemVerilog断言（SVA），通过`bind`指令挂载到底层DUT，在Verilator仿真中实时捕获违规时钟边沿与复位释放时序。对于契约中声明延迟为0且静态分析证实未经过时钟寄存器的纯组合逻辑输出集合 $\mathcal{Y}_{\mathrm{comb}}$，Boolean Proofer从契约合成规范参考模型并构建双电路对比的Miter：
$$e(\mathbf{x}) = \bigvee_{y \in \mathcal{Y}_{\mathrm{comb}}} \Big(y_{\mathrm{DUT}}(\mathbf{x}) \neq y_{\mathrm{spec}}(\mathbf{x})\Big)$$
随后调用SymbiYosys加载Z3求解器证明 $\forall \mathbf{x}, e(\mathbf{x}) = 0$。若证明失败，求解器输出的反例赋值 $\mathbf{x}^\star$ 将作为具象测试向量与诊断线索直传给Debugger。由于形式化模型源自LLM生成的契约，Veri-Sure将其严格限制为辅助诊断提示，最终硬件正确性仍以Golden Testbench通过为最高准则。

### 一个完整示例
以8位带符号乘法器（Prob157）的调试为例，初始生成的RTL代码未能通过仿真。系统启动时序与布尔联合分析：静态分析识别出输出为纯组合逻辑（latency=0），触发Boolean Proofer从设计契约构建规范模型并由SymbiYosys调用Z3进行等价性求解。求解器迅速捕获到反例：当输入操作数 $b$ 的最高位 $b[7]=1$ 时输出发生严重数值偏移。形式化诊断准确指出错误原因：生成代码将乘数 $b$ 当作无符号数展开累加，遗漏了最高位符号位的负权重贡献 $-b[7] \cdot 2^7$。该反例被格式化为提示注入Debugger，后者结合依赖切片锁定的部分积相加块，仅耗费数行局部修改便修复了符号扩展与减法补码逻辑，一次性通过了完备验证。

## 实验关键数据

### 主实验
论文推出了包含53个新增工业级复杂任务（覆盖UART/SPI、FIFO缓存、复杂FSM与多周期DSP数据通路）的扩展基准VerilogEval-v2-EXT，总题量达209道，并依据代码行数、语法块数量与位宽等结构复杂度划分Easy、Medium与Hard三档。主实验在语法通过率（Syn.）与功能通过率（Func. Pass@1）上对比了15种独立LLM、单智能体仿真反馈修复系统以及多智能体系统。

| 方法 / 模型 | 骨干模型 | Easy Func. (%) | Medium Func. (%) | Hard Func. (%) | Overall Func. Pass@1 (%) |
|---|---|---|---|---|---|
| GPT-5.2 (Standalone) | - | 94.12 | 79.12 | 59.70 | 76.56 |
| Gemini-3-Pro (Standalone) | - | 94.12 | 85.71 | 62.69 | 80.38 |
| DeepSeek-3.2 (Standalone) | 685B (37B) | 80.39 | 64.84 | 41.79 | 61.24 |
| Single-Agent Feedback (w. GPT-5.2) | GPT-5.2 | 96.08 | 81.32 | 59.70 | 77.99 |
| VerilogCoder (w. GPT-5.2) | GPT-5.2 | 94.12 | 90.11 | 68.66 | 84.21 |
| MAGE (w. GPT-5.2) | GPT-5.2 | 96.08 | 95.60 | 77.61 | 89.95 |
| **Veri-Sure (w. DS-3.2)** | DeepSeek-3.2 | 90.20 | 73.63 | 53.73 | **71.29** |
| **Veri-Sure (w. GPT-5.2)** | GPT-5.2 | **100.00** | **95.60** | **85.07** | **93.30** |

### 消融实验
消融实验以GPT-5.2为骨干模型，系统剥离了Veri-Sure的核心模块以验证其独立价值。

| 配置 | Hard Func. Pass@1 (%) | Overall Func. Pass@1 (%) | 说明 |
|---|---|---|---|
| Full Veri-Sure | 85.07 | 93.30 | 完整框架 |
| w/o Design Contract | 82.09 (↓2.98) | 90.43 (↓2.87) | 移除结构化契约与Linter规范 |
| w/o Tracing only | 76.12 (↓8.95) | 88.04 (↓5.26) | 移除波形时序追踪与时钟边沿对齐 |
| w/o Slicing only | 77.61 (↓7.46) | 89.00 (↓4.30) | 移除基于AST的静态依赖切片 |
| w/o Patching only | 79.10 (↓5.97) | 89.95 (↓3.35) | 改用全文件重写机制 |
| w/o Tracing, Slicing & Patching | 68.66 (↓16.41) | 82.30 (↓11.00) | 剥离追踪、切片与补丁三位一体机制 |
| w/o Formal Verification | 73.13 (↓11.94) | 89.47 (↓3.83) | 移除Asserter与Boolean Proofer形式化辅助 |

### 关键发现
- **局部补丁机制大幅压低修复熵增**：统计显示，Veri-Sure平均每次补丁修改仅7.9行代码（292字符），而全文件重写平均每次修改68.8行（1,944字符）。将局部补丁退化为全文件重写会导致整体准确率下降3.35个百分点，且极易引发退化问题。
- **形式化验证在困难级任务中至关重要**：在Hard子集上，剥离形式化验证分支导致正确率暴跌11.94个百分点，证明有限激励仿真无法彻底覆盖深度硬件逻辑陷阱，符号求解器生成的反例具象提示是攻克高难度设计的关键。
- **成本与生成效率双重占优**：在API开销分析中，Veri-Sure单任务平均消耗3,653个输出Token，花费仅0.160美元（含缓存0.131美元），显著低于MAGE的0.806美元与VerilogCoder的0.209美元。其原因在于局部补丁极大削减了生成长度，用相对廉价的输入诊断上下文置换了高昂的输出Token生成开销。

## 亮点与洞察
- **多维度波形对齐诊断**：利用VCD历史采样的边缘偏移比对，自动识别硬件设计中高频出现的“多一拍/少一拍”和时钟沿反转问题，将隐晦的时序故障转化为显式的时钟节拍修正建议。
- **带回滚护栏的局部补丁闭环**：结合静态代码切片锁定嫌疑块，并通过失配次数与首错周期构建状态签名，使得不达标的盲目修复自动回滚，确保迭代过程单调非减。
- **可迁移的系统设计范式**：将软件工程中的“契约式设计（Design-by-Contract）”与“程序切片（Program Slicing）”移植至硬件RTL多智能体系统，该范式可无缝拓展至SystemC高层次综合（HLS）、软硬件协同验证等其他复杂领域。

## 局限与展望
- **深层协议与高阶算术的覆盖瓶颈**：作者统计的13个真实失败案例中，76.9%属于复杂多周期时序状态机，23.1%属于高阶浮点与舍入算术逻辑。自然语言在此类任务上的模糊性容易使契约推导失准，导致预算耗尽前未能收敛。
- **形式化求解器超时与容量约束**：SMT求解器对复杂非线性运算扩展性较差，当电路规约超出求解器容量时会出现超时或UNKNOWN报错，无法提供有效反例。
- **未来改进路径**：探索在架构师环节结合自然语言与形式化属性规约语言（SVA/PSL），并在求解器受阻时引入大模型驱动的引导式归纳推理。

## 相关工作与启发
- **vs MAGE / VerilogCoder**: 现有RTL多智能体框架主要依赖自然语言对话流转与文本仿真日志，容易引发长链条下的语义漂移和全文件重写回归；Veri-Sure通过不可变的设计契约统一规范，并首创波形切片与代码局部精确打补丁。
- **vs RTL-Repair / CirFix**: 传统硬件程序修复依赖固定变异算子或SMT重写模板，搜索空间极其受限；Veri-Sure将LLM的宏观代码合成能力与形式化求解器提供的微观反例证人有机结合，兼备泛化性与精确度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙结合设计契约、波形静态切片与软硬件双形式化验证，体系完备且极具针对性。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖15个基线模型，推出53个工业级新题与复杂度分级，消融与开销分析极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰严谨，问题陈述明确，硬件专业细节与算法公式叙述完备。
- 价值: ⭐⭐⭐⭐⭐ 为大模型在EDA与可信芯片自动化领域的工业级落地树立了高水平标杆。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Automated Multi-Agent Workflows for RTL Design](../../NeurIPS2025/code_intelligence/automated_multi-agent_workflows_for_rtl_design.md)
- [\[NeurIPS 2026\] FORALL-LEAN-AGENT for Auditable Reasoning in Formal Mathematics and Software Verification](https://papernotes.org/NeurIPS2026/code_intelligence/forall_lean_agent_for_auditable_reasoning_in_formal_mathematics_and_so/)
- [\[NeurIPS 2026\] LibEvoBench: Probing Temporal Knowledge Stratification in Code Generation Models](https://papernotes.org/NeurIPS2026/code_intelligence/libevobench_probing_temporal_knowledge_stratification_in_code_generation_models/)
- [\[NeurIPS 2026\] VeriPy: Source-Preserving Verification and Compatibility Checking for Python Components](https://papernotes.org/NeurIPS2026/code_intelligence/veripy_source_preserving_verification_and_compatibility_checking_for_py/)
- [\[ICLR 2026\] SpotIt: Evaluating Text-to-SQL Evaluation with Formal Verification](../../ICLR2026/code_intelligence/spotit_evaluating_text-to-sql_evaluation_with_formal_verification.md)

</div>

<!-- RELATED:END -->
