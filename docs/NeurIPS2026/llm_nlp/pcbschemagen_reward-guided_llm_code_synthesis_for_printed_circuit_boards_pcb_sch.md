---
title: >-
  [论文解读] PCBSchemaGen: Reward-Guided LLM Code Synthesis for Printed Circuit Boards (PCB) Schematic Design with Structured Verification
description: >-
  [NeurIPS 2026][LLM 其他][PCB原理图生成] 针对PCB原理图设计缺乏单元测试与单任务真实参考的验证瓶颈，PCBSchemaGen提出一种免训练的推理时优化框架，结合从器件手册自动构建的模式引导知识图谱、分层输出连续奖励的五层确定性验证器以及基于汤普森采样的多臂老虎机迭代修复，在真实商业芯片基准上将开源31B模型的Pass@1提升至81.3%，并实现向外源真实原理图零修改迁移。
tags:
  - "NeurIPS 2026"
  - "LLM 其他"
  - "PCB原理图生成"
  - "代码合成"
  - "过程奖励模型"
  - "知识图谱"
  - "汤普森采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_nlp/pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_nlp/pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PCBSchemaGen: Reward-Guided LLM Code Synthesis for Printed Circuit Boards (PCB) Schematic Design with Structured Verification

**会议**: NeurIPS 2026  
**arXiv**: [2602.00510](https://arxiv.org/abs/2602.00510)  
**OpenReview**: [https://openreview.net/forum?id=tSDSSdj4mC](https://openreview.net/forum?id=tSDSSdj4mC)  
**代码**: [https://github.com/HZou9/PCBSchemaGen_v2](https://github.com/HZou9/PCBSchemaGen_v2)  
**领域**: LLM 其他  
**关键词**: PCB原理图生成, 代码合成, 过程奖励模型, 知识图谱, 汤普森采样  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_nlp/pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch/](https://papernotes.org/NeurIPS2026/llm_nlp/pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch/)  

## 一句话总结
针对PCB原理图设计缺乏单元测试与单任务真实参考的验证瓶颈，PCBSchemaGen提出一种免训练的推理时优化框架，结合从器件手册自动构建的模式引导知识图谱、分层输出连续奖励的五层确定性验证器以及基于汤普森采样的多臂老虎机迭代修复，在真实商业芯片基准上将开源31B模型的Pass@1提升至81.3%，并实现向外源真实原理图零修改迁移。

## 研究背景与动机
PCB原理图设计是电子系统工程中连接元器件选型与板级物理布局的关键纽带，构成了从消费电子、新能源汽车到生成式AI硬件基础设施的核心物理底座。近年来，随着大语言模型在通用代码合成与数字RTL生成（如Verilog生成）领域的蓬勃发展，硬件自动化设计迎来了新的范式。然而，在板级PCB原理图生成领域，现有大模型的直接生成能力仍然严重受限，工程实践高度依赖资深工程师在数以千计的商业元器件引脚与封装物理约束下进行长达数月的人工迭代。

这一领域发展滞后的根本矛盾在于三大约束壁垒：其一，**数据极端匮乏**，板级PCB工程文件缺乏类似开源软件或开源数字代码的大规模公开语料，难以支撑大规模有监督微调（SFT）；其二，**缺乏无参考评判机（Reference-Free Oracle）**，通用代码生成所高度依赖的可执行单元测试在PCB领域天然缺失，单任务的标准黄金参考（Golden Netlist）无法预先获取，而传统模拟电路验证依赖的SPICE仿真只能在已有正确网表下仿真理想器件的功能行为，根本无法校验元器件型号选择、真实封装管脚分配和引脚级拓扑互连的正确性；其三，**面向异构复杂物理实体**，真实PCB设计需要面对不同厂商、具有严格物理与电气边界的商业IC封装，现有基于理想器件或图神经网络的方案无法泛化到具有数十个功能引脚的真实复杂芯片上。

面对无单元测试、无标定真实参考和真实芯片约束的三重挑战，本文的切入角度是：不再追求代价昂贵且泛化脆弱的模型权重微调，而是将冻结的大语言模型视为提议生成器，通过形式化电气与物理不变量构建确定性验证反馈回路，在推理时将原理图生成重塑为一种结构化多臂老虎机序列决策与探索问题。**核心 idea：构建一套完全无需训练的推理时框架，利用芯片数据手册自动诱导领域模式知识图谱以约束LLM生成KiCad兼容的SKiDL代码，配合能够提供引脚级错误定位的五层确定性连续奖励验证器，并依托奖励感知Beta先验的汤普森采样多臂老虎机执行推理时精炼搜索。**

## 方法详解

### 整体框架
PCBSchemaGen将自然语言硬件规范 $\mathcal{T} = (d, \mathcal{I}, \mathcal{O}, \mathcal{C})$（包含设计需求描述 $d$、输入输出网络 $\mathcal{I}, \mathcal{O}$ 以及必需元器件集合 $\mathcal{C}$）转化为可直接编译为KiCad原理图、网表与PCB工程的SKiDL（Python）程序 $c \in \mathcal{P}$。整个框架由三大模块闭环驱动：首先，统一上下文装配（UCA）检索器件手册诱导的知识图谱子集，将引脚角色定义与约束谓词注入冻结的LLM以生成候选代码；随后，候选代码在轻量沙箱中执行并编译为元器件-网络二分图，由五层确定性物理/电气验证器按优先级自底向上校验，输出归一化连续奖励 $\mathcal{V}(c) \in [0, 1]$ 与引脚级结构化错误诊断；最后，将候选修复过程建模为动作获取型多臂老虎机（Arm-Acquiring Bandit），利用汤普森采样与自适应解码温度挑选最优历史分支并结合错误反馈迭代微调，直到达到合格设计或耗尽推理预算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["自然语言硬件规范与引脚定义<br/>𝒯 = (d, ℐ, 𝒪, 𝒞)"] --> B["模式引导知识图谱与统一上下文装配<br/>32类引脚角色与4种约束谓词检索"]
    B --> C["冻结LLM生成SKiDL代码<br/>Python代码实例化器件与网络连接"]
    C --> D["五层确定性结构验证器<br/>分层评估L1-L4并计算连续奖励 r ∈ [0, 1]"]
    D -->|通过 r = 1.0| E["KiCad原理图工程与PCB网表<br/>下游ERC/DRC检查与物理制造"]
    D -->|未通过 r < 1.0| F["引脚级结构化错误定位<br/>提取失败层最高优先级错误集"]
    F --> G["汤普森采样多臂老虎机精炼<br/>奖励感知Beta先验 + 自适应温度探索"]
    G -->|候选臂选择与反馈提示拼接| C
```

### 关键设计

**1. 模式引导的芯片知识图谱与统一上下文装配：解决商业IC引脚歧义与提示词膨胀**  
通用LLM在面对真实商业芯片时极易产生引脚编号错乱、虚构连接或悬空短路等幻觉。为此，框架从元器件厂商官方PDF手册中全自动抽取三元知识条目 $\mathcal{K}_{\text{IC}}$：首先通过版面感知解析器提取引脚表和参考电路，再利用低温LLM从包含7大功能组（供电电源、信号I/O、逻辑、MOSFET、降压控制器、半桥驱动、变压器与无源端）的32类封闭引脚角色本体中为每个物理管脚打标，最后实例化四种形式化约束谓词模板——供电电源对（$\sigma(p_{\text{vdd}}) \neq \sigma(p_{\text{gnd}})$）、强制连接（$\forall p \in P: \sigma(p) \neq \emptyset \wedge |\sigma(P)| = 1$）、驱动互连（$|\text{Endpoints}(\sigma(p_{\text{gate}}))| \geq 2$）与差分对独立性（$\sigma(p_+) \neq \sigma(p_-)$）。每个芯片仅生成约300 tokens的精简JSON元数据。在解码提示构建阶段，统一上下文装配（UCA）执行两阶段检索：先通过元器件目录精准挑选任务所需元器件子集，再动态展开其引脚表、参考电路摘要与约束规则，在将提示词长度减半（约18k tokens对比全量库约35k tokens）的同时，避免了无关器件上下文对模型注意力的干扰。

**2. 五层确定性过程奖励验证器：提供高密度无梯度连续反馈与引脚级根因定位**  
针对传统EDA仿真无法提供无参考过程奖励的困境，框架构建了一个完全基于确定性Python逻辑的五层分层验证器，将生成的SKiDL二分图 $G=(V_C \cup V_N, E)$ 映射为 $[0, 1]$ 区间内的连续标量奖励。五层结构依据严重性由高到低（优先级从低到高）依次校验：L1为电气规则检查（ERC），利用广度优先搜索检查VDD/GND短路、电源可达性与悬空地；L4为电力电子物理不变量，核验开尔文源极独立性、门极驱动串联电阻、隔离域地隔离以及高频母线去耦电容覆盖；L1b为引脚角色相容性，检查同网络内相连管脚在角色本体下的配对合法性；L2为子电路连接模板，验证芯片去耦电容与上拉电阻配置；L3为拓扑签名匹配，利用VF2图同构算法比对半桥、同步Buck、三相逆变器等经典拓扑骨架。设 $\ell^\star$ 为候选代码失败的最高优先级层，若所有层均通过则 $\mathcal{V}(c) = 1$；否则通过层级基准奖励 $r_{\text{base}}^{(\ell)}$ 与该层错误数量 $|E_{\ell^\star}|$ 进行线性插值：

$$\mathcal{V}(c) = r_{\text{base}}^{(\ell^\star)} + \left(r_{\text{base}}^{(\ell^\star+1)} - r_{\text{base}}^{(\ell^\star)}\right) \cdot \left(1 - \min\left(\frac{|E_{\ell^\star}|}{E_{\max}^{(\ell^\star)}}, 1\right)\right) \in [0, 1]$$

该势能设计确保任何更高优先级层的修复都会严格带来奖励的单调递增，同时将错误精确定位到具体的芯片管脚与违规谓词，直接生成自然语言诊断注入提示词。

**3. 基于汤普森采样的动作获取多臂老虎机精炼：平衡推理时探索与利用并自适应调节采样温度**  
在多轮生成修复中，贪心策略极易被初始低质量代码的局部极小值锁定，而独立随机重试则完全浪费了历史候选的结构信息。框架将迭代精炼过程形式化为动作集动态扩张的动作获取型多臂老虎机（每一步增加一个新生成的候选臂）。为充分利用连续验证奖励，算法扩展了Beta-Bernoulli共轭结构：为带有父代奖励 $r_a$ 的新注册臂赋予注入先验强度的Beta分布 $\alpha_a^{\text{prior}} = s + C \cdot r_a$ 与 $\beta_a^{\text{prior}} = s + C \cdot (1 - r_a)$（固定 $s=1, C=5$），使高分候选在新臂生成时即获得乐观初始化；在观测到连续奖励 $r_t \in [0, 1]$ 后，执行分数更新：

$$\alpha_{a^\star} \leftarrow \alpha_{a^\star} + r_t, \quad \beta_{a^\star} \leftarrow \beta_{a^\star} + (1 - r_t)$$

在动作选择阶段，算法从各臂后验采样 $\tilde{\theta}_i \sim \text{Beta}(\alpha_i, \beta_i)$ 并选取最高值进行精炼。此外，模型引入自适应解码温度调度 $\tau_t = \text{clamp}(\tau_{\text{base}} \cdot \gamma(\text{type}_t, r_{a^\star}), 0.1, 1.0)$：遇到语法错误时采取低扰动局部微调（$\gamma=0.6$）；遇到高分拓扑局部错误时执行谨慎利用（$r \geq 0.5 \implies \gamma=0.8$）；而遇到代码提取失败或深层拓扑死锁时大幅提升探索温度（$\gamma=1.4 \sim 1.6$），促使模型跳出陷入的错误拓扑分支。

### 损失函数 / 训练策略
PCBSchemaGen为完全免训练（Training-Free）的推理时搜索优化系统，不涉及任何底层语言模型的参数权重更新。系统优化目标为在总计 $T$ 次LLM调用预算下最小化累计贝叶斯遗憾：

$$\pi^\star = \arg\max_\pi \mathbb{E}_{c_t \sim \pi}\left[\sum_{t=1}^T \mathcal{V}(c_t)\right], \quad \mathcal{R}_T(\pi) = \mathbb{E}\left[\sum_{t=1}^T \bigl(\mathcal{V}^\star - \mathcal{V}(c_t)\bigr)\right]$$

在理论性质上，基于连续奖励与动作获取的汤普森采样保证了期望贝叶斯遗憾上界为 $\mathbb{E}[\mathcal{R}_T] = \tilde{\mathcal{O}}(\sqrt{K_T T})$。在评测中，基准推理预算设为 $T=4$（1次初始代码提议生成 + 最多3次验证器引导的精炼交互），每次评估运行 $n=15$ 条独立轨迹。所有生成的SKiDL代码均在隔离的tmpfs轻量子进程沙箱中运行，施加60秒超时上限与4GB内存配额，完全断开网络访问以防止不可信代码执行风险。

## 实验关键数据

### 主实验
评估在两个全新构建的基准测试集上展开：**PCBBench**（专家手工构建的62项任务，覆盖22个统一电路领域、41种商业IC，分为17个Easy、28个Medium与17个Hard任务）与**Open-Schematics-Eval**（OSE，从开源真实硬件原理图提取的165项任务，包含439种独立商业IC，分为40个Easy、48个Medium与77个Hard任务，验证器代码与提示词在评测前完全冻结，构成零样本外源泛化测试）。横向对比涵盖11种主流大模型，基线方法为在相同Gemma-4-31B骨干上的Circuitron。

下表展示了 $T=4$ 预算、每任务 $n=15$ 次采样的主要性能（单元格展示Pass@1 / Pass@5，百分比%）：

| 测试集 / 难度 | Circuitron (Gemma-4) | InternLM3-8B | DeepSeek-V3.2 | Gemma-4-31B (本文) | Gemini-3.1 Pro | GPT-5.4 |
|---|---|---|---|---|---|---|
| **PCBBench (62任务)** | | | | | | |
| Easy (17) | 53.3 / 99.3 | 27.1 / 66.0 | 97.6 / 100.0 | **98.0** / 100.0 | 96.9 / 100.0 | 95.3 / 98.4 |
| Medium (28) | 54.2 / 99.3 | 11.7 / 32.6 | 88.8 / 98.4 | 91.9 / 97.6 | 98.8 / 100.0 | **98.6** / 100.0 |
| Hard (17) | 10.2 / 57.1 | 0.0 / 0.0 | 53.7 / 90.1 | 47.1 / 80.0 | 84.3 / 97.5 | **85.1** / 99.0 |
| **Overall (全部)** | 41.9 / 95.8 | 12.7 / 32.8 | 81.6 / 96.6 | 81.3 / 93.4 | **94.3** / 99.3 | 94.0 / 99.3 |
| **Open-Schematics-Eval (165任务)** | | | | | | |
| Easy (40) | 48.2 / 98.1 | 8.3 / 23.0 | 76.2 / 94.2 | 86.8 / 94.5 | — | **87.8** / 96.3 |
| Medium (48) | 26.0 / 84.6 | 0.8 / 4.0 | 43.5 / 70.4 | 66.1 / 82.7 | — | **86.0** / 97.7 |
| Hard (77) | 3.2 / 8.3 | 0.1 / 0.4 | 30.3 / 58.9 | 63.4 / 83.9 | — | **70.7** / 86.0 |
| **Overall (全部)** | 20.7 / 48.4 | 2.3 / 6.9 | 45.3 / 70.8 | 69.8 / 86.1 | — | **79.3** / 91.9 |

### 消融实验
消融实验以开源模型Gemma-4-31B为基准，分别考察奖励形式、知识图谱类型、反馈粒度以及多臂老虎机搜索策略对性能的量化影响。

| 评估维度 / 配置 | Easy Pass@1 | Medium Pass@1 | Hard Pass@1 | Overall Pass@1 | 差距 ($\Delta$) |
|---|---|---|---|---|---|
| **精炼搜索策略消融 (PCBBench)** | | | | | |
| S0: 无精炼随机采样 (Pass@4 i.i.d.) | 91.0 | 74.8 | 6.7 | 60.54 | -20.75 |
| S1: $\epsilon$-贪心策略 ($\epsilon=0.2$) | 94.9 | 84.0 | 41.2 | 75.27 | -6.02 |
| S2: 传统二值汤普森采样 (REx风格) | 97.6 | 84.8 | 40.4 | 76.13 | -5.16 |
| S3: UCB1 上置信界策略 | 98.4 | 87.4 | 40.4 | 77.50 | -3.79 |
| S4: 均值贪心策略 (Greedy) | 96.9 | 87.4 | 45.1 | 78.40 | -2.89 |
| **PCBSchemaGen (分数Beta更新+奖励先验)** | **98.0** | **91.9** | **47.1** | **81.29** | **基准** |
| **关键模块消融 (PCBBench)** | | | | | |
| 奖励信号: 离散二值奖励 $\{0, 1\}$ | 97.3 | 86.7 | 39.0 | 72.7 | -5.3 |
| 奖励信号: 连续过程奖励 $[0, 1]$ (本文) | 100.0 | 90.0 | 48.6 | 78.0 | 基准 |
| 知识图谱: 无知识图谱 (None) | 43.5 | 31.7 | 2.0 | 26.8 | -54.5 |
| 知识图谱: 仅器件列表 (Component-only) | 95.3 | 92.1 | 36.1 | 77.6 | -3.7 |
| 知识图谱: 模式引导本体与谓词 (本文) | 98.0 | 91.9 | 47.1 | 81.3 | 基准 |
| 反馈粒度: 无结构化反馈 (仅二值通过/失败) | 83.9 | 69.8 | 11.8 | 57.7 | -23.6 |
| 反馈粒度: 类别级弱反馈 | 85.5 | 73.8 | 13.3 | 60.4 | -20.9 |
| 反馈粒度: 引脚级精准错误定位 (本文) | 98.0 | 91.9 | 47.1 | 81.3 | 基准 |

### 关键发现
- **精炼闭环是首要性能驱动力，算法选择带来二次增益**：对比无精炼直接采样的基线（60.54%），引入验证精炼闭环直接带来超过20个百分点的跃升（提升至78.4%~81.3%）；在闭环内，带有连续奖励感知Beta先验的汤普森采样进一步超越均值贪心算法2.89个百分点，并在最具挑战性的Hard任务上取得47.1%的最佳通过率，有效防范了贪心策略陷入结构性拓扑死锁。
- **模式知识图谱与引脚级错误定位是复杂系统的生命线**：去掉知识图谱会导致Hard任务通过率从47.1%雪崩至2.0%（整体下降54.5个百分点）；同时，若将引脚级错误信息退化为模糊的类别反馈或二值通过/失败，Hard任务通过率直接腰斩至11%~13%，表明大模型在复杂电路修复中极度依赖具体引脚名称与物理约束违背的精确因果归因。
- **验证器具有极高工业专家一致性与可靠泛化力**：在300个生成样本的双盲专家抽样测试中，五层确定性验证器与资深PCB硬件专家判定取得了高达 $\kappa = 0.91$ 的Cohen一致性系数（F1达到95.2%）。更重要的是，在完全未经微调、包含439种未知芯片的Open-Schematics-Eval测试集上，系统无须修改任何验证器代码即可无缝迁移，GPT-5.4在Hard任务上达到70.7%的成功率。

## 亮点与洞察
- **将无参考代码生成解构为确定性过程奖励与物理不变量约束**：在无法运行单元测试的工程领域，论文巧妙避开了昂贵且脆弱的黑盒神经网络PRM，转而将行业公认的电气法则、引脚角色相容性与拓扑同构映射为五层层次化势能奖励，使大模型能在无标定答案的情况下获得密集而可靠的学习信号。
- **软硬件协同的闭环制造落盘验证**：研究不仅停留在代码编译层面，还将该系统完整应用于一台5000W AC-DC工业变换器的端到端设计，生成的SKiDL代码成功导入KiCad，经过物理布局布线与DRC审查后送交PCB打样贴片，最终物理实物板卡一次性上电成功并符合性能指标。
- **动作获取老虎机框架向复杂工程生成任务的通用可迁移性**：带父代奖励先验的Beta更新与依据错误层级自适应调整解码温度的设计，为通用受约束代码合成（如CAD参数化建模、建筑设计规范检查、Verilog时序约束满足）提供了高度可复用的推理时演进模板。

## 局限与展望
- **功能性模拟仿真与高频物理效应的缺失**：作者指出当前五层验证器仅保证原理图层面的结构、封装互连与电气规则正确性，尚未接入SPICE进行闭环瞬态工作波形校验，亦无法评估电磁兼容（EMC/EMI）、高频信号完整性与板级热分布。
- **模型参数容量门槛效应**：在参数量小于8B的模型（如InternLM3-8B）上，精炼循环的提升幅度急剧收窄，说明该推理时框架依赖底层LLM具备基本的语法遵循与因果推断能力，无法完全代偿基础模型的生成能力缺陷。
- **元器件库与复杂引脚本体的扩展成本**：当前32类引脚角色与4种谓词模板主要针对数模混合与功率电子系统，面对射频微波（RF）、超高速SerDes总线或片上复杂SoC时，仍需工程人员进一步扩充领域本体与形式化模板。

## 相关工作与启发
- **vs Circuitron**: Circuitron采用两阶段Planner-Codegen静态提示生成机制，缺乏闭环验证与反馈。PCBSchemaGen引入了5层确定性验证器与汤普森采样迭代修复，在相同Gemma-4-31B骨干下将PCBBench的Pass@1从41.9%大幅拉升至81.3%，尤其在Hard任务上实现从10.2%到47.1%的质的突破。
- **vs AnalogCoder / AutoCircuit-RL**: 模拟电路方向的代表工作通常局限于理想化的MOSFET/运放小规模网络，严重依赖SPICE仿真方程求解。PCBSchemaGen直接面向具有异构封装与几十个管脚的真实商业IC芯片，通过模式知识图谱与SKiDL代码合成填补了板级原理图生成的行业空白。
- **vs REx / UnitCoder**: 通用代码精炼方法依赖离散的单元测试通过率或单轮二值反馈，且采用均匀无信息先验。PCBSchemaGen利用连续奖励构建奖励感知Beta先验，结合引脚级精细化局部错误定位，显著加速了受限离散空间中的高效搜索。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出结合模式知识图谱、分层连续过程奖励与动作获取多臂老虎机的免训练PCB原理图代码合成框架。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖11种主流大模型、227个真实商业芯片任务，包含严谨消融、双盲专家一致性审计以及5000W变换器物理打样闭环。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严密清晰，问题陈述切中工程痛点，理论建模与实证分析高度自洽。
- 价值: ⭐⭐⭐⭐⭐ 为缺乏单元测试的复杂工程领域大模型生成提供了极具说服力的推理时范式，开源代码与基准具有很高的学术与实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] ReLoop: Structured Modeling and Behavioral Verification for Reliable LLM-Based Optimization](reloop_structured_modeling_and_behavioral_verification_for_reliable_llm-based_op.md)
- [\[NeurIPS 2026\] MemReward: Graph-Based Experience Memory for LLM Reward Prediction with Limited Labels](https://papernotes.org/NeurIPS2026/llm_nlp/memreward_graph_based_experience_memory_for_llm_reward_prediction_with_limi/)
- [\[ICLR 2026\] Rethinking Code Similarity for Automated Algorithm Design with LLMs](../../ICLR2026/llm_nlp/rethinking_code_similarity_for_automated_algorithm_design_with_llms.md)
- [\[NeurIPS 2026\] Rethinking Structured Generation: Can Graph-Based Reasoning Resolve Ambiguity?](https://papernotes.org/NeurIPS2026/llm_nlp/rethinking_structured_generation_can_graph-based_reasoning_resolve_ambiguity/)
- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
