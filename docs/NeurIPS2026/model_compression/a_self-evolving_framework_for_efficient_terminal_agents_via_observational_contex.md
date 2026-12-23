---
title: >-
  [论文解读] A Self-Evolving Framework for Efficient Terminal Agents via Observational Context Compression
description: >-
  [NeurIPS 2026][模型压缩][终端智能体] TACO 提出了首个面向终端 CLI Agent 的自进化观测上下文压缩框架，通过任务内隐式反馈与跨任务全局规则池的自监督演进，在不依赖人工规则或模型微调的前提下，过滤冗余终端输出并精准保留任务关键证据，在 6 个基准上显著降低 12%–27% 的 Token 消耗并提升决策准确率。
tags:
  - "NeurIPS 2026"
  - "模型压缩"
  - "终端智能体"
  - "上下文压缩"
  - "自进化规则"
  - "测试期适应"
  - "无监督学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/model_compression/a_self-evolving_framework_for_efficient_terminal_agents_via_observational_contex/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/model_compression/a_self-evolving_framework_for_efficient_terminal_agents_via_observational_contex/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Self-Evolving Framework for Efficient Terminal Agents via Observational Context Compression

**会议**: NeurIPS 2026  
**arXiv**: [2604.19572](https://arxiv.org/abs/2604.19572)  
**OpenReview**: [https://openreview.net/forum?id=MMhankfnpV](https://openreview.net/forum?id=MMhankfnpV)  
**代码**: [https://github.com/multimodal-art-projection/TACO.git](https://github.com/multimodal-art-projection/TACO.git)  
**领域**: 模型压缩  
**关键词**: 终端智能体、上下文压缩、自进化规则、测试期适应、无监督学习  
**网页版**: [https://papernotes.org/NeurIPS2026/model_compression/a_self-evolving_framework_for_efficient_terminal_agents_via_observational_contex/](https://papernotes.org/NeurIPS2026/model_compression/a_self-evolving_framework_for_efficient_terminal_agents_via_observational_contex/)  

## 一句话总结
TACO 提出了首个面向终端 CLI Agent 的自进化观测上下文压缩框架，通过任务内隐式反馈与跨任务全局规则池的自监督演进，在不依赖人工规则或模型微调的前提下，过滤冗余终端输出并精准保留任务关键证据，在 6 个基准上显著降低 12%–27% 的 Token 消耗并提升决策准确率。

## 研究背景与动机
随着大语言模型智能体从单轮代码生成转向长程软件工程与命令行交互任务，Agent 需要通过连续执行 Shell 命令、观察终端返回结果并据此调整后续决策。在诸如软件仓库调试、复杂系统编译、测试与环境配置等长周期任务中，终端返回的执行轨迹具有极其特殊的性质：信息密度极度不均，大量机械重复的构建日志、包安装进度条与冗长测试输出中，往往稀疏却关键地夹杂着不可或缺的精确字符串证据，例如特定错误报错信息、深层文件路径、失败测试用例名以及编译构建参数。

现有的长上下文管理方案在处理终端观测时面临严峻的两难困境。通用的 LLM 抽象式摘要往往会改写、泛化或意外遗漏关键的专有名词与精确路径，使后续决策严重脱节；而基于静态启发式规则或人工编写正则表达式的修剪方法则极度脆弱，无法泛化到跨命令、跨语言、跨仓库的异构终端环境中，且需要高昂的人工维护成本；诸如 SWE-Pruner 等基于微调的压缩模型又高度受限于特定下游任务分布与额外训练数据的开销。更关键的是，若对终端轨迹直接截断或过度压缩，会直接破坏 Agent 的任务执行逻辑。

面对终端输出冗余与关键证据稀疏并存的核心矛盾，本文的切入角度是：终端输出的冗余模式在不同命令与任务之间具有高度复用性，但压缩行为本身必须兼顾安全性与上下文自适应性。**核心 idea：将终端观测压缩构建为无监督、即插即用的自进化规则学习框架，利用任务内的隐式反馈在线抑制过激压缩，并通过全局规则池沉淀高可靠且泛化性强的结构化过滤规则，在零微调、无外部监督标签的前提下实现精准保留证据的高效上下文压缩。**

## 方法详解

### 整体框架
TACO 作为即插即用的观测过滤适配器无缝接入主流终端 Agent 框架。在环境交互的每一步，当主机 Agent 执行命令并接收到原始终端观测输出时，TACO 首先进行敏感度判断，对于包含显式异常报错的严重信息直接原样透传；对于常规输出，则根据当前任务维护的活动规则集合执行保守的结构化过滤，生成压缩后的紧凑观测注入 Agent 历史。在整个任务执行与跨任务求解过程中，TACO 依托任务内进化与跨任务全局演进两大闭环，实现压缩规则的自主沉淀与动态校准。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["环境原始观测 Ot 与命令 Ct"] --> B{"观测分类判别<br/>是否包含 Critical 报错"}
    B -->|是：关键异常信息| C["原样透传 Ot 保留全部证据"]
    B -->|否：普通输出| D["结构化保守规则执行器<br/>应用任务活动规则集 Rt"]
    D --> E["压缩观测 O~t 注入 Agent 上下文"]
    E --> F["任务内规则集演进 (ITRSE)<br/>隐式过压缩反馈驱动在线修复"]
    F --> G["跨任务全局规则池演进 (GRPE)<br/>置信度与频次动态打分更新"]
    G --> H["任务级自适应规则检索与泛化<br/>Top-k 排序与 LLM 场景定制化"]
    H --> D
```

### 关键设计

**1. 结构化保守规则执行器与安全透传机制：杜绝关键执行信号误删**

终端交互的核心风险在于压缩操作破坏关键上下文。TACO 定义了一套结构化的规则模式，每条规则严格包含命令触发正则、保留模式列表、剔除模式列表、首尾保守保留行数以及摘要说明头。在每一步交互中，TACO 首先对原始观测 $O_t$ 执行临界信号判定：若输出中包含语法错误、异常回溯等关键执行信号，则直接标记为 Critical 并完全跳过压缩；若属于非临界常规输出，则交由规则执行算子 $F_{R_t}$ 进行处理：

$$
\tilde{O}_{t} = \begin{cases} O_{t}, & \text{若 } O_{t} \text{ 属于 Critical 报错}, \\ F_{R_t}(O_{t} \mid C_{t}), & \text{其他情况}. \end{cases}
$$

执行算子在过滤时优先强制保留匹配到保留模式的代码行，并保留头部与尾部窗口，仅剔除明确命中噪声模式的中间行。这种基于确定性规则执行器的保守过滤机制，将自进化的搜索空间严格限定在安全、结构化的文本变换范畴内，从根源上消除了大模型抽象摘要所带来的幻觉改写与信息丢失风险。

**2. 任务内规则集演进 (ITRSE)：基于智能体行为隐式反馈的在线修复**

面对终端未见命令或动态异常，静态规则库必然存在覆盖不足或剪裁过激的情况。TACO 在单个任务内部引入闭环动态演进机制。当执行命令产生长文本观测却未命中当前活动规则集 $R_t$ 中的任何规则时，TACO 判定为未覆盖输出，调用轻量 LLM 结合当前命令模式与观测样本自主生成新规则并即时并入 $R_t$。

更关键的是对过压缩的自适应修正。TACO 监控智能体消费压缩观测 $\tilde{O}_t$ 之后的后续行为，将智能体显式请求完整输出、抱怨信息缺失或重复执行完全相同的命令等行为，解析为隐式“过压缩抱怨”信号。一旦触发抱怨，TACO 立即溯源刚刚生效的压缩规则，将其任务内置信度置零并在后续交互步骤中冻结禁用，同时促使 LLM 生成更加保守的修复版本，动态补齐误删模式，确保智能体长程推理免遭信息截断破坏。

**3. 跨任务全局规则池演进 (GRPE)：多轮无监督规则沉淀与自稳收敛**

为了让单个任务探索出的优质压缩经验在异构工作流间沉淀复用，TACO 在系统全局维护共享规则池 $R_g$。当一个任务执行结束，TACO 收集各规则的任务内成功应用次数 $\Delta n_r$ 及最终任务置信度 $c_r^t$。唯有当规则成功应用且未遭遇智能体抱怨（即 $\Delta n_r \geq 1$ 且 $c_r^t \geq \tau$）时，才被允许写回或更新全局规则池。全局规则池对每条规则赋予综合排序分：

$$
R_{gs}(r) = c_r^g \cdot (n_r + 1)
$$

其中 $c_r^g$ 代表跨任务累积全局置信度，$n_r$ 为历史成功应用总频次。凡遭遇抱怨的规则其全局置信度被指数衰减，而高频可靠的规则获得更高权重。当新任务启动时，系统根据排序分检索引导候选集，并交由 LLM 结合当前任务描述进行场景定制化激活。

整个演进过程完全无需依赖测试集标签或环境真实奖励信号。TACO 采用基于顶层规则稳定度的无监督指标 Retention 判定算法收敛性，定义第 $i$ 轮迭代与前一轮在 Top-$K$ 核心规则集合上的重合占比：

$$
\mathrm{Retention}^{(i)}_{K} = \frac{\left|\mathrm{TopK}\left(R_g^{(i-1)}\right) \cap \mathrm{TopK}\left(R_g^{(i)}\right)\right|}{K} \times 100\%
$$

当核心规则池在多轮演进下的留存率趋于稳定时，演化自然终止，得到的通用规则池可直接冻结并永久零成本复用。

### 损失函数 / 训练策略
TACO 是一种完全无监督、免微调、免奖励标签的测试期自适应推理时优化框架。整个流程不修改底层基础模型的权重参数，亦不需要任务的真值 Patch、代码正确性判断或单元测试通过信号。演进的停止判定完全取决于 Retention 准则（默认 $K=30$），在并行批次大小 $N=4$ 的调度下，全局规则池通常在数轮迭代内平稳收敛。此外，生成、微调规则所消耗的额外轻量辅助 LLM Token 占端到端总消耗的比重平均仅约 1%，极低的管理开销即可换取大幅度的上下文净节省。

## 实验关键数据

### 主实验
论文在涵盖异构终端与代码环境的六大基准上展开了系统性评测，包括复杂命令行基准 TerminalBench (TB 1.0, TB 2.0)、真实仓库软件工程修复 SWE-Bench Lite、多语言工程构建 CompileBench、真实开发测试 DevEval 以及 Rust 转译测试 CRUST-Bench，基线模型采用 MiniMax-M2.5 与 Terminus-2 架构。

| 基准数据集 | 准确率 (%) 基线 | 准确率 (%) TACO | 准确率变动 | 总 Token (M) 基线 | 总 Token (M) TACO | Token 节省比例 |
|---|---|---|---|---|---|---|
| SWE-Bench-Lite | 56.30 | 57.12 | +0.82 | 307.61 | 270.53 | -12.1% |
| CompileBench | 75.00 | 75.00 | 0.00 | 14.55 | 11.41 | -21.6% |
| DevEval | 38.10 | 39.74 | +1.64 | 36.72 | 26.82 | -27.0% |
| CRUST-Bench | 47.00 | 48.05 | +1.05 | 163.53 | 134.97 | -17.5% |
| TerminalBench 1.0 | 42.30 | 45.25 | +2.95 | 29.74 | 23.43 | -21.2% |
| TerminalBench 2.0 | 42.80 | 44.16 | +1.36 | 113.74 | 110.63 | -2.7% |

在 TerminalBench 2.0 上对不同规模大模型（Qwen3-Coder-480B、DeepSeek-V3.2 等）的端到端交互步数与 Token 效率进行了深度统计：

| 评估模型 | 基线准确率 (%) | TACO 准确率 (%) | 准确率增益 | 基线单步Token | TACO 单步Token | 单步Token降幅 |
|---|---|---|---|---|---|---|
| Qwen3-Coder-480B | 23.3 | 25.8 | +2.5 | 21,718 | 19,965 | -8.1% |
| DeepSeek-V3.2 | 40.6 | 42.7 | +2.1 | 35,038 | 30,939 | -11.7% |
| MiniMax-M2.5 | 42.8 | 44.1 | +1.3 | 28,631 | 28,559 | -0.3% |
| Qwen3-32B | 3.9 | 7.4 | +3.5 | 8,472 | 8,735 | +3.1% (步数翻倍) |
| Qwen3-14B | 4.0 | 6.1 | +2.1 | 9,663 | 9,393 | -2.8% |
| Qwen3-8B | 1.4 | 3.6 | +2.2 | 9,579 | 9,583 | +0.04% |

### 消融实验
为验证任务内规则演化 (ITRSE) 与跨任务全局规则池 (GRPE) 各自的贡献，论文在 TB 2.0 上基于 DeepSeek-V3.2 开展了系统性消融。同时，在 TB 2.0 (Qwen3-Coder-480B) 上对比了静态人工规则、一次性 LLM 生成规则与全文本摘要基线。

| 消融配置 | 准确率 (%) | 总 Token 消耗 (M) | 说明 |
|---|---|---|---|
| Full TACO | 42.7% | 81.45 | 完整自进化体系 |
| w/o GRPE (无全局规则池) | 40.4% | 81.57 | 仅限单任务内孤立进化，缺乏跨任务通用知识沉淀 |
| w/o ITRSE (无任务内演进) | 38.9% | 69.02 | 静态固定规则池，无法自适应应对意外缺失或新输出 |
| 原始 Terminus-2 Baseline | 40.6% | 99.60 | 不使用任何压缩 |

对比静态压缩方案时，200 条专家精调规则 (+HQ Rule) 达到 24.3% 准确率（压缩 17.9%），直接 LLM 摘要 (+LLM Sum.) 虽砍掉 21.3% Token 但准确率跌落至 20.3%，静态 LLM 规则仅 19.71%，而 TACO 取得了最佳的 25.9% 准确率与 10.78% 的有效 Token 节省。

### 关键发现
- **去冗余能够直接释放智能体推理潜力**：在长程任务中，单纯减少冗余上下文（如去除安装日志中间 150 行无意义的进度与解压字符）使得关键的报错和编译参数在注意力中更为凸显，从而在零训练的情况下使高阶模型的绝对任务准确率普遍提升 1%–4%。
- **小模型行为范式发生良性逆转**：对于低于 40B 的轻量开源模型，原基线往往因为早期上下文被冗余淹没而迅速陷入幻觉并提前终止失败（平均步数极短）；TACO 保证了核心线索不丢失，使小模型的平均有效探索步数由 15.7 步延长至 19.6 步甚至更多，从原本的过早崩溃中“挽救”了大量长尾任务。
- **全局沉淀与在线反馈缺一不可**：消融实验揭示，剥离全局规则池会导致单任务经验无法复用，模型表现停滞；而剥离任务内动态调整机制则会因缺乏过压缩修复通道，直接使准确率跌破无压缩基准（从 40.6% 降至 38.9%），证明了动态安全带的不可替代性。

## 亮点与洞察
- **将压缩规则作为可演进的程序化符号知识**：TACO 摒弃了黑盒神经网络压缩器或不可解释的文本摘要，采用可读、可编辑、可迁移的正则表达式模式作为演变载体，既具备规则匹配的高速确定性，又具备大模型生成的灵活泛化性。
- **基于无监督隐式反馈的安全纠错闭环**：巧妙地将智能体自身的异常重复交互行为（如 `need_full_output` 抱怨、重复执行相同探测命令）作为环境负反馈，在无须真实答案标签的前提下完成了压缩策略的自监督校准。
- **高可迁移性的即时冻结部署**：虽然冷启动阶段需要多轮演化以实现规则收敛，但一旦在训练集或样板任务上稳定，其产出的 Global Rule Pool 可直接固化为轻量配置文件离线部署，为未来同类终端环境提供持久的零推理开销上下文加速。

## 局限与展望
- **依赖底层 Agent 具备可观测的行为反应**：任务内反馈机制高度依赖于模型是否会发出显式的抱怨或展现出重复探测行为，若弱小模型在关键信息丢失后并未尝试重复获取而是直接产生不可逆幻觉，TACO 将难以捕捉该错误压缩信号。
- **无法增强基础模型的本体推理边界**：TACO 本质上属于观测上下文层面的信噪比优化器，只能帮助 Agent 更好地利用其上下文窗口内的既有信息，对于模型由于专业知识匮乏或逻辑推理能力不足而导致的固有失败无能为力。
- **向复杂多模态与 GUI 交互场景的拓展可能**：未来的研究可进一步探索该无监督自进化范式在图形界面（GUI Agent）执行轨迹、视听多模态操作环境以及大规模分布式集群日志压缩中的适应性。

## 相关工作与启发
- **vs LLMLingua / SWE-Pruner**: 通用提示词压缩技术（如 LLMLingua）侧重于基于信息熵或注意力评分进行 Token 级硬修剪，极易切碎精密的代码路径与行号；代码领域的 SWE-Pruner 依赖监督微调模型，而 TACO 完全免训练、即插即用，且聚焦于动态交互轨迹中的环境执行输出。
- **vs ACON / AgentFold 等上下文记忆管理**: 现有智能体记忆管理框架主要在历史观测已经沉淀进长上下文之后进行事后摘要或滑动窗口截断，而 TACO 守在环境与模型交互的最前沿入口，从观测产生的源头进行结构化降噪，二者在工程上互为补充。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将终端上下文压缩形式化为无监督、免奖励、自演化的结构化规则学习范式，设计新颖且极其优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖从 8B 到万亿参数的主流开源与闭源模型，在 6 个极具说服力的异构基准上进行了端到端真实测试与消融。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严谨、叙事清晰，图表与附录中的案例分析、提示词构造极为详实。
- 价值: ⭐⭐⭐⭐⭐ 具有极高工程实用价值与落地前景，直接降低终端智能体 12%–27% 的 Token 成本并提升胜率。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Co-Evolving Policy Distillation](co_evolving_policy_distillation.md)
- [\[NeurIPS 2026\] GeneZip: Region-Aware Compression for Long-Context DNA Modeling](https://papernotes.org/NeurIPS2026/model_compression/genezip_region_aware_compression_for_long_context_dna_modeling/)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] Progress-Aware Distillation for Mitigating Stagnation in Small Language Model Agents](https://papernotes.org/NeurIPS2026/model_compression/progress-aware_distillation_for_mitigating_stagnation_in_small_language_model_ag/)
- [\[ICLR 2026\] CAR-LoRA: Training Compression-Aware and Robust LoRA Adapters for Evolving LLMs](../../ICLR2026/model_compression/car-lora_training_compression-aware_and_robust_lora_adapters_for_evolving_llms.md)

</div>

<!-- RELATED:END -->
