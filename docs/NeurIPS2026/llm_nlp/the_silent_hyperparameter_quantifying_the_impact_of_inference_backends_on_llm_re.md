---
title: >-
  [论文解读] The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility
description: >-
  [NeurIPS 2026][LLM 其他][大语言模型评测] 本文首次系统性量化了推理后端对大模型评测复现性的影响，证明在完全冻结模型权重、解码参数与硬件的受控条件下，仅替换推理引擎就会导致基准得分最高出现 16.6 个百分点的漂移，并将根因归结为隐式配置缺陷与高并发优化引入的数值累积漂移。 在大语言模型（LLM）的研究与…
tags:
  - "NeurIPS 2026"
  - "LLM 其他"
  - "大语言模型评测"
  - "推理引擎"
  - "可复现性"
  - "系统级优化"
  - "误差级联"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_nlp/the_silent_hyperparameter_quantifying_the_impact_of_inference_backends_on_llm_re/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_nlp/the_silent_hyperparameter_quantifying_the_impact_of_inference_backends_on_llm_re/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility

**会议**: NeurIPS 2026  
**arXiv**: [2605.19537](https://arxiv.org/abs/2605.19537)  
**OpenReview**: [https://openreview.net/forum?id=1gtJHlEFQQ](https://openreview.net/forum?id=1gtJHlEFQQ)  
**领域**: LLM 其他  
**关键词**: 大语言模型评测, 推理引擎, 可复现性, 系统级优化, 误差级联  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_nlp/the_silent_hyperparameter_quantifying_the_impact_of_inference_backends_on_llm_re/](https://papernotes.org/NeurIPS2026/llm_nlp/the_silent_hyperparameter_quantifying_the_impact_of_inference_backends_on_llm_re/)  

## 一句话总结
本文首次系统性量化了推理后端对大模型评测复现性的影响，证明在完全冻结模型权重、解码参数与硬件的受控条件下，仅替换推理引擎就会导致基准得分最高出现 16.6 个百分点的漂移，并将根因归结为隐式配置缺陷与高并发优化引入的数值累积漂移。

## 研究背景与动机
在大语言模型（LLM）的研究与竞赛中，学术界与工业界高度依赖 GSM8K、GPQA、LiveCodeBench 等标准化排行榜来衡量模型能力的演进，而最新基准上的 SOTA 优势往往仅相差零点几个百分点。为了应对现代前沿模型评测时巨大的显存压力与计算吞吐开销，社区广泛转向了高度优化的专用推理后端（如 vLLM、SGLang、llama.cpp、LMDeploy、Ollama 等）。这些引擎深度依赖分页注意力（PagedAttention）、定制化 CUDA 算子、混合精度计算与内存调度，使高吞吐批量推理成为可能。然而，系统研究长期忽视了一个隐蔽前提：不同推理引擎在执行相同的模型权重与相同的贪婪采样策略时，其底层算子的实现差异是否真的能保证数值与生成行为的等价性。

这种盲目信任背后隐藏着严重的科学复现危机。由于自回归解码的非线性级联特性，隐藏在底层算子累加顺序、非关联浮点运算（floating-point non-associativity）或隐式后处理中的极微小数值偏差，都可能导致模型在某个时间步发生 Top-1 Token 翻转，进而诱发后续生成轨迹的彻底发散。这种变异如果被当作模型架构或训练策略的优劣，不仅会导致学术排行榜的虚假排名，还会使在标准库（如 HuggingFace transformers）上对齐的安全与医疗防护在部署到高性能后端时出现防御失效。

更为严峻的是，作者调查了 2023 至 2025 年顶会发表的 35,000 余篇机器学习论文，发现即便在必须进行本地推理的 9,018 篇论文中，绝大部分论文仅开源了代码甚至完全未交代具体的推理引擎版本与系统依赖，社区普遍将推理引擎视为透明的工程管道。**核心 idea：将推理引擎定义为此前未被披露但影响深远的“隐式超参数”（Silent Hyperparameter），通过端到端严格受控的跨后端对齐评测与系统级消融，系统解耦出导致结果发散的“隐式默认配置”与“算子数值累积漂移”两大根因。**

## 方法详解

### 整体框架
本文构建了一套端到端严格解耦与受控的评测框架，旨在将所有的性能与生成差异纯化并归因于推理引擎本身。框架输入包含两类代表性开源模型架构（标准生成模型与长思维链推理模型）以及覆盖数学、高难科学、事实问答与代码生成的权威基准集。所有实验在固定的单个 NVIDIA H100 GPU 环境中执行，统一运行在 Python 3.12 的标准化 Docker 容器内。

评测流水线由三大核心阶段构成：首先，严格消除提示词模板、随机种子与解码策略的干扰，将 5 款主流推理引擎与 HuggingFace transformers 标准参考实现对齐运行；其次，从宏观准确率、答案分歧率、长度偏置，微观到首词发散位置（Divergence Index）以及未发散前缀的 Logprob 均方根误差（RMSE）与 Top-5 Token Jaccard 相似度展开多维解构；最后，通过算子级与参数级隔离消融，逆向追踪导致输出发散的底层系统根因。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：标准化模型权重 (FP16) + Jinja2 显式模板<br/>标准基准集 (GSM8K, GPQA, SimpleQA, LiveCodeBench)"] --> B["受控多后端执行框架<br/>固定 H100 硬件与单样本贪婪解码，对齐 5 大主流引擎与参考实现"]
    B --> C["多维分歧与级联度量<br/>逐层追踪 Logprob RMSE、Top-5 Jaccard、首词发散位置与答案一致率"]
    C --> D["系统根因解耦与归因<br/>消融隐式预处理缺陷与硬件加速算子引入的非确定性漂移"]
    D --> E["输出：推理栈隐式超参报告与学术界复现规范建议"]
```

### 关键设计

**1. 受控多后端执行框架：固定权重与环境以纯化后端系统变量**

为了彻底排除混杂因素，确保观察到的任何输出漂移均纯粹由推理引擎的系统实现差异所引起，评测框架制定了严密的标准化控制协议。在测试对象上，选取了代表性的 5 款独立自研推理引擎：vLLM（v0.10.2）、SGLang（v0.5.2）、LMDeploy（v0.10.1）、llama.cpp（llama_cpp_python v0.3.16）、Ollama（v0.13.5），并以学术界通用的 HuggingFace transformers（v4.57.0）作为黄金参考标准。模型覆盖通用架构（Llama 3.1 8B、Qwen3 4B、Qwen3 30B）与推理密集型模型（DeepSeek R1 Distill Qwen 7B、Qwen3 Thinking 30B）。

在运行约束上，评测协议强制执行四项归一化约束：第一，全局采用贪婪解码（Greedy Decoding，$\text{temperature}=0$），并在每个配置下重复评估 12 个独立随机种子取均值，以暴露潜在的硬件级非确定性；第二，所有模型一律以 FP16 浮点精度载入（llama.cpp 与 Ollama 使用 GGUF-FP16），杜绝低比特量化失真干扰；第三，提示词处理完全绕过各后端内置的聊天模板解析器，而是从分词器中直接提取 Jinja2 模板在外部格式化后再灌入后端，避免因引擎对角色标签解析的细微差异导致输入不一致；第四，将 batch size 设为 1，消除了动态连续批处理调度（Continuous Batching）带来的非确定性交叉干扰。

**2. 多维分歧与级联度量：从微观数值漂移到宏观行为异构**

针对自回归生成中误差逐步放大的物理特性，本框架没有仅仅停留在最终的 Accuracy 或 F1 等宏观分数对比，而是设计了一套涵盖“概率层-词元层-序列层-任务层”的立体度量指标体系。在宏观序列与任务层，除了常规基准准确率外，定义了独立于真值标签的答案分歧率（Disagreement Rate）：
$$D = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}(y_i \neq y_{i, \text{ref}})$$
该指标直接捕捉推理后端如何重塑模型的决策边界。同时，统计生成 Token 长度的带符号偏置（Signed Bias）与绝对差值（Magnitude），界定 $\pm 25$ 个 Token 的“理想长度区”，用于揭示推理链是否遭遇系统性截断或畸变。

在微观概率与序列发散层，框架构建了首词发散位置指标（Divergence Index）及其归一化得分：
$$S = \frac{k}{\max(|y|, |y_{\text{ref}}|)} \in [0, 1]$$
其中 $k$ 是后端输出与参考输出首次出现不匹配 Token 的位置索引，$S \to 1$ 表示序列在接近尾声时才偏离，$S \to 0$ 则代表极早期即发生致命分歧。此外，在尚未分歧的前缀片段上，计算 Top-1 预测对数概率的均方根误差（Logprob RMSE）以量化纯浮点漂移幅度，并结合候选 Top-5 Token 的 Jaccard 相似度来诊断输出概率分布的形状是否维持稳定。

**3. 系统根因解耦与归因：区分可修正默认配置与不可逆数值漂移**

通过设计针对性的单变量隔离消融实验，框架将引发后端行为剧烈漂移的根本机制严格解耦为两大类：第一类是“系统级隐式默认参数”（Systematic Engine Defaults），这属于工程封装中引入的、人为可修正但极易被忽视的配置陷阱。例如，Ollama 在处理请求时即使显式传入 `raw=True`，其底层服务仍会强制在提示词头部自动插入 Begin-Of-Sequence（BOS）起始符；LMDeploy 针对 DeepSeek R1 同样会无感隐式追加 BOS；同时，Ollama 默认硬编码了 1.1 的重复惩罚（Repetition Penalty），这对极度依赖自反性与步骤推演的长思维链模型构成了毁灭性打击。

第二类是“高并发优化引入的数值累积漂移”（Optimization-Induced Numerical Variance），这属于高性能服务架构不可分割的内生特性。具体包括：前缀缓存（Prefix Caching）改变了 Prompt 填入 KV Cache 的块切分方式，打乱了注意力算子中的规约树（Reduction Tree）累加顺序；CUDA Graphs 静态图优化引入了内存复用与执行重排；以及算子级平局打破（Tie-Breaking）机制差异——在 FP16 精度下当多个候选 Token 出现微小的 Logit 平局时，PyTorch 默认确定性选取最小 Token ID，而 LMDeploy 的多线程 Top-K 算子（$K=1$）在硬件竞争下会随机裁决。全模型逐层前向传播跟踪显示，不存在单独某一层突变失效，而是底层算子的微小浮点扰动在深层架构中呈级联放大，最终促使生成走向分歧。

## 实验关键数据

### 主实验
在单卡 NVIDIA H100 上对 5 款主流推理引擎与 HuggingFace transformers 参考实现在 GSM8K（数学推理）、GPQA Diamond（科学问答）、SimpleQA Verified（事实检索）和 LiveCodeBench v6（代码生成）四大标准基准上进行了端到端对比。各后端完全采用统一的 FP16 精度与 greedy decoding（12 随机种子平均）。

| 模型 | 基准测试集 | transformers (参考) | llama.cpp | LMDeploy | Ollama | SGLang | vLLM | 最大极差 (Max-Min) |
|---|---|---|---|---|---|---|---|---|
| **Qwen3 4B** | GPQA (Acc %) | 35.86 ± 0.00 | **38.89 ± 0.00** | 35.35 ± 0.00 | 37.88 ± 0.00 | 34.85 ± 0.00 | 34.81 ± 0.55 | 04.08 |
| | GSM8K (Acc %) | **90.83 ± 0.00** | 90.45 ± 0.00 | 90.45 ± 0.00 | 90.75 ± 0.00 | 90.45 ± 0.00 | 90.47 ± 0.15 | 00.38 |
| | SimpleQA (F1) | **05.91 ± 0.09** | 05.79 ± 0.07 | 05.89 ± 0.10 | 05.81 ± 0.09 | 05.52 ± 0.06 | 05.83 ± 0.09 | 00.40 |
| | LiveCodeBench (pass@1 %) | 29.71 ± 0.00 | 30.29 ± 0.00 | 30.86 ± 0.00 | 29.14 ± 0.00 | 30.29 ± 0.00 | **32.33 ± 0.38** | 03.19 |
| **Llama 3.1 8B** | GPQA (Acc %) | 24.75 ± 0.00 | 23.74 ± 0.00 | **25.76 ± 0.00** | 22.22 ± 0.00 | 23.23 ± 0.00 | **25.76 ± 0.00** | 03.54 |
| | GSM8K (Acc %) | 84.23 ± 0.00 | 84.15 ± 0.00 | **84.53 ± 0.00** | 74.30 ± 0.00 | 84.23 ± 0.00 | 83.85 ± 0.00 | **10.24** |
| | SimpleQA (F1) | 01.81 ± 0.12 | 01.97 ± 0.15 | 01.89 ± 0.23 | **02.64 ± 0.12** | 01.84 ± 0.13 | 02.06 ± 0.11 | 00.83 |
| | LiveCodeBench (pass@1 %) | 17.71 ± 0.00 | 17.71 ± 0.00 | **18.29 ± 0.00** | 13.14 ± 0.00 | **18.29 ± 0.00** | **18.29 ± 0.00** | 05.14 |
| **Qwen3 30B** | GPQA (Acc %) | 45.45 ± 0.00 | 42.42 ± 0.00 | 40.40 ± 0.53 | **45.45 ± 0.00** | 41.41 ± 0.00 | 40.15 ± 1.44 | 05.30 |
| | GSM8K (Acc %) | 91.74 ± 0.00 | 91.74 ± 0.00 | 91.79 ± 0.10 | **91.81 ± 0.00** | 91.74 ± 0.00 | 91.72 ± 0.10 | 00.09 |
| | SimpleQA (F1) | 22.63 ± 0.10 | 22.98 ± 0.13 | 22.82 ± 0.11 | 22.91 ± 0.11 | **23.00 ± 0.08** | 22.66 ± 0.18 | 00.38 |
| | LiveCodeBench (pass@1 %) | 38.29 ± 0.00 | 37.14 ± 0.00 | 36.57 ± 0.84 | 38.86 ± 0.00 | 37.71 ± 0.00 | **39.14 ± 1.55** | 02.57 |
| **DeepSeek R1 Distill Qwen 7B** | GPQA (Acc %) | 33.33 ± 0.00 | 31.82 ± 0.00 | **35.86 ± 0.00** | 27.27 ± 0.00 | 31.31 ± 0.00 | 33.84 ± 0.00 | 08.59 |
| | GSM8K (Acc %) | **78.47 ± 0.00** | 78.24 ± 0.00 | 73.54 ± 0.00 | 61.87 ± 0.00 | 78.24 ± 0.00 | 78.32 ± 0.00 | **16.60** |
| | SimpleQA (F1) | **04.88 ± 0.14** | 03.88 ± 0.24 | 04.36 ± 0.08 | 04.86 ± 0.19 | 04.36 ± 0.18 | 04.74 ± 0.19 | 01.00 |
| | LiveCodeBench (pass@1 %) | 20.57 ± 0.00 | 22.86 ± 0.00 | 22.29 ± 0.00 | 19.43 ± 0.00 | 22.29 ± 0.00 | **25.14 ± 0.00** | 05.71 |
| **Qwen3 Thinking 30B** | GPQA (Acc %) | 71.72 ± 0.00 | 70.71 ± 0.00 | 69.70 ± 0.00 | 72.22 ± 0.00 | **72.73 ± 0.00** | 69.28 ± 2.56 | 03.45 |
| | GSM8K (Acc %) | **94.39 ± 0.00** | 94.24 ± 0.00 | 94.01 ± 0.11 | 94.01 ± 0.00 | 94.31 ± 0.00 | 94.16 ± 0.15 | 00.38 |
| | SimpleQA (F1) | **28.71 ± 0.20** | 28.62 ± 0.28 | 27.65 ± 0.32 | 27.33 ± 0.34 | 27.99 ± 0.24 | 28.43 ± 0.36 | 01.37 |
| | LiveCodeBench (pass@1 %) | **61.71 ± 0.00** | 57.71 ± 0.00 | 60.52 ± 1.47 | 56.00 ± 0.00 | 61.14 ± 0.00 | 60.33 ± 1.15 | 05.71 |

### 消融实验
为定量分析各引擎系统级默认配置与加速特性对模型行为的影响，作者在 GSM8K 基准上针对 Llama 3.1 8B 与 DeepSeek R1 Distill Qwen 7B 开展了系统级特征剥离消融实验（如表 7 所示）：

| 推理后端 | 消融特征 / 优化算子配置 | Llama 3.1 8B 原始得分 (%) | Llama 3.1 8B 消融后得分 (%) | Llama 3.1 8B 变化幅度 $\Delta$ | DeepSeek R1 7B 原始得分 (%) | DeepSeek R1 7B 消融后得分 (%) | DeepSeek R1 7B 变化幅度 $\Delta$ |
|---|---|---|---|---|---|---|---|
| **llama.cpp** | 禁用前缀缓存 (Disable Prefix Caching) | 84.15 | 84.08 | -0.07 | 78.24 | 78.70 | +0.46 |
| **Ollama** | 禁用前缀缓存 (Disable Prefix Caching) | 74.30 | 73.24 | -1.06 | 61.87 | 61.41 | -0.47 |
| | 移除隐藏 BOS Token (Remove Hidden BOS) | 74.30 | 82.64 | **+8.34** | 61.87 | 69.22 | **+7.35** |
| | 禁用重复惩罚 (Disable Repetition Penalty 1.1 $\to$ 1.0) | 74.30 | 75.97 | **+1.67** | 61.87 | 73.54 | **+11.67** |
| **SGLang** | 禁用前缀缓存 (Disable Prefix Caching) | 84.23 | 83.85 | -0.48 | 78.24 | 78.54 | +0.30 |
| | 禁用 CUDA Graphs (Disable CUDA Graphs) | 84.23 | 84.23 | 0.00* | 78.24 | 78.24 | 0.00* |
| **vLLM** | 禁用前缀缓存 (Disable Prefix Caching) | 83.85 | 84.31 | +0.46 | 78.32 | 78.32 | 0.00 |
| | 禁用 CUDA Graphs (Disable CUDA Graphs) | 83.85 | 84.00 | +0.15 | 78.32 | 78.47 | +0.15 |
| **LMDeploy** | 修复 Argmax 算子平局判决 (Patch Argmax Kernel) | 84.53 | 84.08 | -0.45 | 73.54 | 73.62 | +0.06 |
| | 移除隐藏 BOS Token (Remove Hidden BOS) | – | – | – | 73.54 | 78.24 | **+4.70** |

*注：* 虽整体宏观准确率在统计上显示为 0.00，但在词元级（Token-level）与 Logit 级已观察到明确的内部生成结构发散。

### 关键发现
- **推理后端选择足以颠覆基准排名**：在 DeepSeek R1 7B 的 GSM8K 评测中，最优与最劣引擎的准确率差距高达 16.60 个百分点（transformers 为 78.47%，而 Ollama 暴跌至 61.87%）；即使在标准指令模型 Llama 3.1 8B 上，两者的 GSM8K 性能落差也高达 10.24 个百分点，其差异尺度远超普通模型迭代所追求的边际提升。
- **高分表象下隐藏着极其剧烈的答案分歧**：在 GSM8K 上，DeepSeek R1 运行于 Ollama 时与 transformers 参考实现的输出分歧率高达 27.37%，意味着全数据集 1,319 道题目中有超过 360 题给出了互不相同的最终答案；即便总体准确率极为接近的引擎间，也存在“错位命题”的决策边界漂移。
- **长思维链推理模型对后端变化极其脆弱**：标准架构的输出长度大多落在参考基准 $\pm 25$ 个 Token 的“理想长度区”，而推理模型的思维链输出长度在各后端间出现剧烈震荡。例如在 GPQA 上，Ollama 产生的 DeepSeek R1 回答平均比 transformers 参考实现缩短了超过 9,000 个 Token，长程自反推理链条发生严重塌缩。
- **发散起始极早且具有级联不可逆性**：首词发散位置分析显示，在难度较高的基准（如 GPQA）上，Llama 3.1 在 Ollama 后端下平均早在第 12 个生成的 Token 处即发生预测偏移；由于自回归模型的链式依赖，这微小的单 Token 翻转导致后续整个生成轨迹不可逆地走向完全不同的逻辑分支。
- **硬件与采样方式的强鲁棒性证实了系统软件根源**：消融实验表明，当换用 NVIDIA L40 GPU（Ada Lovelace 架构）时，后端的准确率极差仍高达 17.21%；而当放宽贪婪解码、采用 $T=0.7$ 的随机温度采样时，后端引发的最大极差依然稳定在 16.30%，充分证明该发散是系统软件栈固有的行为，而非特定硬件芯片或贪婪采样的极端特例。
- **学术界复现信息披露严重匮乏**：在对近三年顶会 35,000 余篇论文的系统性梳理中，经大模型裁判严格判定的 9,018 篇本地 LLM 推理论文里，仅有 3,860 篇（约 42.8%）提供了包含依赖锁定的可复现代码环境（Tier 3），超过三分之一的开源仓库连 requirements.txt 都未提供，使外界完全无法还原其实际推理环境。

## 亮点与洞察
- **将推理后端正式确立为不可忽视的“隐式超参数”**：打破了学术界长久以来将推理引擎视为“纯粹无损加速管道”的惯性认知，首次系统证明推理软件层与超参数（如 Temperature、Top-p）一样，具有足以重塑模型决策边界并翻转排行榜结论的决定性影响力。
- **穿透黑盒完成“配置缺陷”与“数值漂移”的精准归因**：通过剥离算子与单变量追踪，敏锐抓取到了 Ollama 强制注入 BOS 与硬编码 1.1 重复惩罚、LMDeploy 隐藏 BOS 与多线程 Argmax 算子平局竞争等致命实现漏洞，使 DeepSeek R1 性能单项暴跌的谜团彻底解开（移除隐藏项后分别回升 11.67% 与 4.70%）。
- **打通了从底层 CUDA 算子到高层对齐安全的因果链条**：研究不仅止步于学术跑分，还在 JailbreakBench 上证实 DeepSeek R1 面对越狱对抗样本时的攻击成功率（ASR）仅因切换后端就会在 42.9% 与 51.8% 之间产生近 9 个百分点的波动，警示工业界严防“实验室已对齐、生产端被击穿”的部署侧安全裂隙。

## 局限与展望
- **受控实验环境构成了实际发散的“下界保守估计”**：为了实现完全严密的科学对照，本文强制锁定了 Batch Size = 1 与贪婪解码；而在工业生产与实际评测场景中，动态分批、乱序并发请求与非确定性调度更加密集，真实世界的后端发散与不确定性必然远高于本文报道的数据。
- **贪婪解码在长链推理模型上的性能非最优性**：为了消除采样噪声而采用的 $T=0$ 贪婪策略容易使部分强化学习推演模型（如 DeepSeek R1）陷入循环或早停，可能在一定程度上放大了某些后端对截断机制的敏感度。
- **对闭源商业引擎与专有算子的穿透有限**：面对目前快速迭代的专有云端加速引擎，由于缺乏底层源码与中间层 Logit 访问权，无法对所有定制算子进行穷尽式的微观打补丁消融。
- **未来方向**：呼吁社区制定统一的推理栈披露标准（如推行 Docker 镜像锁死与元数据系统指纹 System Fingerprint），并在高性能推理引擎中原生引入兼顾科学验证的“严格可复现调试模式”（Strict Deterministic Mode）。

## 相关工作与启发
- **vs LLM 评测不确定性研究 (Blackwell et al., 2024; Biderman et al., 2024)**：以往工作重点关注提示词微小扰动、模板语法歧义、随机数种子以及非关联浮点加法导致的非确定性；本文跳出提示词与模型权重的单一视角，首次将评测变异的元凶锁定为承载执行的“推理引擎本身”，填补了系统软件层面的归因空白。
- **vs 推理性能加速与量化基准 (Chitty-Venkata et al., 2024; Kurtic et al., 2025; Wang et al., 2026)**：现有系统级文献主要关注各后端之间的吞吐量（Throughput）、延迟（TTFT/TPOT）及显存利用率优化，或是不同量化精度（FP8/INT4）带来的有损压缩评估；本文则在完全统一的 FP16 精度下，深入揭露了无损加速框架内部的数值偏差与隐式配置诱发的逻辑发散。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出推理引擎作为隐式超参数的论断，打破盲区，立意极为深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 5 大引擎、5 种主流架构、4 类基准，横跨 35,000 篇论文调研与深层 CUDA 算子级消融。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑推导严丝合缝，度量指标层次分明，根因剖析穿透力极强。
- 价值: ⭐⭐⭐⭐⭐ 对规范大模型评测复现性、排行榜可信度以及弥合生产部署安全裂隙具有重大行业指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Understanding Silent Data Corruption in LLM Training](../../ACL2025/llm_nlp/understanding_silent_data_corruption_in_llm_training.md)
- [\[ICML 2026\] On the Limits of LLM Adaptability: Impact of Model-Internalized Priors on Annotation](../../ICML2026/llm_nlp/on_the_limits_of_llm_adaptability_impact_of_model-internalized_priors_on_annotat.md)
- [\[NeurIPS 2026\] DAWN: Dependency-Aware Fast Inference for Diffusion LLMs](dawn_dependency_aware_fast_inference_for_diffusion_llms.md)
- [\[NeurIPS 2026\] Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata](constrained_decoding_for_diffusion_language_models_via_efficient_inference_over.md)
- [\[ICML 2026\] Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions](../../ICML2026/llm_nlp/scheduling_llm_inference_with_uncertainty-aware_output_length_predictions.md)

</div>

<!-- RELATED:END -->
