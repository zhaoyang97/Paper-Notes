---
title: >-
  [论文解读] From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM效率][扩散语言模型] 本文提出将自回归到扩散模型的迁移过程形式化为块级扩散（Block-Diffusion）框架下的平滑演进，通过上下文因果注意力、单次前向并行训练矩阵、辅助 AR 引导损失与渐进式块扩展策略，成功以极低成本将开源自回归大模型改造为支持 32K 长程推理的高效扩散模型 NBDiff-7B。
tags:
  - "NeurIPS 2026"
  - "LLM效率"
  - "扩散语言模型"
  - "自回归模型迁移"
  - "块级扩散"
  - "上下文因果注意力"
  - "渐进式块扩展"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_efficiency/from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_efficiency/from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Next-Token to Next-Block: A Principled Adaptation Path for Diffusion LLMs

**会议**: NeurIPS 2026  
**arXiv**: [2512.06776](https://arxiv.org/abs/2512.06776)  
**代码**: [https://github.com/YuchuanTian/NBDiff](https://github.com/YuchuanTian/NBDiff)  
**领域**: 大模型效率  
**关键词**: 扩散语言模型, 自回归模型迁移, 块级扩散, 上下文因果注意力, 渐进式块扩展  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_efficiency/from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/](https://papernotes.org/NeurIPS2026/llm_efficiency/from_next-token_to_next-block_a_principled_adaptation_path_for_diffusion_llms/)  

## 一句话总结

本文提出将自回归到扩散模型的迁移过程形式化为块级扩散（Block-Diffusion）框架下的平滑演进，通过上下文因果注意力、单次前向并行训练矩阵、辅助 AR 引导损失与渐进式块扩展策略，成功以极低成本将开源自回归大模型改造为支持 32K 长程推理的高效扩散模型 NBDiff-7B。

## 研究背景与动机

自回归语言模型（AR LLM）虽然凭借强大的从左至右因果生成能力主导了现代大语言模型生态，但其逐词解码（token-by-token）的固有机制引发了难以规避的显存带宽与推理延迟瓶颈。相比之下，扩散语言模型（Diffusion Language Model, DLM）支持全序列或块内 token 的并行去噪生成，具备显著降低墙上时钟延迟与提高推理吞吐量的理论优势。然而，从零开始预训练大规模掩码扩散模型极其昂贵且数据效率低下；相较于自回归模型中每个位置均可提供下一词预测监督，掩码扩散中仅有被掩蔽的 token 能提供梯度，导致模型优化难度陡增。因此，业界自然希望复用成熟的开源自回归检查点，将其高效迁移为扩散模型。

然而，现有的自回归向扩散模型迁移方案存在严重的结构性缺陷。早期的尝试（如 DiffuLLaMA）主要针对全序列扩散（Full-Sequence Diffusion），试图通过随机退火注意力掩码将下三角因果注意力逐步拉开为全双向注意力。这种方式在长序列场景下极其不稳定，因为在训练过程中让前部 token 随机看见未来 token 会引入语义不完整且相互混淆的上下文信号。近期涌现的块级扩散（Block-Diffusion）虽将序列切分为半自回归的块结构，但多数工作仅将自回归权重机械地硬套入块级扩散流程，既未解决块级扩散训练时随机裁剪导致的极端数据利用率浪费，也忽视了自回归模型与块级双向注意力之间的归纳偏置冲突。

针对上述两难困境，本文给出的根本解法是将自回归与扩散模型的鸿沟统一在“块级扩散”这一连续光谱下考察——自回归解码本质上就是块大小为 1 的特殊块级扩散。**核心 idea：将自回归向扩散模型的迁移确立为块大小从 1 平滑过渡到目标尺寸的块级扩散演进路径，通过保持前序上下文严格因果、构建单次前向并行训练掩码配合辅助自回归损失，并以指数倍增课程逐步放大生成块，实现无损继承自回归长程建模与推理先验的高效扩散迁移。**

## 方法详解

### 整体框架

针对自回归检查点向扩散语言模型迁移时的目标不明确与训练失真问题，本文提出了一个端到端的平滑适配框架。整体方案基于一个核心洞察：块级扩散（Block-Diffusion）兼具长序列训练稳定（避免全序列掩码空间的组合爆炸）、推理时可复用 KV Cache（历史块固定、仅在末尾块内并行去噪）以及与自回归归纳偏置天然贴合三大优势，因此它既是迁移的最佳路径，也是最终的架构终点。

在整个适应过程中，输入序列被重构为拼接的“去噪分支”与“干净上下文分支”。模型通过专门设计的四象限联合注意力掩码 $\mathbf{M}_{\text{all}}$，在一次前向传播中同时完成所有块的去噪并行计算与上下文分支的自回归预测。与此同时，生成块大小从自回归基准（$b=1$）逐步倍增扩展至最终的推理块尺寸（$b=32$）。该架构使模型在平滑解锁块内双向并行生成能力的同时，完整保留了源自回归模型在长上下文中的因果推理能力。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["源自回归权重<br/>block_size=1"] --> B["上下文因果注意力机制<br/>已确认前序上下文保持严格因果"]
    B --> C["结构化并行训练架构<br/>拼接待去噪序列与干净序列成 2L"]
    C --> D["辅助 AR 引导损失<br/>在干净分支施加下一词监督充当正则锚点"]
    D --> E["渐进式块大小扩展策略<br/>块大小从 1 指数倍增过渡至 32"]
    E --> F["NBDiff-7B 扩散模型<br/>支持 KV Cache 复用与 32K 长程推理"]
```

### 关键设计

**1. 上下文因果注意力机制：杜绝历史上下文的伪双向信号干扰**

在从自回归向块级扩散迁移时，主流块级扩散方法（如 Block-Causal）往往在所有已生成的历史块内部也施加双向注意力。本文研究发现，历史块对于当前生成而言属于已经“固化”的上下文背景，如果在历史块内部也放开双向注意，不仅破坏了源自回归模型历经数万亿 token 预训练形成的严格因果归纳偏置，还会让前序 token 捕捉到局部的逆向伪依赖，导致迁移过程中的数学与代码推理性能急剧崩塌。为此，本文设计了上下文因果（Context-Causal）注意力机制：对于 Prompt 以及所有已生成的历史确认块，强制保持严格的下三角因果注意力，每个 token 仅能看到自身及其前序 token；全模型中唯一允许拥有块内双向注意力的区域，仅限于当前处于生成与多步去噪状态的末尾活动块（Active Block）。这种设计在保证当前块享有完整扩散修正自由度的同时，实现了与自回归生成范式的严格语义对齐。

**2. 结构化并行训练架构：打破块扩散单次仅训末尾块的数据利用率瓶颈**

原生的块级扩散训练范式采用随机裁剪策略，每个训练步仅截取前 $K-1$ 个块作为前序条件，并只对第 $K$ 个块内部的部分掩蔽 token 计算去噪损失，这导致整条序列的大量其余 token 被彻底丢弃，数据利用效率极低。为了在单个 Transformer 前向调用中为序列中所有的块同时提供并行梯度，本文提出将加噪序列 $x_t$ 与未加噪的干净序列 $x$ 在序列维度拼接为长度为 $2L$ 的复合输入 $x_{\text{all}} = x_t \oplus x$，并构建四象限结构化注意力掩码 $\mathbf{M}_{\text{all}}$：
$$
\mathbf{M}_{\text{all}}=\begin{bmatrix}\mathbf{M}_{\text{BD}}&\mathbf{M}_{\text{OBC}}\\
\mathbf{0}&\mathbf{M}_{\text{CC}}\end{bmatrix}
$$
其中，左上角子矩阵 $\mathbf{M}_{\text{BD}}$ 为块对角阵，仅开放加噪块内部的相互双向注意；右上角 $\mathbf{M}_{\text{OBC}}$ 为偏移块因果阵，允许加噪块仅单向注意严格处于其前序位置的干净块；左下角为全零矩阵，彻底阻断干净序列向加噪序列的信息泄露以匹配真实推理环境；右下角 $\mathbf{M}_{\text{CC}}$ 则在干净序列内部施加严格因果注意力。通过这种设计，所有块在单次前向中便能同时获取稳定的无噪前序上下文并并行计算反向梯度，不仅成倍提升了 token 吞吐利用率，还规避了全序列全局掩码带来的训练振荡。

**3. 辅助 AR 引导损失：零额外前向开销的迁移轨迹锚定正则化**

在上述并行训练矩阵中，位于右下角分支的干净序列原本仅作为加噪块计算时的上下文条件，其在模型输出端的预测 Logits 未被利用。然而在自回归向扩散模型迁移的过程中，模型极易因单纯拟合掩码扩散目标而逐渐偏离原有自回归参数空间，发生先验遗忘。由于干净上下文分支天然遵循严格的因果注意力掩码 $\mathbf{M}_{\text{CC}}$，本文直接在此分支上复用标准语言模型头，计算自回归下一词预测损失：
$$
\mathcal{L}_{\mathrm{AR}}(\theta)=\mathbb{E}\Bigg[-\sum_{i\in\mathcal{C}}\log p_{\theta}\!\big(x_{i+1}\mid x_{\leq i};\,\mathbf{M}_{\mathrm{CC}}\big)\Bigg]
$$
将该辅助损失与加噪分支的掩码扩散损失 $\mathcal{L}_{\mathrm{MDM}}(\theta)$ 线性加权结合，构成总训练目标 $\mathcal{L}_{\mathrm{total}}(\theta) = \mathcal{L}_{\mathrm{MDM}}(\theta) + \lambda \mathcal{L}_{\mathrm{AR}}(\theta)$。由于干净序列在拼接前向中已经完成了注意力键值计算，提取该损失几乎无需额外前向计算开销，相当于“免费”为扩散适应路径施加了自回归引导约束，牢牢稳固了基础模型的语言建模连贯性。

**4. 渐进式块大小扩展策略：从单词预测至大块并行的平滑课程学习**

自回归生成可数学等价地视为块大小 $b=1$ 的特殊块级扩散。直接将基于 $b=1$ 训练的权重强行切入最终目标的大尺寸块（如 $b=32$）会遭遇突兀的分布跳跃。本文设计了一种基于 2 的整数幂递增的块大小阶梯式扩展课程（Curriculum）：
$$
b(s)=\min\!\Big\{b_{\max},\;b_{0}\cdot r^{\,\left\lfloor\frac{\max(0,\,s-s_{0})}{\Delta}\right\rfloor}\Big\}
$$
在训练初期阶段（步数 $s \le s_0$），保持 $b_0=1$ 以完全贴合自回归的因果归纳偏置；随着训练进行，每经历预设的间隔步数 $\Delta$，块尺寸便翻倍扩展（$1 \to 2 \to 4 \to 8 \to 16 \to 32$），直至达到预定目标 $b_{\max}=32$。在该递增过程中，块内双向注意力与并行去噪监督信号被逐级解锁，优化难度被分解到各个平稳台阶上。同时，在块尺寸扩大过程中还可动态缩减每块的去噪步数并退火 AR 损失权重 $\lambda$，使得梯度容量平稳过渡至全扩散去噪目标。

### 一个完整示例

考虑一个总长度 $L=8$ 的序列，包含 8 个 token，设目标生成块大小为 $b=4$。序列被划分为 Block 1（token 1-4）和 Block 2（token 5-8）。

1. **输入拼接与加噪**：将原始无噪文本 $x = [w_1, \dots, w_8]$ 复制并进行块内随机掩码加噪，生成加噪视图 $x_t = [\tilde{w}_1, \dots, \tilde{w}_8]$。二者在序列维度拼接为复合序列 $x_{\text{all}} = [\tilde{w}_1, \dots, \tilde{w}_8, w_1, \dots, w_8]$，总长为 16。
2. **掩码路由计算**：
    - 对于加噪视图中的 Block 1（位置 1-4）：$\mathbf{M}_{\text{BD}}$ 允许 $\tilde{w}_1 \sim \tilde{w}_4$ 彼此全双向互看；由于前序没有更早的块，$\mathbf{M}_{\text{OBC}}$ 对其全为 0。
    - 对于加噪视图中的 Block 2（位置 5-8）：$\mathbf{M}_{\text{BD}}$ 允许 $\tilde{w}_5 \sim \tilde{w}_8$ 彼此双向注意；$\mathbf{M}_{\text{OBC}}$ 仅开放对干净前序 Block 1（位置 9-12 的 $w_1 \sim w_4$）的注意力，完全遮蔽属于同一块时间步的干净 Block 2（位置 13-16）。
    - 对于干净视图（位置 9-16）：$\mathbf{M}_{\text{CC}}$ 强制执行因果下三角掩码，$w_i$ 仅注意 $w_{\le i}$，且绝不反向注意位置 1-8 的任何加噪 token。
3. **前向与双路梯度反传**：模型单次前向执行自注意力运算。位置 1-8 针对掩码被置为 0 的 token 计算去噪重建损失 $\mathcal{L}_{\text{MDM}}$；位置 9-16 的干净 token 经由因果流计算自回归下一词预测损失 $\mathcal{L}_{\text{AR}}$。梯度同步回传更新同一套 Transformer 参数。
4. **推理阶段部署**：推理时仅输入 Prompt 与待生成文本。生成以 32 个 token 为一组，逐块推进；已确认的历史块固化其 KV Cache 并不再更新，末尾生成块通过设定步数的双向去噪一次性解码出 32 个 token，达成兼顾长文本一致性与数倍于传统自回归模型的生成吞吐量。

### 损失函数 / 训练策略

模型的总优化目标由掩码扩散去噪损失与辅助自回归损失两部分组成：
$$
\mathcal{L}_{\mathrm{total}}(\theta) = \mathcal{L}_{\mathrm{parallel}}(\theta) + \lambda \mathcal{L}_{\mathrm{AR}}(\theta)
$$
其中，并行块级扩散损失针对所有块 $\mathcal{B}$ 内被时间步掩蔽的 token（即 $\mathcal{M}_t(i)=0$）计算交叉熵重建误差：
$$
\mathcal{L}_{\mathrm{parallel}}(\theta) = \mathbb{E}\left[-\sum_{B\in\mathcal{B}}\sum_{i\in B:\,\mathcal{M}_{t}(i)=0}\log p_{\theta}\big(x_{i}\mid x_{t},x;\,\mathbf{M}_{\mathrm{all}}\big)\right]
$$
辅助自回归损失权重默认设为 $\lambda = 0.5$，以维持参与两类损失计算的有效 token 梯度规模处于均衡量级。

在训练超参数与策略方面：
- **优化器与学习率**：采用 Adam 优化器，学习率设为 $1 \times 10^{-5}$。预训练适应阶段采用两阶段调度：前 24,000 步保持学习率常数，随后在 60,000 步内执行线性退火冷凝（Cooldown），累计训练 84,000 步（单步有效批次 8M tokens，累计吞吐约 700B tokens）。
- **时间步与掩蔽调度**：扩散时间步服从均匀分布采样 $t \sim \text{Uniform}[0, 1]$，并映射至离散掩蔽比例。
- **长文本与指令微调扩展**：在完成 8K 长度基础适应后，将序列长度扩展至 $\ell = 32\text{k}$ 继续预训练 23,800 步（约 100B tokens），赋予模型超长上下文建模能力；最后使用 10B tokens 的 32K 长度 SFT 指令数据微调 10 个 Epoch（约 17,000 步），打造出最终的指令模型 NBDiff-7B-Instruct。

## 实验关键数据

### 主实验

在涵盖通用知识（MMLU, MMLU-Pro, CMMLU, CEval, IFEval）、数学推理（GSM8K, MATH）和代码生成（MBPP, HumanEval）的全面评估中，NBDiff-7B-Instruct 与当前具有代表性的先进开源指令级扩散语言模型（DLM）进行了系统对比。

| 基准测试 | LLaDA-MoE (7B-A1B) | LLaDA2.0-mini (16BA1B preview) | Dream-v0-Instruct (7B) | SDAR (8B) | NBDiff-7B-Instruct (本文) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MMLU** | 67.2 | 72.5 | 67.0 | 78.6 | **82.9** |
| **MMLU-Pro** | 44.6 | 49.2 | 43.3 | 56.9 | **71.9** |
| **CMMLU** | 64.3 | 67.5 | 58.8 | 75.7 | **79.8** |
| **CEval** | 63.9 | 66.5 | 58.0 | **72.7\*** | 72.5 |
| **IFEval** | 59.3 | 62.5 | **62.5** | 61.4 | 60.8 |
| **GSM8K** | 82.4 | 89.0 | 81.0 | **91.3** | 91.0 |
| **MATH** | 58.7 | 73.5 | 39.2 | 78.6 | **84.0** |
| **MBPP** | 70.0 | 77.8 | 58.8 | 72.0 | **87.6** |
| **HumanEval** | 61.6 | 80.5 | 55.5 | 78.7 | **89.0** |
| **宏平均 (Avg)** | 61.1 | 71.0 | 58.2 | 74.0 | **79.9** |

*\* 注：标有 \* 项为非官方复现测试结果。*

### 消融实验

为了验证不同适应机制的有效性，作者在 Qwen3-4B-Base、Qwen3-8B-Base 和 openPangu-7B 三款不同规模的开源自回归模型上进行了方法消融；同时针对核心组件（上下文因果方案、AR 引导损失、渐进式块扩展）进行了逐步叠加验证。

| 模型与配置方案 | GSM8K | MATH | HumanEval | MBPP | 平均得分 (Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **openPangu-7B 基线与组件消融** | | | | | |
| 退火注意力掩码 (Annealed Mask) | 70.05 | 35.46 | 26.83 | 45.00 | 44.34 |
| 直接微调 (Plain Finetuning) | 72.63 | 36.14 | 39.63 | 47.40 | 48.95 |
| + 辅助 AR 引导损失 | 75.13 | 43.30 | 40.24 | 53.20 | 52.97 (+4.02) |
| + 辅助 AR 损失 & 渐进式块扩展 (本文完整方案) | **76.57** | **44.06** | **44.51** | **54.60** | **54.94** (+5.99) |
| **不同模型架构的泛化对比** | | | | | |
| Qwen3-4B: 退火掩码基线 | 76.57 | 28.66 | 25.61 | 59.40 | 47.56 |
| Qwen3-4B: 直接微调基线 | 72.18 | 24.84 | 31.10 | 56.80 | 46.23 |
| Qwen3-4B: 本文适配方法 | **79.83** | **32.26** | **27.44** | **61.60** | **50.28** |
| Qwen3-8B: 退火掩码基线 | 80.67 | 25.76 | 39.02 | 49.80 | 48.81 |
| Qwen3-8B: 直接微调基线 | 78.32 | 24.22 | 42.68 | 58.20 | 50.85 |
| Qwen3-8B: 本文适配方法 | **82.26** | **34.68** | **31.71** | **64.40** | **53.26** |
| **注意力范式消融 (2000步初探)** | | | | | |
| Block-Causal (全历史块双向) | 60.10 | 1.60 | 24.40 | 39.40 | 31.40 |
| Context-Causal (本文: 历史严格因果) | **68.80** | **36.80** | **41.50** | **47.40** | **48.60** (+17.20) |

### 关键发现

- **上下文因果掩码在短适配对照中得分更高**：表 1 的 2,000 步实验中，四项平均从 31.4 升至 48.6，MATH 从 1.6 升至 36.8。作者用与 AR 预训练的归纳偏置更一致来解释结果，但对照不证明这是唯一机制。
- **两项改动依次加入后平均分上升**：表 2 的 openPangu-7B 对照中，平均分从 48.95 升至 52.97，再升至 54.94。该顺序对照未单独测量块扩展的效果，也未量化梯度震荡。
- **Base 与 SFT 初始化各有优势**：表 5 中，Qwen3-8B 的 Base 初始化在 GSM8K、MATH、MBPP 上更高，但 SFT 初始化的 HumanEval 得分（42.68 对 31.71）和平均分（54.39 对 53.26）更高。论文的格式先验解释是推测。

## 亮点与洞察

- **统一的连续光谱视角**：将自回归生成与块级扩散统一在 $b=1 \to b=32$ 的动态块谱系中，不再将迁移视为因果模型到全双向模型的“硬跳跃”，这一概念抽象让原本棘手的跨范式迁移转化为了自然的课程学习问题。
- **复用同一次前向的干净分支**：辅助 AR 损失不需要第二次模型前向，但输入包含两份序列，不能据此断言拼接或辅助损失没有计算开销。
- **单次运行的基准结果**：NBDiff-7B-Instruct 在 MATH 和 HumanEval 分别得 84.0 和 89.0，在表 3 中领先所列基线；这些分数不是多随机种子估计，也不是对所有长程推理任务的保证。

## 局限与展望

- **适配数据预算仍大**：论文报告约 700B tokens 的 8K 适配与约 100B tokens 的 32K 扩展，之后才进行指令微调。跨模型分数未控制预训练资源，不能据此计算相对从头训练的节省。
- **块内去噪步数的启发式调度**：当前推理阶段依然主要沿用 Fast-DLLM-v2 的固定或贪心采样步数，尚未针对每个具体块的内容复杂度实现完全自适应的动态去噪步数分配（Dynamic Early-Exit）。
- **向更高参数规模的泛化验证有待推进**：论文实验目前集中在 4B 至 8B 级别模型，在 14B、32B 乃至更大稠密或 MoE 模型上的超长上下文块扩展稳定性仍有待进一步实证验证。

## 相关工作与启发

- **vs DiffuLLaMA (Gong et al., 2025)**: DiffuLLaMA 采用随机退火掩码将自回归模型硬迁移为全序列扩散模型，训练中早期 token 随机查看不完整未来信息导致长上下文极不稳定且推理需整句前向；本文迁移目标明确设定为更稳定的 Block-Diffusion，且前序上下文始终严格因果，支持长文本 KV-Cache 复用与高吞吐。
- **vs SDAR (Cheng et al., 2025)**: SDAR 虽然采用协同自回归与扩散框架，但在块级建模上机械套用 Block-Causal 注意力，并在训练时缺少平滑渐进的课程与并行数据利用机制；本文通过 Context-Causal 保持历史因果性、设计拼接并行掩码与辅助 AR 损失，在多项推理基准上大幅领先 SDAR-8B。
- **vs LLaDA (Nie et al., 2025) / Dream-7B (Ye et al., 2025)**: 后二者侧重于从零开始预训练或在较短上下文（1K / 512）下探索全局掩码扩散；本文则成功探索了复用成熟自回归检查点的低成本路径，并在 32K 长度下展现出超越从头预训练同级别 DLM 的强劲推理实力。

## 评分

- 新颖性: ⭐⭐⭐⭐☆ (将 AR 与扩散统一于块尺寸光谱，设计精巧的上下文因果与拼接并行掩码，思路非常严谨)
- 实验充分度: ⭐⭐⭐⭐⭐ (覆盖多款底模、包含细致的注意机制与组件消融，在 9 大主流基准上达到 7B 扩散模型 SOTA)
- 写作质量: ⭐⭐⭐⭐⭐ (逻辑层层递进，概念定义清晰，数学形式化表达干练自洽)
- 价值: ⭐⭐⭐⭐⭐ (为大语言模型从慢速自回归向高速并行扩散的平滑落地提供了兼具性能与推理效率的标准工业范式)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Sparser Block-Sparse Attention via Token Permutation](../../ICML2026/llm_efficiency/sparser_block-sparse_attention_via_token_permutation.md)
- [\[ICLR 2026\] BoRA: Towards More Expressive Low-Rank Adaptation with Block Diversity](../../ICLR2026/llm_efficiency/bora_towards_more_expressive_low-rank_adaptation_with_block_diversity.md)
- [\[ICLR 2026\] Fast-dLLM v2: Efficient Block-Diffusion LLM](../../ICLR2026/llm_efficiency/fast-dllm_v2_efficient_block-diffusion_llm.md)
- [\[ACL 2026\] Breaking Block Boundaries: Anchor-based History-stable Decoding for Diffusion Large Language Models](../../ACL2026/llm_efficiency/breaking_block_boundaries_anchor-based_history-stable_decoding_for_diffusion_lar.md)
- [\[ICLR 2026\] Diffusion LLMs Can Do Faster-Than-AR Inference via Discrete Diffusion Forcing](../../ICLR2026/llm_efficiency/diffusion_llms_can_do_faster-than-ar_inference_via_discrete_diffusion_forcing.md)

</div>

<!-- RELATED:END -->
