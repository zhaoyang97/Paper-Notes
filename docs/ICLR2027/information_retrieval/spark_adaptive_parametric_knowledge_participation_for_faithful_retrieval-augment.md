---
title: >-
  [论文解读] SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation
description: >-
  [ICLR 2027][信息检索/RAG][检索增强生成] SPARK 冻结大语言模型骨干参数，仅引入不到 0.01% 的逐层前馈网络（FFN）参与度门控参数，并通过基于忠实度奖励的 GRPO 强化学习动态衰减或放大参数化知识贡献，在 MRQA 基准上相对最强基线最高提升 3.49% F1，同时几乎不损失 MMLU 通用能力。
tags:
  - "ICLR 2027"
  - "信息检索/RAG"
  - "检索增强生成"
  - "知识冲突"
  - "参数化知识控制"
  - "强化学习"
  - "忠实生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/information_retrieval/spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/information_retrieval/spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation

**会议**: ICLR 2027  
**arXiv**: [2606.27786](https://arxiv.org/abs/2606.27786)  
**OpenReview**: [https://openreview.net/forum?id=NDlFU2MnU9](https://openreview.net/forum?id=NDlFU2MnU9)  
**代码**: [https://github.com/OpenBMB/SPARK](https://github.com/OpenBMB/SPARK)  
**领域**: 信息检索/RAG  
**关键词**: 检索增强生成, 知识冲突, 参数化知识控制, 强化学习, 忠实生成  
**网页版**: [https://papernotes.org/ICLR2027/information_retrieval/spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/](https://papernotes.org/ICLR2027/information_retrieval/spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/)  

## 一句话总结
SPARK 冻结大语言模型骨干参数，仅引入不到 0.01% 的逐层前馈网络（FFN）参与度门控参数，并通过基于忠实度奖励的 GRPO 强化学习动态衰减或放大参数化知识贡献，在 MRQA 基准上相对最强基线最高提升 3.49% F1，同时几乎不损失 MMLU 通用能力。

## 研究背景与动机
检索增强生成（RAG）通过在推理阶段引入外部检索证据来提升大语言模型（LLM）的事实可靠性，但在实际场景中，检索到的上下文知识与模型预训练编码的参数化知识经常发生矛盾，即知识冲突。面对冲突时，模型往往会忽略外部证据、过度固守错误的参数化记忆，或是在两者之间产生不一致的混合输出。围绕如何缓解知识冲突，现有方法大致沿着两条路线推进：一类从外部输入或解码分布入手（如上下文忠实提示、对比解码 AdaCAD / CoCoA、CK-PLUG 或全参数微调 SFT），但它们大多把内部参数化知识视为固定黑盒，难以在知识存储层面做细粒度调控；另一类则走向内部机制干预，遵循「先定位、再干预」（localize-then-intervene）范式——无论是神经元级的归因定位与编辑（如 ROME、IRCAN），还是层级级的 FFN 路由与抑制（如 WISE、ParamMute、CoRect），都先筛选出特定知识子集，再施加预设的修改或抑制规则。

然而，先定位再干预存在两个根本瓶颈。首先，知识定位本身既脆弱又不稳定，归因结果高度依赖具体查询和定位准则，而且「知识存放在哪里」并不等同于「在哪一处干预最有效」；其次，预先选定一部分子层并施加固定抑制规则，无法适应生成过程中动态变化的上下文状态，甚至可能误伤仍有价值的参数化记忆（例如当检索文档包含噪声或误导信息时，模型反而需要依赖正确的内部知识），或者像全参数微调那样引发通用能力的灾难性遗忘。

本文跳出「找哪里去改」的定位思维，转向「何时以及多大程度上让参数化知识参与生成」的动态调控视角。由于 FFN 子层是参数化知识存储与表达的关键接口，作者将各层 FFN 对残差流的贡献建模为一个随当前隐藏状态变化的连续潜策略；而逐层、逐词元的最优参与系数无法直接标注，因此很自然地借助响应级忠实度反馈通过强化学习间接习得。**核心 idea：保持骨干 LLM 完全冻结，在所有 FFN 子层残差连接处挂载极轻量、输入相关的双向门控作为参数化知识参与策略，在双向冲突对比数据上用忠实度导向的 GRPO 端到端优化，使模型按需衰减或放大内部知识参与度。**

## 方法详解

### 整体框架
SPARK（Selective Participation of pARametric Knowledge）将 RAG 中的知识冲突缓解重构为潜策略学习问题：输入为查询与检索上下文，输出为对可靠证据保持忠实的生成回答，全过程完全冻结骨干 LLM 参数 $\pi_\theta$，仅学习一组极轻量的逐层 FFN 参与度模块 $\rho_\psi$（新增参数量低于骨干的 0.01%）。整体流程分为三个衔接的环节：首先利用自一致性与检索构造兼顾「上下文遵循」与「抗干扰保真」的双向冲突训练数据；接着在骨干模型的每一层 FFN 残差支路上注入输入相关的参与度门控，实现可衰减也可放大的连续调制；最后在固定骨干下以 GRPO 优化这组门控参数，用格式奖励与忠实度奖励驱动策略收敛，并配合 KL 与 $L_2$ 正则保持原模型通用能力。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["问题 + 检索上下文"] --> B["双向冲突对比数据构建<br/>自一致性估计 → 上下文遵循 / 抗干扰样本"]
    B --> C["自适应 FFN 参与度门控<br/>冻结骨干 + 逐层残差缩放 α ∈ (0, 2)"]
    C --> D["忠实度导向的 GRPO 潜策略优化<br/>采样 G 条响应 → 格式/忠实度奖励 + KL/L2 正则"]
    D --> E["优化后的轻量参与策略 ψ*<br/>推理期动态仲裁参数与上下文知识"]
```

### 关键设计

**1. 双向冲突对比数据构建：避免模型只会盲从上下文或固守参数记忆**

如果仅用常规的「问题 + 正确参考段落」训练门控，模型很容易学成无条件压制 FFN、盲目照抄上下文的退化策略，一旦检索结果出现噪声或误导就会全面崩溃。为了让参与策略真正学会双向仲裁，SPARK 基于 MRQA 训练集构造了包含两类互补样本的对比数据集。具体做法是先在无上下文条件下对每个问题采样 5 次，采用自一致性过滤，仅保留出现频次不少于 3 次的多数答案作为模型的「主导参数化信念」，剔除模型本身就不确定的问题，确保冲突信号干净可靠。

随后利用 FlashRAG 检索候选段落，并与数据集标准答案比对，将样本划分为两类：当模型主导参数化答案正确时，挑选语义相关但不包含该正确答案的检索段落作为反事实干扰上下文，目标答案设为参数化答案，构成「参数型（context-resisting）」样本，训练模型抵御误导性上下文；当主导参数化答案错误时，配对原始支撑段落并将目标答案设为上下文标准答案，构成「上下文型（context-following）」样本，训练模型压制错误内部记忆。两类样本比例接近 1:1（例如 Qwen3-1.7B 训练集为 53.38% 对 46.62%，Qwen3-8B 为 50.59% 对 49.41%），迫使门控根据当前输入上下文与内部表征的匹配状态做动态判断。

**2. 自适应 FFN 参与度门控：在全部 FFN 层实现可衰减、可放大的连续调制**

针对传统先定位再干预方法只能固定抑制某几个预设 FFN 子层的局限，SPARK 将全部 $L$ 层 FFN 都纳入可控范围，在每一层 $\ell$ 仅引入一个线性投影向量和标量偏置 $\psi_\ell = (\mathbf{w}_\ell, b_\ell)$。在解码步 $t$，门控直接观测进入该层 FFN 的残差流隐藏状态 $\mathbf{h}_{i,t}^{\ell}$，输出连续的层间参与度动作 $\alpha_{i,t}^{\ell}$ 来缩放 FFN 的残差增量：

$$\alpha_{i,t}^{\ell} = \lambda_{\alpha}\,\sigma\!\left(\mathbf{w}_{\ell}^{\top}\mathbf{h}_{i,t}^{\ell} + b_{\ell}\right), \qquad \mathbf{h}_{i,t}^{\ell+1} = \mathbf{h}_{i,t}^{\ell} + \alpha_{i,t}^{\ell}\operatorname{FFN}^{\ell}\!\left(\operatorname{Norm}(\mathbf{h}_{i,t}^{\ell})\right)$$

这里引入缩放因子 $\lambda_\alpha$（实验中取 2）是关键细节：标准 Sigmoid 的值域 $(0,1)$ 只能单向衰减 FFN 输出，而引入 $\lambda_\alpha=2$ 后，参与系数落入 $(0,2)$ 区间——当 $\alpha_{i,t}^{\ell} < 1$ 时削弱参数化知识以服从可靠证据，当 $\alpha_{i,t}^{\ell} > 1$ 时放大 FFN 贡献以在检索不可靠时强化正确内部记忆。此外，训练开始前所有层均采用恒等初始化，即令 $\mathbf{w}_\ell = \mathbf{0}$ 且 $b_\ell = \operatorname{logit}(1/\lambda_\alpha)$（当 $\lambda_\alpha=2$ 时 $b_\ell = 0$），保证初始时刻 $\alpha_{i,t}^{\ell} \equiv 1$，使挂载门控后的模型在零步时与原骨干行为完全一致，从而为后续策略探索提供稳定起点。

**3. 忠实度导向的 GRPO 潜策略优化：用响应级反馈替代有偏差的词元监督**

逐层、逐词元的最优参与系数属于不可观测的潜变量，参考答案无法给出显式标签。若直接用 SFT 在门控上做监督学习，不仅存在教师强制下的词元似然与响应级忠实度之间的目标错配，还容易受参考文本表述差异的干扰。SPARK 因此将冻结骨干与参与门控组成的整体 $\pi_{\theta,\psi}$ 视为生成策略，仅更新门控参数 $\psi$，借助 GRPO 对每个输入采样一组 $G$ 条候选响应，按组内相对优势更新策略。

每条候选响应由规则化的复合奖励 $R = R_{\mathrm{format}} + R_{\mathrm{faithful}}$ 打分：格式奖励采用三档设计（格式合规且含答案得 1.0，格式合规但缺答案得 0.5，其余得 0.0），比二值奖励提供更稠密的引导信号；忠实度奖励则对提取答案和场景对应的正确参考答案（可靠上下文取上下文答案，误导上下文取参数化答案）做大小写、标点与冠词归一化后计算精确匹配（EM），命中得 1、否则得 0。整体损失函数同时叠加与冻结骨干 $\pi_\theta$ 之间的逐词元 KL 散度约束和门控参数的 $L_2$ 正则项：

$$\mathcal{L} = -\mathcal{J}_{\mathrm{GRPO}} + \beta_{\mathrm{ref}}\mathcal{L}_{\mathrm{ref}} + \lambda_{\mathrm{regular}}\mathcal{R}_{\mathrm{regular}}$$

其中 $\mathcal{L}_{\mathrm{ref}}$ 防止参与策略过度偏离原模型分布、守住通用语言能力，而 $\mathcal{R}_{\mathrm{regular}} = \frac{1}{L}\sum_{\ell=1}^{L}(\|\mathbf{w}_\ell\|^2 + b_\ell^2)$ 抑制激进的门控幅度，使模型在最小扰动下完成知识仲裁。

### 损失函数 / 训练策略
所有实验在 Qwen-3（0.6B / 1.7B / 8B，均关闭思考模式）及 Llama-3（3.2-1B / 3.2-3B / 3.1-8B 指令微调版）上使用统一超参训练：仅优化 FFN 门控参数，采用 AdamW 优化器，学习率 $1\times 10^{-4}$，训练 150 轮迭代，每轮 64 个 episode，单卡批大小 4；GRPO 每样本采样 $G=4$ 条响应（温度 0.6、top-$p$ 0.95、top-$k$ 20）；缩放因子 $\lambda_\alpha=2$，KL 系数 $\beta_{\mathrm{ref}}=0.001$，门控 $L_2$ 正则系数 $\lambda_{\mathrm{regular}}=0.01$。

## 实验关键数据

### 主实验
在 6 个域内开放域 QA 基准（MRQA，指标为词元级 F1）与域外知识冲突基准（ConfiQA，指标为 EM）上，SPARK 在不同规模骨干上均取得最优平均表现。在 Qwen-3-1.7B 上，SPARK 在 HotpotQA 上比最强基线 SFT 高出 3.49%，六数据集均值达 66.96%；在 Qwen-3-8B 上均值达 75.94%，优于所有提示、解码干预与微调基线。

| 模型与方法 | HotpotQA | SearchQA | NewsQA | NQ | TriviaQA | SQuAD | MRQA 均值 (F1) |
|---|---|---|---|---|---|---|---|
| **Qwen-3-1.7B** / No-RAG | 8.82 | 14.77 | 3.09 | 9.22 | 18.33 | 10.40 | 10.77 |
| Vanilla-RAG | 63.41 | 53.89 | 33.08 | 55.07 | 62.53 | 68.15 | 56.02 |
| CtrlA | 24.39 | 30.12 | 12.92 | 22.49 | 34.54 | 23.78 | 24.71 |
| IRCAN | 52.62 | 49.76 | 23.19 | 40.42 | 50.91 | 53.64 | 45.09 |
| CoRect | 65.01 | 54.54 | 45.93 | 59.45 | 67.14 | 72.96 | 60.84 |
| Knowledgeable-R1 | 59.75 | 61.86 | 41.90 | 59.11 | 73.05 | **77.08** | 62.13 |
| CK-PLUG | 57.14 | 58.67 | 51.31 | 58.44 | **76.71** | 76.42 | 63.12 |
| SFT | 65.81 | **67.62** | 47.68 | 63.83 | 71.75 | 76.52 | 65.53 |
| **SPARK (本文)** | **69.30** | 63.86 | **52.91** | **65.55** | 74.17 | 75.99 | **66.96** |
| **Qwen-3-8B** / No-RAG | 21.53 | 49.76 | 6.22 | 28.07 | 56.52 | 23.70 | 30.97 |
| Vanilla-RAG | 78.81 | 75.05 | 60.22 | 70.99 | 81.07 | 84.32 | 75.08 |
| CoRect | 57.19 | 49.15 | 56.25 | 58.52 | 68.45 | 76.49 | 61.01 |
| CK-PLUG | 67.90 | 69.26 | 55.59 | 65.56 | 78.09 | 80.39 | 69.47 |
| IRCAN | 78.71 | 74.35 | 58.34 | 68.73 | 81.19 | 83.52 | 74.14 |
| SFT | 73.10 | **76.39** | 59.10 | 69.43 | 78.19 | **85.93** | 75.23 |
| Knowledgeable-R1 | 78.84 | 75.71 | 60.46 | 70.66 | 81.78 | 84.77 | 75.37 |
| **SPARK (本文)** | **79.08** | 76.27 | **60.93** | **71.57** | **82.28** | 85.50 | **75.94** |

在域外 ConfiQA 基准（EM）上，SPARK 在全部三个冲突子集均显著领先，而全参数 SFT 在 Qwen-3-8B 上出现严重退化：

| 骨干模型 | 方法 | MC (多冲突) | MR (多跳推理) | QA (单跳冲突) |
|---|---|---|---|---|
| Qwen-3-1.7B | Vanilla-RAG | 7.82 | 11.10 | 5.70 |
| Qwen-3-1.7B | SFT | 7.37 | 8.85 | 9.92 |
| Qwen-3-1.7B | Knowledgeable-R1 | 8.17 | 11.72 | 6.70 |
| Qwen-3-1.7B | **SPARK (本文)** | **10.00** | **14.20** | **10.80** |
| Qwen-3-8B | Vanilla-RAG | 18.45 | 21.34 | 27.17 |
| Qwen-3-8B | SFT | 7.80 | 11.70 | 12.60 |
| Qwen-3-8B | Knowledgeable-R1 | 14.72 | 20.83 | 19.42 |
| Qwen-3-8B | **SPARK (本文)** | **21.10** | **30.30** | **28.60** |

### 消融实验
在 HotpotQA、SearchQA 与 TriviaQA 三个代表性子集上的消融结果显示，输入相关的动态门控、GRPO 优化、忠实度奖励、格式奖励以及 $L_2$ 正则均不可替代：

| 配置 | Qwen-3-1.7B 均值 (F1) | Qwen-3-8B 均值 (F1) | 说明 |
|---|---|---|---|
| **SPARK (完整模型)** | **69.11** | **79.21** | 完整动态门控 + GRPO + 双奖励 + 正则 |
| Gate-SFT | 65.16 | 78.95 | 保留门控但改用 SFT，1.7B 掉点 3.95 |
| Static-Gate GRPO | 60.16 | 78.34 | 改为输入无关的静态偏置，1.7B 大跌 8.95 |
| w/o $L_2$ 正则 | 67.62 | 78.35 | 去掉门控 $L_2$ 正则，8B 鲁棒性下降 0.86 |
| w/o 忠实度奖励 | 65.20 | 78.40 | 仅保留格式奖励，1.7B 掉点 3.91 |
| w/o 格式奖励 | 66.96 | 78.37 | 仅保留忠实度奖励，结构稳定性下降 |

### 关键发现
- **动态实例级门控与 RL 优化是小模型跃升的核心**：在 Qwen-3-1.7B 上，将输入相关门控替换为静态标量（Static-Gate GRPO）导致均值暴跌 8.95 F1，将 GRPO 换成 Gate-SFT 也下跌 3.95 F1，证明知识参与度必须随样本与生成状态实时变化，且响应级 RL 比词元级 SFT 更契合潜变量优化。
- **极低参数开销下跨模型族可扩展且几乎无遗忘**：在扩展实验中，SPARK 在 Qwen-3-0.6B（28.7K 参数，0.0048%）、Llama-3.2-1B（32.8K，0.0027%）、Llama-3.2-3B（86.0K，0.0027%）和 Llama-3.1-8B（131.1K，0.0016%）上均显著超越 Vanilla-RAG（例如 Llama-3.2-1B 三数据集均值 F1 从 22.53 跃升至 54.25）。同时在 MMLU 5-shot 上，Qwen-3-1.7B 仅微降 1.2（60.24→59.04，而全参数 SFT 最高掉 5.1），Qwen-3-8B（74.79→74.66）与 Llama-3.1-8B（68.20→68.21）几乎零退化。
- **抗干扰（TN）场景收益最显著且内部机制高度自洽**：在分场景评测中，Qwen-3-8B 在「参数正确但上下文误导（TN）」场景下六个数据集 F1 普遍提升约 8–14 个点（如 TriviaQA 从 48.48 升至 62.79，HotpotQA 从 39.81 升至 52.11），同时在 TP 与 FP 场景保持领先或持平。机制分析进一步发现：冲突敏感神经元高度聚集在深层 FFN（1.7B 晚期层占比 61.7% vs 早期层 0.8%；8B 为 57.6% vs 0.1%），而 SPARK 学到的逐层参与偏离度 $|\alpha^{(l)}-1|$ 与该敏感神经元密度呈强正相关（1.7B $r=0.677$，8B $r=0.768$，均 $p<0.001$），说明 RL 策略自发聚焦到了真正承载冲突信号的深层 FFN。

## 亮点与洞察
- **范式转换：从「先定位再干预」到「全层潜策略参与」**。与其依赖脆弱的归因算法去猜哪几个神经元或层出了问题，不如把所有 FFN 的残差权重参数化为输入相关的连续策略，让端到端忠实度反馈自己决定每层的参与幅度；事后的 Welch $t$-test 分析还反过来验证了学到的策略确实自动对齐到了深层敏感神经元。
- **双向缩放 $\alpha \in (0, 2)$ 与恒等初始化的组合设计非常干净**。常规门控只允许抑制，隐含了「发生冲突就该压制内部知识」的片面假设；引入 $\lambda_\alpha=2$ 允许在检索噪声大时放大 FFN 贡献，而恒等初始化配合极小参数量（<0.01%）使插件式部署和零遗忘微调成为可能。
- **可迁移的轻量化内部调控思路**。这种「冻结骨干 + 残差支路极轻量标量/低秩门控 + 规则化 GRPO」的范式，很容易迁移到其他需要动态权衡内部先验与外部输入的场景，例如多模态 VLM 中的视觉-语言先验冲突（视觉幻觉）、长上下文推理中的注意力/记忆路由，或工具调用时的自主判断。

## 局限与展望
- **评测范围仍偏向开放域短答案 QA**：作者在局限中坦言，当前最系统的对比集中在 MRQA 与 ConfiQA 等短跨度 QA 基准上，在更嘈杂的真实多文档检索流水线、开放式长文本生成以及部分证据或跨跳矛盾等复杂冲突形态上的表现仍有待验证。
- **仅调制 FFN 残差支路，尚未协同调控注意力通路**：当前门控作用于 FFN 输出的标量缩放，没有直接干预负责上下文信息汇聚的注意力头；当检索证据本身很长或需要跨句整合时，联合调节注意力与 FFN 参与度可能是更有潜力的方向。
- **训练依赖 EM 规则奖励与离线自一致性构数**：忠实度奖励基于归一化精确匹配，直接迁移到自由问答、摘要或代码生成等无标准短答案任务时，需要替换为可验证语义判别器或更细粒度的事实核查奖励；同时自一致性筛选（5 次采样）对大规模训练集存在一定预处理成本。

## 相关工作与启发
- **vs ParamMute / CoRect（层级 FFN 干预）**：ParamMute 预先定位知识关键 FFN 并统一抑制，CoRect 在推理期通过上下文对比 logits 动态定位并修正 FFN 隐藏状态；两者仍受限于「先定位再硬干预」且在 Qwen-3-8B 上泛化不稳（CoRect 在 MRQA 均值掉至 61.01）。SPARK 改为全层可学习的连续参与策略并支持正向放大，以极低训练代价取得稳定领先。
- **vs CK-PLUG / IRCAN（解码与神经元级干预）**：IRCAN 通过归因定位并重加权上下文敏感神经元，CK-PLUG 在解码期调整词元概率分布；二者在大模型或跨任务上的增益波动较大。SPARK 将控制点放在结构清晰的 FFN 残差接口，用极少参数从数据中学习实例级动态仲裁。
- **vs 全参数 SFT / Knowledgeable-R1（微调类方法）**：SFT 在域内 MRQA 上有一定竞争力，但会显著损害 MMLU 通用能力（最高掉 5.1）且在域外 ConfiQA 上严重退化（8B 上 MC 仅 7.80）；Knowledgeable-R1 采用 LoRA 提升抗干扰能力，但在多冲突场景仍弱于 SPARK。SPARK 冻结全部骨干参数，以不到 0.01% 的额外参数同时实现了更强的域外泛化与近乎零遗忘。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 RAG 知识冲突从「先定位再干预」重构为全层 FFN 潜策略参与问题，双向门控与 GRPO 结合简洁优雅。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 6 个域内数据集、域外 ConfiQA、MMLU 防遗忘、跨 Qwen/Llama 两大家族多尺寸扩展以及深入的神经元机制分析，但缺少长文本开放生成与真实复杂检索管线评测。
- 写作质量: ⭐⭐⭐⭐⭐ 动机递进清晰、公式简洁克制、消融与机制可视化层层呼应，附录细节完整易于复现。
- 价值: ⭐⭐⭐⭐⭐ 仅需不到 0.01% 新增参数即可即插即用地提升离线 LLM 的 RAG 忠实度且不损通用能力，工程落地与后续方法迁移价值都很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] SeaKR: Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation](../../ACL2025/information_retrieval/seakr_self-aware_knowledge_retrieval_for_adaptive_retrieval_augmented_generation.md)
- [\[ACL 2025\] FaithfulRAG: Fact-Level Conflict Modeling for Context-Faithful Retrieval-Augmented Generation](../../ACL2025/information_retrieval/faithfulrag_fact_level_conflict.md)
- [\[ACL 2026\] Beyond Black-Box Interventions: Latent Probing for Faithful Retrieval-Augmented Generation](../../ACL2026/information_retrieval/beyond_black-box_interventions_latent_probing_for_faithful_retrieval-augmented_g.md)
- [\[NeurIPS 2025\] HyperGraphRAG: Retrieval-Augmented Generation via Hypergraph-Structured Knowledge Representation](../../NeurIPS2025/information_retrieval/hypergraphrag_retrieval-augmented_generation_via_hypergraph-structured_knowledge.md)
- [\[ACL 2025\] Accelerating Adaptive Retrieval Augmented Generation via Instruction-Driven Representation Reduction of Retrieval Overlaps](../../ACL2025/information_retrieval/accelerating_adaptive_retrieval_augmented_generation_via_instruction-driven_repr.md)

</div>

<!-- RELATED:END -->
