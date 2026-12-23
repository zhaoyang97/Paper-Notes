---
title: >-
  [论文解读] Predict, Don’t Iterate: Efficient Adaptive-Length Infilling for Diffusion Language Models
description: >-
  [EMNLP 2026][LLM 其他][扩散语言模型] 针对扩散语言模型（DLM）做文本填空时必须预设掩码长度且传统动态搜索开销巨大的难题，本文提出 PILL 框架，仅需两个额外前向传播（轻量隐状态长度探测 + 块因果事后选择）并结合免额外开销的多槽位位置内插并行解码，在完全无需预设初始长度的前提下全面超越 SOTA。
tags:
  - "EMNLP 2026"
  - "LLM 其他"
  - "扩散语言模型"
  - "文本填空"
  - "自适应长度生成"
  - "探测器"
  - "并行解码"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_nlp/predict_dont_iterate_efficient_adaptive_length_infilling_for_diffusion_language_/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_nlp/predict_dont_iterate_efficient_adaptive_length_infilling_for_diffusion_language_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Predict, Don’t Iterate: Efficient Adaptive-Length Infilling for Diffusion Language Models

**会议**: EMNLP 2026  
**论文**: https://aclanthology.org/2026.emnlp-main.1053/  
**代码**: [https://github.com/Hsu1023/PILL](https://github.com/Hsu1023/PILL)  
**领域**: LLM 其他  
**关键词**: 扩散语言模型, 文本填空, 自适应长度生成, 探测器, 并行解码  
**网页版**: [https://papernotes.org/EMNLP2026/llm_nlp/predict_dont_iterate_efficient_adaptive_length_infilling_for_diffusion_language_/](https://papernotes.org/EMNLP2026/llm_nlp/predict_dont_iterate_efficient_adaptive_length_infilling_for_diffusion_language_/)  

## 一句话总结
针对扩散语言模型（DLM）做文本填空时必须预设掩码长度且传统动态搜索开销巨大的难题，本文提出 PILL 框架，仅需两个额外前向传播（轻量隐状态长度探测 + 块因果事后选择）并结合免额外开销的多槽位位置内插并行解码，在完全无需预设初始长度的前提下全面超越 SOTA。

## 研究背景与动机
扩散语言模型（Diffusion Language Models, DLMs）通过全双向注意力机制以及任意顺序去噪逐步生成文本，天然打破了自回归模型（ARMs）因因果掩码只能从左向右生成、无法自然结合右侧上下文的限制。这一双向特性使其在文本填空（Infilling，即给定前缀 Prefix 和后缀 Suffix 生成中间跨度）任务中展现出独特优势。然而，标准 DLM 在推断前必须严格固定被掩码位置的 token 数量 $L$；而在实际代码补全或文本改写中，最优填空长度事先未知且极具实例特异性。更致命的是，DLM 填空质量对跨度长度极度敏感——掩码数量哪怕多一个或少一个 token，都会直接导致生成的代码出现语法截断、缩进混乱或语法错误。

现有的自适应长度扩散生成方案普遍受制于两大瓶颈。第一是初始长度敏感性：已有方法（如 CAL、DAEDAL）高度依赖预设的初始搜索长度，极易陷入初始长度附近的局部极小值中，导致性能随初始预设值上下剧烈颠簸。第二是推断效率极度低下：已有方案要么在去噪迭代过程中不断插入显式的单 token 长度增删操作，要么在多步去噪早期反复多次前向探测置信度以调整长度，这引入了大量的额外前向传播与计算开销，使得推理耗时成倍激增。

面对这一矛盾，本文抛弃了“在去噪过程中迭代搜索长度”的旧范式，提出“直接预测、无需迭代”的新范式。**核心 idea：利用双向注意力下单个掩码 token 隐状态直接探测最优长度，通过共享上下文与位置内插实现多候选长度并行解码，并设计块因果单前向事后打分选出最佳跨度，仅用两次额外前向开销即实现高精度无预设填空。**

## 方法详解

### 整体框架
PILL（Probing-based InfiLling with preset-Length-free decoding）由三个轻量级阶段构成，完全冻结底层 DLM 主干模型，无需微调：
1. **阶段 I：长度探测（Length Probing）**。在给定前缀 $P$ 与后缀 $S$ 之间插入单个掩码 token $[M]$ 构成探测序列，经过 DLM 的一次前向传播，通过轻量级 MLP 探测器直接预测目标长度 $\hat{L}$，并展开为局部候选集合 $\{\hat{L}-r, \dots, \hat{L}+r\}$。
2. **阶段 II：多槽位并行解码（Multi-slot Parallel Decoding）**。将 $N=2r+1$ 个候选长度打包在同一序列中，借助槽位隔离注意力掩码（Slot-wise Attention Mask）与无空隙位置标号线性内插设计，以接近单槽位解码的计算与显存开销，并行完成所有候选跨度的完整去噪。
3. **阶段 III：事后评估选择（Post-hoc Selection）**。针对 DLM 缺乏自回归概率打分的问题，构造块因果掩码序列，在仅需一次额外前向传播中同时衡量候选跨度的内部流畅度以及与真实后缀的自然衔接度，选出全局最连贯的最优填充跨度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入前缀 P 与后缀 S"] --> B["阶段 I：双向隐状态长度探测<br/>插入单掩码 token 经 MLP 预测目标长度 L_hat"]
    B --> C["候选长度窗口展开<br/>展开为 N = 2r + 1 个候选跨度长度"]
    C --> D["阶段 II：多槽位位置内插并行解码<br/>共享上下文 + 槽位注意力隔离 + RoPE 位置内插"]
    D --> E["阶段 III：单前向块因果事后选择<br/>内部连贯性评分 + 稀疏后缀延续性评分加权决策"]
    E --> F["输出最终最优填空跨度"]
```

### 关键设计

**1. 双向隐状态长度探测：彻底摆脱初始预设长度**
已有自适应方法（如 CAL）必须依赖人工预先设定一个初始掩码长度 $L_0$（如 4、8、16 或 32），然后在此基础上进行多步置信度微调搜索，其最终输出长度死死受限于初始选值。PILL 提出利用 DLM 本身的双向自注意力机制：在 $P$ 与 $S$ 之间只插入一个占位掩码 token $[M]$ 组成探测序列 $x_{\text{probe}} = P \oplus [M] \oplus S$。在底层主干中，这一单个掩码位置的隐状态 $h_{[M]}$ 会天然汇聚来自前缀和后缀的双向全局信息，成为“填空缺口应容纳多少内容”的强语义摘要。为了捕获边界过渡处的细粒度语义，PILL 将前缀最后 4 个 token、掩码 token 本身以及后缀前 4 个 token 的隐状态均值拼接起来构成特征向量 $h = [\text{MeanPool}(h_{p-4:p-1}); h_{[M]}; \text{MeanPool}(h_{s:s+3})] \in \mathbb{R}^{3d}$。随后通过一个仅 3 层的微型 MLP 回归器预测长度对数值：
$$\hat{L} = \left\lfloor \exp(f_\phi(h)) \right\rceil$$
预测对数长度既保证输出为正整数，又有效缓解了长尾长跨度的回归偏差。探测器仅需主干网进行一次前向计算，完全脱钩了对任何初始长度预设的依赖。

**2. 槽位隔离与位置标号线性内插：极低开销的无缝并行解码**
由于生成结果对长度极度敏感，探测出的 $\hat{L}$ 周围可能存在更优长度。PILL 取半径 $r$（默认 $r=2$）展开得到 $N=2r+1$ 个候选长度。若串行对每个候选分别解码，开销将翻倍。PILL 设计了多槽位共享上下文打包机制：将序列排布为 $P \oplus [M]^{\hat{L}} \oplus S \oplus [S_1] \dots [S_N]$，所有候选槽位共享前缀和后缀，并通过自定义槽位注意力掩码实现槽间互相不可见，仅独立关注共享上下文及各自槽位内部 token。
在针对不同长度分配位置 ID（Position IDs）时，作者发现了一个深刻的机制缺陷：若直接通过左对齐或右对齐填入 padding，会导致掩码槽与后缀（或前缀）之间产生位置 ID 断层；而基于 RoPE 的 DLM 会误将断层判定为“未被填补的空间”，从而引发严重的欠生成（Under-generation）。为此，PILL 提出了标号线性内插机制。设前缀末尾位置 ID 为 $p_P$，固定后缀起始于 $p_S = p_P + \hat{L} + 1$，对于长度为 $\ell_j$ 的槽位 $S_j$，其第 $k$ 个 token 的位置 ID 通过下式连续内插：
$$\text{pos}(S_j, k) = (p_P + 1) + (k - 1) \cdot \frac{\hat{L} - 1}{\ell_j - 1}$$
通过该设计，所有候选槽无论长度多长，均完整填满 $[p_P+1, p_S-1]$ 的位置区间，消除了任何位置空隙，且前缀/后缀与针对于共享掩码的 KV Cache 能够在去噪迭代中全量复用，解码 $N$ 个候选的总耗时相比单候选仅增加 3.4%。

**3. 块因果掩码与稀疏后缀打分：单前向完成无偏事后评估**
DLM 在生成时并不具备自回归的自左向右概率输出，在已固定的 token 上无法直接读取生成概率；而基于伪对数似然（PLL）的掩码重新打分需要对每个 token 做一次前向推断，计算开销不可承受。PILL 设计了一套精巧的块因果注意力掩码（Block-wise Causal Attention Mask），在单个前向传播中并行评估所有候选。
对于每个候选跨度 $C_j$，构造可见块 $v = C_j \oplus \tilde{S}$ 及对应的掩码探测块 $\mu$。通过严格的因果掩码控制：每个掩码探针 $\mu_k$ 严格只观察前缀 $P$ 和严格早于自己的可见上下文 $v_{<k}$，绝不允许探针看到 $v_k$ 本身或后续 token，从而在无标签泄露的前提下，单次前向直接读出真实上下文条件概率 $\log p_\theta(v_k \mid P, v_{<k})$。在此基础上，PILL 引入联合打分准则，将内部连贯性与后缀过渡衔接度加权结合：
$$j^\star = \arg\max_j \left[ \alpha \cdot \frac{1}{\ell_j}\sum_{k=1}^{\ell_j} \log p_\theta(c_k \mid P, c_{<k}) + (1-\alpha) \cdot \frac{1}{m}\sum_{t=1}^m \log p_\theta(\tilde{s}_t \mid P, C_j, s_{<t}) \right]$$
其中后缀评估采用稀疏策略（Sparse Suffix Selection），仅选取紧随其后的前几个 token（即 Suffix Head，承接过渡）以及在阶段 II 中受到跨度最高交叉注意力的显著 token（长程依赖关键变量），通常仅取 $m \in [4, 8]$ 个 token，有效避免无谓计算与远端噪声干扰。

### 损失函数 / 训练策略
PILL 的主干 DLM 保持完全冻结。仅有外挂的 3 层 MLP 长度探测器需要在辅助自监督数据上训练。训练数据包含代码语料（Py150、LeetCode、CodeContests）以及清洗后的自然语言语料（C4），共收集 196k 条样本，随机挖空连续 span 作为自监督目标，以 MSE 损失函数在单张 NVIDIA A40 上训练约 100 分钟（50 epochs，AdamW，学习率 $1 \times 10^{-3}$）。训练完成后，探测器参数永久固化，在推断时开箱即用。

## 实验关键数据

### 主实验
在涵盖通用与代码型、Dense 与 MoE 架构的 5 种前沿扩散大语言模型上，PILL 在 8 个代码及文本基准任务上均显著超越了包括固定长度基线 Backbone、单向扩展基线 DAEDAL 以及迭代搜索强基线 CAL 在内的所有对比方法。

| 模型与方法 | Human-S (Pass@1) | Human-M (Pass@1) | MBPP-S (Pass@1) | MBPP-M (Pass@1) | Java (Pass@1) | C/C++ (Pass@1) | WikiText (BLEU-2/ROUGE-L) | Arxiv (BLEU-2/ROUGE-L) |
|---|---|---|---|---|---|---|---|---|
| **LLaDA-8B-Base** | | | | | | | | |
| Backbone (Fixed Avg) | 44.68 | 15.92 | 37.45 | 20.45 | 34.09 | 34.84 | 19.90 / 34.48 | 13.23 / 30.30 |
| DAEDAL | 44.99 | 16.76 | 38.86 | 22.48 | 35.34 | 36.03 | 10.82 / 20.78 | 6.65 / 16.61 |
| CAL | 64.74 | 24.61 | 54.49 | 32.21 | 50.31 | 49.22 | 23.00 / 37.25 | 15.69 / 32.69 |
| **PILL (Ours)** | **71.35** | **28.20** | **57.49** | **38.19** | **57.10** | **54.57** | **29.29 / 44.96** | **20.28 / 39.82** |
| *PILL (Oracle)* | *81.90* | *38.54* | *71.56* | *50.92* | *60.98* | *60.08* | *41.51 / 56.76* | *29.35 / 50.43* |
| **LLaDA-MoE-Base** | | | | | | | | |
| Backbone (Fixed Avg) | 45.84 | 16.43 | 40.42 | 22.56 | 34.53 | 34.92 | 17.23 / 31.51 | 13.04 / 29.69 |
| CAL | 67.79 | 25.96 | 58.32 | 34.45 | 53.06 | 50.41 | 19.39 / 33.75 | 14.78 / 31.25 |
| **PILL (Ours)** | **71.44** | **31.92** | **58.52** | **43.12** | **55.76** | **55.23** | **25.76 / 41.84** | **19.13 / 38.30** |
| **Dream-Coder-7B** | | | | | | | | |
| Backbone (Fixed Avg) | 49.64 | 19.00 | 43.94 | 25.62 | 36.89 | 37.66 | - | - |
| CAL | 68.56 | 28.24 | 61.35 | 38.91 | 51.14 | 49.28 | - | - |
| **PILL (Ours)** | **71.35** | **32.14** | **62.59** | **47.28** | **59.87** | **59.01** | - | - |

在推断耗时方面，在 LLaDA-8B-Base 模型和 HumanEval-S 上，PILL 额外前向传播仅为 2.0 次，单样本耗时仅 1.18s（较固定长度 Backbone 的 1.10s 仅增 7%），而 CAL 则需 13.79 次额外前向、耗时 2.13s（+94%），DAEDAL 耗时 2.29s（+117%）。PILL 相比最强基线 CAL 实现了 **1.82× 的推理加速**。

### 消融实验
消融实验深入验证了阶段 II 的位置标号设计、阶段 III 事后选择策略及各模块计算开销：

| 消融配置维度 | 具体策略 / 变体 | Pass@1 / 关键表现 | 说明与影响 |
|---|---|---|---|
| **位置标号机制 (Stage II)** | 左侧对齐补齐 (Left-padding) | 28.2 (Oracle: 73.2) | 掩码与后缀间产生空隙，引发严重欠生成 |
| | 右侧对齐补齐 (Right-padding) | 31.6 (Oracle: 74.2) | 掩码与前缀间产生空隙，模型生成截断 |
| | **线性内插 (Interpolation, Ours)** | **51.6 (Oracle: 81.9)** | **消除位置断层，完全贴合 RoPE 特性** |
| | 独立单槽位真实解码 (Upper Bound) | 52.9 (Oracle: 83.6) | 证明多槽位并行几乎无质量损失（仅差 1.3） |
| **事后选择策略 (Stage III)** | 随机选择 (Random Candidate) | 51.62 | 无法有效从候选池中挑出正确跨度 |
| | 仅使用预测中心长度 ($\hat{L}$ only) | 66.02 | 证明探测器本身基准准，但缺乏候选容错度 |
| | 仅内部连贯打分 ($\alpha = 1.0$) | 69.02 | 局部通顺但容易忽略与后缀的连贯过渡 |
| | 仅后缀延续打分 ($\alpha = 0.0$) | 63.99 | 忽略自身逻辑连贯性，导致退化 |
| | **内部 + 后缀双重加权 ($\alpha = 0.5$)** | **71.35** | **兼顾局部语言通顺与后缀无缝承接** |
| **长度预测精度对比 (Stage I)** | CAL ($l=4$) | MAE 3.56 / Acc@5 79.1% | 依赖预设初值，在 $l=32$ 时 MAE 恶化至 24.13 |
| | **PILL (Ours, 无预设)** | **MAE 2.50 / Acc@5 86.4%** | **平均误差最低，86.4% 样本落在半径 2 窗口内** |

### 关键发现
- **多槽并行解码逼近独立解码上限**：消融显示多槽位在共享注意力掩码隔离下，其平均 Pass@1 达到 51.6，非常逼近单独为每个长度跑一次完整去噪的独立单槽上限 52.9，证实了槽位隔离机制在数学和表征层面的严格有效性。
- **位置 ID 空隙是扩散模型欠生成的根本元凶**：当使用传统 padding 产生位置空隙时，DLM 会直接把空隙当成待填补区域从而导致生成内容残缺（例如输出 2 个 token 的数字只输出了前一半）。通过将位置标号内插至全区间，生成质量提升了超过 20 个百分点。
- **误差瓶颈在选择而非生成**：在 PILL (Oracle) 设定下，候选集合的 Pass@1 高达 81.90，而 PILL 最终得分为 71.35。这表明多槽位候选已经近乎完美地覆盖了真实解，剩余的 10.5 点差距主要来自于 Stage III 打分选择器的甄别能力，这也为后续工作指明了主要上升空间。

## 亮点与洞察
- **将迭代搜索转为“单步回归预测 + 局部并行容错”**：以往方法在去噪流中动态增删 token 或反复评估早停，打破了 DLM 的去噪平衡。PILL 洞察到双向掩码隐状态本身蕴含充沛的全局容量信息，通过外挂微型探测器一步预测，将原本耗时数倍的试错开销压缩到了常数级的 2 次前向。
- **巧借连续 RoPE 的无空隙标号内插**：RoPE 旋转位置编码支持非整数坐标内插。PILL 利用该特性将离散的不同候选长度均匀拉伸映射到同一固定位置区间，不仅规避了 DLM 的空隙感知陷阱，更使得前缀和后缀的 KV 缓存能够被所有候选槽位完全无损共享。
- **解耦扩散模型打分难点的块因果掩码结构**：DLM 没有内置序列似然概率，直接逐词遮掩计算 PLL 开销过高。PILL 借助双向模型中的自定义单向因果注意力掩码，成功让模型在一次前向中同时完成多个候选的内部生成质量与后缀顺滑度评估，这一打分机制对扩散模型的推断期重排序与验证具有极强的通用迁移价值。

## 局限与展望
- **复杂结构与多跨度代码重构的泛化**：虽然论文在 MBPP 衍生任务上初步验证了多跨度填空，但在真实软件工程中的仓库级跨文件 Patch、嵌套括号跨度或非连续代码段生成场景下，单一长度探测器与内插机制尚需进一步适配。
- **超大规模扩散模型的验证缺口**：实验目前主要在 7B/8B 级别的 LLaDA 和 Dream 上完成，对于未来数十甚至上百 B 规模、或者具备隐空间思考（Latent Reasoning）机制的扩散大模型，其隐藏层语义能否保持如此线性的长度预测能力仍有待检验。
- **打分选择器（Stage III）与 Oracle 仍有提升裕量**：由于后验因果打分仅关注了前缀和部分显著后缀，未完全捕捉全双向联合似然，11.4% 的失败案例归因于选择器挑错了次优候选，未来可探索更轻量的高精度验证头。

## 相关工作与启发
- **vs CAL (Liu et al., 2026)**: CAL 通过在去噪初始的几个前向步中基于置信度进行网格搜索与长度启发式微调。其痛点在于对预设初始长度极度敏感（初始选 4 与 32 效果天差地别），且带来近 100% 的推断时间膨胀。PILL 彻底抛弃初始预设，用一次隐状态前向直接预测，时间增加仅 7% 且精度大幅领先。
- **vs DAEDAL (Li et al., 2025a)**: DAEDAL 通过在去噪过程中动态扩展画布来调整长度，但其本质是面向末尾追加（Append），对同时受前缀和后缀双向强约束的跨度填空无能为力，在文本填空基准上甚至显著劣于未做调整的基线模型。PILL 专注于填空设定，利用位置内插牢牢锚定前后文。
- **vs DreamOn (Wu et al., 2026)**: DreamOn 通过微调 DLM 主干模型、强行引入长度修改专用算子实现动态填空，存在修改主干通用能力、且需要高昂训练成本的隐患。PILL 完全冻结主干模型，依靠免调主干的轻量插件与推断期精巧注意力编排，做到了即插即用与跨领域强迁移。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙跳脱出传统的“迭代动态缩扩”思维，将自适应长度解耦为“探测预测 + 槽位内插并行解码 + 块因果单前向评估”，设计构思极其优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 5 大模型、8 种代码与文本基准、多语言扩展（Java, C/C++）以及深度的各阶段消融、失败模式统计与不确定性分析，证据链极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机与实验对照阐述极具说服力，图表清晰（尤其是位置空隙欠生成机制与注意力掩码的设计展示），方法推导严谨流畅。
- 价值: ⭐⭐⭐⭐⭐ 成功解决了 DLM 在文本编辑、代码 Infilling 关键场景中长期固有的“固定长度锁死”痛点，兼备无预设、即插即用与近乎零推理开销，实用落地价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Unlocking the Potential of Diffusion Language Models through Template Infilling](../../ACL2026/llm_nlp/unlocking_the_potential_of_diffusion_language_models_through_template_infilling.md)
- [\[ICLR 2026\] Don't Settle Too Early: Self-Reflective Remasking for Diffusion Language Models](../../ICLR2026/llm_nlp/dont_settle_too_early_self-reflective_remasking_for_diffusion_language_models.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](../../NeurIPS2026/llm_nlp/confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
