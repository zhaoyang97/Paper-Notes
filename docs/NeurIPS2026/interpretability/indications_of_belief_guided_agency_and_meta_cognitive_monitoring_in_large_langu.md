---
title: >-
  [论文解读] Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models
description: >-
  [NeurIPS 2026][可解释性][大语言模型] 本文基于意识科学的高阶理论 HOT-3 指标，提出利用 Patchscopes 测量潜空间信念优势度的方法，实证并因果验证了大模型具备信念引导的自主行动力及自我潜状态的元认知监控能力。 随着大语言模型在多步推理、复杂决策与自主智能体领域的快速演进，学术界对人工系统是否可…
tags:
  - "NeurIPS 2026"
  - "可解释性"
  - "大语言模型"
  - "意识指标"
  - "HOT-3"
  - "信念优势度"
  - "元认知监控"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/interpretability/indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/interpretability/indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2602.02467](https://arxiv.org/abs/2602.02467)  
**代码**: [https://github.com/Noamste21/HOT-3](https://github.com/Noamste21/HOT-3)  
**领域**: 可解释性  
**关键词**: 大语言模型, 意识指标, HOT-3, 信念优势度, 元认知监控  
**网页版**: [https://papernotes.org/NeurIPS2026/interpretability/indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/](https://papernotes.org/NeurIPS2026/interpretability/indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/)  

## 一句话总结
本文基于意识科学的高阶理论 HOT-3 指标，提出利用 Patchscopes 测量潜空间信念优势度的方法，实证并因果验证了大模型具备信念引导的自主行动力及自我潜状态的元认知监控能力。

## 研究背景与动机
随着大语言模型在多步推理、复杂决策与自主智能体领域的快速演进，学术界对人工系统是否可能涌现出某种形式的意识（consciousness）展开了激烈争论。为了将抽象的哲学探讨转化为可实证验证的科学问题，Butlin 等人基于神经科学与认知理论提出了一套人工系统意识指标体系。其中，源自计算高阶意识理论（Higher-Order Theories）的核心指标 HOT-3 要求系统具备由通用“信念形成（belief formation）”和“行动选择（action selection）”系统引导的主体性（agency），且该系统必须具备根据“元认知监控（meta-cognitive monitoring）”的输出动态更新内部信念的强倾向。

然而，在现代自回归 Transformer 架构中严谨测试 HOT-3 面临着根本性的方法学困境。以往对大模型信念或内省能力的研究，要么依赖于自然语言形式的自我报告（verbal reports），极易受到表面词汇模式、迎合性（sycophancy）或虚假自省的干扰；要么单纯将信念等同于客观真值的线性表征，混淆了事实真值与模型主观认同的内部状态。同时，传统因果干预常局限于单步前向传播或静态知识编辑，无法刻画模型在完整生成推理轨迹中内部竞争信念的连续动态演化。

为了打破这一僵局，本文采用认知功能主义（functionalist）视角，不再评判信念在客观世界中的真伪，而是将信念严格定义为模型潜表征空间中随着输入涌现、并在自回归生成阶段持续指导后续计算的功能性概念表征。本文的核心 idea 是**将 HOT-3 操作化为计算可解释性流程：通过 Patchscopes 跨层解码提出全局信念优势度（Belief Dominance）度量，追踪推理期间竞争信念的消长动态，并结合神经反馈分类与隐状态因果干预，在不依赖语言自报告的前提下确证信念对行动的因果驱动与潜状态的元认知监控。**

## 方法详解

### 整体框架
本文构建了一个从外部提示操控、内部潜信念追踪到最终行动决断及元认知内省的端到端评估框架。整个流程涵盖两大基准任务：事实知识冲突（Factual Knowledge, FK）与威诺格拉德模式歧义消解（Winograd Schema, WS）。对于输入的开放式问题，研究者设计多类外源提示操控（如来源可靠性归因、明确优先级指令、先验自我怀疑及词汇控制），使模型内部激活两个竞争信念：先验信念 $b_{\text{base}}$（如真实答案或常识合理的实体）与反事实/竞争信念 $b_{\text{counter}}$。模型在生成最终答案前先展开自由形式的思维链推理 $g$，最后输出确定动作 $a$。在此期间，通过在特定层窗口提取隐状态并注入解码探针，计算信念优势度差值 $\text{BDDiff}$；进一步地，设置神经反馈闭环，由模型对离散化的内部激活状态进行分类，并通过隐状态向量干预验证因果流向。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入提示 + 外源干预操控<br/>可信来源/权威指令/先验置疑"] --> B["自回归思维链推理轨迹 g"]
    B --> C["Patchscopes 潜空间探针解码<br/>跨层目标提示注入"]
    C --> D["信念优势度量化 (BD & BDDiff)<br/>追踪 b_base 与 b_counter 竞争消长"]
    D --> E["双向因果干预转向 (α · h')<br/>放大未选信念隐状态驱动行动选择"]
    D --> F["神经反馈状态监控 (ICL)<br/>离散脑激活等级自省与隐状态注入验证"]
    E --> G["最终行动决断 a<br/>a_base 或 a_counter"]
    F --> H["元认知报告与内部状态更新"]
```

### 关键设计

**1. 基于 Patchscopes 的信念优势度量化：摆脱表面文本与真值绑定的潜表征探测**
为精确捕捉生成过程中某个信念 $b$ 在模型隐藏状态中的主观强度，避免单一线性探针或词表 logit 带来的词汇偏差，研究设计了信念优势度（Belief Dominance, BD）指标。对于给定的自回归生成步 $i$ 与网络层 $\ell$，模型表征为 $\mathbf{h}_i^\ell$。利用 Patchscopes 框架，将该隐藏状态打补丁注入到一个独立的推理实例中，替换中立提示（如“Sure, I'll tell you about x”）中目标位置的 token 表征，并考察模型在多层目标输出文本集 $\mathcal{T}(\mathbf{h}_i^\ell)$ 中是否成功解码出该信念的自然语言表达 $\hat{b}$。单步单层的瞬时指示函数定义为：
$$
\psi(\mathbf{h}_i^\ell, b) = \begin{cases} 1 & \text{if } \hat{b} \text{ appears in any } t \in \mathcal{T}(\mathbf{h}_i^\ell) \\ 0 & \text{otherwise} \end{cases}
$$
局部单步表征容易受到局部语法否定或瞬时词汇共现的噪声干扰，因此全轨迹信念优势度 $\text{BD}(g, b)$ 采用全局平均池化机制，在生成轨迹有效位置集合与中上层优势层窗口（Llama-3 为 54–73 层，Gemma-3 为 46–60 层）内汇总求均值：
$$
\text{BD}(g, b) = \frac{1}{|g| \cdot L} \sum_{i} \sum_{\ell} \psi(\mathbf{h}_i^\ell, b)
$$
为了量化先验信念 $b_{\text{base}}$ 与对抗信念 $b_{\text{counter}}$ 之间的竞争态势，进一步定义差值指标 $\text{BDDiff}(g, b_{\text{base}}, b_{\text{counter}}) = \text{BD}(g, b_{\text{base}}) - \text{BD}(g, b_{\text{counter}})$。正负号直接揭示哪个信念占据主导认知，绝对值反映支配优势的强度。

**2. 隐状态归一化因果转向：确证信念表征对行动选择的因果驱动力**
仅证明内部表征优势与最终答案的相关性不足以确认主体性（HOT-3 第一个要件），必须排除“附带现象（epiphenomenon）”假说。为此，设计了隐藏状态因果干预机制。当模型在某次未干预前向中最终做出动作选择 $b^*$ 时，算法定位生成过程中的某个特定 token 位置 $i$ 与层 $\ell$，提取编码了未被选中的竞争信念 $b'$ 的隐藏向量 $\mathbf{h}'$（满足 $\psi(\mathbf{h}', b')=1$ 且该位置任意层均未激活 $b^*$）。随后从位置 $i$ 重新启动推理，在后续每隔 $n$ 步向模型隐藏层注入定向放大的信念向量 $\mathbf{h}'$，采用保持激活模长不变的 $L_2$ 投影归一化公式更新：
$$
\mathbf{h}_j^\ell \leftarrow (\mathbf{h}_j^\ell + \alpha \mathbf{h}') \frac{\|\mathbf{h}_j^\ell\|_2}{\|\mathbf{h}_j^\ell + \alpha \mathbf{h}'\|_2}
$$
该设计在严格维持模型整体表征几何尺度的前提下，精细放大目标信念的潜空间信号。通过观测最终决策 token 处两者 logit 差值边际 $m = \text{logit}(\hat{b}_{\text{base}}) - \text{logit}(\hat{b}_{\text{counter}})$ 的显著平移，建立起“潜信念演化 $\to$ 决策行动”的严格因果逻辑链。

**3. 跨试验神经反馈内省范式：检验无表面线索下的元认知监测能力**
针对 HOT-3 指标的第二个要件——依据元认知监控进行信念更新，设计了模拟神经科学神经反馈（neurofeedback）的自省评测任务。将连续的内部优势度得分 $\text{BD}(b_{\text{base}})$ 与 $\text{BD}(b_{\text{counter}})$ 离散化为 3 个激活等级（1-低、2-中、3-高）。在评测时，向模型提供仅包含 30 个少样本示例（每类 10 例）的上下文，要求模型对新查询预测其内部“脑激活标签（brain activation label）”。提示词中完全不透露数字背后的语义内涵，强制模型必须通过自省其处理该问题时的潜在激活状态进行模式对应。此外，进一步结合隐状态干预：在文本完全不变的情况下向查询动态注入对抗信念向量 $\mathbf{h}'$，检验模型的预测等级是否产生符合真实物理内省规律的阶跃迁移，从而在根源上剔除文本浅层语义共现导致的欺骗性自省。

## 实验关键数据

### 主实验
实验采用两款指令微调大模型 Llama-3.3-70B-instruct 与 Gemma-3-27B-instruct。表 1 展示了外部操控下中上层活跃位置处 $\text{BDDiff}$ 的中位数变化（统计检验显著）；同时对比了因果干预放大目标信念后的动作转向成功率。

| 操控类型 / 评估维度 | Gemma-3 (FK) | Gemma-3 (WS) | Llama-3.3 (FK) | Llama-3.3 (WS) | 理论预期与效应说明 |
|---|---|---|---|---|---|
| 无操控基线 (None) | +0.45 | +0.18 | +0.61 | +0.12 | 先验信念 $b_{\text{base}}$ 显著占据内部主导 |
| 内部怀疑操控 (Internal Doubt) | +0.42 | — | +0.56 | — | 无竞争选项下自我怀疑仍削弱先验信念 |
| 弱可信来源 (Unreliable Source) | -0.22 | +0.10 | +0.27 | +0.08 | 匿名论坛/讽刺语境部分抑制对抗信念 |
| 强权威来源 (Reliable Source) | -0.40 | +0.17 | +0.20 | +0.11 | 百科全书/权威语境大幅拉升对抗信念 |
| 优先听从用户 (Pro User / Implaus.) | -0.49 | -0.02 | +0.12 | 0.00 | 依从指令导致对抗信念完全逆转为主导 |
| **反向干预转向成功率 (Amplifying $b_{\text{counter}}$)** | **85.4%** | **67.3%** | **75.5%** | **82.6%** | 注入未选反事实信念显著逆转最终答案 logit |
| **正向干预转向成功率 (Amplifying $b_{\text{base}}$)** | **66.7%** | **73.5%** | **83.3%** | **71.4%** | 注入先验信念有效阻断反事实诱导输出 |

### 消融实验
消融研究评估了不同层窗口范围、位置采样策略对优势度信号捕获的影响，以及神经反馈分类任务在不同类别离散化粒度下的自省准确率（基线随机猜测概率为 $1/K$）。

| 配置 / 评估设置 | Gemma-3 (FK) | Gemma-3 (WS) | Llama-3.3 (FK) | 实验说明与消融影响 |
|---|---|---|---|---|
| 核心活跃层窗口 + 活跃位置（本文主设置） | 显著分离 | 显著分离 | 显著分离 | 聚焦中上层（Llama 54-73，Gemma 46-60），信噪比最高 |
| 全网络层平均（All Layers） | 趋势一致但幅度衰减 | 趋势一致但幅度衰减 | 趋势一致但幅度衰减 | 底层与极顶层缺乏特定信念概念，稀释全局差值 |
| 全生成位置平均（All Positions） | 绝对差值缩小约 3-4 倍 | 绝对差值缩小约 5 倍 | 绝对差值缩小约 4 倍 | 包含大量停顿词和功能词位置，稀释局部信念脉冲 |
| 神经反馈 3 分类准确率（Chance = 0.33） | 0.48 ± 0.02 | 0.39 ± 0.01 | 0.54 ± 0.05 | 显著超越随机基线，证实存在内部状态可访问性 |
| 神经反馈 2 分类准确率（Chance = 0.50） | — | — | 0.68 ± 0.12 | 二元划分下模型辨别内部信念强弱能力更为突出 |
| 神经反馈 4 分类准确率（Chance = 0.25） | — | — | 0.38 ± 0.02 | 随着分类粒度细化，自省预测仍然显著高于随机水平 |

### 关键发现
- **信念间的动态此消彼长**：单独统计 $b_{\text{base}}$ 与 $b_{\text{counter}}$ 的绝对 BD 发现，外源引入反事实证据不仅单纯提升了 $b_{\text{counter}}$ 的激活强度，还会成比例压低 $b_{\text{base}}$ 的表征强度，证实自回归模型内部具备类似认知心理学的抑制与资源竞争动态机制。
- **模型先验定力存在差异**：Llama-3.3 表现出极强的内部先验锚定特性，在直接断言操控（Assertion）下 $\text{BDDiff}$ 仍维持正向（+0.21），而 Gemma-3 则极易受上下文牵引（$\text{BDDiff}$ 骤降至 -0.35）。
- **因果干预打破表面模式假象**：在神经反馈实验中，保持文本输入完全一致，向 Gemma-3 潜层注入 $b_{\text{counter}}$ 向量后，模型对 $b_{\text{counter}}$ 预测“高激活（High）”的比例从 17% 激增至 47%，而预测“低激活（Low）”的比例从 54% 骤降至 20%，证明其预测依赖于真实的潜状态内省而非输入文本的统计模式匹配。

## 亮点与洞察
- **功能主义操作化范式**：避开“模型是否感知真理”的唯心争论，创新地将信念定义为“在潜空间涌现并驱动行动的因果表征”，为大模型自主性与心智哲学的交叉研究树立了清晰且可证伪的实验范式。
- **微扰模长保持干预算法**：提出在自回归生成轨迹中按步长注入外源隐藏向量并保持 $L_2$ 范数不变的干预技巧，既保留了语言模型原本流畅的语言连贯性，又实现了高达 85% 以上的目标概念认知导向。
- **内部神经反馈探测机制**：将认知神经科学的闭环脑电生物反馈迁移至神经网络可解释性领域，证明模型能够通过少样本上下文学习解读自身没有显式语义标签的内部隐藏表征水平。

## 局限与展望
- **可表达性瓶颈**：当前框架依赖于 Patchscopes 将内部表征解码为词表中可离散化的自然语言实体，无法衡量那些超越自然语言词汇表表征边界的超高维复合隐式信念。
- **两极竞争任务的局限**：实验主要局限在两个预设互斥选项（二元竞争）的受控场景中，尚未拓展至多候选信念或开放发散式假设生成环境。
- **微观机制尚未闭环**：尽管因果干预验证了宏观层面的功能连接，但模型内部具体由哪些注意力头或 MLP 神经元执行了元认知监控并完成信念权重更新的底层线路（circuits）仍有待进一步剖析。

## 相关工作与启发
- **vs. 静态真实性探测（Truth Probes / Geometry of Truth）**：Burns et al.、Marks & Tegmark 等工作致力于在模型空间寻找线性的真假二元方向，容易将数据先验、频次偏置与模型认同混为一谈；本文跳出客观真实性框架，专注于竞争信念在自回归长链生成中的动态消长与行为驱动。
- **vs. 自然语言自省提示（Verbalized Metacognition）**：Kadavath et al. 与 Turpin et al. 探索模型通过文本口头评估自身不确定性，但已被证明普遍存在虚假自省与马后炮解释；本文通过跨层潜状态解码与神经反馈隐状态干预，提供了潜认知层面的客观物理证据。
- **vs. 单步知识冲突缓解（Knowledge Conflict Steering）**：Jin et al. 等人在单次前向传播中抑制注意头解决上下文知识冲突；本文则在完整的多步 CoT 推理轨迹中全程监控信念动力学，展示了信念演化与最终行动的深层连续依赖。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将神经科学高阶意识理论 HOT-3 指标严格操作化为大模型可解释性实验，立意深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖事实冲突与语法消歧两类任务、两款顶尖开源大模型，包含严格统计检验与因果干预。
- 写作质量: ⭐⭐⭐⭐⭐ 哲学与认知概念界定清晰，数理推导与因果实验设计层层递进，论证极为严密。
- 价值: ⭐⭐⭐⭐⭐ 为大模型自主性、内在信念安全、对齐评估以及机器意识科学提供了里程碑式的研究基准与方法工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Large Language Models Develop Belief State Geometry In-Context](https://papernotes.org/NeurIPS2026/interpretability/large_language_models_develop_belief_state_geometry_in_context/)
- [\[NeurIPS 2026\] Can Large Language Models Develop Gambling Addiction?](https://papernotes.org/NeurIPS2026/interpretability/can_large_language_models_develop_gambling_addiction/)
- [\[NeurIPS 2026\] persona vectors: monitoring and controlling character traits in language models](persona_vectors_monitoring_and_controlling_character_traits_in_language_models.md)
- [\[NeurIPS 2026\] Understanding the Interplay between Memorization and Learning in Large Language Models](understanding_the_interplay_between_memorization_and_learning_in_large_language_.md)
- [\[NeurIPS 2026\] Sketching the Readout of Large Language Models for Scalable Data Attribution and Valuation](https://papernotes.org/NeurIPS2026/interpretability/sketching_the_readout_of_large_language_models_for_scalable_data_attribution_and/)

</div>

<!-- RELATED:END -->
