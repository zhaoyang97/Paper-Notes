---
title: >-
  [论文解读] Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers
description: >-
  [NeurIPS 2026][学习理论][梯度汇] 本文从反向传播视角揭示因果注意力汇在反向求导时会引发严重的梯度向首 Token 聚集（梯度汇），而 RMSNorm 的雅可比压缩性质使得网络自发涌现巨量激活作为梯度调节器以稳定残差流传输；据此设计的 V-scale 梯度阀干预成功解耦了双汇现象。 在大语言模型与 Trans…
tags:
  - "NeurIPS 2026"
  - "学习理论"
  - "梯度汇"
  - "注意力汇"
  - "巨量激活"
  - "预归一化"
  - "反向传播"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/learning_theory/attention_sinks_induce_gradient_sinks_massive_activations_as_gradient_regulators/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/learning_theory/attention_sinks_induce_gradient_sinks_massive_activations_as_gradient_regulators/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers

**会议**: NeurIPS 2026  
**arXiv**: [2603.17771](https://arxiv.org/abs/2603.17771)  
**OpenReview**: [https://openreview.net/forum?id=c49EUKrp1G](https://openreview.net/forum?id=c49EUKrp1G)  
**论文**: [https://arxiv.org/abs/2603.17771](https://arxiv.org/abs/2603.17771)  
**代码**: [https://github.com/LARS-research/GradientSink](https://github.com/LARS-research/GradientSink)  
**领域**: 学习理论  
**关键词**: 梯度汇, 注意力汇, 巨量激活, 预归一化, 反向传播  
**网页版**: [https://papernotes.org/NeurIPS2026/learning_theory/attention_sinks_induce_gradient_sinks_massive_activations_as_gradient_regulators/](https://papernotes.org/NeurIPS2026/learning_theory/attention_sinks_induce_gradient_sinks_massive_activations_as_gradient_regulators/)  

## 一句话总结
本文从反向传播视角揭示因果注意力汇在反向求导时会引发严重的梯度向首 Token 聚集（梯度汇），而 RMSNorm 的雅可比压缩性质使得网络自发涌现巨量激活作为梯度调节器以稳定残差流传输；据此设计的 V-scale 梯度阀干预成功解耦了双汇现象。

## 研究背景与动机
在大语言模型与 Transformer 架构的研究中，首 Token 处常同时观察到两个显著且伴生的极端 Token 现象：一是注意力汇（Attention Sinks），即少数首部 Token 即使缺乏语义信息，也会吸引大量因果注意力权重；二是巨量激活（Massive Activations），即残差流与 MLP 隐层在对应位置产生极大异常激活范数。由于这两个现象与长文本流式推理的 KV 缓存保留、低比特量化（如 W8A8、W4A16）中的离群值阻碍息息相关，学界此前普遍尝试从前向计算视角进行解释，例如将注意力汇视作 Softmax 归一化约束下的“空操作（no-op）”沉降槽，或将巨量激活视作促进注意力汇形成的诱因。

然而，现代主流的开源语言模型均采用 Pre-RMSNorm 残差块架构。在预归一化设定下，注意力子层与 MLP 子层的输入都会被 RMSNorm 强行标准化，这意味着局部注意力计算和前向分支更新绝大部分只取决于隐状态的方向，而与残差流原始激活范数的大小几乎完全解耦。因此，纯粹从前向视角极难令人信服地解释：为什么预训练模型会顽固且自发地在汇 Token 处演化出数个数量级的极高范数激活？这一训练动态的物理起因长期悬而未决。

本文打破了局限于前向图视角的传统惯性，转而从反向传播动力学进行严谨推导。在因果掩码的下三角注意力矩阵作用下，所有后续位置的 Query 均会把注意力权重回拨给首 Token；反向传播计算梯度时，该注意力权重矩阵发生转置，导致后续所有 Token 的上游损失信号全部沿着 Value 路径聚焦回撤至首 Token，形成极度集中的“梯度汇（Gradient Sink）”。**核心 idea：注意力汇在反向传播中必然引发反向梯度汇聚（梯度汇），而 RMSNorm 雅可比矩阵对输入的逆范数衰减特性，使得网络自适应演化出巨量激活充当局部梯度调节器，以吸收反向梯度过载并保护残差流传输稳定。**

## 方法详解

### 整体框架
本文构建了“正向注意力汇 $\to$ 反向梯度汇 $\to$ RMSNorm 逆范数压缩 $\to$ 巨量激活演化”的理论闭环，并据此提出了针对 Value 路径的反向传播干预机制 V-scale。

整个分析与干预流线包含三个紧密衔接的层级：首先在反向求导链式法则中解析注意力权重的双向路由机制，揭示 Value 路径聚集了绝大部分反向梯度，构建梯度汇定量指标；随后从理论上证明 Pre-RMSNorm 的反向雅可比算子范数反比于输入激活的均方根模长，确立巨量激活压制局部梯度的机制角色；最后在 Value 投影与聚合之间引入以范数为控制变量的梯度阀门 V-scale 及其纯反向对照组（Backward-Only Control），在保持前向注意力分布不变的同时精准切断首 Token 的梯度过载。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["前向计算：因果掩码注意力"] --> B["1. 梯度汇机制分析<br/>反向转置导致 Value 路径梯度集中"]
    B --> C["2. RMSNorm 逆范数压缩机制<br/>雅可比谱界与输入模长成反比"]
    C --> D["3. V-scale 梯度阀干预<br/>基于 Value 模长自适应削弱反向梯度"]
    D --> E["4. 纯反向对照验证<br/>Stop-gradient 解耦前向值与反向雅可比"]
```

### 关键设计

**1. 梯度汇机制分析：注意力转置引起的 Value 路径反向聚集**
针对注意力汇如何反哺反向传播的物理过程，本文分析单头注意力前向聚合 $y_t = \sum_{j \le t} a_{tj} v_j$。当对 Value 状态 $v_s$ 计算上游损失 $\mathcal{L}$ 的梯度时，由链式法则可得精确恒等式：
$$
\nabla_{v_s} \mathcal{L} = \sum_{t=s}^{T-1} a_{ts} g_t
$$
其中 $g_t = \nabla_{y_t} \mathcal{L}$ 为上游输出梯度。当 $s=0$ 对应首 Token 时，每一行后续 Token 均分配大量注意力质量 $a_{ts}$，注意力矩阵转置使得所有 $t \ge s$ 的上游梯度被加权汇入 $v_s$。在统计假设 $g_t = \mu + \varepsilon_t$ 下，设注意力列和为 $M_s = \sum_{t=s}^{T-1} a_{ts}$、二阶矩为 $S_s = \sum_{t=s}^{T-1} a_{ts}^2$，则其梯度二阶矩满足：
$$
M_s^2 \|\mu\|_2^2 \le \mathbb{E}_A \left[ \|\nabla_{v_s}\mathcal{L}\|_2^2 \right] \le M_s^2 \|\mu\|_2^2 + \sigma^2 S_s + \rho(M_s^2 - S_s)
$$
相干分量随着列注意力总量 $M_s^2$ 剧烈放大。与此同时，Key 路径梯度依赖于投影项加权且受内积缩放，而 Query 路径由于因果截断首位置梯度严格为零（$\nabla_{q_0} \mathcal{L} = 0$）。这从理论上解释了实测中 Value 路径首 Token 梯度比其他位置高出 1~2 个数量级、承载最大梯度汇冲击的核心机理。

**2. RMSNorm 逆范数压缩机制：大激活作为自适应梯度调节器**
针对 Value 汇聚产生的巨大局部梯度为何未摧毁残差流的问题，本文推导了 Pre-RMSNorm 的反向传播映射。记 $y = \mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\mathrm{rms}(x)}$，其中 $\mathrm{rms}(x) = \sqrt{\frac{1}{d}\|x\|_2^2 + \epsilon_{\mathrm{rms}}}$。其雅可比矩阵为：
$$
J_{\mathrm{rms}}(x) = \frac{1}{\mathrm{rms}(x)} \operatorname{diag}(\gamma) \left( I - \frac{xx^\top}{d \cdot \mathrm{rms}(x)^2} \right)
$$
因此雅可比算子范数严格满足：
$$
\|J_{\mathrm{rms}}(x)\|_{\mathrm{op}} \le \frac{\|\gamma\|_\infty}{\mathrm{rms}(x)}
$$
当分支反向梯度 $g_y = \nabla_y \mathcal{L}$ 传回残差流时，$\nabla_x \mathcal{L} = J_{\mathrm{rms}}(x)^\top g_y$。为保证残差流梯度平稳落在目标阈值 $\tau$ 之内，充要安全条件为 $\mathrm{rms}(x) \ge \frac{\|\gamma\|_\infty}{\tau} \|g_y\|_2$。这表明模型在训练更新中，唯有在首 Token 处自发将输入残差模长拉升至巨量级别，才能通过雅可比分母强制压缩数个数量级的超额分支梯度，防止残差流发生灾难性梯度膨胀（实测 Change 指标维持在 1 附近）。

**3. V-scale 梯度阀干预：基于 Value 模长的局部平滑门控**
基于注意力汇 Token 的 Value 模长普遍显著小于普通语义 Token（$\|v_0\|_2 \ll \bar{\|v_t\|}_2$）的经验事实，本文提出在注意力值聚合前插入径向收缩映射，充当梯度安全阀：
$$
\hat{v}_j = \phi(\|v_j\|_2^2) v_j, \quad \phi(r) = \frac{r}{r + C}
$$
其中标量阈值参数化为 $C_{\ell,h} = d_{\mathrm{model}} \cdot d_{\mathrm{head}} \cdot \sigma^2 \exp(\theta_{\ell,h})$，初始时 $\theta_{\ell,h}=0$ 恰好对齐初始化时 Value 的均方模长。该映射不仅在前向平滑收缩低能 Value，其雅可比在正交子空间上特征值为 $\lambda_\perp = \frac{r}{r+C}$，在径向方向上特征值为 $\lambda_\parallel = \frac{r^2+3Cr}{(r+C)^2}$。当首 Token 具有极小模长 $r \ll C$ 时，反向梯度被直接压制：
$$
\|\nabla_v \mathcal{L}\|_2 \lesssim \frac{3\|v\|_2^2}{C} \|\nabla_{\hat{v}} \mathcal{L}\|_2 \ll \|\nabla_{\hat{v}} \mathcal{L}\|_2
$$
反之，普通语义 Token 由于 $r \gg C$，其特征值趋近于 1，梯度传输不受扰动。

**4. 纯反向对照验证：彻底排除前向数值改变的干扰**
为了严格检验“巨量激活是由反向梯度过载诱发”这一因果机制，排除前向 $\hat{v}$ 改变对模型表征的直接修正，设计了 Backward-Only（BO）控制实验。借助 Stop-gradient 算子实现前向无感、反向注入：
$$
\hat{v}_{\mathrm{BO}} = \operatorname{sg}(v) + \phi(\|v\|_2^2)v - \operatorname{sg}(\phi(\|v\|_2^2)v)
$$
在前向计算中，缩放项完全对消得到 $\hat{v}_{\mathrm{BO}} \equiv v$，模型前向表征与原生 Baseline 保持绝对数学一致；在反向传播中，自动微分引擎则精准应用 $J_\phi(v)$ 雅可比门控。该设计能在前向完全不破坏原有数值通路的严苛控制下，单一变量测试反向梯度切断对巨量激活涌现的抑制效能。

### 损失函数 / 训练策略
模型预训练采用标准的自回归交叉熵损失 $\mathcal{L}$，基于 AdamW 优化器（$\beta_1=0.9, \beta_2=0.95$），权重衰减为 0.1，学习率采用余弦退火调度，并在前 1000 步进行线性预热。对于 V-scale 模型，可学习参数 $\theta_{\ell,h}$ 与主干参数同步优化，每层每个注意力头仅增加 1 个标量参数。

## 实验关键数据

### 主实验
在 1B 参数模型基线与引入 V-scale 的全量预训练对比中，跨越标准全精度（bfloat16）与四种主流后训练量化方案（SmoothQuant W8A8、BNB W4A16、GPTQ W4A16、AWQ W4A16），在长文本多键检索（Multi-Key Needle-in-a-Haystack）任务上进行了 55 个随机种子的全面评测。在原生上下文（1024、2048）与 YaRN 扩展上下文（4096、8192）下均取得一致提升。

| 量化方案 | 评估上下文 | Baseline 1B (Native / 8k) | V-scale 1B (Native / 8k) | 精度提升 (8k 上下文) |
|---|---|---|---|---|
| bfloat16 (原生) | 1024 / 2048 / 4096 / 8192 | 67.96% / 65.04% / 48.00% / 48.32% | 73.88% / 71.64% / 56.16% / 62.00% | +13.68% |
| SmoothQuant (W8A8) | 1024 / 2048 / 4096 / 8192 | 64.44% / 61.64% / 45.76% / 48.96% | 71.64% / 69.60% / 52.88% / 57.64% | +8.68% |
| BNB (W4A16) | 1024 / 2048 / 4096 / 8192 | 66.16% / 61.60% / 42.72% / 47.56% | 74.04% / 70.56% / 55.88% / 62.60% | +15.04% |
| GPTQ (W4A16) | 1024 / 2048 / 4096 / 8192 | 66.20% / 63.00% / 45.20% / 46.72% | 67.88% / 65.56% / 51.16% / 58.96% | +12.24% |
| AWQ (W4A16) | 1024 / 2048 / 4096 / 8192 | 63.96% / 61.68% / 42.52% / 47.04% | 66.84% / 67.76% / 49.64% / 58.48% | +11.44% |

在常规语言建模基准上（1B bfloat16），V-scale 维持了相当的困惑度（Wiki Perplexity 22.84 vs 22.83，Lambada Perplexity 15.27 vs 15.91），并在常识与推理任务中表现出显著增益，如 ARC-C 准确率从 24.91% 提升至 27.05%，BoolQ 准确率从 51.38% 跃升至 56.27%，COPA 准确率从 69.00% 提升至 70.00%。

### 消融实验
消融实验聚焦于梯度汇强弱及双汇现象解耦度，在 0.3B 模型上对比了 Baseline、全量 V-scale 与纯反向控制组（Backward-Only Control）：

| 实验配置 | 梯度汇比率 $R_{GS}(0)$ 中位数 | 首 Token 汇概率 (Sink Rate) | MLP 输出激活范数下降 | 机制解耦结论 |
|---|---|---|---|---|
| 0.3B Baseline | 40.3 | ~1.0 (全层高度集中) | 基线基准 (存在极端离群点) | AS 与 MA 强共存，伴随强梯度汇 |
| 0.3B V-scale (Full) | 5.6 | ~1.0 (保留且略有强化) | 显著下降 (尤其首 Token MLP 输出) | 梯度汇显著削弱，AS 完好保留，MA 被抑制 |
| 0.3B Backward-Only | 8.2 | ~1.0 (全层高度保留) | 同样显著下降 (与 Full 趋势高度一致) | 仅凭反向梯度门控即足以阻断 MA 生成 |

### 关键发现
- **纯反向干预足以抑制巨量激活**：Backward-Only 实验有力证实，无需更改前向表征数值，单凭在反向传播中削弱 Value 路径回传梯度，就能显著抑制首 Token 处 MLP 与残差流的巨量激活，确立了梯度汇诱导巨量激活的因果关系。
- **注意力汇与巨量激活成功解耦**：实验表明注意力汇机制依然完整保留（甚至在部分深层注意力汇率有轻微提升），证明巨量激活并非形成注意力汇的前向必备先决条件。
- **抵抗粗粒度静态量化崩塌**：在严格的校准静态 W8A8 激活量化下，Baseline 模型由于极端离群值导致量化网格崩塌，2048 上下文检索准确率归零；而 V-scale 模型由于成功消除了 MLP 下投影处的异常离群范数，依然保留了高水平的检索性能。

## 亮点与洞察
- **颠覆前向视角的反向因果建模**：首次将 Pre-norm Transformer 中困扰学界已久的“巨量激活”物理起因，归结为反向传播中因果注意力转置引发的“梯度汇”，将大激活定位为网络抵抗局部梯度膨胀的自发防御调节机制。
- **优雅的纯反向验证范式**：通过设计基于 stop-gradient 的 Backward-Only 控制实验，在完全不改变模型前向计算图与前向数值输出的前提下完成因果反事实推断，极具实验说服力。
- **可复用的极简单参数梯度阀**：V-scale 每头仅引入一个标量，利用 Value 向量的模长作为天然开关，自适应识别注意力汇 Token，既未破坏 Softmax 注意力分布，又实现了对低能 Token 反向激增梯度的平滑限流。

## 局限与展望
- **模型架构受限于稠密自回归语言模型**：当前推导与实验主要在预归一化（Pre-RMSNorm）Llama 类稠密自回归架构上展开，尚未在多专家混合架构（MoE）或多模态 Transformer（如 ViT / VLM）中进行跨结构推广检验。
- **单针检索中较难模板出现偶发退化**：在部分复杂的单针 Needle-in-a-Haystack 任务及特定极低比特（如 AWQ W4A16 配合 YaRN）长文本拓展下，观察到个别精度的波动，说明值状态缩放与位置插值算法之间的细微耦合机制仍待进一步探索。
- **未穷尽数据分布与优化器因素**：分析重点落在架构内在梯度流动上，未将不同分词器前缀策略（如强制 `<bos>`）、数据混合比例以及优化器二阶动量状态对梯度汇形成的潜在次级影响完全解耦。

## 相关工作与启发
- **vs StreamingLLM (Xiao et al., 2024) & KVSink (Su et al., 2025)**：他们聚焦于注意力汇在前向 KV 缓存保留和推理阶段的功能价值，发现首 Token Value 模长异常低；本文则揭示这一特征在反向传播中作为梯度汇源头的负面效应，形成了完整的正反机制拼图。
- **vs Massive Activations (Sun et al., 2024)**：他们发现激活离群点并尝试在前向通过抑制离群值来探究其与注意力汇的共存；本文指出了其在 Pre-norm 下前向解释的局限，明确论证了其在反向传播中作为 RMSNorm 梯度抑制调节器的本质。
- **vs Softpick (Zuhri et al., 2026) & Value-state Gating (Bu et al., 2025)**：他们试图通过修改 Softmax 操作符或添加前向注意力门控强行消除注意力汇；而本文的 V-scale 旨在保留对模型推理至关重要的注意力汇前提下，精准治理梯度汇和巨量激活。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从反向传播视角洞察并建立了梯度汇与巨量激活之间的因果解释链条，机制极具独创性。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 0.1B~1B 自研模型与 7B~9B 开源模型，配有精巧的 Backward-only 因果消融与长文本量化检验。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严丝合缝，理论界限清晰，实证度量与实验对照设计极为严密。
- 价值: ⭐⭐⭐⭐⭐ 对理解 Transformer 训练内部动力学、指导无离群值可量化模型架构设计提供了极高价值的理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] On the Convergence of Multicalibration Gradient Boosting](https://papernotes.org/NeurIPS2026/learning_theory/on_the_convergence_of_multicalibration_gradient_boosting/)
- [\[ICLR 2026\] Continuum Transformers Perform In-Context Learning by Operator Gradient Descent](../../ICLR2026/learning_theory/continuum_transformers_perform_in-context_learning_by_operator_gradient_descent.md)
- [\[NeurIPS 2026\] In-Expectation Convergence of Stochastic Gradient Methods under Heavy-Tailed Noise](in_expectation_convergence_of_stochastic_gradient_methods_under_heavy_tailed_noi.md)
- [\[NeurIPS 2026\] Is $\sqrt{d}$ Separation Necessary for Gradient EM to Learn Gaussian Mixtures in High Dimensions?](https://papernotes.org/NeurIPS2026/learning_theory/is_sqrtd_separation_necessary_for_gradient_em_to_learn_gaussian_mixtures_in_high/)
- [\[ICLR 2026\] Transformers Trained via Gradient Descent Can Provably Learn a Class of Teacher Models](../../ICLR2026/learning_theory/transformers_trained_via_gradient_descent_can_provably_learn_a_class_of_teacher_.md)

</div>

<!-- RELATED:END -->
