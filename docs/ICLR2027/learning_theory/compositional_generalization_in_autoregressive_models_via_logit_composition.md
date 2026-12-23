---
title: >-
  [论文解读] Compositional Generalization in Autoregressive Models via Logit Composition
description: >-
  [ICLR 2027][学习理论][组合泛化] 本文将扩散模型的投影组合理论推广到自回归 Transformer，提出在概率空间按似然比组合基座模型与专家模型的选择性组合算子，证明其在条件因子化、联合技能因子化与特征空间重参数化下的严格正确性及长度泛化保持性，并在合成字符替换与 Gemma 2 2B 数学/代码专家组合任务中验证了有效性。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "组合泛化"
  - "自回归模型"
  - "Logit 组合"
  - "投影组合"
  - "模型合并"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/compositional_generalization_in_autoregressive_models_via_logit_composition/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/compositional_generalization_in_autoregressive_models_via_logit_composition/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Compositional Generalization in Autoregressive Models via Logit Composition

**会议**: ICLR 2027  
**arXiv**: [2605.28304](https://arxiv.org/abs/2605.28304)  
**OpenReview**: [https://openreview.net/forum?id=nUFEYWpezx](https://openreview.net/forum?id=nUFEYWpezx)  
**领域**: 学习理论  
**关键词**: 组合泛化, 自回归模型, Logit 组合, 投影组合, 模型合并  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/compositional_generalization_in_autoregressive_models_via_logit_composition/](https://papernotes.org/ICLR2027/learning_theory/compositional_generalization_in_autoregressive_models_via_logit_composition/)  

## 一句话总结
本文将扩散模型的投影组合理论推广到自回归 Transformer，提出在概率空间按似然比组合基座模型与专家模型的选择性组合算子，证明其在条件因子化、联合技能因子化与特征空间重参数化下的严格正确性及长度泛化保持性，并在合成字符替换与 Gemma 2 2B 数学/代码专家组合任务中验证了有效性。

## 研究背景与动机
将多个各自掌握不同专长的生成模型在推理时组合成一个更强的模块化系统，是避免单一大模型重复联合训练的重要思路。在基于 Transformer 的自回归模型中，现有方案主要分为两类：参数空间方法（如权重插值、Task Arithmetic、TIES/DARE 等稀疏合并）通过加权平均或叠加任务向量融合微调检查点，但缺乏对融合后输出分布的理论保证；架构空间方法（如 Mixture-of-Experts 和基于路由的动态合并）依赖输入相关的门控机制选择子网络或参数子空间，通常不区分共享背景模型，也难以给出静态、显式的分布级组合规则。

另一方面，扩散模型社区已经证明线性组合不同模型的分数函数能够实现组合生成，Bradley 等人（2025）进一步提出了“投影组合”（projective composition）概念，并在因子化条件下严格刻画了分布级组合算子 $\mathcal{C}[(p_1,\dots,p_k,p_b)] \equiv p_b \prod_{i=1}^k (p_i / p_b)$ 的正确性。然而，这套理论并不能直接照搬到自回归语言模型中：自回归生成是逐步串行的，每一步的下一个词元分布都强依赖于不断演化的前缀历史，技能何时被触发往往取决于前面已经生成的推理步骤。

针对这一缺口，本文从分布空间而非参数空间切入，把扩散模型中的投影组合框架推广到逐词元自回归序列生成，并借此反观参数空间中的 Task Arithmetic 为何在特定条件下奏效。**核心 idea：在每一步解码时用共享基座模型 $p_b$ 归一化各专家模型的条件概率比值，构成静态的 Logit 级选择性组合算子 $\hat{p}$，并证明当各专家在词元位置、前缀触发区间或光滑特征空间上满足互不重叠的因子化条件时，组合模型能够精确保留每个专家在其专属子空间上的控制权，同时在条件一致时继承长度泛化能力。**

## 方法详解

### 整体框架
给定一个共享基座（背景）自回归模型 $p_b$ 以及 $k$ 个各自掌握不同专长的专家模型 $p_1, \dots, p_k$（假设共享同一词表并具有共同支撑集），本文构造组合模型 $\hat{p}$ 的方式是在推理阶段对所有模型并行维护各自的 KV 缓存，在每个解码步 $t$ 对各模型的条件对数概率执行显式加减运算并重新归一化，从而静态地将所有专家能力融合成单一的下一词元分布。在此之上，文章建立了一套从简单静态掩码到前缀依赖推理、再到抽象特征空间与参数空间类比的完整理论分析框架。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入提示 x 与历史前缀 y<t"] --> B["选择性 Logit 组合算子<br/>各专家对数概率求和减基座后重归一化"]
    B --> C["条件因子化与投影组合<br/>互不相交词元掩码 Mi 上精确保留各专家边缘分布"]
    C --> D["前缀依赖的联合技能因子化<br/>按停止时间区间 Ii 无冲突激活对应专家"]
    D --> E["特征空间不变性与长度泛化<br/>C1 可逆重参数化保持投影性质并传递目标长度行为"]
    E --> F["与参数空间模型合并的统一解释<br/>线性与切空间不相交支撑下等价于 Task Arithmetic"]
    F --> G["组合序列生成输出 y1:l"]
```

### 关键设计

**1. 选择性 Logit 组合算子：在概率空间实现无路由的静态分布融合**

为了克服参数合并缺乏输出分布保证以及 MoE 需要额外门控网络的问题，本文直接把扩散模型中的分布组合算子迁移到自回归解码的每一步。给定输入 $x$ 与历史前缀 $y_{1:t-1}$，组合模型 $\hat{p}$ 在第 $t$ 步的下一词元分布定义为：

$$\hat{p}(y_t \mid x, y_{1:t-1}) \coloneqq \frac{1}{Z_t(x, y_{<t})}\, p_b(y_t \mid x, y_{1:t-1}) \prod_{i=1}^{k} \frac{p_i(y_t \mid x, y_{1:t-1})}{p_b(y_t \mid x, y_{1:t-1})}$$

其中 $Z_t(x, y_{<t})$ 是词表上的归一化常数。在对数空间中，该算子等价于将各专家模型的条件对数概率相加并减去 $(k-1)$ 倍基座模型的条件对数概率，再通过 Softmax 归一化。当所有专家都不在当前位置发力（即 $p_i = p_b$）时，似然比自动约去为 1，组合分布退化回基座模型；当仅有一个专家偏离基座时，其余专家的比值全部抵消，由该专家完全主导当前步输出。

**2. 条件因子化与投影组合：刻画互不干扰的静态位置组合条件**

为了严格回答“什么时候组合结果算正确”，本文沿用投影组合（Projective Composition）的定义：给定一组投影算子 $\Pi_i$，若组合分布 $\hat{p}$ 经每个 $\Pi_i$ 推前后的边缘分布都与对应专家 $p_i$ 完全一致（即 $\Pi_i \# \hat{p} = \Pi_i \# p_i$），则称组合是正确的。

在此基础上，作者针对静态位置任务提出条件因子化假设（Definition 1）：序列索引 $[\ell]$ 可被划分为互不相交的专家掩码 $M_1, \dots, M_k$ 与背景掩码 $M_b$，使得每个专家 $p_i$ 在掩码 $M_i$ 之外完全退化为基座 $p_b$，且各子序列块在 $p_b$ 下相互独立、$y_{M_i}$ 与 $y_{M_i^c}$ 在 $p_i$ 下独立。Theorem 1 证明，只要满足该性质，任意时间步 $t$ 最多只有一个掩码处于激活状态，其余似然比全为 1 且未归一化得分天然满足归一化（$Z_t=1$），因此整条序列的联合分布精确分解为 $\hat{p}(y \mid x) = p_b(y_{M_b} \mid x)\prod_{i=1}^k p_i(y_{M_i} \mid x)$，直接构成关于 $\Pi_i(y)=y_{M_i}$ 的投影组合。

**3. 前缀依赖的联合技能因子化：将理论推广到多步推理等历史敏感场景**

在三角恒等式证明等真实多步推理任务中，哪项技能该在何时使用无法在输入阶段静态划定，而是取决于已经生成的推理前缀。为此，作者引入了面向序列似然的技能因子化（Definition 3）与联合因子化（Definition 4）：每个专家 $p_i$ 相对基座 $p_b$ 存在一对依赖前缀的停止时间 $(\tau_1^i, \tau_2^i)$，仅在其激活区间 $I_i = \{\tau_1^i+1, \dots, \tau_2^i\}$ 内偏离基座，在区间之外均与 $p_b$ 一致；若所有专家的激活区间两两不相交（$I_i \cap I_j = \emptyset$），即任意生成步至多触发一种专长技能，Theorem 2 证明组合模型 $\hat{p}$ 的序列似然会在每个 $I_i$ 上精确切换为对应专家 $p_i$，而在所有激活区间之外无缝回落到基座 $p_b$。

**4. 特征空间不变性与长度泛化：超越显式词元掩码并保持外推能力**

许多自然语言组合任务（例如融合两种写作风格）并不存在显式不相交的词元位置划分。利用组合算子的 1-齐次性与参数化无关性（Lemma 1），Theorem 3 证明只要存在某个可逆的 $C^1$ 特征映射 $\mathcal{D}$，使得各模型序列分布经 $\mathcal{D}$ 推前后在抽象特征空间中满足条件因子化，那么直接在原词元空间执行 Logit 组合同样等价于在特征空间完成投影组合，各专家依然在其专属特征维度上保持精确边缘分布。

进一步地，由于上述所有定理均对任意序列长度 $\ell$ 成立，作者得出条件长度泛化结论：只要因子化假设以及各子模型在各自任务上的表现能在目标外推长度 $\ell$ 上一致成立，组合模型 $\hat{p}$ 就能自动继承各组件在该长度上的泛化行为。不过作者也明确指出，这是一种条件迁移保证，本身并不证明任意微调 Transformer 必然具备外推能力。

**5. 与参数空间模型合并的统一解释：从 Logit 组合反推 Task Arithmetic 机理**

本文还建立了概率空间组合与参数空间合并之间的桥梁。Task Arithmetic 的权重更新公式 $\theta_{\text{merged}} = \theta_b + \sum_{i=1}^k (\theta_i - \theta_b)$ 在形式上与对数概率组合完全同构。在线性模型情形下，若各专家满足不相交坐标因子化（Definition 5，即每个 $f_i - f_b$ 仅在互不重叠的输出坐标上非零），则参数空间的 Task Arithmetic 与本文的输出空间组合严格等价；而在一般非线性神经网络情形下，Ortiz-Jimenez 等人（2023）在切空间中提出的不相交任务支撑条件正是这种局部非干扰结构的非线性对应物，从而为经验上行之有效的模型合并方法提供了统一的理论视角。

### 一个完整示例
以附录 C.1 的字符替换实验为例：设定词表为 26 个大写字母加空格，基座模型 $p_b$ 学习恒等映射（原样输出长度为 16 的输入字符串），专家 $p_1$ 学习将所有 `A` 替换为 `K` 而保持其余字符不变，专家 $p_2$ 学习将所有 `M` 替换为 `B` 而保持其余字符不变。推理时在每个字符位置并行计算 $\log \hat{p}_t = \log p_{1,t} + \log p_{2,t} - \log p_{b,t}$ 并取贪心解码。遇到字符 `A` 时，$p_2$ 与 $p_b$ 一致导致比值抵消，$\hat{p}$ 听从 $p_1$ 输出 `K`；遇到 `M` 时，$p_1$ 与 $p_b$ 抵消，$\hat{p}$ 听从 $p_2$ 输出 `B`；遇到其他字符时三者均一致，输出原字符。在未见随机字符串上，该组合取得了 100% 的双规则同步替换成功率。

### 损失函数 / 训练策略
本文的核心组合方法完全在推理阶段执行，不涉及组合后的重新训练。在合成字符替换验证中，三个小型 2 层 GPT-2 模型（`n_positions=32`, `n_embd=64`, `n_layer=2`, `n_head=2`）各自在 2,000 条长度为 16 的随机字符串样本上用 AdamW（学习率 $3 \times 10^{-4}$）和词元级交叉熵损失独立训练 5 个 epoch。在 LLM 评测中，直接加载 Hugging Face 上的 `google/gemma-2-2b` 作为基座以及 MergeBench 的 `gemma-2-2b_math` 和 `gemma-2-2b_coding` 作为专家，采用贪心解码（`MAX_NEW=512`，CUDA 上使用 `float16`），并对基座对数概率设置 $-10^4$ 下界截断以保证数值稳定性。

## 实验关键数据

### 主实验
在下游 LLM 评测中，作者使用 Gemma 2 2B 基座（$p_{\text{base}}$）组合数学专家（$p_{\text{math}}$）与代码专家（$p_{\text{coding}}$），在两个数学基准（GSM8K 8-shot flexible exact-match、MATH 2-shot boxed exact-match）和两个代码基准（HumanEval+、MBPP+ pass@1）上与各单模型基线对比（Table 1）：

| 数据集 | 指标 | $p_{\text{base}}$ | $p_{\text{coding}}$ | $p_{\text{math}}$ | 本文组合 $\hat{p}$ | 相对最佳专家变化 |
|--------|------|-------------------|---------------------|-------------------|--------------------|------------------|
| GSM8K | Flexible EM (%) | 3.2 | 3.2 | 50.2 | 41.2 | -9.0 |
| MATH | Boxed EM (%) | 16.3 | 16.7 | 25.5 | 24.2 | -1.3 |
| HumanEval+ | pass@1 (%) | 3.7 | 24.4 | 13.4 | **30.5** | +6.1 |
| MBPP+ | pass@1 (%) | 33.9 | 38.1 | 32.8 | **39.4** | +1.3 |

### 消融实验
论文未提供标准模块消融表，但报告了两项关键受控验证与扩展边界实验（Appendix C.1 与 C.2.2）：

| 实验设置 | 参与模型 | 关键指标 / 现象 | 说明 |
|----------|----------|-----------------|------|
| 合成字符替换（严格满足条件因子化） | $p_b$ (恒等) + $p_1$ (`A->K`) + $p_2$ (`M->B`) | 100% 准确率 | 在未见随机字符串上精确实现双规则组合，验证 Theorem 1 |
| LLM 双专家组合（近似因子化） | Gemma 2 2B + Math + Coding | 代码全面超越单专家，数学保留 82%–95% 性能 | HumanEval+ 提升 +6.1，MATH 仅降 1.3，GSM8K 降 9.0 |
| LLM 多专家扩展（$k > 2$） | Gemma 2 2B + 超过 2 个领域专家 | 生成质量急剧崩溃 | 完整代码生成后仍持续输出乱码，源于专家对 EOS 终止词元概率分布不一致 |

### 关键发现
- **互补技能带来正向协同**：在代码基准上，组合模型 $\hat{p}$ 不仅大幅超越基座，还在 HumanEval+（30.5 vs 24.4，+6.1）和 MBPP+（39.4 vs 38.1，+1.3）上反超专门的代码专家 $p_{\text{coding}}$，说明数学推理专家的加入对算法编程产生了正向迁移。
- **数学性能高度保留但存在轻微干扰**：在 MATH 上 $\hat{p}$ 达到 24.2（接近数学专家的 25.5），而在 GSM8K 上从 50.2 降至 41.2，表明真实微调 LLM 仅近似满足因子化条件，专家间在非目标区域仍有残余分布偏移。
- **多专家组合的终止不稳定瓶颈**：当专家数量超过 2 个时，各专家在何时输出结束符（EOS）上的分歧会在对数似然相加中被放大，导致续写词元仍保有不可忽略的概率质量，使解码器在答完题目后无法正常停止而退化为无意义输出。

## 亮点与洞察
- **将扩散模型的投影组合框架严格引入自回归序列生成**：不同于直觉式的 Logit 集成，本文把扩散分数线性组合背后的“投影组合”和“因子化条件”系统化地改写为词元掩码、前缀停止时间区间以及 $C^1$ 特征空间重参数化三个递进定理，清晰界定了静态分布组合不发生干扰的数学边界。
- **打通推理期 Logit 组合与参数期 Task Arithmetic 的理论联系**：论文敏锐指出 Task Arithmetic 的参数差分求和在形式上与对数概率的似然比组合一致，并在“线性不相交坐标”与“非线性切空间不相交支撑”两种设定下建立了精确对应，为理解模型合并为何有效提供了概率分布层面的新视角。
- **诚实揭示多专家解码的 EOS 冲突失效模式**：附录中记录的“超过两个专家时生成完答案继续输出乱码”是一个极具工程启发意义的诊断，说明未来将 Logit 组合扩展到多专家时，必须针对终止词元（EOS）或生成停止条件设计专门的对齐或门控校准机制。

## 局限与展望
- **强因子化假设与预训练现实的鸿沟**：作者坦承，所有理论保证都建立在严格的条件因子化或联合激活区间互不相交假设之上，但实际经预训练和微调得到的 LLM 往往存在表征纠缠，理论尚未解释为什么微调后的权重或分布会在实践里近似满足这些条件。
- **实证规模与对比基线非常有限**：LLM 实验仅在单一小参数基座（Gemma 2 2B）和一对专家（Math + Coding）上进行，既未与 Task Arithmetic、TIES-Merging、DARE 等主流参数合并方法做同台对比，也未给出 DExperts 或不同组合系数 $\alpha_i$ 的对比消融。
- **推理开销随专家数线性增长且难扩展至 $k > 2$**：推理期需要为基座和每个专家分别前向计算并维护独立的 KV 缓存，显存和算力成本为 $(k+1)\times$；同时缺少针对 EOS 分歧的稳定化方案。后续可探索带温度/权重调节的自适应缩放、仅在关键层或尾部词元介入的轻量组合，以及面向终止符一致性的门控机制。

## 相关工作与启发
- **vs Projective Composition of Diffusion Models (Bradley et al., 2025)**: 该工作在连续扩散模型中提出投影组合与因子化条件，刻画分数函数线性组合的正确性；本文将其推广到离散、串行且前缀依赖的自回归 Transformer，补充了基于停止时间的联合技能因子化（Theorem 2）和条件长度泛化分析。
- **vs Task Arithmetic / Tangent Space Merging (Ilharco et al., 2023; Ortiz-Jimenez et al., 2023)**: 参数合并方法直接在权重空间加减任务向量，推理零额外开销但缺乏对最终条件分布的直接控制；本文在概率/Logit 空间执行同构操作，虽然推理成本更高，却能给出精确的边缘分布保持定理，并反向解释了参数合并在支撑不相交时为何成功。
- **vs DExperts & Contrastive Decoding (Liu et al., 2021; Li et al., 2023)**: 两者同样通过专家与基座/反专家的 Logit 差值引导文本生成，但主要聚焦于单向风格控制或抑制幻觉的启发式解码；本文则针对多专长技能组合，建立了多专家同时无冲突协作的投影组合理论条件。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将扩散模型的投影组合理论清晰推广至前缀依赖的自回归模型，并与 Task Arithmetic 建立结构性联系，视角新颖。
- 实验充分度: ⭐⭐ 仅包含一个微型合成实验和单一 2B 模型上的双专家评测，缺少与参数合并方法的直接横向对比及多模型规模验证。
- 写作质量: ⭐⭐⭐⭐ 理论定义、递进定理、直观例子与附录证明组织清晰，且对假设边界与 $k>2$ 失败模式表述诚实。
- 价值: ⭐⭐⭐ 为自回归模型组合与模型合并的理论理解提供了简洁可复用的分析框架，但距离大规模多专家实用部署仍有明显距离。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Provable Compositional Reasoning via Curriculum Learning](provable_compositional_reasoning_via_curriculum_learning.md)
- [\[ICLR 2027\] Limitations on Autoregressive Token Generation via Sequential Sampling](limitations_on_autoregressive_token_generation_via_sequential_sampling.md)
- [\[ICLR 2026\] Memorizing Long-tail Data Can Help Generalization Through Composition](../../ICLR2026/learning_theory/memorizing_long-tail_data_can_help_generalization_through_composition.md)
- [\[ICLR 2027\] How Width and Data Shape Generalization Scaling Laws in Quadratic Neural Networks](how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network.md)
- [\[ICLR 2027\] Benign Overfitting Does Not Occur in Diffusion Models](benign_overfitting_does_not_occur_in_diffusion_models.md)

</div>

<!-- RELATED:END -->
