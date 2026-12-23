---
title: >-
  [论文解读] Learning with Multiple Correct Answers: Regret Bounds under Different Feedback Models
description: >-
  [NeurIPS 2026][学习理论][在线学习] 本文系统形式化了样本允许多个正确答案的在线多标签学习问题，针对错误未知、错误已知与集合值三种反馈机制，通过定义新型树状组合维度精确刻画了可实现设定的最优错误界，并在不可知设定中揭示出线性、次线性乃至常数阶悔界的分离现象。 现代生成式人工智能（如大语言模型文本补全、开放式问…
tags:
  - "NeurIPS 2026"
  - "学习理论"
  - "在线学习"
  - "多正确答案"
  - "反馈模型"
  - "悔界"
  - "Littlestone维度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/learning_theory/learning_with_multiple_correct_answers_regret_bounds_under_different_feedba/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/learning_theory/learning_with_multiple_correct_answers_regret_bounds_under_different_feedba/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning with Multiple Correct Answers: Regret Bounds under Different Feedback Models

**会议**: NeurIPS 2026  
**arXiv**: [2602.09402](https://arxiv.org/abs/2602.09402)  
**领域**: 学习理论  
**关键词**: 在线学习, 多正确答案, 反馈模型, 悔界, Littlestone维度  
**网页版**: [https://papernotes.org/NeurIPS2026/learning_theory/learning_with_multiple_correct_answers_regret_bounds_under_different_feedba/](https://papernotes.org/NeurIPS2026/learning_theory/learning_with_multiple_correct_answers_regret_bounds_under_different_feedba/)  

## 一句话总结
本文系统形式化了样本允许多个正确答案的在线多标签学习问题，针对错误未知、错误已知与集合值三种反馈机制，通过定义新型树状组合维度精确刻画了可实现设定的最优错误界，并在不可知设定中揭示出线性、次线性乃至常数阶悔界的分离现象。

## 研究背景与动机
现代生成式人工智能（如大语言模型文本补全、开放式问答、人机对话）与推荐检索任务中，同一个输入通常存在多个合理有效的输出候选，而传统单标签学习将正确性视为单一真值标签的范式已无法准确刻画这一现实。在这些前沿任务中，正确性本质上应当建模为目标集合中的成员关系，即多值假设空间将实例映射为有效标签的子集。然而，学习算法在与环境或人类交互时能够获取的监督信号强度各异：有时仅能观测到由专家演示的单一正确答案（错误未知反馈），有时在获得单样本演示的同时还能获知自身生成的回复是否被接受（错误已知反馈），而在信息最完备的理想场景下则能直接获取全部可接受标签集合（集合值反馈）。

以往理论研究多将多正确答案学习局限在有限假设类或特定弱反馈模式下，或者借用传统的单值在线分类理论。然而，单标签分类中可实现性往往能自然泛化到不可知设定并保证 $\tilde{\Theta}(\sqrt{T})$ 的标准悔界，但在多正确答案的复杂反馈交互下，这一经典规律是否依然成立、不同监督粒度如何定量影响学习器的累积损失与样本复杂度，此前缺乏系统严密的组合维度与泛化理论支撑。如果仍沿用传统的单值 Littlestone 维度或简单松弛子集关系，要么会导致不可知设定的对抗对手过于强大而使反馈信息完全失效，要么无法刻画无限假设类的可学习性边界。

本文的切入角度是直接面向多值假设类，将在线多标签预测构建为序贯对抗博弈，建立适应不同反馈机制的树状组合维度，并探索可实现错误界向不可知悔界的理论跨越。**核心 idea：针对错误未知、错误已知与集合值三种反馈模型分别构造新型组合维度 $\mathsf{LDunknown}$、$\mathsf{LDknown}$ 与 $\mathsf{LDset}$，不仅在可实现设定下建立极小极大最优错误界，更证明了不可知设定下三种反馈分别对应线性、次线性 $\tilde{O}(\sqrt{T})$ 与常数阶悔界的三重分离结构。**

## 方法详解

### 整体框架
在每一轮 $t \in [T]$ 中，环境选择输入实例 $x_t \in \mathcal{X}$ 以及可接受标签集合 $S_t \subseteq \mathcal{Y}$，并将 $x_t$ 呈现给学习器。学习器基于历史交互输出单个预测 $\hat{y}_t \in \mathcal{Y}$，并遭受指示损失 $\mathbb{I}[\hat{y}_t \notin S_t]$。随后对抗环境根据特定的反馈模型提供监督信息：在错误未知模型中仅揭示一个预设正例 $y_t \in S_t$；在错误已知模型中额外提供错误比特 $b_t = \mathbb{I}[\hat{y}_t \notin S_t]$；在集合值模型中直接揭示完整集合 $S_t$。学习器的目标是在可实现设定下最小化总错误数，在不可知设定下最小化与最优假设 $h^* \in \arg\min_{h \in \mathcal{H}} \sum_{t=1}^T \mathbb{I}[h(x_t) \neq S_t]$ 相比的累积悔。

整个理论框架由三个核心模块构成：首先通过包含历史错误偏置的组合树结构定义三种反馈对应的 Littlestone 维度；其次设计标准最优算法（Standard Optimal Algorithm, SOA）并证明其在可实现设定下的最优性；最后通过专家归约与权重多数表决机制，将可实现学习器泛化至不可知在线设定与离线批处理 PAC 泛化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入实例与多标签环境<br/>x_t 及真实集合 S_t ⊆ Y"] --> B["多模型组合维度定义<br/>LDunknown / LDknown / LDset"]
    B --> C["可实现标准最优算法<br/>极小极大消除版本空间与错误偏置更新"]
    C --> D["不可知在线悔界分析<br/>EXP4强盗归约与集合值加权多数表决"]
    D --> E["批处理PAC样本复杂度导出<br/>Freedman鞅差不等式 Online-to-Batch"]
```

### 关键设计

**1. 多模型组合维度定义：基于博弈树与动态错误偏置的维度刻画**

为了捕捉不同反馈信息下的极限博弈能力，本文针对性地设计了三种树状组合维度。对于集合值与错误已知模型，博弈树为完备 $|\mathcal{Y}|$ 叉树，沿路径的边对应学习器的预测 $\hat{y}_t$，节点存储实例与环境反馈；当且仅当存在假设 $h_\sigma \in \mathcal{H}$ 对沿途所有观测均一致且对所有预测均判定为错误（即 $\hat{y}_t \notin h_\sigma(\nu_x(\sigma_{<t}))$）时，该树被粉碎，最大粉碎深度分别定义为 $\mathsf{LDset}(\mathcal{H})$ 与 $\mathsf{LDknown}(\mathcal{H})$。而在错误未知模型中，由于学习器无法直接知晓自身预测是否命中，环境即使给出 $y_t \in S_t$ 也不必然能排除使得 $\hat{y}_t \in h(x_t)$ 的假设。为此引入错误偏置函数 $\mathsf{off}: \mathcal{H} \to \mathbb{N} \cup \{0\}$，其累积定义为：
$$\sum_{t=1}^T \mathbb{I}[\hat{y}_t \notin h_\sigma(\nu_x(\sigma_{<t}))] + \mathsf{off}(h_\sigma) \geq d$$
偏置函数 $\mathsf{off}(h)$ 精确记录了假设 $h$ 在历史中已经被验证犯错的累积次数，从而将不可观测的隐式错误状态转化为显式的剩余错误预算。由此定义的 $\mathsf{LDunknown}(\mathcal{H}, \mathbf{0})$ 首次将单正例反馈下的在线多标签可学习性从有限假设类推广至任意（可能无限的）假设类。

**2. 可实现标准最优算法：版本空间极小化极大消除与单调收敛**

在可实现设定（存在 $h^* \in \mathcal{H}$ 使得 $\forall t, h^*(x_t) = S_t$）下，本文为三种反馈设计了统一的 SOA 决策范式。以错误未知模型为例，算法维护活跃版本空间 $V_t \subseteq \mathcal{H}$ 和偏置状态 $\mathsf{off}_t$。接收到 $x_t$ 后，对每一个候选预测 $\hat{r} \in \mathcal{Y}$，算法虚拟计算如果环境揭示任意标签 $r \in \mathcal{Y}$ 时产生的新子类 $V_t^{(r)} = \{h \in V_t: r \in h(x_t)\}$ 以及更新偏置 $\mathsf{off}_t^{(\hat{r})}(h) = \mathsf{off}_t(h) + \mathbb{I}[\hat{r} \notin h(x_t)]$，并选择使最坏可能维度最小的候选作为预测：
$$\hat{y}_t = \arg\min_{\hat{r} \in \mathcal{Y}} \max_{r \in \mathcal{Y}} \mathsf{LDunknown}(V_t^{(r)}, \mathsf{off}_t^{(\hat{r})})$$
该设计利用了博弈树的子树拼接性质，证明了序列 $\mathsf{LDunknown}(V_t, \mathsf{off}_t)$ 随时间单调非递增，从而严格保证最坏情况总错误数恒不超过 $\min(\mathsf{LDunknown}(\mathcal{H}), T)$。对于错误已知和集合值模型，算法在发生实际错误时驱动相应维度严格下降至少 1，直至维度归零后所有剩余假设在当前实例上的交集非空，保证后续不再犯错。

**3. 不可知在线悔界分析：从不可学线性下界到非随机多臂强盗与常数阶上界**

在不可知设定下，三种反馈展现出剧烈的理论性能分歧。在错误未知模型下，构造单实例三标签反例证明了即便是大小仅为 3 且 $\mathsf{LDunknown}=1$ 的极小假设类，对抗者通过随机采样正例即可彻底掩盖未呈现集合的信息，迫使任何在线算法承受至少 $T/9$ 的线性悔界，表明可实现可学习性无法泛化至不可知环境。相反，在错误已知模型下，虽然反馈仍属部分信息，本文通过将子集历史索引 $I \subseteq [T]$（$|I| \leq \mathsf{LDknown}(\mathcal{H})$）上的 SOA 实例化为专家群，利用 EXP4 算法求解非随机多臂强盗博弈，消除了对未选动作真实奖励的依赖，证明了通用悔界上界：
$$\mathcal{R}_{\mathcal{A}}^{\mathrm{known}}(T, \mathcal{H}) \leq O\left(\sqrt{\mathsf{LDknown}(\mathcal{H}) |\mathcal{Y}| T \log T}\right)$$
在集合值模型下，针对满足特定重叠约束 $2|h'(x) \setminus h(x)| \leq |h(x)|$ 的假设族，设计了乘性权重表决算法（Algorithm 4），通过调整一致与不一致假设的加倍与折半更新规则，使势函数期望单调不增，惊人地实现了与时间 $T$ 完全无关的 $O(\log |\mathcal{H}|)$ 常数悔界；对一般假设类则实现了不依赖标签空间基数 $|\mathcal{Y}|$ 的 $O(\sqrt{\mathsf{LDset}(\mathcal{H}) T \log T})$ 悔界。

**4. 批处理 PAC 样本复杂度导出：基于 Freedman 鞅差不等式的在线到离线转换**

为将序贯博弈结果迁移至离线 PAC 学习，设计了随机化在线转批处理转换器 $\mathcal{A}_{\mathrm{o2b}}$，其在接收到大小为 $m$ 的样本集后均匀随机选取在线学习器历史中的某一个时步假设进行推断。利用 Freedman 鞅差序列集中不等式，克服了单正例指示损失的非独立性与有偏方差波动，严格约束了离线风险与在线累积错误之间的界限：
$$\mathbb{P}_{x \sim \mathcal{D}_{\mathcal{X}}}\left[\mathcal{A}_{\mathrm{o2b}}(U)(x) \notin h^*(x)\right] \leq \frac{1 + \sum_{t=1}^m \ell_t + 12 \log\left(\frac{2 \log m}{\delta}\right)}{m}$$
由此在可实现单正例反馈下，将样本复杂度严格绑定到组合参数 $m = O(\varepsilon^{-1}(\mathsf{LDunknown}(\mathcal{H}) + \log(1/\varepsilon\delta)))$，成功将前人仅在有限类下成立的样本复杂度推广至任意无限假设类。

## 实验关键数据

### 主实验
论文对三种反馈模型在不同学习设定下的核心理论指标进行了严格的数学推导与全景对比，下表展示了理论极小极大错误界与不可知最优悔界表现：

| 反馈模型 (Feedback Model) | 反馈监督信息 ($z_t$) | 可实现错误界 (Realizable Mistake Bound) | 不可知悔界 (Agnostic Regret Bound) | 标签空间依赖性 ($|\mathcal{Y}|$) |
|---|---|---|---|---|
| 错误未知 (Mistake-Unknown) | 单个正例 $y_t \in S_t$ | $\min(\mathsf{LDunknown}(\mathcal{H}), T)$ | 线性下界 $\Omega(T)$ (可达 $\geq T/9$) | 严重失真 (对抗环境可隐藏集合) |
| 错误已知 (Mistake-Known) | 正例 $y_t$ + 错误指示 $b_t$ | $\min(\mathsf{LDknown}(\mathcal{H}), T)$ | $\tilde{O}\left(\sqrt{\mathsf{LDknown}(\mathcal{H}) |\mathcal{Y}| T \log T}\right)$ | 次线性依赖 $O(\sqrt{|\mathcal{Y}|})$ |
| 集合值 (Set-Valued) | 完整集合 $S_t \subseteq \mathcal{Y}$ | $\min(\mathsf{LDset}(\mathcal{H}), T)$ | $\tilde{O}\left(\sqrt{\mathsf{LDset}(\mathcal{H}) T \log T}\right)$ 或 $O(1)$ | 独立于 $|\mathcal{Y}|$ (支持无限标签) |

### 消融实验
论文在第 5 节与附录中针对代表性反例假设类 $\mathcal{H}_3 = \{h_1, h_2, h_3\}$（在单点输入域 $\mathcal{X}=\{x\}$ 上分别预测 $\{2,3\}$、$\{1,3\}$、$\{1,2\}$）以及不同理论设计选择进行了对比分析：

| 机制配置 / 假设设定 | 核心评估指标 / 理论界 | 机制作用与对比说明 |
|---|---|---|
| 假设类 $\mathcal{H}_3$ (错误未知设定) | 累积悔 $\mathcal{R}_{\mathcal{A}}^{\mathrm{unknown}} \geq T/9$ | 维度 $\mathsf{LDunknown}=1$，但信息缺失导致不可知悔随时间线性发散 |
| 假设类 $\mathcal{H}_3$ (集合值设定，Algorithm 4) | 累积悔 $\mathcal{R}_{\mathcal{A}}^{\mathrm{set}} \leq \log_2(3) \approx 1.585$ | 维度 $\mathsf{LDset}=1$，完整集合反馈下乘性更新实现常数阶悔界 |
| 错误已知设定采用 EXP4 强盗算法 | 悔界 $O\left(\sqrt{\mathsf{LDknown} |\mathcal{Y}| T \log T}\right)$ | 解决无法观测未选标签损失的局部反馈问题，相比单标签基线仅差 $\tilde{O}(\sqrt{\log T})$ |
| 悔定义消融：真值损失 vs 子集损失 (式 2.8) | 子集定义下悔界 $\geq T/2$ | 若用 $h(x_t) \nsubseteq S_t$ 作为比较基准，对抗者填充随机负样本即可让反馈完全无效 |
| 批处理学习泛化：有限类 vs 无限类 | 样本数 $O(\varepsilon^{-1}(\mathsf{LD} + \log(1/\varepsilon\delta)))$ | 摆脱了先前对 $\log |\mathcal{H}|$ 的依赖，对任意有界组合维度的假设类均成立 |

### 关键发现
- 维度单调层级：对于任意有限假设类，其组合维度天然满足 $\mathsf{LDset}(\mathcal{H}) \leq \mathsf{LDknown}(\mathcal{H}) \leq \mathsf{LDunknown}(\mathcal{H}) \leq \log_2 |\mathcal{H}|$；且三者归零的充要条件完全相同，即所有假设在所有点上的交集处处非空。
- 可实现与不可知割裂：错误未知模型在可实现设定下具有有限错误界，但在不可知设定下即便 $|\mathcal{H}|=3$ 也会退化出 $\Omega(T)$ 线性悔，打破了单标签统计学习中“可实现可学必能不可知弱学习”的经典推论。
- 标签空间维度依赖：错误已知模型因受制于局部强盗反馈，其悔界显式包含 $\sqrt{|\mathcal{Y}|}$；而集合值模型通过多标签全观测直接消除了对标签空间基数的依赖，使其能够直接适用于连续或超大规模输出空间。

## 亮点与洞察
- 创新性地在博弈树定义中引入动态错误偏置函数 $\mathsf{off}(h)$，将无反馈错误场景下的历史隐式惩罚形式化为严格的剩余错误预算，一举解决了无限假设类在单正例弱反馈下的错误界刻画难题。
- 揭示了多正确答案在线学习中悔界的三重相变现象（线性、次线性 $\tilde{O}(\sqrt{T})$ 与常数阶 $O(1)$），证明了多正例结构在集合值反馈下具备单标签学习不可能具备的“零增长悔”潜力。
- 将错误已知反馈巧妙归约为非随机多臂强盗与 EXP4 算法，将局部部分可观测性转化为专家顾问问题，给大模型用户对齐与强化学习在线反馈提供了严密的理论分析工具。

## 局限与展望
- 算法的计算复杂度较高：SOA 算法依赖在每一轮枚举评估所有子树的极小极大 Littlestone 维度，在一般无限类上计算上是不可行的（NP-hard 或更高复杂度），未给出高效多项式时间近似实现。
- 损失函数仅考虑二值命中指标 $\mathbb{I}[\hat{y}_t \notin S_t]$，未考虑语言生成等任务中普遍存在的连续语义相似度或加权代价度量。
- 理论假设环境为最坏情况对抗生成，未能结合强化学习中常见的马尔可夫决策过程或隐式结构化状态转移。

## 相关工作与启发
- **vs Joshi et al. (2025) [11]**: 该工作首次探讨了演示数据下的错误未知在线多标签学习，但结论严格受限于有限假设类且使用了易偏向无用大集合的基准悔定义；本文给出了任意假设类的上下界完备刻画，并修正了不可知悔界定义。
- **vs Raman et al. (2024) [20]**: 他们研究了集合值反馈下的在线学习，但其假设类局限于单标签预测器；本文全面推进至多值假设映射 $h: \mathcal{X} \to 2^{\mathcal{Y}}$，并证明了在重叠几何结构下存在常数悔界的全新性质。
- **vs Daniely et al. (2015) [5] & Hanneke et al. (2023) [6]**: 经典多分类在线学习中单标签假设类的悔界严格固定在 $\Theta(\sqrt{\mathsf{LD} \cdot T})$；本文证明多正确答案结构打破了这一刚性束缚，呈现出更丰富且与反馈紧密相关的复杂理论谱系。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统建立多正确答案下三种反馈的组合维度与最优错误界，发现常数悔界现象。
- 实验充分度: ⭐⭐⭐⭐ 纯理论工作，理论证明严密完整，包含紧致的反例与下界构造，缺少实证模拟。
- 写作质量: ⭐⭐⭐⭐⭐ 概念动机直观，数学定义严谨清晰，从可实现到不可知及批处理层层推进。
- 价值: ⭐⭐⭐⭐⭐ 为大模型指令微调、RLHF多答案评估与在线偏好对齐奠定了坚实的统计学习理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] The Sample Complexity of Multiple Change Point Identification under Bandit Feedback](https://papernotes.org/NeurIPS2026/learning_theory/the_sample_complexity_of_multiple_change_point_identification_under_bandit_feedb/)
- [\[NeurIPS 2026\] Online Set Learning from Precision and Recall Feedback](https://papernotes.org/NeurIPS2026/learning_theory/online_set_learning_from_precision_and_recall_feedback/)
- [\[NeurIPS 2026\] Learning Distributions from Multiple Data Providers](https://papernotes.org/NeurIPS2026/learning_theory/learning_distributions_from_multiple_data_providers/)
- [\[NeurIPS 2026\] From Average Sensitivity to Small-Loss Regret Bounds under Random-Order Model](https://papernotes.org/NeurIPS2026/learning_theory/from_average_sensitivity_to_small_loss_regret_bounds_under_random_order_model/)
- [\[ICLR 2026\] Learning to Answer from Correct Demonstrations](../../ICLR2026/learning_theory/learning_to_answer_from_correct_demonstrations.md)

</div>

<!-- RELATED:END -->
