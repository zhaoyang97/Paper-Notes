---
title: >-
  [论文解读] A Theory of Platonic Representations in Language Models
description: >-
  [ICLR 2027][可解释性][柏拉图表示假说] 本文提出多语言随机层级模型（MRHM）并用置信传播（BP）构造解析理论网络，从第一性原理统一解释了多语言语言模型中间层跨语言几何相似性、坐标对齐条件以及逐层新颖性提取等核心现象，并在预训练大模型上验证了理论预测。 近年来，柏拉图表示假说（Platonic Represen…
tags:
  - "ICLR 2027"
  - "可解释性"
  - "柏拉图表示假说"
  - "多语言大语言模型"
  - "置信传播"
  - "随机层级模型"
  - "逐层新颖性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/a_theory_of_platonic_representations_in_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/a_theory_of_platonic_representations_in_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Theory of Platonic Representations in Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.07168](https://arxiv.org/abs/2610.07168)  
**OpenReview**: [https://openreview.net/forum?id=fxtLdanc2R](https://openreview.net/forum?id=fxtLdanc2R)  
**代码**: [https://github.com/d-doshi/platonic.git](https://github.com/d-doshi/platonic.git)  
**领域**: 可解释性  
**关键词**: 柏拉图表示假说, 多语言大语言模型, 置信传播, 随机层级模型, 逐层新颖性  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/a_theory_of_platonic_representations_in_language_models/](https://papernotes.org/ICLR2027/interpretability/a_theory_of_platonic_representations_in_language_models/)  

## 一句话总结
本文提出多语言随机层级模型（MRHM）并用置信传播（BP）构造解析理论网络，从第一性原理统一解释了多语言语言模型中间层跨语言几何相似性、坐标对齐条件以及逐层新颖性提取等核心现象，并在预训练大模型上验证了理论预测。

## 研究背景与动机
近年来，柏拉图表示假说（Platonic Representation Hypothesis）指出不同模态或不同语言上训练的神经网络会在内部趋同于共享的现实表示。在多语言大语言模型中，研究者已经积累了五类稳定的经验观察：跨语言表示既保留语言特有信息又存在共享语义结构；翻译句对的表示相似性在网络中间层达到峰值，靠近输入与输出层则偏向语言特定处理；语言在结构与类型上越接近，跨语言相似性越强；相似性随模型容量、训练质量和语料暴露量增强，低资源语言明显偏弱；此外，微调后的零样本跨语言迁移依赖比几何相似性更强的「坐标对齐」，而混语（code-switching）语料能显著强化这种对齐。

尽管这些现象在 OLMo、Mistral 等模型中被反复观测到，学术界却一直缺乏一个能同时推导出这五条规律的统一理论框架。现有针对合成文法与 Transformer 的研究大多聚焦于单语场景下模型是否实现句法解析或自底向上学习规则，既没有将跨语言共享抽象结构与表层差异纳入生成模型，也未能从数学上区分「局部邻域几何相似」与「共享坐标系对齐」的产生机制，更难给出可用于改进真实大语言模型表示的可验证推论。

本文从语言学与视觉理论中共通的「隐式层级结构」假设切入：不同语言或模态共享高层抽象语义规则，仅在底层词汇与表层句法规则上分叉。在这一极简生成假设下，自回归下一词元预测的贝叶斯最优算法恰好是树上的置信传播（Belief Propagation, BP）。**核心 idea：用共享高层规则、分离底层规则的多语言随机层级模型（MRHM）刻画翻译与混语数据，并将精确及有限深度 BP 消息按层线性编码为理论网络，从而在解析层面复现并解释多语言表示的层级几何、坐标对齐相变与「逐层新颖性」语义提纯效应。**

## 方法详解

### 整体框架
本文构建了一套「合成数据生成 → 理论最优推断网络 → 实证对照与机制验证 → 真实 LLM 表示提纯」的完整分析管线。首先基于概率上下文无关文法设计多语言随机层级模型（MRHM），用共享深度与表层深度显式控制语言距离，并用子树替换概率控制混语强度；随后针对下一词元预测任务推导出树上的精确与有限深度置信传播（BP）算法，将其自底向上编码与自顶向下解码的逐步消息拼接为理论网络的各层隐状态，用以和在同一数据上训练的 GPT 风格 Transformer 做逐层几何相似性对照；进一步通过线性跨语言探针刻画几何相似与坐标对齐的分离边界；最后依据理论关于「浅层信息经残差流向深层滞留」的推论，提出「逐层新颖性」线性回归残差算子，在合成模型与 Mistral-7B、OLMo-3-7B、EuroLLM-9B 等预训练大模型上验证其对跨语言共享语义的增强效果。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["隐式层级语法<br/>与双语配置"] --> B["多语言随机层级模型<br/>共享高层规则 + 分离表层规则"]
    B --> C["置信传播理论网络<br/>上行编码与下行解码按层展开"]
    C --> D["几何相似与坐标对齐解耦<br/>邻域几何 vs 混语驱动跨探针"]
    C --> E["逐层新颖性提取<br/>减去前层仿射可预测分量"]
    D --> F["Transformer 与预训练<br/>LLM 实证验证"]
    E --> F
```

### 关键设计

**1. 多语言随机层级模型：用共享与表层深度参数化语言距离与混语信号**

为了在不引入自然语言噪声的前提下可控地研究跨语言表示，作者将随机层级模型（RHM）扩展至双语场景。模型生成深度为 $L$、分支因子为 $s$、字母表大小为 $v$ 的树，每个父符号在每层拥有 $m$ 条无放回采样的产生式规则，确保子元组可唯一反推父节点。两种语言 $A$ 和 $B$ 在最上方的 $L_{\mathrm{shared}}$ 层共享完全相同的符号与产生式规则，而在底部的 $L_{\mathrm{surface}}$ 层（满足 $L = L_{\mathrm{shared}} + L_{\mathrm{surface}}$）使用彼此独立的规则与符号；在分界层 $L_{\mathrm{surface}}$，每个共享父符号同时对应语言 $A$ 和 $B$ 各 $m$ 条展开规则。

翻译句对通过先采样同一棵上半部语义树、再分别用语言 $A$ 与语言 $B$ 的底层规则展开得到，因此 $L_{\mathrm{surface}}$ 直接成为语言距离的可控代理变量：表层深度越大，共享语义层级越少。为模拟真实语料中的跨语言混合上下文，训练时对句中每个第 $L_{\mathrm{surface}}$ 层子树以独立概率 $\epsilon$ 替换为另一语言的对应实现，从而把「混语强度」精确量化为单一超参数 $\epsilon$。

**2. 置信传播理论网络：用逐层消息累积与衰减解释中间层相似性峰值**

在树状依赖结构上，给定前缀预测下一词元的贝叶斯最优后验分布可通过两阶段置信传播（BP）精确求得：上行编码阶段从已观测叶节点逐层向上汇总子树似然，得到各级隐变量置信度向量；下行解码阶段沿目标词元的祖先路径自顶向下传递后验分布，最终在叶层输出下一词元预测概率。作者将这两阶段共 $2L - 1$ 步递归计算映射为理论网络的逐层隐状态：编码阶段第 $k$ 层直接拼接已算出的前 $k$ 级上行消息，而在解码阶段，由于 Transformer 存在残差连接、已用完的上行消息不会瞬间清零，设计引入衰减因子 $\gamma \in [0, 1]$ 对已使用消息逐步衰减：

$$\mathbf{h}_{t}^{(k)} = \mathbf{d}_{t}^{(2L-1-k)} \oplus \left(\bigoplus_{\ell=1}^{2L-2-k} \mathbf{u}_{t}^{(\ell)}\right) \oplus \left(\bigoplus_{\substack{\ell=2L-1-k \\ \ell \neq 0}}^{L-1} \gamma^{\ell-(2L-2-k)} \mathbf{u}_{t}^{(\ell)}\right), \quad L \le k \le 2L-1$$

这一构造天然解释了为何跨语言相似性在中间层达到峰值且不会达到完美：浅层仅处理语言特定的底层规则；中间层汇聚了双语共享的高层隐变量，但由于还必须携带底层消息供后续解码使用，跨语言几何相似性始终与语言特定结构并存；进入解码后期后，计算重新切回语言特定的底层规则，相似性随之回落。此外，为刻画有限数据与低资源场景，作者构造了「有限深度 BP」，仅恢复到深度 $\ell_* < L$ 的真实规则并将更高层因子替换为均匀分布，从而再现了随样本量 $P$ 或低资源语言占比 $P_B/P$ 增加而分阶段涌现的跨语言相似性。

**3. 几何相似与坐标对齐解耦：用局部邻域度量与跨语言探针刻画混语相变**

现有研究常将「表示相似」与「零样本跨语言迁移」混为一谈，但本文指出两者在机制上完全解耦。作者采用局部邻域指标——对称化信息不平衡（Information Imbalance, II，值越低表示越相似，独立时为 $1$）和互 $k$ 近邻重叠率（mKNN）——来刻画旋转不变的「几何相似性」，并证明只要共享高层语法树，即便在独立初始化的两个单语模型之间或完全无混语（$\epsilon = 0$）的双语模型中，中间层依然会自发形成强几何相似。

然而，零样本迁移要求共享语义沿相同坐标轴编码，即「坐标对齐」。作者在分界层 $L_{\mathrm{surface}}$ 对应子树的末尾词元位置上，用纯语言 $A$ 表示训练线性探针去预测共享隐变量，再不经重新拟合直接测试语言 $B$ 的准确率（latent cross-probing）。理论分析表明，跨语言特征共现仅通过混语子树发生，有效跨语言信号规模正比于 $\epsilon P$，因此模型进入坐标对齐区域所需的样本量阈值满足标度律 $P_{\mathrm{threshold}} \propto \epsilon^{-1}$；当 $\epsilon = 0$ 时，无论增大多少训练数据，模型都只能获得几何相似而无法实现坐标对齐。

**4. 逐层新颖性提取：减去前层仿射可预测分量以剥离滞留的表层噪声**

根据上述理论网络方程，Transformer 中间层的原始隐状态同时混杂了当前层新计算出的高层抽象消息与从前面各层通过残差流保留下来的语言特定低层消息，后者会掩盖跨语言共享结构。由此直接导出一个可操作的表示提纯方法「逐层新颖性（Layerwise Novelty）」：在每个层间转换处，利用带句长归一化权重的岭回归拟合一个跨词元共享的仿射映射，然后从当前层表示中减去可由前一层线性预测的部分：

$$r_{n,t}^{(k)} = h_{n,t}^{(k)} - \left(h_{n,t}^{(k-1)} W_k + b_k\right)$$

将残差向量在有效词元上取平均即得到新颖性句子表示。在编码阶段，这一减法有效剥离了沿残差流携带的浅层语言特有信息，把当前层新生成的抽象语义单独暴露出来；而在解码后期，由于高层共享信息本就来自前层跳跃连接，减去前层可预测分量反而会降低相似性——这一正反两面的细粒度预测同时检验了理论的准确性。

### 损失函数 / 训练策略
所有合成实验采用 8 层 GPT 风格纯解码器 Transformer（隐藏维 512、4 注意力头、ReLU 激活），默认 MRHM 参数为 $L = 4, s = 2, m = 4, v = 16$，并测试 $(L_{\mathrm{shared}}, L_{\mathrm{surface}}) \in \{(3, 1), (2, 2), (1, 3)\}$ 三种语言距离切分。训练使用标准下一词元交叉熵损失和 AdamW 优化器（$\beta_1 = 0.9, \beta_2 = 0.999$，峰值学习率 $10^{-3}$，权重衰减 $10^{-2}$，批大小 1024），学习率遵循 10% 线性预热、80% 恒定、10% 余弦衰减至峰值 $10^{-2}$ 倍的策略，最多训练 128 个 epoch 并选取验证损失最低的检查点。所有指标在 4 个随机种子（42、420、4200、42000）上平均，测试集规模为 $2^{15}$ 句，II 与 mKNN（$k = 10$，余弦距离与均匀平局打破）在 $N = 2048$ 对翻译句的词元平均表示上计算；逐层新颖性的岭回归正则系数 $\lambda$ 在验证集上按最小均方预测误差选取。

## 实验关键数据

### 主实验
论文核心实验以曲线与相图形式呈现，以下汇总合成 MRHM 与真实预训练大语言模型上的主要对照结果与定量标度关系：

| 实验场景 | 模型与评测数据 | 评估指标 | 核心定量/趋势结果 | 与 BP 理论一致性 |
|---|---|---|---|---|
| 层级几何相似与语言距离 | 8 层 Transformer vs 7 层 BP（MRHM $L=4$，$L_{\mathrm{surface}} \in \{1,2,3\}$） | 对称 II、mKNN（$k=10$） | II 呈 U 形、mKNN 呈倒 U 形，在中间层达最优；$L_{\mathrm{surface}}$ 越小（语言越近）中间层相似性越强 | 理论网络与单模型及独立双单语模型曲线高度一致 |
| 训练规模与低资源标度 | 8 层 Transformer（固定 $P$ 变 $P_B/P$，$\epsilon=0$）vs 真实多语言 LLM | 跨层最小 II 随 $P_B/P$ 变化 | 最小 II 随低资源占比单调下降，呈近似幂律标度，MRHM 指数 $\alpha \approx 0.5$，自然语言 LLM 指数 $\alpha \approx 0.2$ | 有限深度 BP（$\ell_*^A$ 满深、$\ell_*^B$ 逐步增长）复现单调趋势 |
| 坐标对齐相变 | 8 层 Transformer（遍历样本量 $P$ 与混语率 $\epsilon$） | $L_{\mathrm{surface}}$ 层线性跨语言探针准确率 | 高准确率对齐区由相边界 $P_{\mathrm{threshold}} \propto \epsilon^{-1}$ 划定；$\epsilon=0$ 时无论 $P$ 多大均无法对齐 | 与有效跨语言信号 $\propto \epsilon P$ 的解析预测吻合 |
| 真实 LLM 逐层新颖性 | Mistral-7B-v0.1、OLMo-3-7B、EuroLLM-9B（Europarl En–De/Ro/Pl/Fi） | 对称 II、mKNN（$k=10$） | 逐层新颖性在绝大多数中间层取得显著低于原始隐状态的 II 与更高 mKNN，稳定优于残差增量与 supra-word 残差 | 与 MRHM 编码期提升、解码期回落的理论预测一致 |

### 消融实验
论文通过一系列机制消融与结构变体检验了 BP 理论假设的稳健性：

| 消融/变体配置 | 对比基线 | 关键观测与指标变化 | 机制说明 |
|---|---|---|---|
| 已用消息衰减率 $\gamma = 1/2$ | $\gamma = 0$（立即删除）、$\gamma = 1$（全部保留） | $\gamma = 1/2$ 在 Transformer→理论线性映射 MSE 热力图与 II 曲线上均最贴合训练模型 | 残差连接使已用消息呈渐进衰减而非瞬间擦除 |
| 逐层新颖性（仿射岭回归残差） | 原始隐状态 / 简单残差块增量 $h^{(k)}-h^{(k-1)}$ / supra-word 残差 | 在 3 个 7B–9B LLM × 4 组 Europarl 语言对上最稳定地降低中间层 II、提高 mKNN | 单纯去掉恒等残差或词级投影无法剥离跨层线性变换传递的表层信息 |
| 混语率 $\epsilon = 0$（固定树拓扑） | $\epsilon = 0.1$ 或可变树拓扑（$s \in \{2,3\}$） | $\epsilon = 0$ 时最小 II 移至倒数第二层（$(L+1)$ 步编码器捷径）；增大 $\epsilon$ 或拓扑可变时恢复中间层峰值 | 固定拓扑且无混语允许单步解码捷径；自然语言的可变句法结构强制采用完整编解码 BP |
| 精简 BP（仅完整子树存消息）与网络深度变化 | 标准 BP（含部分子树边缘化）；8 层 vs 更深 Transformer | 精简 BP 与加深网络仅拉伸层级曲线，不改变 U 形轮廓与中间层峰值结论 | 只要层数 $\ge 2L-1$，Transformer 会将 BP 步骤按可用深度平滑拉伸 |
| 独立双单语模型（A、B 分开训练） | 联合训练的双语单模型 | 独立训练模型的 II / mKNN 同样在中间层出现强几何相似峰值 | 证实几何相似源自数据共享层级结构本身，无需共享参数空间 |

### 关键发现
- **几何相似与坐标对齐由不同机制驱动**：共享高层隐结构本身就足以在单模型乃至独立训练的两个模型中间层催生强几何相似性，但坐标对齐完全依赖跨语言共现信号（如混语子树），且样本复杂度严格服从 $P_{\mathrm{threshold}} \propto \epsilon^{-1}$；有趣的是，模型从「编码器捷径」向「完整编解码 BP」的算法相变与坐标对齐相变几乎同时发生。
- **逐层新颖性在编码与解码阶段呈现不对称效应**：在 MRHM 中，减去前层仿射可预测分量在前半段编码层显著降低 II（提升跨语言相似性），而在后半段解码层反而提高 II（因为剥离了经跳跃连接保留的高层共享表示）；在 Mistral-7B、OLMo-3-7B 与 EuroLLM-9B 的真实双语平行句对上，中间层同样稳定展现出跨语言相似性增益。
- **测试损失平台与隐式层级逐级习得一一对应**：训练样本量 $P$ 增加时，Transformer 的测试交叉熵损失呈阶梯状下降，每个平台精确对齐有限深度 BP 在不同 $\ell_*$ 下的理论条件熵，直接佐证了模型自底向上逐层恢复语法规则的学习动力学。

## 亮点与洞察
- **用极简生成假设一举统合五大经验现象**：只需假设数据具备「高层共享、底层分叉」的隐式层级结构，无需对 Transformer 结构做任何额外修改，就能通过精确 BP 网络同时推导出中间层峰值、共享与特异并存、语言距离依赖、低资源幂律衰减以及混语对齐相变。这种从数据统计结构出发的物理建模视角非常优雅，将零散的可解释性观测收束为可计算的数学对象。
- **明确区分「几何相似」与「坐标对齐」的理论边界**：论文清晰指出了旋转不变邻域指标（II / mKNN）与线性跨探针所测属性的本质差异，并用 $P_{\mathrm{threshold}} \propto \epsilon^{-1}$ 定量解释了为何增加单语数据无法解锁零样本迁移、而少量合成混语数据就能高效撬动低资源语言对齐。
- **从理论推导出可直接用于真实 LLM 的表示提取算子**：「逐层新颖性」并非启发式工程技巧，而是 BP 方程中残差流信息累积的自然推论；将其应用于真实 7B–9B 预训练模型即可在多个语种上稳定提纯语义表示，这一思路同样有望迁移至跨模态对齐分析、检索嵌入去噪以及神经科学中 LLM 隐状态与脑活动预测的逐层对齐研究。

## 局限与展望
- **模型范式局限于自回归生成式预测**：作者在脚注中明确指出，当前理论仅覆盖下一词元预测的生成式语言模型，尚未扩展至对比学习或联合嵌入（joint embedding）类表示学习算法，而柏拉图表示假说的许多跨模态证据也来自此类方法。
- **合成文法与真实语言及跨模态存在结构差距**：尽管附录扩展到了二元/三元混合的可变树拓扑，MRHM 仍假设规则无歧义（子元组唯一对应父节点）且语义共享严格按层级一刀切，未涵盖自然语言中普遍存在的歧义、长程非树状依赖以及视觉-语言之间更复杂的局部-全局映射。
- **逐层新颖性的下游任务效用尚待检验**：在预训练大模型上，论文目前仅验证了逐层新颖性在 Europarl 平行句对上的 II 与 mKNN 提升，尚未进一步测试该表示在跨语言检索、零样本分类或跨模态对齐等下游任务上的实际增益，也未探索非线性预测器或分层聚合策略的潜力。

## 相关工作与启发
- **vs Huh et al. (2024)《The Platonic Representation Hypothesis》**：前者系统提出跨模型与跨模态表示趋同的经验假说并用 mKNN 等指标提供实证支持，但缺乏可计算的生成与推断理论；本文以 MRHM 与 BP 网络补齐了该假说在多语言自回归模型中的理论机制，并进一步区分了几何相似与坐标对齐。
- **vs Cagnetta & Wyart (2024) / Sclocchi et al. (2025) / Parley et al. (2026) 的 RHM 系列工作**：该系列工作此前建立了单语 RHM 下的自底向上学习动力学、缩放律、扩散模型 BP 去噪及可变拓扑解析；本文将 RHM 推广到多语言与混语设置，将 BP 展开为逐层对比的理论网络，并首次推导出逐层新颖性与坐标对齐标度律。
- **vs Toneva et al. (2022) 的 Supra-word Residual**：两者都试图通过线性回归残差从上下文嵌入中剥离表层信息，但 supra-word 残差仅减去由静态词嵌入可预测的分量，而本文的逐层新颖性按网络深度逐层减去前一隐层的仿射可预测分量，在多个 7B–9B 模型与语言对上取得了更一致的跨语言语义提纯效果。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次为多语言柏拉图表示假说建立可解析计算的 BP 理论框架，清晰解耦几何相似与坐标对齐，并推导出可验证的逐层新颖性算子。
- 实验充分度: ⭐⭐⭐⭐☆ 合成控制实验与机制消融非常扎实，覆盖多深度、可变拓扑与独立模型，并在三款 7B–9B 预训练 LLM 上完成验证；若补充下游任务评测与跨模态实证将更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑脉络极为清晰，从五大经验现象出发逐一收束到理论解释与新预测，公式克制且直觉透彻，附录推导详尽。
- 价值: ⭐⭐⭐⭐⭐ 不仅为理解大模型内部抽象层次与多语言对齐提供了重要理论工具，也为低资源混语预训练配比与语义表示提取提供了直接启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Matryoshka attribution: Learning to attribute language model outputs to representations and weights](matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent.md)
- [\[ACL 2026\] On Emergent Social World Models -- Evidence for Functional Integration of Theory of Mind and Pragmatic Reasoning in Language Models](../../ACL2026/interpretability/on_emergent_social_world_models_--_evidence_for_functional_integration_of_theory.md)
- [\[ICML 2026\] Textual Supervision Enhances Geospatial Representations in Vision-Language Models](../../ICML2026/interpretability/textual_supervision_enhances_geospatial_representations_in_vision-language_model.md)
- [\[ICLR 2027\] Beliefs in feedback: Factored representations of interacting agents in transformers](beliefs_in_feedback_factored_representations_of_interacting_agents_in_transforme.md)
- [\[ICLR 2027\] CANS: Capability-Preserving Neuron Steering for Large Language Models](cans_capability-preserving_neuron_steering_for_large_language_models.md)

</div>

<!-- RELATED:END -->
