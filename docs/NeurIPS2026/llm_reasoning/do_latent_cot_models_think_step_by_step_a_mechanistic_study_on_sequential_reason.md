---
title: >-
  [论文解读] Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks
description: >-
  [NeurIPS 2026][Reasoning][隐式思维链] 通过对基于蒸馏的连续隐式思维链模型（CODI）在多跳多项式迭代任务上的机械可解释性剖析，发现模型在短视野下形成真实的中间桥接状态并结合直连输入做晚期融合，而在长视野下退化为仅表征末期中间状态的晚期瓶颈策略，并在不可压缩的素数模代数结构下完全崩溃。
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "隐式思维链"
  - "机械可解释性"
  - "序列推理"
  - "任务可压缩性"
  - "瓶颈表征"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks

**会议**: NeurIPS 2026  
**arXiv**: [2602.00449](https://arxiv.org/abs/2602.00449)  
**OpenReview**: [https://openreview.net/forum?id=LAS8pm4WJ6](https://openreview.net/forum?id=LAS8pm4WJ6)  
**领域**: Reasoning  
**关键词**: 隐式思维链, 机械可解释性, 序列推理, 任务可压缩性, 瓶颈表征  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/](https://papernotes.org/NeurIPS2026/llm_reasoning/do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/)  

## 一句话总结
通过对基于蒸馏的连续隐式思维链模型（CODI）在多跳多项式迭代任务上的机械可解释性剖析，发现模型在短视野下形成真实的中间桥接状态并结合直连输入做晚期融合，而在长视野下退化为仅表征末期中间状态的晚期瓶颈策略，并在不可压缩的素数模代数结构下完全崩溃。

## 研究背景与动机
大语言模型在多步复杂推理任务中展现出卓越能力，其推理范式主要分为隐式推理（在标准Transformer固定计算层深中隐式完成多跳推理，不输出中间文本）与显式推理（通过显式生成自然语言思维链token，如Chain-of-Thought）。近年来，连续隐式思维链（Latent-CoT，如CODI）作为第三种范式崭露头角：它通过在内部隐藏空间引入连续思维token、迭代精炼或自蒸馏机制，试图兼顾显式CoT的计算深度扩展优势与无自回归解码长文本开销的紧凑性。

然而，隐式思维链将全部推理过程封装在高维连续向量轨迹中，带来了极高的黑盒不透明性。缺乏离散文本作为窗口，学术界难以验证模型内部是真正执行了严格的逐步推理，还是仅仅拟合了浅层启发式捷径。现有机械可解释性工具大多针对显式CoT或标准隐式推理，隐式CoT内部如何形成、表征、存储并路由多跳中间状态的机制依然处于未解状态。如果无法理清其内部计算图，仅凭最终准确率根本无法判定隐式思考的忠实性与组合泛化边界。

为了系统解答隐式思维链在多步任务中是否真能实现逐步思考，本文以严格依赖多步中间状态的多项式顺序迭代任务为受控试验台，针对代表性自蒸馏隐式思维链框架CODI开展全方位机械可解释性探究。**核心 idea：通过 Logit Lens、线性探测、注意力路由与因果激活补丁技术揭示出 CODI 依赖“隐式桥接状态构造 + 最终输入直连路由”的双路径晚期融合机制；并提出代数可压缩性理论，证明在多对一压缩映射下模型退化为晚期瓶颈局部展开，而在保持全历史依赖的双射代数系统下隐式逐步推理彻底瓦解。**

## 方法详解

### 整体框架
本文针对基于显式CoT自蒸馏训练的CODI模型展开受控分析。在多项式迭代任务中，给定输入序列 $x_1, \dots, x_{n+1} \in \mathbb{Z}_m$，真实多跳状态满足 $s_1 = x_1$ 以及 $s_t = (s_{t-1} \cdot x_t + b) \pmod m$（默认 $m=50, b=1$）。教师模型生成完整的离散逐步轨迹并预测最终答案 $s_{n+1}$；学生模型仅接收输入序列并在 `[BoT]`（思维起始）与 `[EoT]`（思维终止）标记之间生成固定长度 $p$（默认 6）的连续隐向量，最后在答案前置标记 `[Ans]` 处预测 $s_{n+1}$，同时在 `[Ans]` 处通过 $\ell_1$ 损失对齐教师与学生的内部表征。

为了完整解析学生模型的内部工作机制，研究组合运用了 Logit Lens、线性探针、注意力热力图、针对性注意力剔除、因果激活补丁（Activation Patching）与状态交换干预（State-Swap Intervention），追踪中间桥接状态在不同位置与层深的形成、流动与因果贡献。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入序列<br/>x_1, ..., x_{n+1}"] --> B["自蒸馏隐空间桥接表征<br/>[BoT] 与连续隐式思维向量 ℓ_1~ℓ_p"]
    A --> C["末尾输入直接路由通路<br/>x_{n+1} 拷贝直连 [Ans] 读出位置"]
    B --> D["晚期融合预测机制<br/>[Ans] 融合隐式桥接状态与 x_{n+1}"]
    D --> E["双路径因果归因与干预检验<br/>激活补丁 / 注意力剔除 / 状态交换"]
    E --> F["代数可压缩性与任务难度相变<br/>合数模压缩收敛 vs 素数模全历史依赖"]
    F --> G["预测最终答案 s_{n+1}"]
```

### 关键设计

**1. 自蒸馏隐式思维链与多跳中间桥接状态解耦：解析内部思考机制**
在受控多项式迭代任务中，前 $n$ 个输入决定了关键的中间桥接状态 $s_n$，而最终答案 $s_{n+1}$ 必须结合 $s_n$ 与末尾输入 $x_{n+1}$。为了判断连续隐向量是否真正编码了离散推理中间步，研究利用 Logit Lens 将各层及各连续隐向量位置的残差流向量 $h_t^{(l)}$ 映射到词表概率分布 $\tilde{z}_t^{(l)} = W_U \mathrm{LN}(h_t^{(l)}) + b_U$。实验发现，在 2 跳任务（$n=2$）中，中间状态 $s_2$ 在隐思维步 $[\ell_1] \sim [\ell_6]$ 全程呈现高度可解码性，解码概率达 0.359 至 0.709；同时，在冻结激活上训练的线性分类器在各隐向量位置处对 $s_2$ 的测试准确率接近 1.0。这证实了连续隐空间确实承担了维护内部中间计算状态的功能，而非单纯的无序启发式映射。

**2. 答案读出处的双路径路由与晚期融合：末位输入直连与前序状态融合**
虽然隐向量维护了桥接状态，但最终预测依赖于 $s_n$ 与 $x_{n+1}$ 两项输入。注意力图分析显示，在多个注意力头中，`[Ans]` 标记直接对末尾输入 token $x_{n+1}$ 分配了极高的注意力权重，形成了一条显式的“拷贝直连通路”；线性探针结果证实 $x_{n+1}$ 在连续思维 token 处几乎完全不可解码，但在 `[Ans]` 处解码准确率激增至 0.85 左右。注意力剔除实验显示，若同时切断 `[Ans]` 对隐向量与结构边界 token 的注意力，预测准确率暴跌至 3.8%；而孤立保留实验表明，仅保留早期至中期隐向量（$\ell_1 \sim \ell_4$）即可恢复绝大部分精度（最高 97%）。因果激活补丁进一步证实：扰动 $x_3$ 时在隐向量位置打补丁无法恢复任何精度（0%），而在 `[Ans]` 处替换为正确激活即可 100% 恢复；扰动 $x_2$ 时，在 `[BoT]` 和早期隐向量 $\ell_1, \ell_2$ 处打补丁即可恢复 70%~100% 精度。这确凿地证明了模型内部的“两路分工与晚期融合”机制：隐向量负责合成多跳桥接状态，而末位输入沿独立通道直达读出层进行联合计算。

**3. 长视野下的晚期瓶颈塌缩与局部展开：从逐步计算到单步捷径**
当任务步数增加至 $n \ge 4$ 乃至 $n=31$ 时，隐思维轨迹并未如显式 CoT 那样依次逐步展开全部前序状态序列 $(s_1, \dots, s_n)$。通过 Logit Lens 与线性探测系统检查发现，前期的中间状态（如 $s_2, \dots, s_{n-2}$）在隐向量位置完全无法被解码，仅有紧邻答案的最后一个桥接状态 $s_n$（或最后两步 $s_{n-1}, s_n$）在连续隐向量中显现。激活补丁实验也证实，扰动早期输入 $x_i$ 时补丁挽救效果微弱，而扰动靠后输入时在隐向量末端能够实现显著挽救。即使将连续隐 token 数量从 1 增加至 20、或扩展 Transformer 层数与注意力头数，模型依然稳固地收敛为“晚期瓶颈（late-bottleneck）”策略，证明隐式思维链在长序列下倾向于直接压缩或跳过早期细粒度状态。

**4. 基于代数收缩与状态秩的可压缩性理论：合数模与素数模的相变根源**
为了解释为何模型在模 $m=50$ 下能稳定保持晚期瓶颈而在某些模数下完全失败，论文从环 $R_m := \mathbb{Z}/m\mathbb{Z}$ 的代数结构给出了严密证明。仿射变换 $f_x(s) = (sx + b) \pmod m$ 为双射当且仅当 $\gcd(x, m) = 1$（$x$ 为可逆元）；当 $d = \gcd(x, m) > 1$ 时，$f_x$ 为严格的 $d$-to-1 收缩映射，使得状态空间缩减为 $m/d$。对于合数模 $m=50$，乘子落入非可逆元的概率 $q(m) > 0$，末尾全可逆元后缀长度 $L$ 服从几何衰减 $\mathbb{E}[L] = \frac{u(m)(1-u(m)^T)}{1-u(m)}$，极大概率在靠近终点处发生信息抹除收缩，使最终答案仅依赖于低熵前缀汇总及最后几步输入，从而天然适配晚期瓶颈计算。相反，当模数取素数 $m=p$（如 $m=41$）时，非零乘子全为单位元，状态转移无任何信息坍缩，展开式：
$$s_T \equiv x_1 \prod_{i=2}^T x_i + b \sum_{t=2}^T \prod_{i=t+1}^T x_i \pmod p$$
构成了全历史严格依赖的高次多项式，无法进行局部低秩压缩。由于固定隐式计算预算无法维持全长非线性历史依赖，CODI 在素数模任务中晚期瓶颈表征彻底消失，性能断崖式下跌。这一相变机制在抽象的有限状态函数复合（FSC）任务中通过调控双射转移比例 $\alpha$ 得到了跨代数体系的一致验证。

### 损失函数 / 训练策略
教师模型在全量离散步骤及最终答案上监督标准交叉熵损失 $\mathcal{L}_{\text{CE}}^{\text{teacher}}$；学生模型在最终答案上计算交叉熵损失 $\mathcal{L}_{\text{CE}}^{\text{student}}$，并在预答案标记 `[Ans]` 处与教师残差流激活计算特征级自蒸馏损失 $\mathcal{L}_{\text{distill}} = \| h_{\text{student}} - \mathrm{stop\_gradient}(h_{\text{teacher}}) \|_1$，总目标函数为：
$$\mathcal{L} = \mathcal{L}_{\text{CE}}^{\text{student}} + \mathcal{L}_{\text{CE}}^{\text{teacher}} + \lambda \frac{\mathcal{L}_{\text{distill}}}{\sigma(\mathcal{L}_{\text{distill}})}$$
其中权重 $\lambda=1.0$。模型为 3 层、2 个注意力头、隐层维度 256、包含 6 个隐式连续 token 的 GPT-2 架构，采用 BF16 精度、AdamW 优化器、学习率 $3 \times 10^{-4}$ 并配合余弦退火。

## 实验关键数据

### 主实验
在序列总长度为 32（$T=32$）的序列迭代任务中，对比全量显式CoT、无CoT标准Transformer以及连续隐式思维链CODI在不同模数 $m$ 下的全序列加权平均准确率（%）：

| 模数 $m$ 类型 | 模数取值 $m$ | Full-CoT (显式思维链) | Non-CoT (标准Transformer) | CODI (连续隐式思维链) |
| :--- | :--- | :--- | :--- | :--- |
| 素数模 (不可压缩) | $m=41$ | **100.00%** | 5.44% | 8.67% |
| 合数模 (高度可压缩) | $m=42$ | **100.00%** | 35.73% | 66.40% |
| 素数模 (不可压缩) | $m=43$ | 28.66% | 5.31% | 8.59% |
| 合数模 (可压缩) | $m=44$ | **97.30%** | 18.44% | 34.19% |
| 合数模 (可压缩) | $m=45$ | **100.00%** | 39.94% | 67.05% |
| 合数模 (偶数合数) | $m=46$ | **93.60%** | 5.93% | 16.74% |
| 素数模 (不可压缩) | $m=47$ | **90.85%** | 2.08% | 8.31% |
| 合数模 (高度可压缩) | $m=48$ | **100.00%** | 45.62% | 91.07% |
| 合数模 (平方数) | $m=49$ | **100.00%** | 8.50% | 19.97% |
| 合数模 (默认基准) | $m=50$ | **100.00%** | 25.81% | 43.95% |

### 消融实验
在 31 跳（$n=31$）、合数模 $m=50$ 场景下对目标损失函数与注意力路由路径进行因果消融验证：

| 实验类型 / 配置 | 考察对象 / 扰动位置 | 最终任务准确率 / 恢复率 Lift | 核心表征与机制结论 |
| :--- | :--- | :--- | :--- |
| 损失消融：完整 CODI | 教师损失 + 蒸馏损失 + 学生损失 | 基线水平（稳定表现） | 隐空间出现稳定的晚期中间态 $s_n$（及 $s_{n-1}$） |
| 损失消融：去蒸馏损失 | 仅保留教师监督 + 学生监督 | 稳定保持晚期中间态 | 表征空间仍由共享骨干网络教师损失塑形，晚期机制不依赖蒸馏项 |
| 损失消融：去蒸馏+教师损失 | 仅保留纯学生无思维链损失 | 晚期中间态表征完全消失 | 失去教师监督的隐空间退化为平凡启发式，无法自发学得瓶颈表征 |
| 注意力剔除：全阻断 | 切断 `[Ans]` 至 `[BoT]`, $\ell_1 \sim \ell_6$, `[EoT]` | 准确率暴跌至 **3.8%** | 证实答案读出必须依赖隐思维通道供给的中间状态输入 |
| 注意力孤立测试：保留 $\ell_2$ | 仅允许 `[Ans]` 关注 $\ell_2$ | 准确率恢复至 **97.0%** | 早期至中期隐向量已完成桥接状态的完备合成并支持读出 |
| 激活补丁干预：扰动 $x_3$ | 在隐向量位置打补丁 vs `[Ans]` 补丁 | 隐向量处 **0%** / `[Ans]` 处 **100%** | 证实末尾输入不经过隐空间循环，而是经直连通道直通读出端 |
| 状态交换干预：交换 $s_2$ | 在 `[BoT]` 及 $\ell_1, \ell_2$ 处替换激活 | 答案翻转至目标值达 **71.5% ~ 90.1%** | 桥接状态在隐思考起始阶段具有强因果决定性，后随层深逐步固化 |

### 关键发现
1. **素数与合数模数的两极分化**：无论 Non-CoT 还是 CODI，在素数模（41, 43, 47）下的准确率均跌至 2%~8% 的极低水平；而显式 Full-CoT 在大多数模数下保持 100% 求解率。这表明显式外部离散符号存储在处理不可压缩全历史依赖任务中具备本质的表达力优势。
2. **容量与难度的相变非单一由步长决定**：有限状态函数复合（FSC）实验证明，当双射比率 $\alpha=0.0$ 时，即使在 5 跳任务中仍能观察到忠实的逐步展开；而在 $\alpha=1.0$ 时，2~4 跳尚可支撑，到 7 跳则彻底崩溃。这证明隐式思维链的瓶颈并非纯粹的 token 长度或网络层深，而是任务的内在信息熵压缩率与模型有限表征预算之间的博弈。

## 亮点与洞察
- **透视连续隐空间的解构范例**：巧妙结合离散词表投影（Logit Lens）与因果介入（激活补丁/状态交换），打破了以往“连续隐向量不可解释”的迷思，清晰绘制出“隐式桥接表征 + 末位显式直连 + 晚期融合”的双通道拓扑。
- **任务内在代数特性决定架构行为**：揭示了深度学习经验现象背后的纯数学根源——环上的可逆元分布与除法群结构决定了信息的不可逆收缩概率，首次将形式语言/自动机中的秩收缩原理成功映射到 Transformer 隐式思维链的可解释性分析中。
- **对大模型长思考机制的警示**：研究表明隐式连续思维并不会自发形成深层次的长程逻辑链，而是极易被捷径驱动、坍缩为仅仅缓存末尾结果的晚期瓶颈。在缺乏严格离散符号约束的复杂逻辑任务中，强行压缩为短潜空间可能遭遇表达力硬上限。

## 局限性 / 可改进方向
- **受控合成任务与真实语言语料的跨度**：实验基于多项式迭代与有限状态机复合，其状态转移与可逆元结构极为纯粹，而自然语言推理任务中的信息冗余、歧义与软对齐机制更加复杂，可压缩性在开放域语料中的量化仍需进一步探索。
- **模型范式局限于前馈自蒸馏架构**：研究主要针对 CODI 这种依靠固定连续 token 进行师生自蒸馏的静态架构，未涵盖循环迭代（Looped Transformer）、递归状态更新或混合式“潜空间思考+文本生成”模型。
- **缺乏在可变长度隐式思考机制下的动态探测**：CODI 采用了预设固定长度的连续 token 序列，未来可结合自适应动态停机（Adaptive Computation Time）隐思维架构，探索模型是否会在不可压缩任务中自适应扩展思考步数以避免表征崩溃。

## 相关工作与启发
- **vs. Iteration Head (Cabannes et al., 2024)**：Iteration Head 在显式 CoT 中发现模型利用自注意力重用已生成的文本 token 作为外置显存进行步步递推；本文针对其在隐式连续思维链（CODI）中的对应机制进行研究，发现连续潜变量并不维护全链条递推，而是退化为晚期瓶颈。
- **vs. 隐式推理极限研究 (Biran et al., 2024; Saunshi et al., 2025)**：既有工作指出标准无 CoT 模型的推理能力严格受限于网络层深且极易学得虚假捷径；本文证明即便引入了专用连续思维 token 扩展计算预算，若任务本身不可压缩，模型依然难逃计算容量瓶颈。
- **vs. 连续潜思维模型研究 (CODI, Coconut, Hao et al.)**：此类架构通常仅汇报最终端到端准确率并声称实现了紧凑的隐式推理；本文的因果机械分析首次从底层证伪了其在多跳场景下具备完整连续推理链条的假象，为设计更鲁棒的神经符号混合推理架构提供了重要启示。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次对自蒸馏隐式思维链展开全流程因果机械可解释性拆解，并发现双路径及晚期瓶颈机制]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖多跳深度、模数代数结构、注意力剔除、激活补丁、状态交换以及跨任务 FSC 验证]
- 论证严密性: ⭐⭐⭐⭐⭐ [数学上严格证明了合数模下的 $d$-to-1 收缩因子与素数模下全历史依赖多项式展开，理论与实证高度吻合]
- 实用价值: ⭐⭐⭐⭐☆ [为评估与改进当前火热的隐式/连续空间 Reasoning 架构（如 o1-like 紧凑化）提供了极为扎实的诊断工具与理论边界]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Inside the Loop: A Mechanistic Study of Weight-Tied Transformers on Depth-Bound Algorithmic Tasks](https://papernotes.org/NeurIPS2026/llm_reasoning/inside_the_loop_a_mechanistic_study_of_weight_tied_transformers_on_depth_bound_a/)
- [\[NeurIPS 2026\] A Mechanistic Analysis of Looped Reasoning Language Models](a_mechanistic_analysis_of_looped_reasoning_language_models.md)
- [\[NeurIPS 2026\] Step-by-Step Optimization-like Reasoning in LLMs over Expanding Search Spaces](https://papernotes.org/NeurIPS2026/llm_reasoning/step_by_step_optimization_like_reasoning_in_llms_over_expanding_search_spaces/)
- [\[NeurIPS 2026\] Are Your Reasoning Models Reasoning or Guessing? A Mechanistic Analysis of Hierarchical Reasoning Models](are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar.md)
- [\[NeurIPS 2026\] Quantifying the Stability of Multi-Step Reasoning via Error Amplification](https://papernotes.org/NeurIPS2026/llm_reasoning/quantifying_the_stability_of_multi_step_reasoning_via_error_amplificati/)

</div>

<!-- RELATED:END -->
