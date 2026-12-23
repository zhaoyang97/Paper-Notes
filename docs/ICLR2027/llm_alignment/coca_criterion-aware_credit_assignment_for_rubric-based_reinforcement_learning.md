---
title: >-
  [论文解读] CoCA: Criterion-Aware Credit Assignment for Rubric-Based Reinforcement Learning
description: >-
  [ICLR 2027][LLM对齐][评分细则强化学习] 针对开放域任务中基于评分细则（rubric）的强化学习将多维评判压缩为单一标量并均匀分配给所有 token 的问题，本文提出 CoCA 框架，先通过组内相对结果分解出带符号的细则级信用预算，再利用细则条件化的 next-token 分布偏移（JSD）将其定向分配到相关 token，在医学与科学 7 个基准上比标准方法平均提升 4.2%。
tags:
  - "ICLR 2027"
  - "LLM对齐"
  - "评分细则强化学习"
  - "信用分配"
  - "GRPO"
  - "大语言模型后训练"
  - "开放域问答"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_alignment/coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_alignment/coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CoCA: Criterion-Aware Credit Assignment for Rubric-Based Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2610.17733](https://arxiv.org/abs/2610.17733)  
**OpenReview**: [https://openreview.net/forum?id=BzSjz4MgZ3](https://openreview.net/forum?id=BzSjz4MgZ3)  
**代码**: [https://github.com/gczhu/CoCA](https://github.com/gczhu/CoCA)  
**领域**: LLM对齐  
**关键词**: 评分细则强化学习、信用分配、GRPO、大语言模型后训练、开放域问答  
**网页版**: [https://papernotes.org/ICLR2027/llm_alignment/coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/](https://papernotes.org/ICLR2027/llm_alignment/coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/)  

## 一句话总结
针对开放域任务中基于评分细则（rubric）的强化学习将多维评判压缩为单一标量并均匀分配给所有 token 的问题，本文提出 CoCA 框架，先通过组内相对结果分解出带符号的细则级信用预算，再利用细则条件化的 next-token 分布偏移（JSD）将其定向分配到相关 token，在医学与科学 7 个基准上比标准方法平均提升 4.2%。

## 研究背景与动机
将强化学习（RL）扩展到医学咨询、科学解释等开放域任务是大语言模型（LLM）后训练的核心难题。与数学、代码等可确定性验证的任务不同，开放域任务存在多种合理回答，需要从多个维度评估质量。评分细则（rubric）通过将整体质量拆解为一组带权重、可独立判定的具体标准，为开放域 RL 提供了可扩展的结构化监督。然而，标准做法（如 RaR）在用 LLM 裁判逐条评估后，会将所有细则得分汇总成一个标量奖励，再用 GRPO 算出回复级优势并均匀赋给整条回复的每一个 token。这种做法在评估端是细粒度的，在学习端却是粗粒度的：两个在不同细则上各有优劣的回答可能拿到完全相同的标量奖励，正负细则贡献相互抵消；更糟糕的是，当整条回复优势为正时，违反某条细则的片段也会被顺带强化，反之亦然（实验统计显示医学和科学任务中此类信号冲突率分别高达 54.6% 和 50.4%）。

为了获得 token 级别的细粒度监督，近期工作尝试引入在策略自蒸馏（OPSD）：让同一个策略模型以评分细则作为特权上下文充当自教师，在学生自己采样的回复上最小化学生与教师 next-token 分布之间的逆向 KL 散度，作为独立目标或 GRPO 的辅助损失。但本文的实证与理论分析揭示了一个根本矛盾：即便加了细则提示的教师整体生成质量更高，模仿教师的局部预测分布也未必能提高实际细则满足率。OPSD 决定强化还是抑制某个 token 的依据是师生概率差，而非采样回复真实的细则评判结果；当师生对数概率差与真实奖励呈负协方差时，缩小 KL 散度反而会导致期望奖励下降（实测中蒸馏梯度与结果导向梯度在近一半的细则-token 对上方向冲突）。

基于这一诊断，本文提出将特权细则信息的角色从「模仿目标来源」重新定义为「信用分配的相关性线索」，把问题重构为面向细则的信用分配（criterion-aware credit assignment）。**核心 idea：将信用判定与信用分配解耦——用组内相对的细则评判结果确定每条细则带符号的信用预算（信用锚定），再用细则条件化引起的 next-token 分布 Jensen-Shannon 散度作为无符号相关性权重，将各条细则的预算分别定向分配给最相关的 token（信用解析），最终聚合成同时具备结果锚定与细粒度定位能力的 token 级优势用于 GRPO 更新。**

## 方法详解

### 整体框架
CoCA 在标准基于评分细则的 GRPO 流程中替换了优势构造环节，整体包含信用锚定、Top-K 细则筛选、细则条件化信用解析、以及 token 级优势聚合优化四个核心环节。给定问题与评分细则，冻结的采样策略先生成一组候选回复并由 LLM 裁判逐条打分；接着 CoCA 将回复级相对优势线性拆解为逐细则的带符号信用预算，并仅对预算绝对值最大的前 $k$ 条细则做条件化前向传播，以分布偏移衡量每个 token 与该细则的相关程度；最后将每条细则的预算按相关性权重重新分配到各 token 并求和，直接代入 GRPO 损失更新策略，无需额外蒸馏损失。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["问题 + 评分细则<br/>冻结策略采样 G 条回复"] --> B["LLM 裁判逐条评判<br/>输出二值满足矩阵"]
    B --> C["信用锚定<br/>组内居中分解细则带符号预算"]
    C --> D["Top-K 细则筛选<br/>按预算绝对值选前 k 条"]
    D -->|入选细则| E["细则条件化信用解析<br/>计算无/有细则分布 JSD 并 Softmax 归一化"]
    D -->|未选细则| F["保持均匀权重 1"]
    E --> G["Token 级优势聚合<br/>累加各细则定向信用"]
    F --> G
    G --> H["GRPO 策略更新<br/>替换标量优势 A_i"]
```

### 关键设计

**1. 信用锚定：将回复级优势无损拆解为带符号的细则级信用预算**

标准 rubric-based RL 将各条细则的加权二值判定汇总为标量奖励，再减去组内均值得到回复级优势，直接抹平了每条细则的独立贡献。作者指出，在采用 Dr. GRPO（不除以组内标准差）的线性居中形式下，整条回复的相对优势可以精确分解为每条细则相对组内平均满足率的加权偏差之和：

$$A_{ij} = \frac{s_j (z_{ij} - \bar{z}_j)}{\sum_{\ell: s_\ell > 0} s_\ell}, \qquad A_i = \sum_{j=1}^M A_{ij}$$

其中 $s_j$ 是第 $j$ 条细则的分值（允许负分惩罚项），$z_{ij} \in \{0,1\}$ 表示第 $i$ 条回复是否满足第 $j$ 条细则，$\bar{z}_j$ 是该细则在组内 $G$ 条回复中的平均得分。这样每条细则都拥有独立且带有明确正负号的信用预算：表现优于组均值则预算为正（需要强化），劣于组均值则预算为负（需要抑制）。即使两条正负细则恰好抵消导致回复总优势 $A_i = 0$，它们各自的细则预算依然非零，为后续定向更新保留了完整的结果信号。

**2. Top-K 细则筛选：将条件化前向开销聚焦在最突出的优缺点上**

一篇问答样本通常包含 7-8 条细则，若对每条回复的每条细则都额外做一次条件化前向传播，计算开销会显著膨胀。作者观察到，对一条回复而言，真正主导学习信号的是那些相对组均值偏差最大的关键强项或短板。因此，CoCA 在信用解析前仅从非零预算的细则中选取 $|A_{ij}|$ 最大的至多 $k$ 条组成集合 $\mathcal{S}_i$ 进行精细分配（默认 $k=2$），其余细则保持均匀权重（即所有 token 权重为 1）。这样每条回复最多只需增加 $k$ 次细则条件化前向传播，在保留绝大部分细粒度收益的同时将额外耗时压缩到单步总时长的 3.7%。

**3. 细则条件化信用解析：用 JSD 分布偏移作无符号相关性线索定向分配预算**

拿到每条入选细则的带符号预算后，核心问题在于判断回复中哪些 token 真正与该细则相关。不同于 OPSD 强行让策略模仿细则条件化教师的分布，CoCA 只把细则文本作为特权上下文拼在用户输入末尾（根据原始分值 $s_j$ 的正负选用对应的正向要求或避坑模板，不依赖预算正负号），对比冻结采样策略在普通上下文与细则上下文下的 next-token 分布差异，用 Jensen-Shannon 散度（JSD）衡量每个位置的相关度，并截断梯度：

$$d_{ij,t} = \operatorname{sg}\!\left[D_{\mathrm{JS}}\!\left(\pi_{\theta_{\mathrm{old}}}(\cdot \mid h_{i,t}) \,\|\, \pi_{\theta_{\mathrm{old}}}(\cdot \mid h_{i,t}(c_j))\right)\right], \qquad \bm{\omega}_{ij} = T_i \operatorname{softmax}(\beta \mathbf{d}_{ij})$$

选用 JSD 而非前向/逆向 KL 或单 token 对数概率比，是因为 JSD 对称且有界，不会因个别极端 logit 差产生数值爆炸，同时捕捉的是整个词表分布的语义偏移而非单一采样 token 的方向变化。通过带温度系数 $\beta \ge 0$ 的 Softmax 并乘以回复长度 $T_i$，所得权重严格为正且均值恒为 1。理论上（Proposition 3），只要相关 token 上的平均 JSD 高于无关 token（论文在 1,000 对人工核验的词级标注上验证该条件满足率达 98.8%），且 $\beta$ 处于合理上界内，这种分配既严格守恒每条细则的带符号预算，又能保证无关 token 分到的误导信用严格少于均匀分配。

**4. Token 级优势聚合：合并各细则定向信用并直接驱动 GRPO 更新**

将每条细则的带符号预算乘以其对应的 token 权重后跨细则累加，即可得到每个 token 的最终优势估计：

$$\widehat{A}_{i,t} = A_i + \sum_{j \in \mathcal{S}_i} A_{ij}\bigl([\bm{\omega}_{ij}]_t - 1\bigr)$$

这一表达非常简洁：它在标准回复级优势 $A_i$ 的基础上，对入选的 Top-K 细则叠加了零均值的定向重分配项。不同细则拥有各自独立的分配曲线，因此同一条回复中满足某条细则的段落可以得到正优势、违反另一条细则的段落可以同时得到负优势；即便 $A_i = 0$，只要正负细则关注的 token 位置不同，模型依然能获得清晰且有针对性的梯度。训练时直接用 $\widehat{A}_{i,t}$ 替换标准 GRPO 中的 $A_i$，不引入任何辅助蒸馏项，从根源上避免了模仿目标与奖励优化的冲突。

### 损失函数 / 训练策略
CoCA 直接沿用 Dr. GRPO 风格的裁剪策略梯度目标，仅将回复级标量优势 $A_i$ 替换为上述 token 级优势 $\widehat{A}_{i,t}$：

$$\mathcal{L}_{\mathrm{CoCA}} = -\mathbb{E}_{x \sim \mathcal{D},\, \{y_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\bigl(\rho_{i,t}\widehat{A}_{i,t},\, \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\widehat{A}_{i,t}\bigr)\right]$$

其中不使用组内标准差归一化，也不加 KL 惩罚或熵正则（$\text{use\_kl\_loss}=\text{False}$，$\text{entropy\_coeff}=0$）。默认配置基于 Qwen3-8B 与 verl 框架，在 8×A100 上训练 400 步，学习率 $10^{-6}$（恒定调度，AdamW，weight decay 0.01），每批 64 个问题、每题采样 $G=8$ 条回复，裁剪系数 $\epsilon=0.2$，默认 $k=2$，分配集中度 $\beta$ 在医学域取 5、科学域取 3；评分裁判默认使用 `gpt-oss-120b`。

## 实验关键数据

### 主实验
在 Qwen3-8B 基座与 `gpt-oss-120b` 裁判下，分别在 RaR-Medicine 和 RaR-Science 上训练医学与科学策略，并在 7 个域内与域外基准上对比 7 个代表性基线（单位：%）：

| 方法 | RaR-Med | HealthBench | LLMEval-Med | MedQA | RaR-Sci | ResearchQA | GPQA-D | 均值 | 相对 RaR |
|------|---------|-------------|-------------|-------|---------|------------|--------|------|----------|
| Initial | 54.2 | 41.9 | 51.1 | 72.0 | 67.6 | 50.7 | 49.7 | 55.3 | -5.0 |
| RaR（标准 GRPO） | 65.0 | 47.5 | 55.4 | 73.8 | 72.4 | 56.6 | 51.6 | 60.3 | 0.0 |
| OPSD | 44.7 | 30.6 | 48.8 | 69.0 | 65.5 | 47.5 | 46.6 | 50.4 | -9.9 |
| RaR+OPSD | 61.8 | 42.1 | 53.4 | 72.1 | 67.9 | 50.6 | 48.8 | 56.7 | -3.6 |
| RuscaRL | 58.4 | 45.3 | 55.6 | 73.8 | 67.9 | 53.1 | 44.4 | 56.9 | -3.4 |
| POW3R | 66.7 | 49.3 | 55.3 | 72.4 | 72.9 | 58.8 | 52.0 | 61.1 | +0.8 |
| CoRT | 67.1 | 48.0 | 55.7 | 75.9 | 72.6 | 58.1 | 47.7 | 60.7 | +0.4 |
| HeRL | 67.5 | 49.8 | 56.7 | 73.3 | 72.7 | 58.4 | 51.6 | 61.4 | +1.1 |
| **CoCA（本文）** | **69.8** | **54.3** | **61.8** | **77.6** | **74.2** | **59.6** | **54.4** | **64.5** | **+4.2** |

此外，在 Qwen3-4B（均值 58.0% vs RaR 53.9%）和 Olmo3-7B-Instruct-SFT（均值 41.5% vs RaR 40.2%）两个额外基座上，以及改用 `DeepSeek-V4.1-Flash` 重新评测（均值 64.8% vs RaR 61.4%）时，CoCA 均保持全面领先。

### 消融实验
在相同 7 个基准上的平均分（%）对比信用分配机制、相关性度量与细则筛选策略：

| 消融维度 | 配置 | RaR-Med | HealthBench | RaR-Sci | GPQA-D | 7 基准均值 | 相对完整模型 |
|----------|------|---------|-------------|---------|--------|------------|--------------|
| 完整模型 | CoCA（JSD + Top-$\|A_{ij}\|$） | 69.8 | 54.3 | 74.2 | 54.4 | 64.5 | 0.0 |
| 分配机制 | Uniform（均匀权重，即 RaR） | 65.0 | 47.5 | 72.4 | 51.6 | 60.3 | -4.2 |
| 分配机制 | Shared（跨细则共享平均权重） | 67.7 | 50.1 | 72.7 | 52.0 | 61.7 | -2.8 |
| 分配机制 | Shuffled（随机打乱 token 权重） | 50.7 | 39.4 | 65.2 | 43.8 | 53.1 | -11.4 |
| 相关性度量 | Reverse KL | 66.7 | 49.7 | 72.9 | 52.4 | 61.7 | -2.8 |
| 相关性度量 | Forward KL | 60.8 | 48.8 | 70.3 | 49.1 | 59.2 | -5.3 |
| 相关性度量 | Log-ratio（单 token 对数概率比） | 53.4 | 41.4 | 66.9 | 46.3 | 54.2 | -10.3 |
| 细则筛选 | Top-$\|s_j\|$（按原始分值选） | 69.4 | 52.3 | 74.0 | 52.2 | 63.2 | -1.3 |
| 细则筛选 | Random（随机选 $k=2$ 条） | 67.3 | 49.6 | 73.4 | 51.3 | 61.4 | -3.1 |

### 关键发现
- **细则级独立定位是最大增益来源**：将 token 权重随机打乱（Shuffled）虽保留了完全相同的优势数值分布，均值却暴跌 11.4%，证明收益来自准确的位置对齐而非梯度方差变化；而跨细则共享权重（Shared）仍掉点 2.8%，验证了不同细则必须分别定向分配。
- **纠错更强、回退更少**：在细则级统计中，CoCA 将医学和科学域的未满足细则纠正率分别从 RaR 的 36.7%/26.5% 提升至 46.3%/32.0%，同时将已满足细则的回退率从 10.8%/9.5% 降至 8.6%/7.6%；而 RaR+OPSD 在两项指标上均劣于 RaR。
- **相关性度量与超参权衡清晰**：JSD 明显优于无界不对称的 Forward/Reverse KL（-5.3%/-2.8%）和仅看采样 token 的 Log-ratio（-10.3%）。细则预算 $k=1$ 即可带来大部分提升，$k=2$ 之后收益趋缓（全选仅再增 0.3%-0.5%）；$\beta$ 需适中（医学 5、科学 3），过小会稀释信号，过大则过度聚焦于局部少数 token。
- **训练效率净提升**：尽管增加了至多 $k=2$ 次前向传播，CoCA 单步耗时仅比 RaR 增加 3.8%（348.94s vs 336.16s，信用分配仅占总时长的 3.7%，85.7% 耗在采样和裁判打分）；按墙钟时间计算，CoCA 在 12.12 小时即超过 RaR 35.02 小时的最佳验证分，实现 2.89× 的有效加速。
- **收益不依赖刷长度且保持探索**：医学域中 CoCA 回答变长，但科学域中后半程回答比 RaR 更短却拿到更高奖励；同时 CoCA 的策略熵下降更平缓，维持了更健康的探索能力，三随机种子下的平均分标准差也低于 RaR（0.17% vs 0.24%）。

## 亮点与洞察
- **将特权信息的角色从「分布模仿目标」转为「无符号相关性探针」**：以往自蒸馏方法把特权上下文当成教师直接拉近分布，导致与真实奖励发生梯度冲突；CoCA 只借用分布偏移的幅度（JSD）来定位 token，而把更新方向（正负号和预算大小）严格交给真实的组内评判结果，这一解耦思想干净地解决了两类范式的核心缺陷。
- **兼具理论优雅与工程极简的信用守恒形式**：通过 `T_i * softmax(beta * d)` 构造均值为 1 的正权重，天然保证每条细则的预算和符号严格守恒，且无需训练额外的归因模型或过程奖励模型，仅需对 Top-K 细则做少量前向推理即可无缝接入现有 GRPO 管线。
- **高度可迁移的通用范式**：只要任务存在多维可分解评价标准（如代码规范/安全性/效率多维评估、长文写作多维度审稿、多约束指令遵循、甚至多目标安全对齐），都可以直接复用「组内分解多维预算 + 条件化 JSD 定向分配」的框架，把粗粒度标量奖励升级为细粒度 token 优势。

## 局限与展望
- **依赖基座策略自身的条件化敏感度**：CoCA 用冻结策略自身在有无细则上下文下的 JSD 定位相关 token，如果基座模型能力较弱、本身难以理解某条细则的要求（例如在 Olmo3-7B 上相对 RaR 的增益从 Qwen3-8B 的 +4.2% 收缩到 +1.3%），相关性线索的信噪比就会下降。
- **超参数 $\beta$ 存在领域差异**：最优分配集中度在医学域为 5、科学域为 3，说明不同任务中细则对应的 token 跨度与 JSD 动态范围不同；目前需按领域手动调参，未来可结合 Proposition 3 给出的上界 $8\Delta_{ij}/b_{ij}^2$ 设计自适应温度调节机制。
- **离线评测与任务覆盖面仍可拓展**：实验集中在医学与科学开放域问答，尚未在长程多轮 Agent 轨迹、创意写作或代码工程等多步交互场景中验证；同时高昂的 LLM 裁判开销仍占训练时间大头，如何与轻量级校验器结合值得进一步探索。

## 相关工作与启发
- **vs RaR（标准 rubric-based RL）**: RaR 将所有细则压成单一标量优势均匀赋给每个 token，导致正负细则抵消与误伤；CoCA 在不改变裁判输入和 GRPO 外壳的前提下，将细则级结果无损分解并定向解析到相关 token，平均领先 4.2%。
- **vs OPSD / RaR+OPSD（细则条件化自蒸馏）**: OPSD 直接用细则提示构造自教师并用逆向 KL 模仿其分布，虽然提供 token 级信号但脱离真实评判结果，在所有基准上均发生性能退化；CoCA 放弃模仿教师分布，仅提取 JSD 作为相关性权重，既保持结果锚定又获得细粒度更新。
- **vs CoRT（反事实细则重放信用分配）**: CoRT 同样用反事实似然差异做 token 重加权，但它把单一权重施加在聚合后的回复级优势 $A_i$ 上，所有 token 仍被迫共享同一符号；CoCA 为每条入选细则保留独立符号预算并分别分配，因此能在同一回复中同时强化合规片段、抑制违规片段，平均领先 CoRT 3.8%。
- **vs POW3R / HeRL（细则重加权 / 后见探索）**: POW3R 依据组内方差调整细则权重，HeRL 利用失败回复与未满足细则引导探索，但两者本质上仍停留在回复级优势分配；CoCA 从 token 级信用分配切入，与之形成互补且在全部 7 个基准上均取得更高分数。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将特权细则信息从自蒸馏模仿目标重构为无符号 JSD 相关性线索，与组内结果锚定解耦，切入点非常精准且有理论支撑。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖医学与科学 7 个基准、7 个强基线、3 个不同规模/架构基座、2 个裁判模型，并配有详尽的消融、人工核验定位分析、耗时剖析与多随机种子验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题诊断、三条理论命题与方法设计环环相扣，公式推导严谨清晰，图表直击要害。
- 价值: ⭐⭐⭐⭐⭐ 改动极简、额外计算开销仅 3.8%，却能直接大幅提升开放域 RL 效果，对整个 LLM 后训练与多维对齐领域具有很强的实用与迁移价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Calibrating LLM Explanations to Human Decisions with Reinforcement Learning](calibrating_llm_explanations_to_human_decisions_with_reinforcement_learning.md)
- [\[ICML 2026\] TruthRL: Incentivizing Truthful LLMs via Reinforcement Learning](../../ICML2026/llm_alignment/truthrl_incentivizing_truthful_llms_via_reinforcement_learning.md)
- [\[NeurIPS 2025\] DeepVideo-R1: Video Reinforcement Fine-Tuning via Difficulty-aware Regressive GRPO](../../NeurIPS2025/llm_alignment/deepvideor1_video_reinforcement_finetuning_via_difficultyawa.md)
- [\[NeurIPS 2025\] Strategyproof Reinforcement Learning from Human Feedback](../../NeurIPS2025/llm_alignment/strategyproof_reinforcement_learning_from_human_feedback.md)
- [\[ACL 2026\] Too Correct to Learn: Reinforcement Learning on Saturated Reasoning Data](../../ACL2026/llm_alignment/too_correct_to_learn_reinforcement_learning_on_saturated_reasoning_data.md)

</div>

<!-- RELATED:END -->
