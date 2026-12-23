---
title: >-
  [论文解读] Lean Finder V2: Semantic Search for Mathlib That Disambiguates User Queries
description: >-
  [ICLR 2027][信息检索/RAG][Mathlib 语义检索] 本文提出面向 Lean 4 Mathlib 的语义检索框架 Lean Finder V2，通过检索器引导的对抗强化学习生成 60 万+ 条带标注的简短歧义查询，并在模型侧对比微调与输入侧 GEPA 查询重写提示优化两个层面协同消歧，在 MathlibQR 上将 Recall@10 相对此前最佳语义搜索引擎提升 14%，并把 Claude Code 在 FATE-H 上的定理证明通过率提升至 39.3%。
tags:
  - "ICLR 2027"
  - "信息检索/RAG"
  - "Mathlib 语义检索"
  - "查询消歧"
  - "对抗强化学习"
  - "查询重写"
  - "形式化定理证明"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/information_retrieval/lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/information_retrieval/lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Lean Finder V2: Semantic Search for Mathlib That Disambiguates User Queries

**会议**: ICLR 2027  
**arXiv**: [2610.30843](https://arxiv.org/abs/2610.30843)  
**OpenReview**: [https://openreview.net/forum?id=WyVkkjeYVr](https://openreview.net/forum?id=WyVkkjeYVr)  
**论文**: [Lean Finder V2 Project Page](https://leanfinder.github.io)  
**领域**: 信息检索/RAG  
**关键词**: Mathlib 语义检索, 查询消歧, 对抗强化学习, 查询重写, 形式化定理证明  
**网页版**: [https://papernotes.org/ICLR2027/information_retrieval/lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/](https://papernotes.org/ICLR2027/information_retrieval/lean_finder_v2_semantic_search_for_mathlib_that_disambiguates_user_queries/)  

## 一句话总结
本文提出面向 Lean 4 Mathlib 的语义检索框架 Lean Finder V2，通过检索器引导的对抗强化学习生成 60 万+ 条带标注的简短歧义查询，并在模型侧对比微调与输入侧 GEPA 查询重写提示优化两个层面协同消歧，在 MathlibQR 上将 Recall@10 相对此前最佳语义搜索引擎提升 14%，并把 Claude Code 在 FATE-H 上的定理证明通过率提升至 39.3%。

## 研究背景与动机
随着 Lean 4 及其核心数学库 Mathlib 扩展到超过 40 万条定理与定义（分布于约 1 万个文件），高效的语义定理检索已成为人类数学家和自动化证明智能体（如 Numina-Lean-Agent、Hilbert、Claude Code 等）在形式化证明中复用已有结论的关键基础设施。然而，真实场景中的查询往往非常简短且充满隐含前提：统计显示，人类用户和编程智能体提交的查询中位长度分别只有 16 和 15 个 token，通常只包含零散性质、符号记法、别名或局部假设，而把完整的数学概念与 Mathlib 命名体系留作隐含信息。相比之下，现有 Lean 搜索引擎（如 LeanSearch V2、LeanExplore、LeanDojo 和第一代 Lean Finder）大多依赖定理的非形式化改写（informalization，中位长度高达 82 个 token）或静态合成的上下文丰富查询来训练和建库，导致所有现有系统在短歧义查询上的表现都显著落后于上下文丰富查询。

这一性能落差的根源并非单纯的模型容量不足，而是严重的训练数据瓶颈：带真值 Mathlib 声明标注的真实短歧义查询极其稀缺。已有工作（如 Lean Finder V1）虽然尝试从 Zulip 讨论中聚类用户意图来合成查询，但生成过程与检索器当前的失效模式完全脱节，且中位长度仍达 34 token，难以覆盖检索器真正容易混淆的简短表述。如果直接用大模型自由生成短查询，又极易陷入两个极端——要么生成过于简单、检索器本就能命中的样本，要么为了制造难度而丢掉关键数学条件，产生与目标声明不匹配的噪声监督。

因此，本文从数据侧切入，将查询消歧统一到「合成高质量、针对当前检索器弱点的忠实歧义查询」这一核心抓手上，并在模型侧与输入侧同时发力。**核心 idea：利用检索器排名反馈与对齐门控驱动的对抗强化学习，持续生成忠实于目标声明但难倒当前检索器的简短歧义查询，并将同一批合成查询-声明对同时用于检索器的多轮对比微调（模型侧消歧）和基于 GEPA 的查询重写提示优化（输入侧消歧）。**

## 方法详解

### 整体框架
Lean Finder V2 围绕「如何从同一批合成歧义查询出发，在模型侧与输入侧协同消歧」构建两阶段互补流水线。在模型侧，系统先用大规模上下文丰富数据初始化 8B 稠密检索器（Round 0），随后开展两轮「查询生成器对抗强化学习 → 采样 30 万+ 条短歧义查询 → 检索器掩码对比学习重训」的交替迭代，累计产出超过 60 万条高质量短查询-声明对。在输入侧，系统复用同一批合成查询-声明对，利用固定下来的 Lean Finder V2 检索器作为排名评估器，通过 GEPA 反思式提示演化优化出一条通用的查询重写提示，在推理前显式补全用户查询中的隐含数学语境。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Mathlib 声明 +<br/>上下文丰富语料"] --> B["Round 0 检索器<br/>Qwen3-Embedding-8B 掩码 InfoNCE"]
    subgraph M["模型侧对抗训练（交替两轮）"]
        direction TB
        C["对抗查询生成与复合奖励<br/>对齐门控 × 排名难度 - 长度惩罚"] --> D["专家查询锚定与多轮交替优化<br/>CHORD 混合 SFT/GRPO → 重训检索器"]
    end
    B --> C
    D -->|下一轮更新难度信号| C
    D --> E["60 万+ 合成歧义查询<br/>+ Lean Finder V2 检索器"]
    E --> F["基于合成数据的 GEPA 查询重写优化<br/>排名标量分 + 反思式提示演化"]
    F --> G["推理部署：重写查询 → 检索<br/>（可选 Qwen3-Reranker-8B 重排）"]
```

### 关键设计

**1. 对抗查询生成与复合奖励：精准挖掘检索器盲区且防止语义漂移**

直接让语言模型针对 Mathlib 声明生成短查询存在两个痛点：一是生成的查询往往偏易，无法暴露当前检索器的排序缺陷；二是若只奖励高难度，模型会通过故意省略关键条件或胡言乱语来把目标排名压低，污染检索器训练数据。为此，本文把 Qwen3-4B 作为查询生成器，在每轮针对 2,000 条覆盖多数学模块的 Mathlib 声明采样 $G=8$ 条候选查询，并用 GRPO 进行在策略优化。其核心在于设计了一个乘性耦合的检索器引导奖励函数：

$$r(q, d) = \max\left\{0,\; j(q, d)\, f_{\mathrm{rank}}(k) - \lambda_{\mathrm{len}}\, p_{\mathrm{len}}(L)\right\}$$

当输出格式无效时奖励直接置零。式中最关键的是由 GPT-OSS-120B 充当的二值对齐门控 $j(q, d) \in \{0, 1\}$，它与难度项相乘而非相加，这意味着「忠实于目标声明」是不可交易的硬前提——任何偏题查询无论排名多差都只能得到 0 分（人工审计显示该门控与人类标注一致率达 98/100，假阳性仅 2.5%）。排名难度项 $f_{\mathrm{rank}}(k)$ 依据真实部署日志的返回深度分布进行分段标定：当目标排名 $k \le 5$ 时奖励为 0（说明当前检索器已把目标送入用户必然看到的 Top-5）；在 $5 < k \le 30$ 区间内按 $\log(k/5)/\log(30/5)$ 对数递增；在 $30 < k \le 100$ 区间内饱和为 1；当 $k > 100$ 时重新归零，避免把严重丢失目标信息的彻底失配样本误当作有效难题。此外，软长度惩罚 $p_{\mathrm{len}}(L)$ 在查询超过 40 token（略高于人类与智能体查询的 90 分位）后线性增长并在 50 token 处封顶，配合 $\lambda_{\mathrm{len}}=0.15$ 防止生成器通过堆砌冗余废话人为拉低排名。

**2. 专家查询锚定与多轮交替优化：贴合真实搜索习惯并动态追踪检索器演化**

仅靠对齐门控和难度奖励仍不足以让生成器学会人类数学家和编程智能体的真实提问风格（如缩写、符号片段、局部假设写法）。同时，随着检索器不断变强，固定生成器产出的样本会迅速过时。为了解决风格偏离与静态数据瓶颈，本文在第一轮生成器训练中引入了基于 CHORD 动态加权的混合目标：先从人类与编程智能体通过 `lean-lsp-mcp` 访问现有搜索引擎的真实交互日志中收集无标注查询，借助检索 Top-50 加 Claude Opus 5 裁判筛选出 2,000 条带真值标注的专家查询-声明对（严格去重以隔离所有评测集），再按 $\mathcal{L}_{\mathrm{hybrid}} = (1-\mu)\mathcal{L}_{\mathrm{GRPO}} + \mu\mathcal{L}_{\mathrm{SFT}}$ 训练，其中监督权重 $\mu$ 在 30 个衰减步内从 0.9 平滑降至 0.05，先将生成分布锚定在真实部署风格上，再过渡到在策略强化学习。

第一轮训练完成后，生成器为全量 Mathlib 声明采样约 30.7 万条短查询（中位长度 15 token），与原有上下文丰富数据合并，采用带假阴性掩码的 InfoNCE 损失重训检索器（Round 1）：当批内其他候选与当前查询的余弦相似度超过标注正例加边际 $m=0.1$ 时将其掩码，防止同义或高度等价的 Mathlib 声明被误当负样本压低。进入第二轮时，生成器从已完成风格对齐的第一轮检查点出发，去掉固定专家 SFT 项，完全依托更新后 Round 1 检索器的新排名反馈继续做纯 GRPO 适应，再生成约 30.7 万条中位长度 14 token 的短查询，累计 60 万+ 条合成对微调得到最终的 Lean Finder V2 检索器。

**3. 基于合成数据的 GEPA 查询重写优化：输入侧显式补全隐含数学语境**

即便检索器本身已针对短查询强化训练，许多真实查询在词面层面依然把关键的 Mathlib 概念名藏在符号或等式背后。现有的查询增强方法（如 LeanSearch、LeanDex 的重写接口）往往随意扩写冗长背景甚至引入错误定理名，反而把检索注意力带偏。本文观察到，对抗训练产出的合成歧义查询-声明对天然构成了输入侧提示优化的监督集，因此采用反思式提示演化框架 GEPA（以 DeepSeek-V4.1-Flash 同时担任重写模型与反思模型），在固定 Lean Finder V2 检索器的前提下优化一条通用的查询重写提示。

具体而言，作者从合成数据中抽取 200 条样本均分为反馈集与 Pareto 集。每一步从候选提示池中按 Pareto 支配优势采样一条提示，对反馈集小批量（大小 3）查询进行重写并送入固定检索器获取目标排名，随后计算兼顾绝对排名、相对原始查询增益与相对种子提示增益的标量分：

$$s_i(p) = \frac{\lambda_{\mathrm{abs}}}{\log_2(\mathrm{rank}_i(p)+1)} + \lambda_{\mathrm{orig}}\frac{\mathrm{rank}_i^{\mathrm{orig}}}{\mathrm{rank}_i^{\mathrm{orig}}+\mathrm{rank}_i(p)} + \lambda_{\mathrm{seed}}\frac{\mathrm{rank}_i^{\mathrm{seed}}}{\mathrm{rank}_i^{\mathrm{seed}}+\mathrm{rank}_i(p)}$$

其中权重设为 $\lambda_{\mathrm{abs}}=0.5$、$\lambda_{\mathrm{orig}}=\lambda_{\mathrm{seed}}=0.25$。系统同时把目标声明、原始查询、当前重写、种子重写、三者排名变化及 Top-10 召回列表打包成诊断文本交给反思模型，由其分析成败并提出可复用的提示修改规则；只有当新提示在当前小批量上平均分严格提升时才被保留并进入 Pareto 集评估。最终选出 Pareto 集平均分最高的单一提示用于所有测试查询的重写。

### 一个完整示例
以附录 J 中目标声明为 `CategoryTheory.Adjunction.homEquiv_naturality_left` 的查询为例，用户原始查询仅写出了伴随函子间的目标等式，将符号 $\Phi$ 的具体含义留作隐含信息，此时直接检索仅将目标排在第 7 位。若使用种子提示重写，只机械补上「lemma that」，排名仍停留在第 7 位；LeanSearch 增强则把精确等式替换成冗长改写并错误贴上「Left Triangle Identity」标签（与 Mathlib 中关于 unit/counit 的三角恒等式混淆），排名跌至第 8 位；LeanDex 增强堆砌了泛化的自然变换背景却未点明 hom-set 等价，排名进一步滑落到第 16 位。相比之下，GEPA 优化后的提示严格保留原等式与伴随语境，只精准补出「$\Phi$ 即 `Adjunction.homEquiv`，所求等式为其左自然性」，不额外添加多余假设，直接将目标声明从第 7 位拉升至第 1 位。

### 损失函数 / 训练策略
- **检索器训练**：基于 `Qwen3-Embedding-8B` 全参微调，使用带假阴性掩码的 InfoNCE（温度 $\tau=0.1$，掩码边际 $m=0.1$），单卡 batch size 32，学习率 $10^{-5}$，5% 线性预热；各轮对比实验均对齐总优化步数以保证公平。
- **查询生成器训练**：基于 `Qwen3-4B`，每轮在 2,000 条 Mathlib 声明上训练 1 个 epoch，GRPO 组大小 $G=8$，采样温度 1.0，KL 系数 $\beta=0.001$，学习率 $5\times 10^{-7}$，1% 预热；仅第一轮叠加 CHORD 混合 SFT 项（2,000 条 Opus 5 辅助标注的真实交互查询，$\mu$ 从 0.9 衰减至 0.05）。
- **GEPA 提示优化**：采用 `DeepSeek-V4.1-Flash`，反馈集与 Pareto 集各 100 条合成样本，反思小批量大小 3，总标量评估预算 $B=1,000$。
- **可选重排器（附录 E）**：基于 `Qwen3-Reranker-8B` 使用 LoRA（$r=8, \alpha=32$，全线性层）训练 1 个 epoch，学习率 $5\times 10^{-5}$，batch size 64，以 yes/no token logit 差经 sigmoid 输出相关性并用二元交叉熵优化。

## 实验关键数据

### 主实验
在 810 条人工构建的短歧义查询基准 MathlibQR（fair set）和 2,526 条上下文丰富测试集上，仅凭单阶段 8B 检索器，Lean Finder V2 在 MathlibQR 所有指标上均大幅超越现有系统（含两阶段 8B+8B 的 LeanSearch V2 以及通用智能体 Claude Code Sonnet 5），同时在上下文丰富查询上保持最高精度，并将两类查询的 Recall@10 差距收窄至 2.6 个百分点。

| 系统 | 参数规模 | MathlibQR nDCG@1 | MathlibQR nDCG@10 | MathlibQR Recall@10 | MathlibQR Recall@100 | Context-Rich nDCG@10 | Context-Rich Recall@10 |
|------|----------|------------------|-------------------|---------------------|----------------------|----------------------|------------------------|
| LeanExplore | 109M | 0.246 | 0.393 | 0.569 | 0.789 | 0.406 | 0.661 |
| LeanSearch V2 (retriever-only) | 8B | 0.340 | 0.494 | 0.657 | 0.830 | 0.596 | 0.783 |
| LeanSearch V2 (retriever+reranker) | 8B+8B | 0.470 | 0.623 | 0.780 | 0.858 | 0.691 | 0.873 |
| Claude Code (Sonnet 5) | – | 0.527 | 0.641 | 0.747 | – | 0.363 | 0.485 |
| TheoremGraph | 8B | 0.391 | 0.558 | 0.733 | – | – | – |
| Lean Finder | 7B | 0.370 | 0.533 | 0.698 | 0.875 | 0.742 | 0.914 |
| Lean Finder V2 Round 0 | 8B | 0.463 | 0.611 | 0.760 | 0.901 | 0.743 | 0.910 |
| Lean Finder V2 Round 1 | 8B | 0.520 | 0.682 | 0.842 | 0.951 | 0.743 | 0.916 |
| **Lean Finder V2 (最终单检索器)** | 8B | **0.558** | **0.732** | **0.893** | **0.973** | **0.749** | **0.919** |
| Lean Finder V2 + GEPA 重写 | 8B | 0.588 | 0.741 | 0.895 | 0.975 | – | – |
| Lean Finder V2 + Reranker + GEPA 重写 | 8B+8B | **0.610** | **0.746** | 0.890 | **0.981** | 0.779* | 0.939* |

> 注：带 `*` 的 Context-Rich 数值来自仅加 Reranker 配置（附录 Table 13），论文未在 Context-Rich 集上额外叠加 GEPA 重写。

在 200 条真实无标注部署查询上，GPT-5.6 Sol 与 Claude Opus 5 两位裁判均将 Lean Finder V2 排在首位：平均排名分别为 1.980 和 1.945，首位胜率分别为 35.0% 和 38.0%（次优 LeanSearch V2 为 26.0% 和 32.0%），两裁判首位一致率达 89.0%，且在 MathlibQR 人工标签一致性校验上均超 91%。在下游形式化代数证明基准 FATE-H（100 题、单题 $1 预算、三次独立运行）上，为 Claude Code (Sonnet 5) 接入不同检索工具的通过率对比如下：

| 检索工具配置 | FATE-H 平均通过率 (%) | 100 题总 Token 成本（估算） |
|--------------|------------------------|----------------------------|
| 无语义检索工具（仅内置知识 + grep） | 34.0 ± 1.0 | ~$94 |
| LeanExplore | 27.3 ± 0.6 | ~$98 |
| Lean Finder | 30.7 ± 1.2 | ~$97 |
| LeanSearch V2 (retriever+reranker) | 36.0 ± 1.0 | ~$92 |
| **Lean Finder V2** | **39.3 ± 1.2** | **~$90** |

### 消融实验
附录 B 在对齐生成步数、采样量与检索器优化步数的严格控制下，分别拆解了复合奖励项以及多轮 RL 迭代的贡献（表为 MathlibQR fair set 结果）：

| 消融配置 | nDCG@1 | nDCG@10 | Recall@10 | Recall@100 | 说明 |
|----------|--------|---------|-----------|------------|------|
| Round 0（仅上下文丰富数据） | 0.463 | 0.611 | 0.760 | 0.901 | 基准对照 |
| Round 1（仅难度奖励） | 0.453 | 0.602 | 0.762 | 0.919 | 缺少对齐门控，Top 排序低于 Round 0 |
| Round 1（仅对齐奖励） | 0.463 | 0.623 | 0.780 | 0.910 | 避免退化，但提升微弱 |
| Round 1（完整奖励） | 0.520 | 0.682 | 0.842 | 0.951 | 对齐+难度协同，Recall@10 跃升 +8.2 pt |
| 冻结基座生成器 ×2 轮采样 | 0.469 | 0.620 | 0.789 | 0.919 | 单纯增加采样量无效，甚至略降 |
| 仅专家查询 SFT 生成器 ×2 轮 | 0.473 | 0.633 | 0.795 | 0.914 | 只模仿风格不针对弱点，增益有限 |
| 固定 Round 1 RL 生成器 ×2 轮 | 0.515 | 0.676 | 0.830 | 0.954 | 不重训生成器再采样第二条几乎无收益 |
| **Lean Finder V2（两轮交替 RL）** | **0.558** | **0.732** | **0.893** | **0.973** | 第二轮自适应新弱点，Recall@10 再涨 +5.1 pt |

在输入侧查询重写消融（固定 Lean Finder V2 检索器、三次独立生成均值）中，未经优化的重写方法全部倒退，只有 GEPA 优化提示实现全面正收益：

| 查询重写配置 | nDCG@1 | nDCG@10 | Recall@10 | 说明 |
|--------------|--------|---------|-----------|------|
| 原始查询（不重写） | 0.558 | 0.732 | 0.893 | 单检索器基线 |
| LeanSearch 增强 | 0.475 ± 0.006 | 0.637 ± 0.004 | 0.808 ± 0.004 | 易过度改写甚至贴错定理名 |
| LeanDex 增强 | 0.520 ± 0.013 | 0.688 ± 0.009 | 0.852 ± 0.008 | 引入宽泛背景稀释精确意图 |
| GEPA 种子提示重写 | 0.532 ± 0.002 | 0.695 ± 0.005 | 0.854 ± 0.010 | 仅做表面措辞调整，反而掉点 |
| **GEPA 优化提示重写** | **0.588 ± 0.004** | **0.741 ± 0.002** | **0.895 ± 0.002** | 精准补全隐含术语，nDCG@1 提升 +3.0 pt |

### 关键发现
- **对齐门控与难度奖励缺一不可**：仅用难度奖励不仅在 MathlibQR 的 nDCG@1 上跌破 Round 0（0.453 vs 0.463），连上下文丰富集的 nDCG@10 也从 0.743 跌到 0.711；只有乘性对齐门控把住语义忠实底线，难度奖励才能转化为有效监督。
- **收益来自「自适应攻击」而非「多采样」**：无论是冻结基座模型、纯 SFT 生成器，还是固定第一轮 RL 生成器，多采样第二条查询都几乎不带来收益甚至略微下降；只有根据 Round 1 检索器的新弱点重新执行第二轮 GRPO，MathlibQR Recall@10 才从 0.842 跃升至 0.893。
- **检索质量决定了智能体是否值得调用工具**：在 FATE-H 固定 $1 预算下，接入较弱的 LeanExplore（27.3%）和 Lean Finder V1（30.7%）反而不如不用语义检索工具（34.0%），因为低相关结果会白白消耗智能体的上下文与推理轮次；只有 LeanSearch V2（36.0%）和 Lean Finder V2（39.3%）带来了净收益，且 Lean Finder V2 总成本最低（约 $90）。
- **强检索器上的查询重写以「精准拉升首位」为主**：Lean Finder V2 的 Recall@100 已达 0.973，GEPA 重写的主要价值是将真值声明从前排候选进一步推至 Top-1（nDCG@1 从 0.558 升至 0.588，叠加重排器达 0.610）。

## 亮点与洞察
- **用同一套对抗合成数据打通模型侧与输入侧消歧**：传统检索系统往往把模型训练与查询改写割裂开来，而本文精准抓住「缺少带标注短歧义查询」这一共同根因，让同一份 60 万+ 合成语料既用于对比学习微调，又用于 GEPA 提示演化，架构简洁且收益可叠加。
- **用真实部署统计而非盲目调参来标定 RL 奖励阈值**：将难度奖励的零点、饱和点与截断点（5 / 30 / 100）以及长度惩罚区间（40–50 token）直接对齐真实人类与智能体的请求深度和长度分位数，既省去了昂贵的全流程网格搜索，又天然避免了奖励黑客。
- **乘性对齐门控 + 动态衰减专家锚定（CHORD）的组合可直接迁移**：任何缺乏真实短查询标注的垂直领域检索（如大型代码库 API 检索、企业知识库检索、法律条文检索），都可以复用「日志少样本 SFT 锚定风格 → LLM 裁判乘性保真 → 检索器排名驱动多轮对抗生成 → GEPA 反思优化重写提示」这一闭环范式。

## 局限与展望
- **多轮迭代与超参敏感性尚未充分探索**：论文仅执行了两轮交替训练，且因每改动一次奖励阈值都需要重跑完整生成器-检索器流水线，未对 3 轮以上收敛极限及 $k_{\min}/k_{\mathrm{sat}}/k_{\mathrm{cut}}$ 阈值敏感性做系统消融。
- **依赖强闭源/超大 LLM 充当裁判与反思器**：训练管线需要 GPT-OSS-120B 做在线对齐门控、Claude Opus 5 辅助标注 2,000 条专家日志查询、DeepSeek-V4.1-Flash 做 GEPA 演化与在线重写，若将其推广到其他库或资源受限团队，标注与推理延迟成本仍需进一步压降。
- **输入侧重写未评估在上下文丰富查询及端到端定理证明中的代价**：GEPA 重写只在 MathlibQR 上验证了离线检索增益，未报告它在上下文丰富查询上是否会引入退化，也未测试「重写 + 重排」在 FATE-H 固定预算下带来的额外延迟与 token 开销是否划算。
- **后续可探索与多步证明状态更紧密的融合**：将当前局部 proof state、已有假设与短文本查询联合建模，并在 Mathlib 持续演进时支持增量式对抗刷新而非全量重训。

## 相关工作与启发
- **vs LeanSearch V2 (Gao et al., 2026)**：两者共享相同的 `Qwen3-Embedding-8B` 基座，但 LeanSearch V2 直接用层次化非形式化语料建库并依赖 8B 检索器 + 8B 重排器两阶段补强；本文通过针对短歧义查询的对抗微调，单靠一个 8B 检索器就在 MathlibQR 上反超其两阶段系统 11.3 个百分点的 Recall@10，证明适配真实查询分布比单纯堆叠重排更治本。
- **vs Lean Finder V1 (Lu et al., 2026)**：V1 从 Zulip 讨论中聚类用户意图静态合成查询（中位长度 34 token），未与检索器失效模式联动；V2 通过检索器排名反馈动态攻击自身弱点，将合成查询长度压缩至 14–15 token，全面覆盖人类与编程智能体的真实提问形态。
- **vs LeReT / DeepRetrieval 等 RL 查询优化方法**：已有基于 RL 的信息检索工作大多固定检索器、只训练查询重写器去迎合检索器；本文反过来把 RL 攻击器生成的难样本作为监督信号去迭代进化检索器本身，再辅以轻量的输入侧提示演化，实现了双向协同。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将检索器引导的对抗 RL 数据合成同时赋能模型微调与 GEPA 查询重写，直击真实短查询歧义痛点，设计克制而有效。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖人工短查询基准、上下文丰富基准、200 条真实无标注日志双裁判盲评、FATE-H 端到端定理证明以及细粒度的奖励与多轮消融。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定清晰，数据长度统计与案例剖析直观，公式定义、附录实现细节与超参理据交代得非常完整。
- 价值: ⭐⭐⭐⭐⭐ 为 AI4Math 与 Lean 4 智能体提供了极具实用价值的检索基础设施，并计划开源 60 万+ 歧义查询-声明语料。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Lean Finder: Semantic Search for Mathlib That Understands User Intents](../../ICLR2026/information_retrieval/lean_finder_semantic_search_for_mathlib_that_understands_user_intents.md)
- [\[ICLR 2027\] SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation](spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment.md)
- [\[NeurIPS 2026\] LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving](../../NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving.md)
- [\[NeurIPS 2026\] Semantic Search over 9 Million Mathematical Theorems](../../NeurIPS2026/information_retrieval/semantic_search_over_9_million_mathematical_theorems.md)
- [\[ACL 2025\] Uncovering Visual-Semantic Psycholinguistic Properties from the Distributional Structure of Text Embedding Space](../../ACL2025/information_retrieval/psycholinguistic_visual_semantic.md)

</div>

<!-- RELATED:END -->
