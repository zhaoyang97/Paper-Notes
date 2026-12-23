---
title: >-
  [论文解读] Group then Scale: Dynamic Mixture-of-Experts Multilingual Language Model
description: >-
  [ACL 2025][多语言/翻译][multilingual LLM] 提出 DMoE——基于参数偏差的动态语言分组 + 选择性 MoE 层扩展方法，通过仅 10 步微调量化语言间相似性，将相似语言分组共享同一 expert，只在参数偏差大的层（语言特定层）扩展为 MoE 层，在 18~128 种语言上 PPL 比持续预训练降低 11.4%，用 3.6 倍少的参数超越 X-ELM 9.6%。
tags:
  - "ACL 2025"
  - "多语言/翻译"
  - "multilingual LLM"
  - "mixture of experts"
  - "curse of multilinguality"
  - "language grouping"
  - "parameter deviation"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multilingual_mt/group_then_scale_dynamic_mixture-of-experts_multilingual_language_model/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multilingual_mt/group_then_scale_dynamic_mixture-of-experts_multilingual_language_model/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Group then Scale: Dynamic Mixture-of-Experts Multilingual Language Model

**会议**: ACL 2025  
**arXiv**: [2506.12388](https://arxiv.org/abs/2506.12388)  
**代码**: [GitHub](https://github.com/ZNLP/DMoE)  
**领域**: LLM效率/多语言  
**关键词**: multilingual LLM, mixture of experts, curse of multilinguality, language grouping, parameter deviation  
**网页版**: [https://papernotes.org/ACL2025/multilingual_mt/group_then_scale_dynamic_mixture-of-experts_multilingual_language_model/](https://papernotes.org/ACL2025/multilingual_mt/group_then_scale_dynamic_mixture-of-experts_multilingual_language_model/)  

## 一句话总结
提出 DMoE——基于参数偏差的动态语言分组 + 选择性 MoE 层扩展方法，通过仅 10 步微调量化语言间相似性，将相似语言分组共享同一 expert，只在参数偏差大的层（语言特定层）扩展为 MoE 层，在 18~128 种语言上 PPL 比持续预训练降低 11.4%，用 3.6 倍少的参数超越 X-ELM 9.6%。

## 研究背景与动机

**领域现状**：多语言 LLM 在中低资源语言上性能远不及高资源语言，核心原因是"多语言诅咒"（curse of multilinguality）——大量语言竞争有限模型容量，不相似语言间产生负迁移。

**现有痛点**：(a) X-MOD 为每种语言训练一个 adapter，需要语言识别，参数随语言数线性增长；(b) X-ELM 为每组语言分别训练模型，推理时融合 top-m 模型，成本高；(c) 缺乏精确量化语言相似性和定位"哪些层需要更多容量"的方法。

**核心矛盾**：如何灵活增加 LLM 对大量语言的容量，同时促进相似语言间的正迁移？

**本文目标**：(a) 确定哪些层是语言特定的（需要扩展）；(b) 如何分组语言以最大化组内相似性；(c) 如何支持新语言动态适配。

**切入角度**：用参数偏差（parameter deviation $\Delta\theta^x$）同时解决两个问题——层级偏差大 → 该层需 MoE 扩展；语言间偏差相似度高 → 归入同组共享 expert。

**核心 idea**：先对每种语言微调 10 步获取 $\Delta\theta^x$ → 按余弦相似度分组语言 → 偏差大的层扩展为 MoE（每个 expert 服务一个语言组）→ 新语言拷贝最近组的 expert 微调。

## 方法详解

### 整体框架
三步流程：(1) 计算每种语言的参数偏差 → (2) 分组语言 + 选择扩展层 → (3) 训练 MoE 模型（每组语言微调对应 expert）

### 关键设计

1. **参数偏差作为语言表示**

    - 功能：用 $\Delta\theta^x = \theta_{\text{finetuned}} - \theta_{\text{base}}$（仅 10 步微调）表征每种语言的特性
    - 核心思路：语言相似度 = $\cos(\Delta\theta^x, \Delta\theta^y)$；发现输入/输出附近层偏差最大（语言特定），中间层偏差小（可共享的"概念空间"）
    - 设计动机：比 LANG2VEC 等纯语言学特征更能捕获模型内部的语言表示差异

2. **语言分组（Maximin 优化）**

    - 功能：将 $K$ 种语言平衡分为 $G$ 组，最大化每组内最小相似度
    - 核心思路：贪心算法——每次找最相似的语言对合并，逐步扩展直到组满
    - 设计动机：组内高相似 = 梯度冲突少 = 共享 expert 更有效

3. **动态 MoE 层扩展**

    - 功能：只将偏差最大的 top-$\epsilon$ 层扩展为 MoE（而非全部层）
    - 核心思路：每个 MoE 层有 $g$ 个 expert（每组语言 1 个），训练时同组语言的 token 进同一 expert；Router 用语言组分类损失训练：$\mathcal{L}_{RC} = -\sum_x \sum_i \log P_i(l|x;\theta)$
    - 总损失：$\mathcal{L} = \mathcal{L}_{CLM} + \alpha \mathcal{L}_{RC}$

4. **新语言动态适配**

    - 功能：为新语言找到最近的 expert 并拷贝微调
    - 核心思路：新语言输入所有 expert → PPL 最低的 expert 是最相似的 → 拷贝该 expert 并只微调它（其余参数冻结）
    - 设计动机：只更新新 expert → 不影响已学语言 → 缓解灾难性遗忘

## 实验关键数据

### 18 语言 PPL (BLOOM-560M)

| 方法 | 参数量 | 高资源 Avg | 中资源 Avg | 低资源 Avg | 全部 Avg |
|------|--------|-----------|-----------|-----------|---------|
| BLOOM (原始) | 560M | — | — | — | 56.9 |
| + Pre-train | 560M | — | — | — | 21.6 |
| X-ELM | 5.03B | — | — | — | 21.5 |
| Branch-Train-Mix | 1.57B | — | — | — | 21.2 |
| **DMoE (6 groups)** | **937M** | — | — | — | **19.5** |

### 消融：分组方法对比

| 分组方法 | 18语言 Avg PPL |
|---------|---------------|
| 随机分组 | 20.8 |
| LANG2VEC 分组 | 19.8 |
| **参数偏差分组 (本文)** | **19.5** |

### 128 语言扩展

| 方法 | Avg PPL |
|------|---------|
| + Pre-train | 26.3 |
| **DMoE** | **23.1** |

### 关键发现
- **只扩展 top 层即可**：输入/输出附近层偏差最大，只扩展这些层就获得大部分收益，中间层共享不损失性能
- **参数偏差分组优于语言学分组**："从模型学到的"相似性比"先验语言学知识"更有效——例如发现中文和日语被分在一起（共享汉字系统）
- **DMoE 用 937M 参数超越 X-ELM 的 5.03B 参数**——5.4 倍参数效率
- **新语言适配不损害旧语言**：冻结其他参数+只微调新 expert，旧语言 PPL 几乎不变
- **从 18 → 128 语言可扩展**：分组策略在大规模语言集上仍有效

## 亮点与洞察
- **"10步微调即可量化语言相似性"极其高效**：不需要训练额外的语言向量或计算梯度矩阵，只需 10 步就能产生有意义的参数偏差表示
- **"偏差大=需要更多容量"的直觉精准**：与"概念空间在中间层、语言特定层在首尾"的发现一致
- **语言分组 + MoE 的结合自然**：相比为每种语言一个 adapter（X-MOD）或每种语言一个模型（X-ELM），语言组 MoE 是参数效率和性能的最佳平衡
- **动态适配设计对实际部署有价值**：新语言上线不需要重训模型，只需拷贝最近 expert 微调

## 局限与展望
- **分组数 $K$ 是超参**：需要手动选择，不同模型/语言集可能需要不同的 $K$
- **路由依赖语言分类**：虽然不需要显式语言 ID，但 Router 的训练本质上是语言组分类
- **仅在小模型上验证**：最大 BLOOM-560M / Gemma-2B，未在 7B+ 上实验
- **语言组固定**：训练后不能动态调整组结构（如合并/分裂）
- **未与最新的 MoE 路由策略对比**：如 ST-MoE、Switch Transformer 的 load balancing

## 相关工作与启发
- **vs X-MOD (Pfeiffer et al., 2022)**：X-MOD 每语言一 adapter + 需要语言 ID，DMoE 每组一 expert + 自动路由
- **vs X-ELM (Blevins et al., 2024)**：X-ELM 每组一个完整模型，DMoE 共享大部分参数只扩展关键层——参数效率高 5x+
- **vs Branch-Train-Mix (Sukhbaatar et al., 2024)**：BTM 用领域分支，DMoE 用语言分支+动态层选择

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 参数偏差量化语言相似性+选择性 MoE 扩展，idea 精准且优雅
- 实验充分度: ⭐⭐⭐⭐ 18~128语言+多模型+多分组策略消融，但模型规模偏小
- 写作质量: ⭐⭐⭐⭐ 方法描述清晰，Figure 2 的三步流程图直观
- 价值: ⭐⭐⭐⭐⭐ 对多语言 LLM 的容量扩展和语言特化有直接实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Less, but Better: Efficient Multilingual Expansion for LLMs via Layer-wise Mixture-of-Experts](less_but_better_efficient_multilingual_expansion.md)
- [\[ICLR 2026\] Multilingual Routing in Mixture-of-Experts](../../ICLR2026/multilingual_mt/multilingual_routing_in_mixture-of-experts.md)
- [\[ACL 2025\] Towards Global AI Inclusivity: A Large-Scale Multilingual Terminology Dataset (GIST)](towards_global_ai_inclusivity_a_large-scale_multilingual_terminology_dataset_gis.md)
- [\[ACL 2025\] SIFT-50M: A Large-Scale Multilingual Dataset for Speech Instruction Fine-Tuning](sift-50m_a_large-scale_multilingual_dataset_for_speech_instruction_fine-tuning.md)
- [\[ACL 2025\] Just Go Parallel: Improving the Multilingual Capabilities of Large Language Models](just_go_parallel_improving_the_multilingual_capabilities_of_large_language_model.md)

</div>

<!-- RELATED:END -->
