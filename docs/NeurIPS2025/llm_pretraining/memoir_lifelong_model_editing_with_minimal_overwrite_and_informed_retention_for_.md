---
title: >-
  [论文解读] MEMOIR: Lifelong Model Editing with Minimal Overwrite and Informed Retention for LLMs
description: >-
  [NeurIPS 2025][预训练][模型编辑] 提出MEMOIR框架，通过在FFN层引入零初始化的残差记忆矩阵，利用基于TopHash的稀疏掩码将每次编辑限制在记忆参数的不同子集上，推理时通过掩码重叠率识别相关编辑并条件性激活知识，在15000次连续编辑下仍保持可靠性、泛化性和局部性的最优平衡。
tags:
  - "NeurIPS 2025"
  - "预训练"
  - "模型编辑"
  - "终身学习"
  - "稀疏掩码"
  - "残差记忆"
  - "灾难性遗忘"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_pretraining/memoir_lifelong_model_editing_with_minimal_overwrite_and_informed_retention_for_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_pretraining/memoir_lifelong_model_editing_with_minimal_overwrite_and_informed_retention_for_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MEMOIR: Lifelong Model Editing with Minimal Overwrite and Informed Retention for LLMs

**会议**: NeurIPS 2025  
**arXiv**: [2506.07899](https://arxiv.org/abs/2506.07899)  
**代码**: [https://github.com/qym7/MEMOIR](https://github.com/qym7/MEMOIR)  
**领域**: 预训练  
**关键词**: 模型编辑, 终身学习, 稀疏掩码, 残差记忆, 灾难性遗忘  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_pretraining/memoir_lifelong_model_editing_with_minimal_overwrite_and_informed_retention_for_/](https://papernotes.org/NeurIPS2025/llm_pretraining/memoir_lifelong_model_editing_with_minimal_overwrite_and_informed_retention_for_/)  

## 一句话总结
提出MEMOIR框架，通过在FFN层引入零初始化的残差记忆矩阵，利用基于TopHash的稀疏掩码将每次编辑限制在记忆参数的不同子集上，推理时通过掩码重叠率识别相关编辑并条件性激活知识，在15000次连续编辑下仍保持可靠性、泛化性和局部性的最优平衡。

## 研究背景与动机
**领域现状**：LLM部署后需要持续更新知识（修正错误事实、纳入新信息），但完整微调成本高且易遗忘。模型编辑（model editing）方法分为两类：非参数方法（如GRACE，存储固定的输入-输出激活模式）和参数方法（如ROME/MEMIT/AlphaEdit，修改模型参数来注入知识）。

**现有痛点**：非参数方法虽然精确且局部性好，但泛化性差——无法处理语义相似但措辞不同的查询。参数方法泛化性较好，但连续编辑时**新编辑会覆盖旧编辑的参数更新**，导致灾难性遗忘。MEMIT在100次编辑后可靠性降到接近0，ROME在1000次编辑后几乎完全失效。

**核心矛盾**：可靠性（reliability）、泛化性（generalization）和局部性（locality）三者之间存在根本性的trade-off。GRACE完美的可靠性和局部性换来的是极差的泛化性（1000次编辑后仅0.37）；AlphaEdit泛化较好但局部性在大量编辑后急剧下降（1000次编辑后0.56）。

**本文目标** 设计一个能同时保持三个指标都高、并且能扩展到上万次连续编辑的终身模型编辑框架。

**切入角度**：借鉴持续学习中**稀疏性减轻遗忘**的思想——如果每次编辑只修改参数空间的一个小子集，且不同编辑使用不同子集，就能大幅减少干扰。关键创新是设计了TopHash机制来自动分配语义一致的稀疏掩码。

**核心 idea**：用输入激活的top-k选择+固定随机置换生成稀疏掩码，编辑时限制梯度更新到掩码对应的参数列，推理时通过掩码匹配判断是否激活残差记忆。

## 方法详解

### 整体框架
MEMOIR在LLM的一个中间Transformer block的FFN层中引入一个**残差记忆矩阵** $\mathbf{W}_m$（零初始化，与原始投影矩阵 $\mathbf{W}_0$ 同形状）。编辑时，通过稀疏掩码 $\mathcal{M}$ 将输入激活限制到 $k \ll D$ 个活跃维度，只更新 $\mathbf{W}_m$ 的对应列。推理时，计算输入的掩码与编辑数据库中所有掩码的重叠率，判断是否激活残差记忆。最终输出为：$\text{FFN}_{\text{edited}}(\mathbf{a}) = \mathbf{W}_0 \mathbf{a} + \mathbf{W}_m (\mathcal{M} \odot \mathbf{a})$。

### 关键设计

1. **TopHash稀疏掩码机制**：

    - 功能：为每个输入生成一个样本相关的二值掩码，决定哪些参数列参与编辑/推理
    - 核心思路：对输入激活 $\mathbf{a}$ 做中心化（减去不相关样本的均值），取top-k最大激活维度得到 $\mathcal{T}(\mathbf{a})$，再施加一个固定的随机置换 $\pi$ 得到最终掩码 $\mathcal{M}(\mathbf{a}) = \pi(\mathcal{T}(\mathbf{a}))$
    - 设计动机：Top-k选择保证**语义一致性**（语义相似的输入产生相似的激活模式→相似的掩码），随机置换引入**多样性**（避免所有编辑都集中在最显著的几个特征上，减少相互干扰）。中心化去除了在所有输入上都很大的"全局显著"特征，使掩码更具区分度
    - 本质上是一种Locality-Sensitive Hashing（LSH），将语义相似的输入映射到相同或接近的二值编码

2. **编辑阶段：稀疏分布式知识存储**：

    - 功能：每次编辑只更新 $\mathbf{W}_m$ 中掩码对应的 $k$ 列
    - 核心思路：对第 $t$ 次编辑 $(\mathbf{x}_e^t, \mathbf{y}_e^t)$，计算掩码 $\mathcal{M}(\mathbf{a}(\mathbf{x}_e^t))$，然后在masked forward pass下对 $\mathbf{W}_m$ 做梯度更新。只有掩码为1的列会收到梯度
    - 设计动机：不同编辑使用不同的参数子集，存储的知识在参数空间中分散分布，最大限度减少覆写。与MEMIT等方法在整个参数空间上做无约束更新形成对比
    - 不需要大量不相关样本做正则化（MEMIT需要10万样本，AlphaEdit也需要不相关样本），因为局部性由推理阶段的条件激活保证

3. **推理阶段：条件知识激活**：

    - 功能：判断输入是已编辑样本、其改写变体、还是无关样本，据此决定是否激活残差记忆
    - 核心思路：维护一个编辑掩码数据库。对新输入 $\mathbf{x}$，计算其掩码，找到数据库中Hamming距离最小的匹配 $\mathbf{x}_{\text{match}}$，计算重叠率 $R_{\text{match}} = \frac{1}{N}\|\mathcal{M}(\mathbf{a}(\mathbf{x})) \wedge \mathcal{M}(\mathbf{a}(\mathbf{x}_{\text{match}}))\|_1$
    - 如果 $R_{\text{match}} \geq \tau$（阈值），用匹配编辑的掩码激活残差记忆；否则完全跳过 $\mathbf{W}_m$，只用 $\mathbf{W}_0$
    - 关键细节：对改写变体使用**匹配编辑的掩码**（而非自身的掩码），这样改写输入能精确检索到原始编辑存储的知识列

### 损失函数 / 训练策略
每次编辑使用标准的交叉熵损失对 $\mathbf{W}_m$ 做几步梯度下降。原始模型参数全部冻结。超参数：稀疏度 $k/D$、重叠率阈值 $\tau$。

## 实验关键数据

### 主实验（ZsRE问答数据集，LLaMA-3-8B-Instruct）

| 方法 | T=1 Avg | T=100 Avg | T=1000 Avg | 说明 |
|------|---------|-----------|------------|------|
| Fine-tuning | 0.54 | 0.09 | 0.09 | 完全崩溃 |
| ROME | 0.97 | 0.06 | 0.03 | 百次后失效 |
| MEMIT | 0.98 | 0.02 | 0.00 | 百次后归零 |
| GRACE | 0.82 | 0.80 | 0.79 | 泛化始终差 |
| WISE | 0.92 | 0.74 | 0.77 | 可靠性不够 |
| AlphaEdit | 0.96 | 0.88 | 0.72 | 千次后局部性下降 |
| **MEMOIR** | **1.00** | **0.95** | **0.93** | 全面最优 |

### 消融实验

| 配置 | Rel. | Gen. | Loc. | Avg. | 说明 |
|------|------|------|------|------|------|
| Full MEMOIR | 0.94 | 0.85 | 1.00 | 0.93 | 完整模型 |
| w/o 置换 $\pi$ | 0.90 | 0.81 | 0.99 | 0.90 | 去掉随机置换，可靠性和泛化下降 |
| w/o top-k（随机掩码） | 0.96 | 0.41 | 1.00 | 0.79 | 泛化性崩溃——语义一致性丧失 |
| w/o 条件路由 | 0.94 | 0.79 | 0.47 | 0.73 | 局部性大幅下降 |

### 关键发现
- MEMOIR在1000次编辑下三个指标都超过0.85，是唯一做到这点的方法
- 扩展到15000次编辑仍保持竞争力，远超所有基线
- TopHash的两个组件（top-k选择+置换）缺一不可：top-k保证泛化，置换保证多样性
- 条件路由对局部性至关重要（从1.00降到0.47）
- 在LLaMA-3、Mistral、LLaMA-2、GPT-J四个backbone上均表现最优
- 在幻觉校正和OOD泛化基准上也达到SOTA

## 亮点与洞察
- **TopHash机制**非常巧妙：top-k选择本身就是一种天然的LSH——LLM的激活模式本身就对语义编码，利用这个性质来做知识路由，完全不需要额外的embedding模型或检索器。随机置换的加入更是精妙，将"最显著但最拥挤"的特征重映射到"不那么热门"的参数列上
- **零初始化 + 条件路由**的设计使得对不相关样本完全零影响（$\mathbf{W}_m$ 被完全绕过），实现了完美的locality，而无需任何不相关样本正则化
- 编辑阶段只需几步梯度下降，不需要MEMIT那样的10万样本前向传播来估计协方差矩阵，计算效率高很多

## 局限与展望
- 随着编辑数量增长，掩码数据库的Hamming距离搜索会变慢（虽然二值向量搜索相对快），对于超大规模（百万级）编辑可能需要近似最近邻搜索
- 稀疏度 $k/D$ 是一个需要调整的超参数，太大则干扰增多，太小则表达能力不足
- 只编辑单层FFN的 $\mathbf{W}_{\text{proj}}$——对于需要跨多层修改的复杂知识更新，可能不够
- 阈值 $\tau$ 的选择对性能敏感，不同数据集最优值不同
- 没有测试在真正的多跳推理场景下的表现（需要多个编辑知识协同工作）

## 相关工作与启发
- **vs GRACE**：GRACE也是非参数存储但用精确匹配，泛化差。MEMOIR用稀疏掩码做"模糊匹配"，兼得可靠性和泛化性
- **vs AlphaEdit**：AlphaEdit在null space中编辑以保持局部性，但长序列编辑后null space耗尽。MEMOIR的稀疏参数分配从根本上减少了干扰
- **vs WISE**：WISE引入外部记忆但用合并策略处理冲突，长序列下可靠性不足。MEMOIR的条件路由更精确
- **vs 持续学习方法**：借鉴了PackNet/SupSup等稀疏子网络方法的思想，但TopHash实现了无需训练的样本相关掩码分配

## 评分
- 新颖性: ⭐⭐⭐⭐ TopHash机制和条件路由的组合是新颖的，虽然各个组件（稀疏性、LSH、残差连接）本身不新
- 实验充分度: ⭐⭐⭐⭐⭐ 4个模型、多个基准、15000次编辑、详细消融，非常全面
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰，方法描述精确，图示直观
- 价值: ⭐⭐⭐⭐⭐ 终身模型编辑是实际部署中的刚需，MEMOIR在扩展性上有质的突破

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] WikiBigEdit: Understanding the Limits of Lifelong Knowledge Editing in LLMs](../../ICML2025/llm_pretraining/wikibigedit_understanding_the_limits_of_lifelong_knowledge_editing_in_llms.md)
- [\[NeurIPS 2025\] Edit Less, Achieve More: Dynamic Sparse Neuron Masking for Lifelong Knowledge Editing in LLMs](../interpretability/edit_less_achieve_more_dynamic_sparse_neuron_masking_for_lifelong_knowledge_edit.md)
- [\[ACL 2025\] Efficient Knowledge Editing via Minimal Precomputation](../../ACL2025/llm_nlp/efficient_knowledge_editing.md)
- [\[ACL 2026\] Representation Interventions Enable Lifelong Knowledge Memory Control in LLMs](../../ACL2026/llm_pretraining/representation_interventions_enable_lifelong_knowledge_memory_control_in_llms.md)
- [\[ACL 2026\] HiEdit: Lifelong Model Editing with Hierarchical Reinforcement Learning](../../ACL2026/llm_safety/hiedit_lifelong_model_editing_with_hierarchical_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
