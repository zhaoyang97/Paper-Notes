---
title: >-
  [论文解读] Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference
description: >-
  [NeurIPS 2025][模型压缩][KV Cache] 发现现有 KV cache 驱逐方法对所有注意力头均匀分配预算忽略了头间注意力集中度的巨大差异,提出 Ada-KV——首个 head-wise 自适应预算分配策略,将稀疏头的预算重新分配给分散头,理论证明最小化驱逐损失上界,在 29 个数据集上即插即用地提升现有方法。
tags:
  - "NeurIPS 2025"
  - "模型压缩"
  - "KV Cache"
  - "注意力驱逐"
  - "自适应预算分配"
  - "长序列推理"
  - "高效推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/model_compression/ada-kv_optimizing_kv_cache_eviction_by_adaptive_budget_allocation_for_efficient_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/model_compression/ada-kv_optimizing_kv_cache_eviction_by_adaptive_budget_allocation_for_efficient_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference

**会议**: NeurIPS 2025  
**arXiv**: [2407.11550](https://arxiv.org/abs/2407.11550)  
**代码**: [GitHub](https://github.com/FFY0/AdaKV)  
**领域**: LLM效率 / 模型压缩  
**关键词**: KV Cache, 注意力驱逐, 自适应预算分配, 长序列推理, 高效推理  
**网页版**: [https://papernotes.org/NeurIPS2025/model_compression/ada-kv_optimizing_kv_cache_eviction_by_adaptive_budget_allocation_for_efficient_/](https://papernotes.org/NeurIPS2025/model_compression/ada-kv_optimizing_kv_cache_eviction_by_adaptive_budget_allocation_for_efficient_/)  

## 一句话总结
发现现有 KV cache 驱逐方法对所有注意力头均匀分配预算忽略了头间注意力集中度的巨大差异,提出 Ada-KV——首个 head-wise 自适应预算分配策略,将稀疏头的预算重新分配给分散头,理论证明最小化驱逐损失上界,在 29 个数据集上即插即用地提升现有方法。

## 研究背景与动机

**领域现状**：LLM 推理中 KV cache 随序列长度线性增长,8B 模型处理 2M tokens 需 256GB 缓存。Top-k 驱逐方法（H2O、SnapKV、PyramidKV）通过保留注意力权重最高的 k 个元素来压缩 cache。

**现有痛点**：所有头共用相同的预算 $B_i = B/h$（均匀分配），但不同注意力头的注意力集中模式差异巨大——有的头高度集中在少数 token 上（稀疏头），有的则分散在很多 token 上（分散头）。

**核心矛盾**：均匀分配导致：稀疏头预算浪费（只需少量即可保留几乎全部注意力权重），分散头预算不足（丢失大量有用信息）。结果是整体驱逐损失非必要地高。

**切入角度**：建立驱逐损失的理论上界，证明自适应分配可以最小化该上界。

**核心 idea**：把稀疏头的多余预算调到分散头，全局 Top-B 选择自然实现最优分配。

## 方法详解

### 整体框架
给定总预算 $B$ 和所有头的注意力权重 $\{A_i\}$ → 拼接所有头的注意力权重 → 全局选 Top-B → 按各头被选中数量分配预算 $\{B_i^*\}$ → 各头独立执行 Top-k 驱逐。即插即用，与现有方法组合使用。

### 关键设计

1. **驱逐损失上界 (Theorem 3.1)**:

    - 功能：量化 cache 驱逐对注意力输出的影响
    - 核心思路：$L_1$ 驱逐损失 $\|y - \hat{y}\|_1 \leq \epsilon = 2hC - 2C \sum_{i} \sum_{j} \mathcal{I}_i^j A_i^j$，其中 $C = \max\{\|V_i W_i^O\|_\infty\}$
    - 含义：保留的注意力权重总和越大，驱逐损失上界越紧

2. **Top-k 驱逐的最优性 (Theorem 3.2)**:

    - 功能：证明给定预算分配后，Top-k 选择是最优的驱逐决策
    - 核心思路：$\{\mathcal{I}_i^*\} = \arg\min_{\{\mathcal{I}_i\}} \epsilon$——在固定预算下，保留注意力权重最大的 k 个元素最小化上界
    - 意义：解释了现有方法的优化目标

3. **自适应预算分配 (Algorithm 1, Theorem 3.3)**:

    - 功能：在头之间最优分配总预算
    - 核心思路：将所有头的注意力权重拼接为一个向量 $A = \text{Cat}(\{A_i\})$，全局选 Top-B，统计每个头被选中的频率 $f_i$ 作为预算 $B_i^* = f_i$
    - 理论保证：**Theorem 3.3** 证明此策略达到上界的全局最小值 $\epsilon^{**} = \min_{\{B_i\}} \epsilon^*$
    - 设计动机：稀疏头天然只有少数权重进入全局 Top-B，自动获得小预算；分散头有更多权重进入，自动获得大预算

4. **安全保护 (Safeguard)**:

    - 功能：在自适应分配和均匀分配之间插值
    - 核心思路：$B_i^* = \alpha \cdot B_i^* + (1-\alpha) \cdot B/h$，防止极端分配导致某些头预算过低
    - 默认 $\alpha$ 接近 1，绝大部分保持自适应

### 集成方式
- **Ada-SnapKV**：将 Ada-KV 集成到 SnapKV（用观察窗口的 query 识别关键 cache）
- **Ada-Pyramid**：将 Ada-KV 集成到 PyramidKV（层间预算调度）
- 即插即用，无需修改底层驱逐逻辑

### 高效实现
- CUDA kernel 实现，全局 Top-B 选择和频率统计的额外开销极小
- 不改变总预算，仅调整分配

## 实验关键数据

### 主实验

| 方法 | Ruler (13 datasets) 平均 | LongBench (16 datasets) 平均 | 预算 |
|------|------------------------|---------------------------|------|
| SnapKV (均匀) | 基线 | 基线 | 20%/40% |
| **Ada-SnapKV** | **+显著提升** | **+显著提升** | 20%/40% |
| PyramidKV (均匀) | 基线 | 基线 | 20%/40% |
| **Ada-Pyramid** | **+显著提升** | **+显著提升** | 20%/40% |

### Question-Aware vs Question-Agnostic

| 场景 | Ada-KV 提升 | 说明 |
|------|-----------|------|
| Question-Aware | +显著 | 标准场景 |
| **Question-Agnostic** | **+更大提升** | 更挑战，Ada-KV 优势更大 |

### 关键发现
- **自适应分配在低预算时优势更大**：预算越紧张（如 20%），均匀分配的浪费越严重，Ada-KV 的改善越明显
- **Question-Agnostic 场景更受益**：不利用问题信息时注意力模式更不均匀，自适应分配的价值更大
- **实际驱逐损失一致降低**：Figure 2 可视化显示，几乎所有样本的实际 L1 驱逐损失都在自适应分配下减少
- **跨模型通用**：在 Llama-3.1-8B-Instruct 等多个模型上验证

## 亮点与洞察
- **理论导向的算法设计**：从推导驱逐损失上界出发 → 证明 Top-k 最优性 → 证明自适应分配全局最优，逻辑链完整优雅。上界虽然不直接约束实际损失，但 empirically 也降低了实际损失。
- **极致简洁的实现**：Algorithm 1 仅 4 行伪代码——拼接、全局 Top-B、计数、分配。如此简单的方法却有严格理论保证和显著效果。
- **即插即用设计**：不改变驱逐方法本身，只优化预算分配，与任何 Top-k 方法正交组合。后续工作已大量采用此策略。
- **对注意力头多样性的深入分析**：揭示了不同头的注意力集中度差异可达数十倍，这个 observation 对理解 transformer 内部机制也有价值

## 局限与展望
- **仅优化 L1 上界**：实际使用 L2 或其他范数可能需要不同的分析
- **未考虑层间预算分配**：Ada-KV 只做头间分配，与 PyramidKV 的层间分配正交但未联合优化
- **安全保护超参 α**：需要根据场景调整，缺乏自动选择机制
- **改进方向**：(1) 联合优化层间+头间分配；(2) 动态预算（不同解码步不同分配）；(3) 与 sparse attention 方法结合

## 相关工作与启发
- **vs SnapKV**：SnapKV 提出用观察窗口识别关键 cache 但均匀分配预算，Ada-KV 在其基础上加自适应分配
- **vs H2O**：H2O 的 heavy hitter 策略同样均匀分配，Ada-KV 理论上改进了所有 Top-k 方法的预算策略
- **vs StreamingLLM**：StreamingLLM 用滑动窗口（无选择性），Ada-KV 是选择性驱逐的改进，效果远好于滑动窗口
- **vs Sparse Attention**：sparse attention 保留全部 cache 只选择性计算，Ada-KV 物理删除 cache 节省内存，两者正交可组合

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个头间自适应预算分配，理论证明全局最优性
- 实验充分度: ⭐⭐⭐⭐⭐ 29 个数据集，两个基准，两个场景（question-aware/agnostic），多种预算比例
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰，从上界→最优性→自适应分配的逻辑链紧密
- 价值: ⭐⭐⭐⭐⭐ 极度实用——简单、理论完备、即插即用、效果显著，后续工作已广泛采用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Inference-Time Hyper-Scaling with KV Cache Compression](inference-time_hyper-scaling_with_kv_cache_compression.md)
- [\[NeurIPS 2025\] KeyDiff: Key Similarity-Based KV Cache Eviction for Long-Context LLM Inference in Resource-Constrained Environments](keydiff_key_similarity-based_kv_cache_eviction_for_long-context_llm_inference_in.md)
- [\[NeurIPS 2025\] ChunkKV: Semantic-Preserving KV Cache Compression for Efficient Long-Context LLM Inference](chunkkv_semanticpreserving_kv_cache_compression_for_efficien.md)
- [\[NeurIPS 2025\] MUSTAFAR: Promoting Unstructured Sparsity for KV Cache Pruning in LLM Inference](mustafar_promoting_unstructured_sparsity_for_kv_cache_pruning_in_llm_inference.md)
- [\[ACL 2026\] DASH-KV: Accelerating Long-Context LLM Inference via Asymmetric KV Cache Hashing](../../ACL2026/model_compression/dash-kv_accelerating_long-context_llm_inference_via_asymmetric_kv_cache_hashing.md)

</div>

<!-- RELATED:END -->
