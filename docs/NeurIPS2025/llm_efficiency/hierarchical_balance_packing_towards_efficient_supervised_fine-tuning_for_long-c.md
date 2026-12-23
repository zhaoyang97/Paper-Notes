---
title: >-
  [论文解读] Hierarchical Balance Packing: Towards Efficient Supervised Fine-tuning for Long-Context LLM
description: >-
  [NeurIPS 2025][LLM效率][数据打包] 提出层次均衡打包（HBP）方法，通过多级打包分组、均衡批处理、自适应序列并行和稳定损失归一化，解决长短上下文混合 SFT 中的注意力计算不均衡和通信浪费问题，在 DeepSeek-V2 (236B) 上实现 2.4× 训练加速且性能无损。 领域现状：长上下文 LLM 在…
tags:
  - "NeurIPS 2025"
  - "LLM效率"
  - "数据打包"
  - "长上下文微调"
  - "序列并行"
  - "注意力均衡"
  - "课程学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_efficiency/hierarchical_balance_packing_towards_efficient_supervised_fine-tuning_for_long-c/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_efficiency/hierarchical_balance_packing_towards_efficient_supervised_fine-tuning_for_long-c/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hierarchical Balance Packing: Towards Efficient Supervised Fine-tuning for Long-Context LLM

**会议**: NeurIPS 2025  
**arXiv**: [2503.07680](https://arxiv.org/abs/2503.07680)  
**代码**: [https://github.com/ModelTC/HBP](https://github.com/ModelTC/HBP)  
**领域**: LLM效率  
**关键词**: 数据打包, 长上下文微调, 序列并行, 注意力均衡, 课程学习  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_efficiency/hierarchical_balance_packing_towards_efficient_supervised_fine-tuning_for_long-c/](https://papernotes.org/NeurIPS2025/llm_efficiency/hierarchical_balance_packing_towards_efficient_supervised_fine-tuning_for_long-c/)  

## 一句话总结
提出层次均衡打包（HBP）方法，通过多级打包分组、均衡批处理、自适应序列并行和稳定损失归一化，解决长短上下文混合 SFT 中的注意力计算不均衡和通信浪费问题，在 DeepSeek-V2 (236B) 上实现 2.4× 训练加速且性能无损。

## 研究背景与动机
**领域现状**：长上下文 LLM 在 SFT 阶段需要同时训练长上下文（如 128K）和短上下文数据以保持通用能力，主流做法是数据打包（packing）将变长数据拼接为等长 mini-batch。

**现有痛点**：朴素打包存在三个问题——(a) 长短样本混合导致注意力计算复杂度严重不均衡（ABR 高达 0.506），GPU 空等严重；(b) 短数据被迫参与序列并行通信，通信开销浪费（CR=1.0）；(c) 不同 DP 组间算力分配不均导致同步等待。

**核心矛盾**：单一打包长度无法同时优化短序列（无需 SP，低注意力复杂度）和长序列（需 SP，高注意力复杂度）的训练效率，二者的最优训练策略（SP 度、GC 配置）截然不同。

**本文目标** (a) 如何自动确定最优的多级打包分组？(b) 如何将样本分配到最优分组并均衡注意力计算？(c) 如何设计动态训练流水线适配多级输入？

**切入角度**：作者提出两个新指标 ABR（注意力均衡比）和 CR（通信比）来量化朴素打包的低效，发现不同长度的最优 SP/GC 策略差异巨大（32K 最优 SP=8，128K 最优 SP=8 但 GC 层数不同），因此应分级处理。

**核心 idea**：将单级打包替换为多级层次打包，每级配置最优 SP/GC 策略，物理隔离长短数据以消除通信浪费和注意力不均衡。

## 方法详解

### 整体框架
HBP 包含三个阶段：(1) **层次分组自动选择**：通过 profiling 确定最优打包长度集合及对应的 SP/GC 配置；(2) **均衡打包**：将数据分配到各分组，通过贪心填充和基于注意力复杂度的排序构建均衡 batch；(3) **动态训练流水线**：自适应 SP 切换、课程学习、稳定损失归一化。

### 关键设计

1. **层次分组自动选择 (Algorithm 1)**:

    - 功能：自动确定最优的打包长度集合 $L_p = \{l_1, l_{best}, l_2, l_{max}\}$
    - 核心思路：Stage 1 对每个候选长度（如 8K/16K/32K/64K/128K）搜索最优 SP 度和 GC 配置，选出迭代时间最短的 $l_{best}$；Stage 2 进一步优化通信——计算 $l_1 = \lfloor l_{best}/sp \rfloor$ 作为无需 SP 通信的最小分组
    - 设计动机：手动选分组次优（消融实验证明自动选择比手动快 12%），且不同硬件/模型的最优策略不同，自动化是必要的

2. **均衡打包 (Algorithm 2)**:

    - 功能：将样本分配到各层级分组，确保 ABR、CR、DBR、PR 四个指标同时优化
    - 核心思路：(a) 按长度将数据集划分为子集 $D_1, ..., D_n$；(b) 各子集独立打包到对应长度 $l_i$；(c) GreedyFill 用小分组剩余数据填充大分组的空隙降低 PR；(d) Balance Batching 按注意力复杂度排序构建均衡 batch 降低 ABR
    - 设计动机：层次结构天然隔离长短数据，短数据不参与 SP 通信（CR 从 1.0 降到 0.173），按注意力复杂度排序使各 DP 组算力均衡（ABR 从 0.506 降到 0.002）

3. **稳定损失归一化器 (Stable Loss)**:

    - 功能：用全局平均 token 数 $T_{ave}$ 归一化损失，替代 Token-Mean 或 Sample-Mean
    - 核心思路：$\mathcal{L}_{stable} = \frac{\sum_i^{B_l} loss_i}{B_l \cdot T_{ave}}$，其中 $T_{ave} = \frac{\sum_i^{B_g} T_i}{B_g}$ 是全局 batch 的平均 token 数
    - 设计动机：Token-Mean 在 DP 组间 token 数不同时产生偏差；Sample-Mean 过度加权短序列；Sum Loss 导致梯度爆炸（1e+5）。Stable Loss 确保每个 token 对总损失贡献相等

### 训练策略
- **课程学习**：前 500 步仅训短上下文数据，之后混合长短数据交替训练，避免初始阶段因缺乏指令能力导致的损失剧烈波动
- **自适应 SP**：预初始化多个 SP 配置（零切换开销），不同打包组使用各自最优的 SP 度

## 实验关键数据

### 主实验

| 模型 | 方法 | 通用任务 AVE | Ruler-32K | Ruler-128K | LongBench | GPU Days | 加速比 |
|------|------|-------------|-----------|-----------|-----------|----------|--------|
| LLaMA3.1-8B | ISF (baseline) | 56.0 | 85.0 | 67.4 | 44.0 | 5.22 | 1.0× |
| LLaMA3.1-8B | **HBP** | **58.2** | 85.6 | **70.8** | 43.1 | **3.73** | **1.4×** |
| Qwen2.5-32B | ISF | 73.5 | 88.2 | 59.3 | 51.0 | 21.3 | 1.0× |
| Qwen2.5-32B | **HBP** | **76.2** | 88.3 | 59.0 | **51.9** | **16.0** | **1.33×** |
| LLaMA3.1-70B | ISF | 72.1 | 91.8 | 57.1 | 50.4 | 44.4 | 1.0× |
| LLaMA3.1-70B | **HBP** | **74.2** | **93.4** | 57.5 | **52.2** | **31.1** | **1.42×** |
| DeepSeek-V2 (236B) | ISF | 71.8 | 86.6 | - | 47.1 | 57.1 | 1.0× |
| DeepSeek-V2 (236B) | **HBP** | **72.0** | **87.3** | - | **50.3** | **23.8** | **2.4×** |

### 消融实验

| 配置 | ABR | CR | AVE | GPU Days (加速比) |
|------|-----|-----|-----|-----------------|
| ISF baseline | 0.506 | 1.0 | 56.0 | 5.22 (1.0×) |
| + 层次打包 | 0.288 | 0.173 | 56.4 | 4.51 (1.2×) |
| + 均衡批处理 | **0.002** | **0.173** | 56.6 | **3.73 (1.4×)** |
| + 课程学习 | 0.002 | 0.173 | **58.2** | 3.73 (1.4×) |

### 关键发现
- **层次打包**将 CR 从 1.0 降到 0.173（短数据不再参与无效 SP 通信），贡献 1.2× 加速
- **均衡批处理**将 ABR 从 0.288 降到 0.002，进一步贡献 0.2× 加速
- **Stable Loss** 在四种归一化器中全面最优：AVE 57.6, Ruler-128K 70.8 vs Token-Mean 的 56.6, 67.5
- **MoE 模型收益最大**：DeepSeek-V2 的高通信开销使 HBP 的通信节省效果放大到 2.4×
- 课程学习仅需 100-500 步即可显著提升性能（AVE +1.6, LongBench +1.5）

## 亮点与洞察
- **用新指标驱动新方法**：ABR 和 CR 两个指标精准量化了朴素打包的低效根源，直接指引了层次打包的设计。这种"先量化问题再解决问题"的思路很有方法论价值。
- **层次结构一举多得**：多级分组天然隔离长短数据（降 CR）、天然适配课程学习（先短后长）、天然匹配不同 SP/GC 配置，一个结构解决三个问题。
- **Stable Loss 的理论推导**：从"每个 token 对损失贡献相等"出发推导出 $T_{ave}$ 归一化，简洁优雅且效果显著，可直接应用于任何混合长度训练场景。
- **可迁移性**：HBP 的分级策略可迁移到多模态训练（图文混合长度差异大）或 MoE 预训练。

## 局限与展望
- **需要 profiling 阶段**：自动选择分组需预先 profiling 各配置的迭代时间，对新硬件/模型有一次性开销
- **静态分组**：分组方案在训练前确定后不再调整，无法适应训练过程中数据分布的动态变化
- **仅验证 SFT 阶段**：未在预训练阶段验证，预训练的数据分布和规模可能带来新的挑战
- **课程学习策略较简单**：仅用"先短后混合"的两阶段策略，更精细的课程设计（如渐进增长长度）可能进一步提升

## 评分
- 新颖性: ⭐⭐⭐⭐ 多级打包思路清晰自然，ABR/CR 指标有洞察力，但各技术组件（打包、课程学习、SP）均为已知技术的组合
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 8B→236B 四种模型规模，全面的消融和指标分析
- 写作质量: ⭐⭐⭐⭐ 问题分析清晰，算法描述完整，指标定义严谨
- 价值: ⭐⭐⭐⭐⭐ 解决长上下文 SFT 的实际瓶颈，2.4× 加速真实可用，工业界直接受益

## 与相关工作的对比

| 方法 | 核心思路 | HBP 优势 |
|------|---------|----------|
| LongAlign | 单级打包 + loss reweighting | HBP 多级打包消除注意力不均衡（ABR 0.506→0.002），且不牺牲长上下文性能（Ruler-128K 70.8 vs 57.5） |
| FlexSP | 在线动态分组 + 灵活 SP | HBP 全局离线分组零运行时开销（vs FlexSP 每迭代 5-15s），ABR 更低（0.002 vs 0.36），更快（3.73 vs 4.35 GPU Days） |
| ISF Packing | 单级迭代采样填充 | ISF 忽略注意力复杂度差异和 SP 通信浪费，HBP 在所有模型规模上均加速 1.33-2.4× |
| Sorted Batching | 按长度排序构建 batch | 排序无法控制跨 DP 组的注意力均衡，且长序列仍需与短序列共享 SP 通信 |

核心区别：HBP 首次将"打包长度"从单一固定值扩展为多级层次结构，每级独立配置 SP/GC 策略，从根本上解耦了长短数据的训练流水线。

## 启发与关联
- **指标驱动设计的方法论**：ABR 和 CR 两个新指标的提出是整篇工作的基石——先量化问题（注意力不均衡、通信浪费），再针对性设计解决方案。这种"定义指标→分析瓶颈→设计方法"的研究范式值得借鉴。
- **与多模态训练的关联**：多模态 SFT 中图文数据长度差异更大（图像 token 可能 576-2048，文本 100-8K），HBP 的分级策略可直接迁移。
- **Stable Loss 的广泛适用性**：$T_{ave}$ 归一化的理论推导（每个 token 对损失贡献相等）不依赖 HBP 的层次结构，可独立应用于任何混合长度训练场景，包括预训练。
- **与 MoE 训练的协同**：DeepSeek-V2 上 2.4× 加速说明 MoE 模型因专家通信开销大，对 SP 通信优化更敏感。HBP 的通信节省策略对 MoE 架构尤为重要。
- **课程学习的自然嵌入**：层次结构天然支持"先短后长"的课程策略，无需额外的采样器设计，这种方法上的简洁性是工程落地的关键。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Long-Context Modeling with Dynamic Hierarchical Sparse Attention for On-Device LLMs](long-context_modeling_with_dynamic_hierarchical_sparse_attention_for_on-device_l.md)
- [\[NeurIPS 2025\] Hardware-aligned Hierarchical Sparse Attention for Efficient Long-term Memory Access](hardware-aligned_hierarchical_sparse_attention_for_efficient_long-term_memory_ac.md)
- [\[ICLR 2026\] TokenSeek: Memory Efficient Fine Tuning via Instance-Aware Token Selection](../../ICLR2026/llm_efficiency/tokenseek_memory_efficient_fine_tuning_via_instance-aware_token_selection.md)
- [\[NeurIPS 2025\] Technical Debt in In-Context Learning: Diminishing Efficiency in Long Context](technical_debt_in_in-context_learning_diminishing_efficiency_in_long_context.md)
- [\[ICML 2026\] ReMoE: Boosting Expert Reuse through Router Fine-Tuning in Memory-Constrained MoE LLM Inference](../../ICML2026/llm_efficiency/remoe_boosting_expert_reuse_through_router_fine-tuning_in_memory-constrained_moe.md)

</div>

<!-- RELATED:END -->
