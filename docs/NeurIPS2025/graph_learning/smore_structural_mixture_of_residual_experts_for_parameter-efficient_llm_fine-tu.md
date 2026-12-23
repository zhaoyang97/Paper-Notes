---
title: >-
  [论文解读] S'MoRE: Structural Mixture of Residual Experts for Parameter-Efficient LLM Fine-tuning
description: >-
  [NeurIPS 2025][图学习][参数高效微调] 提出S'MoRE框架，将低秩残差专家组织成多层树状结构，通过层次化路由为每个token构建定制化的"残差树"，在与LoRA相当的参数量下实现指数级增长的结构灵活性，显著提升LLM微调效果。 领域现状：大语言模型微调面临参数效率与模型容量的双重挑战。LoRA通过低秩分解实…
tags:
  - "NeurIPS 2025"
  - "图学习"
  - "参数高效微调"
  - "混合专家"
  - "LoRA"
  - "图神经网络"
  - "结构灵活性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/graph_learning/smore_structural_mixture_of_residual_experts_for_parameter-efficient_llm_fine-tu/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/graph_learning/smore_structural_mixture_of_residual_experts_for_parameter-efficient_llm_fine-tu/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# S'MoRE: Structural Mixture of Residual Experts for Parameter-Efficient LLM Fine-tuning

**会议**: NeurIPS 2025  
**arXiv**: [2504.06426](https://arxiv.org/abs/2504.06426)  
**代码**: [GitHub](https://github.com/ZimpleX/SMoRE-LLM)  
**领域**: 图学习  
**关键词**: 参数高效微调, 混合专家, LoRA, 图神经网络, 结构灵活性  
**网页版**: [https://papernotes.org/NeurIPS2025/graph_learning/smore_structural_mixture_of_residual_experts_for_parameter-efficient_llm_fine-tu/](https://papernotes.org/NeurIPS2025/graph_learning/smore_structural_mixture_of_residual_experts_for_parameter-efficient_llm_fine-tu/)  

## 一句话总结

提出S'MoRE框架，将低秩残差专家组织成多层树状结构，通过层次化路由为每个token构建定制化的"残差树"，在与LoRA相当的参数量下实现指数级增长的结构灵活性，显著提升LLM微调效果。

## 研究背景与动机

**领域现状**：大语言模型微调面临参数效率与模型容量的双重挑战。LoRA通过低秩分解实现参数高效但容量有限；MoE通过条件计算提升容量但参数利用率低。

**现有痛点**：
   - LoRA容量受限于固定的低秩结构，难以处理复杂任务
   - 传统MoE中多个专家需独立学习参数，参数效率低
   - 增加专家数量导致路由开销增大和专家利用不均

**核心矛盾**：DeepSeek-MoE等工作表明细粒度专家可提供更多路由选择（从 $\binom{16}{2}=120$ 到 $\binom{64}{8}=4.4B$），但在PEFT场景中专家本身已是低秩的，继续拆分并不理想。如何在不增加专家数量的情况下获得更高灵活性？

**本文目标**：在保持LoRA级参数效率的同时，通过利用专家间的结构关系（而非简单增加专家数量）指数级提升模型灵活性。

**切入角度**：关键洞察——相同的专家集合可以通过不同的连接方式形成指数多个非同构树结构，每种结构产生不同输出。从"选哪些专家"扩展到"已选专家如何连接"。

**核心 idea**：用多层残差专家的树状组合替代单层MoE的扁平聚合，通过结构多样性获得指数级路由灵活性。

## 方法详解

### 整体框架

S'MoRE将残差专家组织为 $L$ 层结构。对每个输入token $\bm{x}$：
1. **路由阶段**（自顶向下）：从最高层开始，层次化选择专家，构建深度为 $L$ 的"残差树"
2. **聚合阶段**（自底向上）：token沿激活的残差树自底向上传播，逐层聚合子节点信息

### 关键设计

#### 层次化残差分解

- **功能**：将专家权重分解为多阶残差项 $\bm{W}^i \approx \sum_{\ell=0}^{L-1} \bm{B}_\ell^i \cdot \bm{A}_\ell^i$
- **核心公式**（逐层传播）：
$$\bm{x}_{\ell+1}^i = \sum_{n \in \mathcal{N}_\ell^i} \alpha_\ell^{i,n} \cdot \sigma\left(\bm{B}_\ell^n \cdot \bm{A}_\ell^n \cdot \bm{x} + \bm{W}_\ell \cdot \bm{x}_\ell^n\right)$$
- **设计动机**：两路输入——原始token $\bm{x}$（跳连到各阶残差）和前一层输出 $\bm{x}_\ell^n$（深层交互），非线性 $\sigma$ 是区分非同构结构的关键

#### 层次化路由

- **功能**：自顶向下递归构建每个token的专家树
- **条件概率**：$p(i_{\ell-1} | i_{L-1}, \ldots, i_\ell, \bm{x})$，基于已激活的祖先专家选择子节点
- **路由实现**：为每个专家分配key向量 $\bm{k}_\ell^i$，用轻量MLP生成query向量
$$\bm{q} = \text{MLP}_\ell(\text{concat}(\bm{x}_{\text{down}}, \bm{k}_{\ell+1}^{i'}, \ldots))$$
$$\alpha_\ell^i = \text{softmax}(\langle \bm{k}_\ell^i, \bm{q} \rangle)$$

#### 维度设计

$$d_{\ell+1} = d_\ell + s_\ell \cdot r_\ell, \quad d_0 = 0$$

这是保证无信息损失的最小中间维度。确保 $d_L \ll d$（例如 $d_L=64$，$d=4096$）从而控制计算开销。

### 理论保证

**Theorem 3.4**（结构灵活性）：S'MoRE的结构灵活性为
$$\Gamma_{\text{S'MoRE}} = \prod_{\ell=0}^{L-1} \binom{s_\ell}{f_\ell}^{F_{\ell+1}}$$
其中 $F_\ell = \prod_{i=\ell}^{L-1} f_i$。对比MoMOR的上界 $\Gamma_{\text{MoMOR}}$，S'MoRE的灵活性呈指数级增长。

关键证明思路：将Eq.3视为图同构网络(GIN)的变体，S'MoRE的 $L$ 层传播模拟 $L$ 步WL测试，非线性 $\sigma$ 保证颜色细化过程的单射性，从而可区分所有非同构树。

### 参数效率

总参数量 $\approx 2 \cdot d \cdot d_L$，与等价秩为 $d_L$ 的LoRA相同。额外开销 $\Delta = \sum_{\ell=1}^L d_\ell^2$，$r_\ell=8$ 时仅1%，$r_\ell=16$ 时仅2%。

## 实验关键数据

### 主实验（LLaMA 3.2 1B, 5个NLU任务平均准确率）

| 方法 | Dense门 | Noisy Top-k | Switch门 | 参数量 |
|------|---------|-------------|----------|--------|
| LoRA | 59.15 | - | - | 0.022B |
| HydraLoRA(4) | 59.63 | - | - | 0.013B |
| MixLoRA(4) | 59.93 | 59.49 | 60.40 | ~0.086B |
| MixLoRA(8) | 60.25 | 59.62 | 60.40 | ~0.106B |
| **S'MoRE(2-2)** | **61.30** | 59.87 | **60.97** | 0.048B |
| **S'MoRE(4-4)** | **61.24** | **60.89** | **61.35** | ~0.099B |

### LLaMA 3 8B上的效果

S'MoRE在更大模型上同样持续超越LoRA和MixLoRA等基线，在ARC-c、CSQA等复杂任务上优势尤为明显。

### 消融实验

| 组件 | 影响 |
|------|------|
| 非线性激活 $\sigma$ | 移除后退化为MoMOR，无法区分非同构树 |
| 跨层参数共享(S'MoRE#) | 性能略降但参数更少，灵活性仍呈指数增长 |
| 层数 $L$ | $L=2$ 已获显著提升，$L=3,4$ 收益递减 |
| 路由方向 | 自顶向下优于自底向上 |

### 关键发现

1. 所有三种门控类型下S'MoRE均优于基线，表明框架对路由策略鲁棒
2. 2层S'MoRE(4-4)以Switch门在LLaMA 3.2 1B上达最高61.35%
3. 参数开销 $\Delta$ 占比极小：$r_\ell=8$ 两层时仅1.0%
4. 结构灵活性理论与实证一致：$s_\ell=4, f_\ell=2, L=2$ 时 $\Gamma_{\text{S'MoRE}}=1296$ 远超 $\Gamma_{\text{MoMOR}}=225$

## 亮点与洞察

1. **从"选哪些专家"到"怎么连接"**：开辟了MoE设计的新维度，超越了简单的细粒度拆分思路
2. **GNN视角的理论分析**：巧妙利用WL测试/图同构的理论工具分析MoE的表达力
3. **参数效率的精确控制**：通过维度递推公式(Eq.4)实现无信息损失的最小化设计
4. **实用性**：框架与LoRA参数量相当，可即插即用替换现有MoE-PEFT方法

## 局限与展望

1. 路由MLP引入少量额外计算（虽然论文声称可忽略，但层数增加时可能显著）
2. 推理延迟分析缺失——多层传播可能增加实际推理时间
3. 仅在NLU任务上验证，生成任务（如指令微调、代码生成）效果未知
4. 每层专家数 $s_\ell$ 和扇出 $f_\ell$ 的自适应选择未探索
5. $L \geq 3$ 时收益递减，如何打破这一瓶颈值得研究

## 相关工作与启发

- **DeepSeek-MoE** [Dai et al., 2024]：细粒度专家提升路由灵活性的实证发现，本文从结构角度提供了更优方案
- **GIN** [Xu et al., 2019]：图同构网络的WL测试表达力分析，被创新性地用于MoE结构灵活性证明
- **Mowst** [Zeng et al., 2024]：混合强弱专家，本文的多阶残差可视为垂直异构设计
- **HydraLoRA** [Tian et al., 2024]：LoRA多头设计，S'MoRE可视为其多层推广

## 评分

⭐⭐⭐⭐⭐

方法设计优雅，理论分析扎实（GNN+WL测试视角非常有趣），实验全面。"结构灵活性"的概念为MoE设计开辟了新维度，且参数效率控制精确。唯一不足是缺少生成任务实验和推理延迟分析。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Moscat: Mixture of Scope Experts at Test for Generalizing Deeper GNNs](mixture_of_scope_experts_at_test_generalizing_deeper_graph_neural_networks_with_.md)
- [\[NeurIPS 2025\] MoEMeta: Mixture-of-Experts Meta Learning for Few-Shot Relational Learning](moemeta_mixture-of-experts_meta_learning_for_few-shot_relational_learning.md)
- [\[AAAI 2026\] Magnitude-Modulated Equivariant Adapter for Parameter-Efficient Fine-Tuning of Equivariant Graph Neural Networks](../../AAAI2026/graph_learning/magnitude-modulated_equivariant_adapter_for_parameter-efficient_fine-tuning_of_e.md)
- [\[NeurIPS 2025\] The Underappreciated Power of Vision Models for Graph Structural Understanding](the_underappreciated_power_of_vision_models_for_graph_structural_understanding.md)
- [\[NeurIPS 2025\] ReMindRAG: Low-Cost LLM-Guided Knowledge Graph Traversal for Efficient RAG](remindrag_low-cost_llm-guided_knowledge_graph_traversal_for_efficient_rag.md)

</div>

<!-- RELATED:END -->
