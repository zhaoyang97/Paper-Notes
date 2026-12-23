---
title: >-
  [论文解读] Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse
description: >-
  [NeurIPS 2026][LLM效率][KV Cache 跨模型复用] 针对同家族多尺度大模型在级联路由或会话切换时接收端重新计算 Prefill 的高昂延迟，本文提出一种基于逐头闭式岭回归的跨模型 KV 缓存传输方法，通过跨层贪心筛选与 RoPE 解耦，无需梯度训练即可复用源模型 KV 缓存，在保持 73%–98% 准确率的同时实现 2.7–25 倍 Prefill 加速。
tags:
  - "NeurIPS 2026"
  - "LLM效率"
  - "KV Cache 跨模型复用"
  - "Prefill 加速"
  - "岭回归闭式解"
  - "内容空间解耦"
  - "大模型家族"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_efficiency/cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_efficiency/cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse

**会议**: NeurIPS 2026  
**arXiv**: [2608.03893](https://arxiv.org/abs/2608.03893)  
**论文**: [arXiv:2608.03893](https://arxiv.org/abs/2608.03893)  
**领域**: LLM 效率  
**关键词**: KV Cache 跨模型复用, Prefill 加速, 岭回归闭式解, 内容空间解耦, 大模型家族  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_efficiency/cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/](https://papernotes.org/NeurIPS2026/llm_efficiency/cross-model_kv_cache_transfer_in_llm_families_a_closed-form_linear_mapping_for_p/)  

## 一句话总结
针对同家族多尺度大模型在级联路由或会话切换时接收端重新计算 Prefill 的高昂延迟，本文提出一种基于逐头闭式岭回归的跨模型 KV 缓存传输方法，通过跨层贪心筛选与 RoPE 解耦，无需梯度训练即可复用源模型 KV 缓存，在保持 73%–98% 准确率的同时实现 2.7–25 倍 Prefill 加速。

## 研究背景与动机
在大语言模型的多智能体交互与长上下文推理服务中，会话上下文往往在数十轮交互中累积至数万 token。工业界为了兼顾服务质量与推理成本，普遍采用在同一模型家族内部不同尺度模型之间动态切换、路由级联（如高难度步骤切换大模型，日常简单交互回退小模型）的架构。然而，现有的前缀缓存机制仅局限于单模型自身重复请求的 KV 缓存复用。一旦发生跨模型切换，接收模型即使面对完全一致的前序上下文，也不得不重新执行完整的 Prefill 前向计算以重新构建属于自身层数与维度的 KV 缓存，由此引入了沉重的计算冗余、显存带宽压力和首字延迟（TTFT）。

这种调度的核心矛盾在于：源模型与目标模型在参数规模、网络深度甚至层级隐状态空间上均存在显著差异，使接收模型难以直接消费小模型产生的原始张量。以往试图打通跨模型 KV 共享的工作，要么需要引入额外的神经网络融合器（Neural Fusers）或潜在空间适配层并进行昂贵的梯度微调（如 C2C、LatentAlign），要么强行受限于完全相同的网络骨架或仅共享注意力权重模式（如 IAM、DroidSpeak）。这些方案不仅部署维护成本高昂，且训练过程繁琐，无法满足在线服务的轻量适配需求。

本文敏锐地发掘出同家族模型在预训练数据与注意力表征上的强共性，通过系统性探索证实同家族匹配 KV 配置的模型间存在显著的线性映射结构（例如在 Qwen3 14B 到 32B 上，多层线性回归即可解释目标层 79% 的 Key 与 65% 的 Value 方差）。**核心 idea：将跨模型 KV 缓存复用形式化为解耦位置编码后的逐头线性映射问题，利用少量无标注校准样本闭式求解岭回归权重，结合跨层贪婪筛选与内容空间变换，实现零梯度、即插即用且跨上下文长度通用的高效 Prefill 复用。**

## 方法详解

### 整体框架
跨模型 KV 缓存传输的目标是学习映射函数 $f: \mathcal{C}_{\mathcal{S}} \to \hat{\mathcal{C}}_{\mathcal{T}}$，使得目标模型 $\mathcal{T}$ 在直接使用重建缓存 $\hat{\mathcal{C}}_{\mathcal{T}}$ 解码时，其下游性能无损逼近自身全量 Prefill 的基线效果。整体处理流水线分为三个紧密衔接的阶段：
1. **RoPE 解耦与位置无关变换**：接收源模型生成的原始 Key 缓存，利用 RoPE 旋转矩阵的正交性逆转其位置旋转，抽取出纯净的内容语义表征；
2. **跨层源层筛选与特征拼接**：依据验证集上单源层决定系数 $R^2$ 的高低，为每一个目标层自适应选取预测力最强的 top-$k$ 个源层，并将对应层的所有 KV 头特征跨头拼接为高维输入表征；
3. **逐头闭式岭回归与目标 RoPE 注入**：针对目标模型的每个注意力头，独立计算闭式岭回归投影矩阵完成跨模型映射，并在推理端为重建出的目标 Key 重新注入目标模型当前位置的 RoPE，最终组装成目标模型可直接读取的 KV 缓存送入解码引擎。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["源模型 KV 缓存输入<br/>K 带源模型 RoPE 旋转，V 无位置编码"] --> B["RoPE 解耦与位置逆变换<br/>正交逆矩阵逆转旋转，剥离语义内容"]
    B --> C["跨层源层筛选与特征拼接<br/>基于 R² 选 top-k 源层拼接输入"]
    C --> D["逐头闭式岭回归投影<br/>闭式求解映射矩阵，零梯度无参数共享"]
    D --> E["目标 RoPE 注入与缓存重构<br/>注入目标模型位置旋转，输出目标 KV"]
    E --> F["目标模型直接跳过 Prefill 启动生成解码"]
```

### 关键设计

**1. 逐头闭式岭回归：解耦层宽与头配置的无梯度独立映射**
不同尺度模型在网络深度 $L$、隐藏层维度以及注意力头配置上常常不一致。为了避免参数耦合带来的优化病态，本文将全模型映射细粒度拆解为目标模型每一层、每一个注意力头的独立线性求解。针对目标层 $l$、注意力头 $h$，构建线性变换：
$$\hat{\mathbf{K}}_{t}^{l,h} = \mathbf{X}_{K}^{l} \mathbf{W}_{K}^{l,h} + \mathbf{b}_{K}^{l,h}, \qquad \hat{\mathbf{V}}_{t}^{l,h} = \mathbf{X}_{V}^{l} \mathbf{W}_{V}^{l,h} + \mathbf{b}_{V}^{l,h}$$
由于拼接后的源层特征维度高达数千甚至上万，协方差矩阵极易呈现近奇异状态。本文引入吉洪诺夫正则化（Tikhonov Regularization），设定惩罚系数 $\lambda = 0.01$，通过闭式正则化方程：
$$\mathbf{W}^{*} = (\mathbf{X}^{\top} \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^{\top} \mathbf{Y}$$
直接求得全局最优权重。偏置 $\mathbf{b}$ 则通过中心化均值直接回填。该设计的巧妙之处在于，全过程完全无需反向传播或学习率调优，且协方差矩阵 $\mathbf{X}^{\top} \mathbf{X}$ 在同一目标层的所有注意力头之间完全复用，使得单个模型对的拟合时间缩短至 1 小时内（8×H100 上仅需 47–87 分钟）。

**2. 跨层源层筛选：跨层深浅关联打破一一对应限制**
由于源模型和目标模型的深度存在非线性对应关系（如 8B 与 70B 的层数相差 2.5 倍），若机械式地采用一对一或均匀插值层映射，会造成严重的信息损失。探测实验发现，单层源特征仅能解释目标层约 56% 的 Key 方差和 32% 的 Value 方差，而多个源层中分布着高度互补的语义。为此，算法在离线校准阶段针对每个目标层计算全部源层的单层预测 $R^2$，动态筛选出综合表现最好的前 $k$ 个源层 $\{l_1, l_2, \dots, l_k\}$，并将对应层的全部 KV 头特征横向拼接成复合特征矩阵 $\mathbf{X}^l$。实验表明，随着 $k$ 从 1 扩展至 8，Key 的方差解释度跃升至 79%，Value 跃升至 65%，赋予了网络跨深度重构深层抽象表征的能力。

**3. 内容空间解耦与 RoPE 逆变换：实现跨序列长度通用泛化**
现代 LLM 广泛采用旋转位置编码（RoPE），导致缓存中的 Key 张量不仅携带语义信息，还被紧紧绑定了绝对/相对位置旋转相位 $\mathbf{k}_{\text{RoPE}}(t) = \mathbf{R}_{\Theta}(t) \mathbf{k}_{\text{content}}$。若直接在带 RoPE 的张量上拟合回归，回归权重会被迫过拟合于校准阶段见过的短序列（如 1024 长度）位置分布，在长文本推理时彻底失效。本文利用 RoPE 旋转矩阵的正交性（其逆变换严格等于转置 $\mathbf{R}_{\Theta}^{-1}(t) = \mathbf{R}_{\Theta}^{\top}(t)$），在进入岭回归之前对源 Key 执行严格的逆旋转脱敏，剥离出位置无关的内容空间；在回归映射完成后，再按目标模型的位置基频与当前 token 步数重新执行目标 RoPE 旋转 $\mathbf{R}_{\Theta_t}(t)$。这使得线性映射矩阵完全转变为“语义流形转换器”，天然支持任意长文本推理（验证至 32k 长度），且计算开销仅为毫秒级的逐元素正交变换。

### 损失函数 / 训练策略
该映射框架属于完全**无梯度（Gradient-Free）**方法。校准数据仅采用通用无标注语料 FineWeb-Edu 中的 500 条序列，截断至 1024 token 并采用 stride=4 进行降采样，形成约 12.8 万个 token 级的观测样本。每个模型对的求解均在单台 8×H100 节点上执行，全精度矩阵求逆与投影权重导出仅耗时约 50 分钟，所得权重占用 4–12 GB 磁盘或主机内存，在线推理时仅相当于一层轻量的批量矩阵乘法（Batched Matmul）。针对部分非线性程度极高的难迁移模型对，论文补充探索了非线性 MLP 变体（2 层 1024 单元的 ReLU 结构），使用 Adam 优化器在相同校准集上以均方误差（MSE）目标训练 20 个 epoch，作为探索误差分布的非线性扩展。

## 实验关键数据

### 主实验
主实验在 Qwen3、Llama 3.1 和 Ministral 3 三大模型家族的 6 个 KV 头配置匹配的模型对上展开，全面评估 ARC-Challenge、HellaSwag、WinoGrande、MMLU 和 GSM8K 上的小到大（S→L）迁移性能。

| 模型家族 | 模型对 (选择 $k$) | 总体平均留存率 (Avg) | 底线归一化留存率 ($\text{Avg}_{\text{fn}}$) | ARC-C | HellaSwag | WinoGrande | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|---|
| **随机基线** | — | — | — | 25.0% | 25.0% | 50.0% | 25.0% | ≈0.0% |
| **Qwen3** | 14B → 32B ($k=8$) | **97.6%** | **96.3%** | 101.0% | 97.6% | 98.5% | 95.0% | 95.6% |
| **Qwen3** | 8B → 32B ($k=12$) | **87.5%** | **80.7%** | 94.0% | 95.2% | 91.0% | 88.5% | 68.8% |
| **Llama 3.1** | 8B → 70B ($k=20$) | **72.8%** | **62.9%** | 90.9% | 94.4% | 87.1% | 73.3% | 18.2% |
| **Ministral 3**| 3B → 8B ($k=\text{all}$) | **76.2%** | **65.9%** | 90.6% | 93.3% | 91.3% | 69.4% | 36.6% |
| **Ministral 3**| 3B → 14B ($k=20$) | 44.2% | 14.7% | 43.6% | 68.0% | 74.0% | 32.0% | 3.2% |
| **Ministral 3**| 8B → 14B ($k=12$) | 41.6% | 11.1% | 40.7% | 58.7% | 74.2% | 32.7% | 1.6% |

### 消融实验
在最佳表现的 Qwen3 14B → 32B 模型对上，对核心映射组件逐步剥离消融，以评估各模块的关键效用。

| 配置 | ARC-C | HellaSwag | WinoGrande | MMLU | GSM8K | WikiText-2 PPL | 说明 |
|---|---|---|---|---|---|---|---|
| **完整模型 (Full, $k=8$, Ridge, Content-space)** | **61.60** | **80.70** | **68.98** | **78.09** | **90.98** | **7.33** | 完整线性解耦映射 |
| 去掉推理端 RoPE 逆向注入 | 44.97 | 75.39 | 56.59 | 25.79 | 4.17 | 7.70 | 训练/推理端位置编码失配 |
| 全耦合 RoPE 拟合与推理 | 61.09 | 80.73 | 68.59 | 77.70 | 90.98 | 7.35 | 短序列性能持平，长序列失去通用性 |
| 去掉解耦 RoPE & 仅单源层 ($k=1$) | 27.65 | 44.81 | 51.78 | 26.07 | 0.38 | 22.73 | 跨层信息断崖式下跌，GSM8K 彻底失效 |
| 去掉解耦 RoPE & $k=1$ & 去掉岭正则化 | 36.43 | 62.26 | 51.22 | 51.26 | 1.44 | 9.86 | 普通 OLS 数值病态振荡 |

在非线性 MLP 对比实验中，针对发生严重退化的两个 Ministral 难对，非线性映射展现了显著的挽救能力：在 Ministral 3B → 14B 上 HellaSwag 留存率从 68.0% 提升至 92.3%（+24.3 pp）；在 Ministral 8B → 14B 上从 58.7% 提升至 95.5%（+36.8 pp）。

### 关键发现
- **跨层特征聚合至关重要**：$k=1$ 在所有基准测试中均无法维持性能，单层源特征严重欠拟合；随着 $k$ 增至 8–12，模型快速饱和并逼近理论上限，跨层信息的协同吸收是线性映射成立的关键。
- **决定下游性能的是误差在注意力敏感子空间的分布而非均方误差大小**：在 12 组模型迁移评估中，传统校准集 $R^2$ 与下游留存率甚至呈现弱负相关（Pearson $r = -0.20$）；而映射后注意力输出与真实注意力输出的余弦相似度与下游 HellaSwag 留存率呈现显著正相关（$r = +0.57$）。非线性 MLP 之所以能挽救退化对，其根本机理在于将残差误差从高注意力权重的敏感子空间重分配到了注意力忽略的正交子空间中（$K$-concentration 指标下降约 2.5）。
- **超高加速比与极低长会话漂移**：在 Qwen3 14B ↔ 32B 双向切换实验中，随着序列长度从 64 扩展至 32,768 token，线性映射器运行时间仅从 14 ms 微增至 278 ms，相比目标模型重新跑 Prefill（从 61.7 ms 暴增至 6975 ms）实现了高达 **4.4 至 25.1 倍**的延迟缩减；在 CoQA 连续 10 轮交互中，准确率漂移增幅仅在 1.7 pp 左右，具备极高的工程实用度。

## 亮点与洞察
- **闭式求解颠覆深度微调依赖**：发现同家族模型 KV 缓存存在极强的底层线性对应结构，以最朴素的岭回归替代了深度网络微调，摆脱了以往研究必须训练庞大 Adapter 的传统范式。
- **RoPE 正交分解释放长度外推自由**：巧妙利用 RoPE 旋转矩阵的正交几何性质剥离位置信息，使得原本绑死特定位置的回归器升格为与位置无关的语义映射器，无缝支持长序列复用。
- **注意力子空间误差重分配启示**：打破了以往模型重构“均方误差（MSE）越小越好”的直觉认知，指出下游注意力计算对误差方向具备强选择性，为未来跨模型特征蒸馏与对齐指明了以注意力输出余弦为导向的新目标。

## 局限与展望
- **依赖严格匹配的 KV 头配置**：当前线性映射严格要求源模型与目标模型共享相同的 KV 头数 $n_{\text{kv}}$ 与单头维度 $d_h$，对非对称 GQA 架构或跨家族模型（如 Qwen 到 Llama）尚未涵盖。
- **部分难模型对需引入非线性开销**：在 Ministral 14B 等目标模型对上，由于架构演进或训练配方差异，纯线性映射退化严重，必须依赖额外训练的非线性 MLP 才能挽救，增加了系统异构复杂度。
- **跨机通信带宽开销边界**：虽然计算延迟缩短至 1/25，但在分布式多机部署下，源端向目标端传输庞大 KV 缓存本身的跨机网络通信开销仍需结合具体网络拓扑仔细权衡。

## 相关工作与启发
- **vs C2C (Fu et al., 2026)**：C2C 采用两层前馈网络作为神经融合器，需要复杂的大规模微调；本文证实同家族内闭式线性投影已足够充分，推理耗时更低且零训练成本。
- **vs LatentAlign (Dery et al., 2026)**：LatentAlign 需要显式引入潜在空间对齐网络；本文直接在原始注意力头特征空间进行跨层拼接与解析，保持了纯粹的数学闭式结构。
- **vs IAM (Zhao et al., 2025)**：IAM 仅尝试复用小模型的注意力分布模式；本文直接迁移底层的 Key/Value 数值张量，保留了深层注意力的真实细粒度内容。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次发掘同家族跨尺度大模型 KV 缓存的线性结构，提出免训练的闭式解复用方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖三大主流开源家族、6 组跨尺度模型对、多种推理任务及深入的几何子空间分析。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰严密，实验消融切中要害，机理解释透彻令人信服。
- 价值: ⭐⭐⭐⭐⭐ 为长文本智能体服务与多模型级联调度提供了立竿见影的工程优化途径，极具实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] CompactAttention: Accelerating Chunked Prefill with Block-Union KV Selection](https://papernotes.org/NeurIPS2026/llm_efficiency/compactattention_accelerating_chunked_prefill_with_block_union_kv_selection/)
- [\[NeurIPS 2026\] Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://papernotes.org/NeurIPS2026/llm_efficiency/reformulating_kv_cache_eviction_problem_for_long-context_llm_inference/)
- [\[NeurIPS 2026\] DepthGraft: Structural Regularization through Hierarchical Cross-Layer KV Reconstruction](https://papernotes.org/NeurIPS2026/llm_efficiency/depthgraft_structural_regularization_through_hierarchical_cross_layer_kv_rec/)
- [\[NeurIPS 2026\] PatchKV: Weight-Space Compensation of KV Cache](https://papernotes.org/NeurIPS2026/llm_efficiency/patchkv_weight_space_compensation_of_kv_cache/)
- [\[NeurIPS 2026\] Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management](efficient_serving_for_dynamic_agent_workflows_with_prediction-based_kv-cache_man.md)

</div>

<!-- RELATED:END -->
