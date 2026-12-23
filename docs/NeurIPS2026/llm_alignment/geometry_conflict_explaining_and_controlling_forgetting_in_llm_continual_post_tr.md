---
title: '[论文解读] Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training'
description: '[NeurIPS2026][LLM安全][持续学习] 本文将LLM持续后训练中的灾难性遗忘解释为状态相关的更新整合失败，提出几何冲突指标与无数据融合方法GCWM，基于Bures-Wasserstein度量和冲突门控显著提升留存与下游综合性能。
  在大模型持续后训练中，序列化更新往往导致历史知识严重遗忘。本文揭示了任务协方差几何与演化模型状态几何失配是遗忘主因…'
tags:
- NeurIPS2026
- LLM安全
- 持续后训练
- 模型融合
- 灾难性遗忘
- 任务几何
- Wasserstein重构

---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_alignment/geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_alignment/geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training

**会议**: NeurIPS 2026  
**arXiv**: [2605.09608](https://arxiv.org/abs/2605.09608)  
**代码**: [https://github.com/wyy-code/GCWM](https://github.com/wyy-code/GCWM)  
**领域**: LLM对齐  
**关键词**: 持续后训练、灾难性遗忘、任务几何、几何冲突、模型融合、Wasserstein重心  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_alignment/geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/](https://papernotes.org/NeurIPS2026/llm_alignment/geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/)  

## 一句话总结

本文提出将大语言模型持续后训练的遗忘归因于“状态相对的更新整合失败”，通过归一化 Bures-Wasserstein 距离刻画任务协方差几何冲突，并构建几何冲突 Wasserstein 融合算法（GCWM），在无需回放数据的条件下实现了受控的几何感知增量融合更新。

## 研究背景与动机

随着大语言模型（LLM）落地需求的不断演化，持续后训练（Continual Post-Training）已成为向基座模型持续注入新领域知识、推理技能和对齐规范的核心范式。然而，在序列化后训练过程中，新任务的学习极易对既有知识造成不可逆的破坏，即灾难性遗忘（Catastrophic Forgetting）。现有的缓解策略主要涵盖四种路线：序列化微调（Seq. SFT）、重访历史样本的回放机制（Replay）、约束参数漂移的正则化方法（如 EWC）以及将任务适配向量组合的模型融合（Model Merging）。然而，现有方法在面对高度异构的 LLM 后训练任务时，缺乏对任务间兼容性的严密判定准则，无法回答核心的实践疑问：新任务参数更新在何时应该被强力整合进当前模型，在何时又应当受到抑制？

深入探究遗忘诱因时，传统直觉往往假设参数漂移范数越大则遗忘越严重。但实证分析表明，单纯依靠参数更新范数仅能作为粗粒度的漂移度量，其与遗忘损失的秩相关性较低；孤立的任务间成对子空间重叠比（SAR）或梯度余弦冲突同样不足以解释遗忘行为。核心矛盾在于：持续学习是一个序列化的累积过程，新任务更新所作用的对象是已经融合了过往历史的动态演化模型状态；仅分析孤立任务对之间的几何关系忽视了当前模型状态的几何基准。此外，梯度冲突主要暴露出优化层面的对立，且集中于注意力机制中的 Query/Key 投影，而更新整合层面的几何失配则高度集中于 MLP 层的 Gate/Up/Down 投影。

为了建立兼容性可控的后训练更新整合机制，本文从任务几何（Task Geometry）切入，将每个后训练任务抽象为其诱导的协方差几何结构，并基于 Bures-Wasserstein 距离量化任务与模型状态之间的几何冲突。**核心 idea：将灾难性遗忘视为状态相对的更新整合失败，利用高斯 Wasserstein 重心构建共享几何度量空间，并以分层几何冲突作为动态门控，自适应调控几何感知校正的融合强度。**

## 方法详解

### 整体框架

GCWM（Geometry-Conflict Wasserstein Merging）是一种在融合阶段完全无需历史或当前训练数据的增量整合方法。整体流程包括：首先从活跃任务更新中提取低秩协方差几何，通过正交化右奇异基底构建统一的投影空间；随后计算成对归一化 Bures-Wasserstein 距离以评估层级几何冲突，将其转化为非线性平滑门控系数；继而在投影空间内求解高斯 Wasserstein 重心以确定共享度量，执行白化变换、基底融合与再着色重构；最终通过增量差分机制仅将相对于前一合并状态的净变化注入演化模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务更新向量集合<br/>Δ_i = θ_i - θ_pre"] --> B["低秩投影与正交共享基底<br/>截断 SVD 构建 Q^(ℓ)"]
    B --> C["分层几何冲突评估<br/>归一化 Bures-Wasserstein 距离"]
    C --> D["自适应冲突门控<br/>计算 α^(ℓ) 调控校正权重"]
    B --> E["高斯 Wasserstein 重心<br/>局部共享度量 B_bar^(ℓ)"]
    E --> F["度量白化与几何感知融合<br/>白化 → 基础融合 → 再着色"]
    D --> G["门控混合与增量差分更新<br/>Δ_merge^(ℓ) 增量注入演化模型"]
    F --> G
```

### 关键设计

**1. 任务协方差几何与归一化 Bures-Wasserstein 冲突度量：刻画多维谱特征与主方向差异**

传统的向量余弦或范数度量无法反映参数更新所影响的子空间与能量分布。对于线性层 $\ell$，任务 $T_i$ 的更新矩阵为 $\Delta_i^{(\ell)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，其诱导的协方差几何定义为正则化的 Gram 矩阵 $C_i^{(\ell)} = (\Delta_i^{(\ell)})^\top \Delta_i^{(\ell)} + \lambda I$。为在统一坐标下对多个任务进行横向对比，GCWM 对每个更新执行截断 SVD 保留主右奇异方向，拼接后正交化构造共享基底 $Q^{(\ell)} = \text{orth}([V_1^{(\ell)}, \dots, V_m^{(\ell)}])$，并将协方差投影至共享空间：$B_i^{(\ell)} = (Q^{(\ell)})^\top C_i^{(\ell)} Q^{(\ell)}$。两任务间的几何冲突采用归一化 Bures-Wasserstein 距离定义：

$$
\gamma_{ij}^{(\ell)} = \frac{d_{\text{B}}^2\left(B_i^{(\ell)}, B_j^{(\ell)}\right)}{\text{tr}\left(B_i^{(\ell)}\right) + \text{tr}\left(B_j^{(\ell)}\right) + \varepsilon}, \quad d_{\text{B}}^2(A, B) = \text{tr}(A) + \text{tr}(B) - 2\,\text{tr}\left(\left(A^{1/2} B A^{1/2}\right)^{1/2}\right).
$$

该指标严格满足黎曼几何距离公理，能够灵敏捕捉任务间主特征空间的旋转偏差与特征值谱能量错配，为下游决策提供了比参数范数和子空间重叠率更精确的相容性信号。

**2. 自适应冲突门控机制：建立冲突驱动的层级更新控制信号**

获取成对几何冲突后，算法依据任务重要性权重计算层级加权冲突值 $g^{(\ell)} = \sum_{i < j} w_{ij} \gamma_{ij}^{(\ell)}$。该值不再仅作为被动分析指标，而是被转化为指导参数融合的主动门控因子 $\alpha^{(\ell)}$：

$$
\alpha^{(\ell)} = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min}) \, \sigma\left(\kappa (g^{(\ell)} - \tau)\right),
$$

其中 $\tau$ 为冲突阈值，$\kappa$ 控制激活锐度，$\sigma$ 为标准 Sigmoid 函数。当层级几何冲突较低（$g^{(\ell)} \le \tau$）时，表明任务更新几何与模型状态兼容性良好，$\alpha^{(\ell)}$ 趋于较小值，系统退化为普通无门控合并；而在几何冲突剧烈（$g^{(\ell)} \ge \tau$）的关键层，$\alpha^{(\ell)}$ 被推高，激活强力的几何感知重构分支，从而对高风险层实施精确的干扰抑制。

**3. 高斯 Wasserstein 重心与度量白化再着色：在共享曲率流形上实施无偏融合**

针对不同任务在各自参数流形上的曲率畸变，GCWM 通过求解正定矩阵流形上的高斯 Wasserstein 重心构建局部基准度量：$\bar{B}^{(\ell)} = \arg\min_{B \succeq 0} \sum_{i=1}^m \omega_i d_{\text{B}}^2(B, B_i^{(\ell)})$。在所获得的中心度量空间内，先对各任务的投影更新进行白化去相关处理 $\tilde{\Delta}_i^{(\ell)} = \Delta_i^{(\ell)} Q^{(\ell)} (\bar{B}^{(\ell)})^{-1/2}$，消除异构方差所导致的参数主导效应；随后调用鲁棒的基础聚合算子（如加权 WUDI）合成中间更新 $\tilde{\Delta}_{\text{geo}}^{(\ell)}$；最后施加逆向着色变换与基底投射 $\Delta_{\text{geo}}^{(\ell)} = \tilde{\Delta}_{\text{geo}}^{(\ell)} (\bar{B}^{(\ell)})^{1/2} (Q^{(\ell)})^\top$。最终层级更新由几何感知分支与常规融合分支按门控动态加权合成：

$$
\Delta_{\text{merge}}^{(\ell)} = \alpha^{(\ell)} \Delta_{\text{geo}}^{(\ell)} + (1 - \alpha^{(\ell)}) \Delta_{\text{plain}}^{(\ell)}.
$$

**4. 增量差分注入机制：保障序列化后训练的稳定性**

在持续学习的第 $t$ 步，若直接全量覆盖合并参数，会引入累积漂移并破坏已有优化轨迹。GCWM 采用状态差分策略，仅计算当前合并提议与前一步合并状态之间的增量偏置 $\Delta_{\text{inc}, t}^{(\ell)} = \Delta_{\text{merge}, t}^{(\ell)} - \Delta_{\text{merge}, t-1}^{(\ell)}$，并以学习率步长更新当前模型：$\theta_t^{(\ell)} = \theta_{t-1}^{(\ell)} + \eta_t \Delta_{\text{inc}, t}^{(\ell)}$。这一机制从数学上保证了模型参数沿着受控的几何相容路径持续演进。

### 损失函数 / 训练策略

在理论层面，论文证明了在局部平滑性与投影几何充要性假设下，先前任务 $u$ 在 GCWM 提议下的附加损失上界严格由成对几何冲突 $g_t^{(\ell)}$ 和度量位移 $\|\Delta_{\text{merge}, t}^{(\ell)} - \Delta_{\text{plain}, t}^{(\ell)}\|_{\widetilde{B}_t^{(\ell)}}^2$ 控制：

$$
\mathcal{L}_u(\Theta_{\text{GCWM}, t}) - \mathcal{L}_u(\Theta_{\text{plain}, t}) \le \eta_t \sum_{\ell} c_{u, t}^{(\ell)} g_t^{(\ell)} + \frac{\eta_t^2}{2} \sum_{\ell} d_{u, t}^{(\ell)} \left\|\Delta_{\text{merge}, t}^{(\ell)} - \Delta_{\text{plain}, t}^{(\ell)}\right\|_{\widetilde{B}_t^{(\ell)}}^2.
$$

在算力开销控制上，截断奇异值保留秩固定为 $r=16$，将昂贵的高斯 Wasserstein 重心不动点迭代限制在小规模 $r \times r$ 投影矩阵内完成，避免了全维度 $d_{\text{in}} \times d_{\text{in}}$ 的高负荷密集计算。

## 实验关键数据

### 主实验

实验涵盖 Qwen3 全系列规模（0.6B 至 14B），设置包含 14 个领域的序列化领域持续后训练（评估基准为 MMLU-Pro 14 个子领域）以及序列化数学和代码持续能力扩展（评估基准包括 GSM8K、MATH-500、MBPP、HumanEval、GPQA-Diamond、MMLU-Pro）。所有报告成绩均基于 5 次独立评测取平均值。

**表1：Qwen3 跨尺度领域持续后训练综合准确率（MMLU-Pro 14 领域，单位：%）**

| 方法类型 | 方法 | Qwen3-1.7B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|---|
| 上界参考 | MTL（联合微调） | 44.4 | 65.3 | 68.6 |
| 持续基线 | Seq. SFT | 36.8 | 55.2 | 60.4 |
| 正则化参考 | EWC | 40.0 | 60.4 | 65.3 |
| 回放参考 | FOREVER | 38.5 | 59.6 | 66.5 |
| 无数据融合 | Localize-and-Stitch (L&S) | 41.1 | 62.4 | 65.6 |
| 无数据融合 | AIMMerging | 41.8 | 62.9 | 66.4 |
| 无数据融合 | OPCM | 41.7 | 61.9 | 66.6 |
| **无数据融合** | **GCWM（本文）** | **43.5** | **63.7** | **67.8** |

**表2：能力持续后训练评测结果对比（Qwen3-1.7B 与 14B，准确率 / pass@1，单位：%）**

| 模型规模 | 方法 | 平均得分 (Avg.) | GPQA-D. | GSM8K | HumanEval | MATH-500 | MBPP | MMLU-Pro |
|---|---|---|---|---|---|---|---|---|
| **1.7B** | MTL (参考) | 57.1 | 26.7 | 76.1 | 61.6 | 63.6 | 56.8 | 57.5 |
| | Seq. SFT | 51.9 | 18.2 | 70.6 | 64.0 | 64.2 | 59.1 | 35.3 |
| | EWC | 54.7 | 24.8 | 75.7 | 61.6 | 67.8 | 57.6 | 40.5 |
| | FOREVER (回放) | 58.3 | 27.3 | 76.7 | 62.2 | 69.6 | 66.9 | 47.3 |
| | L&S | 52.4 | 21.3 | 71.0 | 62.8 | 57.5 | 58.4 | 43.5 |
| | AIMMerging | 53.4 | 21.7 | 72.4 | 64.0 | 58.6 | 59.5 | 44.3 |
| | OPCM | 56.8 | 23.2 | 73.0 | 65.2 | 67.6 | 59.9 | 51.9 |
| | **GCWM (本文)** | **58.3** | **26.3** | **79.0** | **67.4** | **63.4** | **61.5** | **52.0** |
| **14B** | MTL (参考) | 74.6 | 33.3 | 92.1 | 84.2 | 87.8 | 80.5 | 69.8 |
| | Seq. SFT | 70.4 | 43.4 | 95.8 | 86.6 | 66.2 | 63.4 | 67.2 |
| | EWC | 73.5 | 43.4 | 95.4 | 86.0 | 68.0 | 78.6 | 69.4 |
| | FOREVER (回放) | 75.9 | 54.0 | 96.4 | 87.2 | 69.2 | 75.9 | 72.8 |
| | L&S | 71.3 | 38.4 | 94.1 | 83.7 | 76.5 | 78.5 | 56.8 |
| | AIMMerging | 72.2 | 38.8 | 95.2 | 84.7 | 77.4 | 79.4 | 57.5 |
| | OPCM | 72.9 | 38.0 | 94.5 | 80.5 | 79.7 | 78.6 | 66.3 |
| | **GCWM (本文)** | **74.3** | **39.9** | **95.8** | **86.6** | **78.2** | **76.7** | **68.8** |

### 消融实验

**表3：核心组件消融评测（Qwen3-8B 能力持续设置）**

| 配置 | 平均得分 (Avg.) | GPQA-D. | GSM8K | HumanEval | MATH-500 | MBPP | MMLU-Pro | 说明 |
|---|---|---|---|---|---|---|---|---|
| **完整 GCWM** | **72.5** | **38.8** | 94.5 | **84.9** | 75.4 | 75.0 | **66.5** | 完整模型 |
| w/o gate（移除冲突门控） | 67.9 | 34.8 | **95.0** | 81.7 | 61.4 | 71.2 | 63.4 | 门控失效导致均值下降 4.6% |
| w/o WB（替换为协方差均值） | 68.8 | 35.4 | 88.9 | 76.8 | **76.8** | **76.6** | 58.3 | 缺少重心度量导致均值下降 3.7% |

### 关键发现

- **状态相对几何差距最强相关于遗忘**：全局状态-活跃几何冲突（Global Gap）与遗忘损失的 Spearman 秩相关系数高达 $|\rho_s| = 0.59$，而在 14B 模型上达到 $|\rho_s| = 0.86$，显著强于参数更新范数（$|\rho_s| = 0.48$）与孤立任务对冲突（$|\rho_s| = 0.30$）。
- **几何与梯度冲突揭示互补失效模式**：高几何冲突层集中在 MLP 投影家族（`gate_proj`、`up_proj`、`down_proj` 占比约 89%），而梯度对立则重度聚集于自注意力键值投影（`q_proj`、`k_proj` 占比约 86%），证实几何冲突是模型参数整合层面的原生信号，而非梯度的简单冗余。
- **消融印证门控与度量重心的必要性**：移除冲突门控使得 Qwen3-8B 的数学和推理表现显著滑坡（平均分损失达 4.6%）；移除高斯 Wasserstein 重心使通用常识与代码能力大幅退化。

## 亮点与洞察

- **将灾难性遗忘重构为状态相对的整合失败**：摆脱了将遗忘单纯视为参数漂移大小或静态成对任务干扰的局限，明确指出了以动态演化的模型状态为参照系来衡量几何失配的必要性。
- **基于 Wasserstein 重心的低秩白化融合设计**：通过在低秩投影流形上构造正定算子重心和度量对齐，在完全不依赖训练数据的前提下消除异构任务之间的尺度与方向偏差，计算开销可控（8B 模型单步融合耗时约 40 分钟，显存仅需约 7.8 GB）。

## 局限与展望

- **依赖任务独立检查点**：GCWM 要求每个持续阶段提供独立的任务微调模型或参数更新向量，在纯粹流式在线单模型微调场景下需要额外的任务分支保存逻辑。
- **低秩投影超参数敏感度**：虽然 $r=16$ 表现稳健，但在超大规模或极端异构任务序列中，低秩截断是否会遗漏深层关键几何特征仍待进一步理论推导。
- **硬件与算力开销**：离线矩阵分解与 Wasserstein 重心不动点迭代需要额外的 CPU/GPU 计算，未来可探索闭式近似或更轻量的自适应流形逼近算法。

## 相关工作与启发

- **vs OPCM / AIMMerging**：以往的无数据模型融合大多基于正交投影或训练轨迹对齐，未能显式建模更新矩阵诱导的二次型几何流形。GCWM 引入严格的 Bures-Wasserstein 几何距离，为模型参数融合提供了具有理论保证的收敛与误差控制。
- **vs EWC / FOREVER**：EWC 依赖 Fisher 信息矩阵正则化但易过约束，FOREVER 依赖昂贵的数据回放与重复前向传播。GCWM 在融合阶段完全无需数据接入，达到了比肩甚至超越部分回放策略的表现。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次从任务诱导协方差几何与状态相对失配的视角系统解释 LLM 遗忘机理，并基于 Wasserstein 重心构建融合框架。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 0.6B 到 14B 全尺度 Qwen3 模型，在领域持续（14 任务）与能力持续上全面评测，结合了理论推导与完备的消融分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑链条严密自洽，数学表述规范，从经验观察、机理解释到算法落地层层递进。
- 价值: ⭐⭐⭐⭐⭐ 为无数据的大模型持续后训练与模块化技能集成提供了极具实用价值与理论深度的通用解决方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Consolidating Rewarded Perturbations for LLM Post-Training](consolidating_rewarded_perturbations_for_llm_post_training.md)
- [\[NeurIPS 2026\] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training.md)
- [\[NeurIPS 2026\] Explaining and Preventing Alignment Collapse in Iterative RLHF](https://papernotes.org/NeurIPS2026/llm_alignment/explaining_and_preventing_alignment_collapse_in_iterative_rlhf/)
- [\[ICLR 2026\] Spectrum Tuning: Post-Training for Distributional Coverage and In-Context Steerability](../../ICLR2026/llm_alignment/spectrum_tuning_post-training_for_distributional_coverage_and_in-context_steerab.md)
- [\[ICLR 2026\] Fluent Alignment with Disfluent Judges: Post-training for Lower-Resource Languages](../../ICLR2026/llm_alignment/fluent_alignment_with_disfluent_judges_post-training_for_lower-resource_language.md)

</div>

<!-- RELATED:END -->
