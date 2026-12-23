---
title: >-
  [论文解读] PRPO: Perception-Reinforced Policy Optimization via Token-Level Dynamic Advantage Reshaping
description: >-
  [NeurIPS 2026][多模态VLM][多模态强化学习] 针对多模态推理中关键感知 token 稀疏且被语言先验淹没的粗粒度信用分配痛点，提出感知强化策略优化（PRPO），通过强弱扰动联合量化鲁棒视觉依赖度（RVD），并结合 S 型突触激活曲线动态重塑 token 级优势函数，显著提升 LVLM 的视觉对齐与复杂多模态推理能力。
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "多模态强化学习"
  - "视觉语言模型"
  - "信用分配"
  - "视觉依赖度"
  - "策略优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PRPO: Perception-Reinforced Policy Optimization via Token-Level Dynamic Advantage Reshaping

**会议**: NeurIPS 2026  
**arXiv**: [2606.08708](https://arxiv.org/abs/2606.08708)  
**OpenReview**: [https://openreview.net/forum?id=EBgHiMRxW5](https://openreview.net/forum?id=EBgHiMRxW5)  
**领域**: 其他  
**关键词**: 多模态强化学习, 视觉语言模型, 信用分配, 视觉依赖度, 策略优化  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage/](https://papernotes.org/NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage/)  

## 一句话总结
针对多模态推理中关键感知 token 稀疏且被语言先验淹没的粗粒度信用分配痛点，提出感知强化策略优化（PRPO），通过强弱扰动联合量化鲁棒视觉依赖度（RVD），并结合 S 型突触激活曲线动态重塑 token 级优势函数，显著提升 LVLM 的视觉对齐与复杂多模态推理能力。

## 研究背景与动机
近年来，可验证奖励强化学习（RLVR）与组相对策略优化（GRPO）等在线算法的结合，极大地激发了大语言模型（LLM）的复杂链式推理潜力。受此鼓舞，学术界迅速将该范式迁移至大视觉语言模型（LVLM），试图通过多模态强化学习增强图像理解与几何、数学多模态推理。然而，现有多模态 RLVR 方案在底层优化机制上基本沿袭了纯文本设定，依赖整条生成轨迹的标量终局结果奖励（outcome reward），并将统一的优势值标量广播至轨迹内的每一个生成 token。

这一粗粒度信用分配机制在多模态推理中暴露出严重的结构性失配。多模态推理轨迹通常长达数百至数千 token，但其中真正因果依赖于输入视觉证据的感知 token（如特定坐标、局部读数、几何线段标识与空间拓扑关系）高度稀疏，绝大多数 token 实质上是由语言先验、符号计算与推理模板词驱动的。对 Qwen2.5-VL-7B 在 MathVerse 上的详细错误归因分析表明，多模态推理失败的主要根源并非大模型的纯逻辑推理能力不足，而是推理链路早中期出现的局部感知错误（步骤感知错误累积为级联感知错误）。在均匀优势分配下，稀疏但致命的感知 token 承受了严重的梯度稀释（gradient dilution），其微弱的优化信号被海量模板 token 的梯度完全淹没，致使模型往往只学会了表面上更流畅的“思维链黑话”，而未能真正扎根于视觉证据。

解决该矛盾的核心挑战在于如何精确识别并差异化激励这些长程序列中的关键感知节点：若仅凭单向扰动的视觉敏感度打分，模型极易把高频数值噪声和脆弱伪相关误判为核心感知信息；若粗暴地切断非感知 token 的梯度，又会摧毁基础语言推理骨架并引发梯度坍塌。**核心 idea：联合强语义破坏与弱语义保持双向扰动构建鲁棒视觉依赖度（RVD），精准剥离数值脆弱锚点并锁定真正因果扎根的感知 token，进而通过平滑有界的 S 型突触响应函数将轨迹标量优势动态重塑为 token 级优势，在放大关键视觉梯度的同时维持语言推理的平稳更新。**

## 方法详解

### 整体框架
PRPO 面向多模态长程推理任务，输入为图像 $I$ 与文本问题 $q$，策略模型 $\pi_\theta$ 自回归生成包含思维链的输出序列 $o = (o_1, \dots, o_T)$。系统整体优化流水线由四个核心阶段构成：首先针对输入 prompt 采样生成一组候选轨迹（Rollouts）并记录原始动作分布；随后通过双模态扰动探测计算每个 token 的鲁棒视觉依赖度（RVD）；接着利用突触激活映射函数（PAR）将轨迹级标量相对优势动态调制为 token 级非均匀优势；最后将重塑优势代入非对称截断的代理目标函数完成策略参数更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态输入<br/>图像 I + 文本查询 q"] --> B["候选轨迹采样<br/>Group Rollouts"]
    B --> C["鲁棒视觉依赖度评估 RVD<br/>强扰动破坏 + 弱扰动稳健性探测"]
    C --> D["动态感知优势重塑 PAR<br/>S型突触非线性映射"]
    D --> E["非对称信任域策略更新<br/>Token-level Clipped Surrogate"]
```

### 关键设计

**1. 鲁棒视觉依赖度：双扰动协同过滤脆弱伪感知锚点**

为了在长推理链中精准找出真正受视觉因果驱动的 token，直接计算条件概率对图像的敏感度是常用直觉，即利用强破坏扰动 $\mathcal{P}_{\text{str}}$（如随机 patch 掩码以破坏图像语义）定义视觉依赖度（Visual Dependency, $S_t$）：
$$S_t \coloneqq D_{\text{KL}}\big(\pi_{\theta}(\cdot \mid I, q, o_{<t}) \,\|\, \pi_{\theta}(\cdot \mid \mathcal{P}_{\text{str}}(I), q, o_{<t})\big)$$
信息论推导表明，$S_t$ 形式上对应 token 与图像之间的点式互信息（PMI）下界。然而，深入分析揭示了“脆弱锚点（Brittle Anchors）”现象：大量具有高 $S_t$ 的 token 实际上仅仅源于高频数值噪声或注意力偶发漂移，对微小输入扰动极其敏感。为此，设计引入弱扰动探测算子 $\mathcal{P}_{\text{wk}}$（在像素空间施加无穷小高斯抖动 $\bm{\delta} \sim \mathcal{N}(0, \sigma^2 I)$，严格保持语义不变），定义视觉不一致性（Visual Inconsistency, $S'_t$）：
$$S'_t \coloneqq D_{\text{KL}}\big(\pi_{\theta}(\cdot \mid I, q, o_{<t}) \,\|\, \pi_{\theta}(\cdot \mid \mathcal{P}_{\text{wk}}(I), q, o_{<t})\big)$$
信息几何分析表明，$S'_t$ 在二阶泰勒展开下由 Fisher 信息矩阵度量，表征策略在感知流形上的局部曲率。高 $S'_t$ 意味着损失曲面尖锐脆弱。真正的核心感知 token 必须同时满足高视觉依赖（$S_t \uparrow$）与低视觉不一致（$S'_t \downarrow$）。据此定义鲁棒视觉依赖度：
$$\text{RVD}_t = S_t \cdot \text{ReLU}\left(1 - \frac{S'_t}{S_t + \eta}\right)$$
式中 $\eta$ 为数值稳定阈值。当 $S'_t \ge S_t$ 时，ReLU 门控强力置零消除脆弱噪声；当 $S'_t \ll S_t$ 时则完整保留黄金视觉锚点的强度。

**2. 动态感知优势重塑：S型突触激活与非零梯度保底**

直接将长尾分布的原始 $\text{RVD}_t$ 乘在优势函数上会引发严重的优化灾难：由于超过 75% 的 token 其 RVD 接近于零，朴素线性加权会使大部分序列的梯度萎缩为零，导致表示坍塌并严重损伤语言推理能力。为此，受神经生物学突触响应特征启发，设计了基于广义 Logistic 曲线的有界平滑映射函数 $\mathcal{T}(x)$：
$$\mathcal{T}(x) = m + \frac{M - m}{1 + \exp\left(-k \cdot (x - \mu)\right)}$$
该曲线受四个高可解释性参数控制：激活阈值 $\mu$（设为序列 RVD 的前 25% 分位数）、最大饱和上界 $M$（设为 4.0）、激活陡峭度 $k$（设为 2.0）以及至关重要的最小抑制基线 $m$（设为 0.10）。通过将轨迹级标量优势 $\hat{A}_i$ 映射为 token 级优势：
$$\hat{A}_t^{i, \text{PAR}} = \hat{A}_i \cdot \mathcal{T}(\text{RVD}_t^i)$$
该机制在越过阈值 $\mu$ 后对感知 token 进行平滑放大，同时严格确保 $m > 0$，为所有非感知语言 token 保留了稳定且非零的基础梯度，既打破了均一信用的梯度稀释，又避免了非感知步骤出现优化死区。

### 损失函数 / 训练策略
在策略更新阶段，PRPO 将重塑后的 token 级动态优势 $\hat{A}_t^{i, \text{PAR}}$ 与非对称裁剪信任域（Asymmetric PPO/DAPO Clip）深度结合，构建序列全局长度归一化的代理优化目标：
$$\mathcal{J}_{\text{PRPO}}(\theta) = \mathbb{E}\left[\frac{1}{\sum_{i=1}^G |o^i|} \sum_{i=1}^G \sum_{t=1}^{|o^i|} \min\left(r_t^i(\theta) \hat{A}_t^{i, \text{PAR}}, \,\text{clip}\big(r_t^i(\theta), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}}\big) \hat{A}_t^{i, \text{PAR}}\right)\right]$$
其中重要性采样比率为 $r_t^i(\theta) = \frac{\pi_\theta(o_t^i \mid I, q, o_{<t}^i)}{\pi_{\theta_{\text{old}}}(o_t^i \mid I, q, o_{<t}^i)}$，非对称截断边界设定为 $\epsilon_{\text{low}} = 0.20$ 与 $\epsilon_{\text{high}} = 0.28$。模型基于 ViRL39K 数据集展开两轮在线强化学习，采用 AdamW 优化器，恒定学习率 $1\times 10^{-6}$，每个 prompt 采样 8 条候选响应，最大生成长度为 2048。

## 实验关键数据

### 主实验
在涵盖几何数学、综合逻辑与多学科大学水平推理的 7 个权威多模态基准（Geo3K、MathVista、We-Math、MMK12、MathVerse 及其纯视觉子集 MathVerse$_V$、LogicVista、MMMU-Pro）上进行系统评估，对比纯基线模型、基础 GRPO、DAPO、PAPO 以及当前最强基线 VPPO。

| 模型 / 算法 | Geo3K | MathVista | We-Math | MMK12 | MathVerse | LogicVista | MMMU-Pro | MathVerse$_V$ | 平均 (AVG) |
|---|---|---|---|---|---|---|---|---|---|
| **3B 参数组** | | | | | | | | | |
| Qwen2.5-VL-3B (Base) | 18.8 | 46.4 | 29.8 | 37.1 | 33.8 | 30.8 | 19.3 | 30.1 | 30.7 |
| + GRPO | 28.7 | 59.3 | 58.9 | 57.2 | 55.3 | 38.1 | 25.7 | 52.3 | 46.9 |
| + DAPO | 31.2 | 60.9 | 60.0 | 66.8 | 56.3 | 40.7 | 28.4 | 53.1 | 49.7 |
| + PAPO-D | 35.7 | 62.5 | 62.7 | 64.1 | 60.5 | 41.7 | 28.8 | 57.7 | 51.7 |
| + VPPO | 35.8 | 63.6 | 61.4 | 65.3 | 61.3 | 42.0 | 28.8 | 58.1 | 52.1 |
| **+ PRPO (本文)** | **37.3** | **65.3** | **63.9** | **66.9** | **62.7** | **44.9** | **30.3** | **60.7** | **54.0** |
| **7B 参数组** | | | | | | | | | |
| Qwen2.5-VL-7B (Base) | 36.7 | 63.6 | 46.7 | 43.3 | 39.5 | 42.0 | 25.2 | 34.3 | 41.4 |
| + GRPO | 40.2 | 65.5 | 68.1 | 72.3 | 66.5 | 45.6 | 35.2 | 61.7 | 56.9 |
| + DAPO | 35.9 | 61.9 | 58.5 | 75.9 | 55.6 | 37.1 | 29.0 | 51.0 | 50.6 |
| + PAPO-D | 44.1 | 67.5 | 68.3 | 80.6 | 68.6 | 46.7 | 36.3 | 64.9 | 59.6 |
| + VPPO | 44.4 | 70.5 | 68.9 | 80.1 | 71.0 | 47.5 | 38.8 | 65.5 | 60.8 |
| **+ PRPO (本文)** | **46.9** | **72.2** | **70.8** | **82.8** | **72.2** | **49.7** | **38.8** | **66.3** | **62.5** |

### 消融实验
在 Qwen2.5-VL-7B 骨干上对核心设计组件、启发式度量指标及 PAR 参数敏感性开展消融验证。

| 配置 | Geo3K | MathVista | We-Math | MMK12 | MathVerse | LogicVista | MMMU-Pro | MathVerse$_V$ | 平均 (AVG) | 说明 |
|---|---|---|---|---|---|---|---|---|---|---|
| Full Model (PRPO) | **46.9** | **72.2** | **70.8** | **82.8** | **72.2** | **49.7** | **38.8** | **66.3** | **62.5** | 完整模型方案 |
| w/o VI (去掉视觉不一致惩罚) | 44.8 | 71.0 | 69.2 | 80.5 | 71.3 | 48.1 | 38.6 | 65.8 | 61.2 | 仅靠单向依赖，放大了数值脆弱噪声 |
| w/o PAR (去掉突触优势重塑) | 43.9 | 69.9 | 68.4 | 79.5 | 70.2 | 46.9 | 38.1 | 65.0 | 60.2 | 缺乏平滑有界映射导致梯度坍塌 |
| DAPO 基线 (轨迹级标量优化) | 35.9 | 61.9 | 58.5 | 75.9 | 55.6 | 37.1 | 29.0 | 51.0 | 50.6 | 均匀优势广播，稀释严重 |

### 关键发现
- **双向扰动缺一不可**：消融实验显示，移除弱扰动视觉不一致惩罚（w/o VI）后平均准确率下降 1.3%，词频词云分析表明高依赖词与脆弱词在“数字”、“几何对象”、“坐标顶点”上高度重合，单向 KL 无法辨析真感知与数值幻觉；而移除 PAR 映射（w/o PAR）后平均准确率剧烈滑落 2.3%，证实非线性平滑门控对维持语言能力和梯度的关键作用。
- **等时间算力下收敛效率显著领先**：在 38.2 小时完全相同的训练时间约束下，DAPO 陷入平缓平台期（性能仅从 48.7% 微升至 48.9%），而 PRPO 达到 60.2%，证明即使计算扰动带来单步前向开销，其高质量梯度指引所换来的样本效率提升远大于计算代价。
- **超参鲁棒性与更紧凑的推理路径**：PAR 曲线中将阈值 $\mu$ 设为前 25% 分位数表现最优，表明仅需对最关键的四分之一感知 token 强化放大；同时案例研究显示，由于感知锚点纠偏，模型推理链条变得更加精炼紧凑，有效避免了长链自我怀疑带来的 token 冗余。

## 亮点与洞察
- **信息论与信息几何的双重严谨证明**：将强扰动下的 KL 散度与点式互信息（PMI）下界绑定，将弱扰动下的 KL 散度与 Fisher 信息矩阵局部曲率绑定，从理论上阐明了感知真实性与数值稳定性的数学本质。
- **突触响应曲线化解梯度坍塌矛盾**：创造性地采用带下界非零保底（$m=0.1$）与上界饱和（$M=4.0$）的 S 型 Logistic 映射，既打破了均一信用的梯度稀释，又杜绝了离散 token 掩码导致的非感知死区。
- **通用多模态 RL 迁移价值**：该动态优势重塑范式与底层基础 PPO/GRPO 算法解耦，为具身智能交互轨迹和长视频定位中的稀疏跨模态信用分配提供了可复用的数学框架。

## 局限与展望
- **训练期额外前向传播开销**：作者在附录中指出，由于需要在强扰动与弱扰动图像下分别进行前向推理以获得分布差分，计算开销高于普通单次前向的 GRPO/DAPO。
- **静态扰动对时序/复杂版面的适用性**：当前弱扰动采用均匀像素抖动，强扰动采用 Patch Masking，对于高分辨率细长图表或复杂文档 OCR，静态 patch 可能破坏全局拓扑，未来可探索自适应注意力区域掩码。

## 相关工作与启发
- **vs PAPO**：PAPO 关注模态差异并引导内部感知对齐，但在反向传播时依然把奖励均匀赋予整个轨迹；PRPO 则推进至细粒度 token 级动态加权，彻底根除了梯度稀释。
- **vs VPPO**：VPPO 尝试利用单向 KL 依赖度在轨迹层面调整奖励并筛选 token，但易将高频数值脆弱锚点误判为关键感知；PRPO 引入强弱双扰动 RVD 与 S 型连续重塑，解决了脆弱噪声放大和梯度不稳定的缺陷。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从强弱扰动信息论/几何曲率视角解耦真实感知与脆弱噪声，并提出 S 型 token 级优势重塑。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 7 大公开权威评测集，提供 3B/7B 双规模、组件消融、超参敏感度与等算力耗时对比。
- 写作质量: ⭐⭐⭐⭐⭐ 动机严谨，数学推导完备，实验对比与错误根因分析逻辑链条清晰有力。
- 价值: ⭐⭐⭐⭐⭐ 突破多模态 RLVR 粗粒度信用分配瓶颈，对多模态思维链推理对齐具有重要的范式推动作用。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Visual-Advantage On-Policy Distillation for Vision-Language Models](visual-advantage_on-policy_distillation_for_vision-language_models.md)
- [\[CVPR 2026\] SketchVL: Policy Optimization via Fine-Grained Credit Assignment for Chart Understanding and More](../../CVPR2026/multimodal_vlm/sketchvl_policy_optimization_via_fine-grained_credit_assignment_for_chart_unders.md)
- [\[ECCV 2026\] ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents](https://papernotes.org/ECCV2026/multimodal_vlm/regrpo_reflection-augmented_policy_optimization_for_tool-using_agents/)
- [\[NeurIPS 2026\] SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models](https://papernotes.org/NeurIPS2026/multimodal_vlm/sensebench_a_benchmark_for_remote_sensing_low-level_visual_perception_and_descri/)
- [\[NeurIPS 2026\] I-Perceive: A Foundation Model for Vision-Language Active Perception](https://papernotes.org/NeurIPS2026/multimodal_vlm/i_perceive_a_foundation_model_for_vision_language_active_perception/)

</div>

<!-- RELATED:END -->
