---
title: >-
  [论文解读] Lost in Adaptation: Layer-Selective Recovery of Temporal Reasoning in Video-Language Models
description: >-
  [ICLR 2027][VLM Reasoning][视频语言模型] 本文提出无梯度的层级选择性模型合并框架 MERIT，通过 CMA-ES 在感知约束目标下为视频语言模型的各层自注意力选择 VLM 主导或预适应 LLM 主导的参数插值，在不新增参数与推理开销的前提下恢复被多模态适应削弱的时序推理能力，跨 3 个模型家族和 5 个视频基准在全部 15 项推理指标上取得稳定提升（相对最高达 27.8%）。
tags:
  - "ICLR 2027"
  - "VLM Reasoning"
  - "视频语言模型"
  - "时序推理"
  - "模型合并"
  - "层级选择"
  - "CMA-ES"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_reasoning/lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_reasoning/lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Lost in Adaptation: Layer-Selective Recovery of Temporal Reasoning in Video-Language Models

**会议**: ICLR 2027  
**arXiv**: [2604.11399](https://arxiv.org/abs/2604.11399)  
**OpenReview**: [https://openreview.net/forum?id=xjhDSxr3GE](https://openreview.net/forum?id=xjhDSxr3GE)  
**领域**: VLM 推理  
**关键词**: 视频语言模型, 时序推理, 模型合并, 层级选择, CMA-ES  
**网页版**: [https://papernotes.org/ICLR2027/vlm_reasoning/lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/](https://papernotes.org/ICLR2027/vlm_reasoning/lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/)  

## 一句话总结
本文提出无梯度的层级选择性模型合并框架 MERIT，通过 CMA-ES 在感知约束目标下为视频语言模型的各层自注意力选择 VLM 主导或预适应 LLM 主导的参数插值，在不新增参数与推理开销的前提下恢复被多模态适应削弱的时序推理能力，跨 3 个模型家族和 5 个视频基准在全部 15 项推理指标上取得稳定提升（相对最高达 27.8%）。

## 研究背景与动机
多模态适应赋予了预训练大语言模型（LLM）处理视觉与视频输入的能力，但也往往会削弱其在语言预训练阶段习得的推理能力。本文在时序推理（Temporal Reasoning, TR）上直接隔离出了这一退化现象：在纯文本时序基准 TempReason 上，经过多模态适应后的视频语言模型（VLM）语言主干表现明显低于其配对的预适应 LLM；映射到视频问答场景中，这种能力退化体现为「感知与推理脱节」——模型能够准确识别画面中的物体和动作，却难以推断跨帧的事件先后顺序、状态演变与因果依赖。

这一诊断指向一个核心矛盾：恢复时序推理的源能力其实已经保存在配对的预适应 LLM 检查点中，而视频理解所需的视觉落地与时序感知（Temporal Perception, TP）则保存在适应后的 VLM 检查点里。如果直接用少量数据做监督微调（如 LoRA 或全参微调），模型容易过拟合诊断集而损害泛化与感知能力；如果采用现有的全局模型合并（对整个语言主干或所有注意力层施加统一插值权重），则会迫使每一层在「恢复推理」与「保留感知」之间做相同的折中，忽略了不同网络层对多模态适应和推理行为的敏感度差异。

本文的切入角度是将适应导致的时序推理退化视为一个可事后修复的「层级选择性能力恢复」问题：不必重新学习推理，只需找出语言主干中哪些自注意力层应当向预适应 LLM 回调、哪些层应当保留 VLM 参数。**核心 idea：提出无梯度框架 MERIT，将各层自注意力建模为 VLM 主导或 LLM 主导的离散合并配方，并在奖励时序推理恢复、单侧惩罚时序感知退化的约束目标下，利用 CMA-ES 在少量诊断样本上搜索最优层级配置，最终编译为零额外开销的单检查点 VLM。**

## 方法详解

### 整体框架
MERIT 接收两个共享语言主干架构的冻结检查点：经过多模态适应的视频语言模型 $M$ 与其配对的预适应纯文本大语言模型 $N$。整个流程分为离线搜索与部署编译两个阶段：在搜索阶段，MERIT 在外层遍历离散的插值强度网格，内层通过 CMA-ES 维持并演化连续门控向量，将其阈值化为二值层级分配模式，据此对两套检查点的自注意力参数进行逐层定向插值，并在包含 55 条时序感知（TP）与 177 条时序推理（TR）的诊断集上计算感知约束目标；搜索结束后，将最优配方直接编译为单个合并后的 VLM 检查点，推理架构与计算开销与原始 VLM 完全一致。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["冻结配对检查点<br/>适应后 VLM M + 预适应 LLM N"] --> B["层级选择性自注意力合并<br/>二值层模式 + 插值强度 α 逐层融合"]
    B --> C["感知约束恢复目标<br/>在 232 条 TP/TR 诊断集评估适应度"]
    C -->|反馈适应度更新协方差分布| D["进化配方搜索<br/>外层 α 网格 + 内层 CMA-ES 搜索"]
    D -->|生成新一代候选配方| B
    D -->|选取最优配方编译| E["单检查点合并 VLM<br/>零新增参数与推理开销"]
```

### 关键设计

**1. 层级选择性自注意力合并：在层粒度解耦「哪里恢复」与「恢复多强」**

全局主干插值或全注意力统一插值强迫所有层采用同一混合比例，导致恢复推理的同时容易破坏负责视觉对齐与时序感知的层。MERIT 将干预范围精确限定在语言主干的**自注意力层**——因为跨帧证据筛选与长程因果聚合主要由自注意力介导，而层粒度既能区分主干内不同区域的功能差异，又避免了注意力头粒度过于庞大且依赖特定架构的搜索空间。具体地，一个合并配方由二值层级模式 $\hat{\mathbf{u}} \in \{0,1\}^L$ 和插值强度 $\alpha \in [0,1]$ 组成。为了便于连续进化优化，算法维护连续门控向量 $\mathbf{u} \in [0,1]^L$ 并以 $0.5$ 为阈值二值化为 $\hat{u}_\ell$，随后按层构造自注意力权重：

$$\theta_{\ell}=\begin{cases}(1-\alpha)\theta^{M}_{\ell}+\alpha\theta^{N}_{\ell},&\hat{u}_{\ell}=1,\\ \alpha\theta^{M}_{\ell}+(1-\alpha)\theta^{N}_{\ell},&\hat{u}_{\ell}=0.\end{cases}$$

这一参数化天然具备互补对称性：配方 $(\hat{\mathbf{u}}, \alpha)$ 与 $(\mathbf{1}-\hat{\mathbf{u}}, 1-\alpha)$ 产生的合并模型完全等价。因此搜索时只需限制 $\alpha \in [0.5, 1]$ 而不损失任何表达能力——在该区间内，$\hat{u}_\ell=1$ 表示该层由预适应 LLM 主导（侧重回调推理能力），$\hat{u}_\ell=0$ 表示由适应后 VLM 主导（侧重保留多模态接地），$\alpha=0.5$ 时两分支重合为单一均等插值点。相比全局插值，该设计把「哪些层该回调」与「混合强度多大」清晰解耦，同时将 MLP 与视觉编码器等其余参数完整保留为 VLM 原状。

**2. 感知约束恢复目标：非对称地奖励推理恢复并单侧保护感知能力**

恢复需求本身是非对称的：我们希望最大限度拉回退化的时序推理（TR），同时绝不牺牲多模态适应已经赋予模型的时序感知（TP）。如果直接优化 TR 准确率，搜索容易偏向过度回归纯文本 LLM 而导致视觉感知崩塌。为此，MERIT 先以原始适应后 VLM 的感知准确率为基准，定义单侧感知退化惩罚 $D_{\mathrm{TP}}(g)=\max(0, \mathrm{Acc}^{\mathrm{base}}_{\mathrm{TP}}-\mathrm{Acc}_{\mathrm{TP}}(g))$——只惩罚低于基线的感知下降，而不抑制顺带提升感知的配方。最终的黑盒适应度目标定义为：

$$\mathcal{F}(g)=\mathrm{Acc}_{\mathrm{TR}}(g)-\lambda D_{\mathrm{TP}}(g)$$

在具体实现中，惩罚系数设为 $\lambda = 55/177$，恰好与诊断集中 TP（55 条）和 TR（177 条）样本数之比一致，使得损失 1 条 TP 样本与多对 1 条 TR 样本在目标函数中等权。由于整个过程仅把这 232 条样本作为黑盒选优信号、不产生任何梯度回传或参数更新，因此最终获得的提升只能来自对两套检查点既有能力的有效重组，而非对诊断集的过拟合记忆。

**3. 进化配方搜索：利用 CMA-ES 探索跨层交互的组合空间**

对于一个 28 层（如 LongVA-7B、InternVL3-8B）或 36 层（如 Qwen3-VL-4B）的语言主干，在固定 $\alpha \neq 0.5$ 时二值层模式就构成 $2^{28}$（超 2.68 亿）乃至 $2^{36}$ 量级的离散组合空间，且不同层的干预存在强烈的非线性耦合，无法逐层独立评估，目标函数对离散分配也不可微。MERIT 利用互补对称性，在外层仅对 $\alpha \in \{1.0, 0.9, 0.8, 0.7, 0.6\}$ 五个强度分别启动独立的 CMA-ES 搜索，外加 $\alpha=0.5$ 的单点评估。

在每个固定 $\alpha$ 下，CMA-ES 在连续门控空间中采样种群（规模 $\lambda_{\mathrm{pop}} = 4 + \lfloor 3 \ln L \rfloor$）、经阈值化映射为离散配方并评估 $\mathcal{F}(g)$，通过自适应更新协方差矩阵显式建模不同层之间的协同依赖关系。同时实现中对重复出现的离散配方及视觉编码器特征进行了缓存，带来 2–3× 加速。所有搜索开销均发生在离线阶段，选出的最优配方直接写入单份模型权重，部署时无需适配器、集成或多步解码。

### 损失函数 / 训练策略
MERIT 全程无梯度更新、无可训练参数。离线搜索基于 `mergekit-evolve` 实现：每个固定 $\alpha$ 最多评估 1,600 个候选配方，完整网格最多 8,001 次评估（$5 \times 1{,}600 + 1$），五个 $\alpha$ 可并行搜索。在 InternVL3-8B 上，使用 4 张 NVIDIA A100-SXM4-80GB GPU 与 16 个并行 worker 时，单次固定 $\alpha$ 搜索约需 1.7 小时（串行跑满 5 个 $\alpha$ 约 8.5 小时）。评测阶段全部采用温度为 0 的确定性解码；LongVA 最多采样 128 帧，InternVL3 与 Qwen3-VL 最多采样 64 帧。

## 实验关键数据

### 主实验
实验覆盖 3 个不同规模与家族的 VLM（LongVA-7B 配 Qwen2-7B-Instruct、InternVL3-8B 配 Qwen2.5-7B-Instruct、Qwen3-VL-4B 配 Qwen3-4B-Instruct-2507），仅用 Video-MME 的 232 条 TP/TR 样本搜索配方，随后冻结权重迁移至 4 个未见视频基准（LongVideoBench、LVBench、MMBench-Video、Video-Holmes）。下表汇总 MERIT 在全部 5 个基准上的推理对齐核心指标与代表基线对比（MMBench-Video 为 0–3 分 LLM-as-a-Judge 得分，其余为准确率 %；括号内为相对 Base 的变化幅度）：

| 模型 | 方法 | Video-MME TP (诊断) | Video-MME TR (诊断) | Video-MME Others (留出) | LongVideoBench Relation | LVBench TR | MMBench-Video TR | Video-Holmes Overall |
|------|------|---------------------|---------------------|------------------------|-------------------------|------------|------------------|----------------------|
| **LongVA-7B** | Base | 60.0 | 40.1 | 55.0 | 48.0 | 45.3 | 1.05 | 15.2 |
| | LoRA (232 样本监督) | 72.7 | 53.1 | 54.7 | 47.2 | 45.3 | 1.04 | 14.5 |
| | FFT (232 样本监督) | 81.8 | 64.4 | 53.0 | 35.5 | 41.8 | 0.98 | 4.7 |
| | Full-backbone ($\alpha$-tuned) | 60.0 | 40.1 | 55.0 | 47.9 | 44.8 | 1.08 | 14.6 |
| | All-attention ($\alpha$-tuned) | 61.8 | 39.5 | 55.2 | 48.0 | 46.3 | 1.08 | 15.4 |
| | Random-$k$ ($\alpha$-tuned) | 59.6±0.8 | 40.8±0.9 | 54.8±0.5 | 48.2±0.7 | 45.3±1.8 | 1.07±0.01 | 15.8±2.5 |
| | **MERIT** | **61.8 (+3.0%)** | **49.7 (+23.9%)** | **55.3 (+0.5%)** | **48.6 (+1.3%)** | **46.8 (+3.3%)** | **1.09 (+3.8%)** | **18.9 (+24.3%)** |
| **InternVL3-8B** | Base | 74.5 | 52.0 | 67.4 | 54.8 | 51.2 | 1.44 | 36.5 |
| | LoRA (232 样本监督) | 83.6 | 71.2 | 67.4 | 54.4 | 52.2 | 1.42 | 36.2 |
| | FFT (232 样本监督) | 85.5 | 71.2 | 66.3 | 52.2 | 50.2 | 1.41 | 35.7 |
| | Full-backbone ($\alpha$-tuned) | 76.4 | 53.1 | 67.3 | 55.1 | 50.7 | 1.44 | 36.3 |
| | All-attention ($\alpha$-tuned) | 76.4 | 54.2 | 67.3 | 54.8 | 50.2 | 1.44 | 36.2 |
| | Random-$k$ ($\alpha$-tuned) | 78.6±2.3 | 53.1±0.9 | 67.3±0.3 | 55.2±0.5 | 48.1±0.8 | 1.44±0.02 | 36.5±0.5 |
| | **MERIT** | **81.8 (+9.8%)** | **57.6 (+10.8%)** | **67.9 (+0.7%)** | **55.2 (+0.7%)** | **53.2 (+3.9%)** | **1.46 (+1.4%)** | **37.2 (+1.9%)** |
| **Qwen3-VL-4B** | Base | 69.1 | 45.2 | 65.3 | 56.0 | 39.3 | 1.08 | 31.5 |
| | LoRA (232 样本监督) | 76.4 | 57.1 | 65.0 | 55.5 | 42.3 | 1.24 | 32.0 |
| | FFT (232 样本监督) | 85.5 | 70.6 | 64.1 | 51.5 | 43.3 | 1.11 | 30.7 |
| | Full-backbone ($\alpha$-tuned) | 67.3 | 45.8 | 64.7 | 55.9 | 33.3 | 1.26 | 31.2 |
| | All-attention ($\alpha$-tuned) | 67.3 | 44.1 | 65.5 | 56.3 | 43.3 | 1.27 | 31.9 |
| | Random-$k$ ($\alpha$-tuned) | 69.5±1.5 | 44.4±1.1 | 62.4±2.6 | 56.2±0.3 | 41.5±1.4 | 1.26±0.08 | 31.7±0.7 |
| | **MERIT** | **70.9 (+2.6%)** | **46.9 (+3.8%)** | **64.6 (-1.1%)** | **56.9 (+1.6%)** | **46.3 (+17.8%)** | **1.38 (+27.8%)** | **32.9 (+4.4%)** |

### 消融实验
在 InternVL3-8B 上，固定 MERIT 发现的二值层模式 $\hat{\mathbf{u}}^*$ 对比不同干预模块（各变体均在诊断集上重调最优 $\alpha$），并在相同预算（1,600 候选、$\alpha=0.9$）下对比 CMA-ES 与均匀随机搜索：

| 配置 | 最优 $\alpha$ | Video-MME TR | Video-MME Overall | LVBench TR | LVBench Overall | Video-Holmes Overall | 说明 |
|------|--------------|--------------|-------------------|------------|-----------------|----------------------|------|
| Base | – | 52.0 | 66.5 | 51.2 | 44.8 | 36.5 | 未修改基线模型 |
| Attention only (MERIT) | 0.9 | **57.6** | **67.5** | **53.2** | **45.0** | **37.2** | 仅合并自注意力，迁移最强 |
| MLP only | 0.1 | 52.0 | 66.5 | 49.8 | 44.6 | 36.5 | 无 TR 收益且 LVBench TR 下降 1.4 |
| Attention + MLP | 0.3 | 54.8 | 66.7 | 51.2 | 44.6 | 36.7 | 被迫降 $\alpha$，泛化弱于纯注意力 |
| Full block | 0.3 | 54.8 | 66.7 | 50.7 | 44.7 | 36.7 | LVBench TR 低于 Base |
| Random Search (1,600 预算) | 0.9 | 54.8±0.6 | 66.4±0.4 | 49.7±1.8 | 43.8±0.6 | 36.6±0.6 | 同预算下明显弱于 CMA-ES |

注：原文 Table 4 报告的 InternVL3-8B MERIT Video-MME Overall 为 67.9，Table 6 与 Table 11 报告为 67.5（差异应源于统计口径/子集汇总，核心 TR 与跨基准结论完全一致）。

### 关键发现
- **跨 15 项评测全胜且强泛化**：MERIT 在 3 个模型 × 5 个基准的全部 15 项推理对齐指标上均超越 Base，同时在 Video-MME 上全部保持甚至提升了 TP（+2.6% 至 +9.8%），且留出类别 Others 仅波动 -1.1% 到 +0.7%。在更大规模的 InternVL3-14B 上同样成立：Video-MME TR 从 59.3 提至 66.7，LVBench TR 从 48.8 提至 50.7，Video-Holmes 从 37.3 提至 38.0。
- **拟合强不等于恢复好**：在同样的 232 条诊断样本上，LoRA 和 FFT 把诊断集 TP/TR 刷得极高（例如 FFT 在 LongVA-7B 上将 TR 拉到 64.4），但迁移到未见基准时普遍掉点甚至崩塌（LongVA-7B FFT 在 Video-Holmes 上从 15.2 暴跌至 4.7）。MERIT 只能重组既有参数，因此避免了过拟合诊断集。
- **「在哪里改」和「改什么」缺一不可**：即使为 Full-backbone、All-attention 和 Random-$k$ 独立调优 $\alpha$，它们仍全面落后于 MERIT；固定 MERIT 层模式但把干预换成 MLP、Attention+MLP 或 Full block 后，模型被迫选择极小的 $\alpha$（0.1–0.3）且泛化收益大幅缩水。同时，三个模型家族搜出的最优配方（层数、具体层索引与 $\alpha$）各不相同（如 LongVA-7B 选 11 层、$\alpha=1.0$；InternVL3-8B 选 9 层、$\alpha=0.9$；Qwen3-VL-4B 选 16 层、$\alpha=1.0$），且 CMA-ES 三次独立运行在每个模型上都稳定收敛到同一配方。
- **因果验证与语言主干闭环**：直接对未修改 VLM 中 MERIT 选中的层做自注意力输出缩放干预（$\kappa \to 0$），发现 LVBench 的 Reasoning 跌幅远超 Others（LongVA-7B 在 $\kappa=0.4$ 时 Reasoning 降 35.1% vs Others 仅降 2.7%；InternVL3-8B 在 $\kappa=0$ 时为 58.2% vs 35.2%），证实所选层确实是时序推理敏感点。纯文本 TempReason 上，MERIT 同样恢复了适应后退化的语言主干表现（如 InternVL3-8B 整体 EM 提升 9.63%，LongVA-7B 甚至反超原 LLM）。帧级梯度归因进一步显示，修复后的模型不再过度锚定单一显著局部线索，而是把权重分配到跨时间分布的因果关键事件上。

## 亮点与洞察
- **用「诊断—修复—验证」闭环确立问题范式**：论文先在纯文本 TempReason 上证明多模态适应确实在语言主干内部削弱了时序推理，再用 MERIT 修复视频端推理，最后回测纯文本主干、做层屏蔽因果干预和帧级梯度归因。整条证据链把「模型合并提点」提升到了「机制性能力恢复」的高度。
- **互补对称性剪枝与单侧感知惩罚设计精炼**：通过发现 $(\hat{\mathbf{u}}, \alpha)$ 与 $(\mathbf{1}-\hat{\mathbf{u}}, 1-\alpha)$ 的精确等价性，直接将 $\alpha$ 搜索空间砍半而不损表达力；单侧感知退化项 $\max(0, \mathrm{Acc}^{\mathrm{base}}_{\mathrm{TP}}-\mathrm{Acc}_{\mathrm{TP}}(g))$ 搭配按样本数对齐的 $\lambda=55/177$，免去了繁琐的超参调优，避免了对同时提升感知的优质配方施加误伤。
- **可迁移至其他多模态能力退化场景**：只要满足「存在配对的预适应基座检查点 + 可构造少量目标能力与保护能力的诊断集」，这种「自注意力层粒度二值分配 + 单侧约束 CMA-ES 搜索」完全可以平移到 VLM 的数学推理、代码推理、长上下文检索或安全对齐退化修复中，且零推理开销。

## 局限与展望
- **依赖配对检查点与干净的诊断集**：方法前提是必须能获取与 VLM 架构一致的预适应 LLM 权重，且依赖基准中预先划分好的 TP/TR 标签；对于闭源权重或从头联合预训练的多模态原生模型无法直接套用。作者也指出，未来可探索用弱监督、合成诊断集或偏好信号替代人工标注的诊断子集。
- **离散化与外层网格的表达受限**：当前每层只允许在 $\alpha$ 与 $1-\alpha$ 两个对称权重之间二选一，且全局共享同一个 $\alpha$；虽然压缩了搜索空间，但排除了不同层采用不同连续插值强度的可能。结合更样本高效的黑盒优化或联合搜索连续逐层系数与子模块，有望进一步释放恢复上限。
- **部分模型留出指标略有轻微波动**：在 Qwen3-VL-4B 上，虽然 5 个基准的推理对齐指标全线上升（MMBench-Video TR 提升 27.8%），但 Video-MME 的 Others 留出子集微降 1.1%，LongVideoBench Overall 下降 2.1%。如何在约束目标中引入少量通用感知/综合样本以进一步平滑非目标指标，值得后续改进。

## 相关工作与启发
- **vs 全局/模块级多模态合并（如 Bring Reason to Vision、REMEDY）**：已有工作通常对整个语言主干或预定义模块组施加统一合并权重，或将外部推理特化 LLM 注入 VLM；本文聚焦于 VLM 自身的配对预适应检查点，证明在自注意力层粒度做差异化分配才能同时兼顾推理恢复与视觉感知保护。
- **vs 神经元级遗忘缓解（如 Locate-then-Merge）与进化合并（如 Evolutionary Model Merging）**：Locate-then-Merge 从神经元维度融合参数以缓解灾难性遗忘，而演化合并面向通用多任务组合；MERIT 将 CMA-ES 与显式单侧感知约束结合到层粒度自注意力干预上，既保留了跨家族可移植性，又仅凭 232 条黑盒诊断样本实现强跨基准泛化。
- **vs 监督微调与推理时增强（如 LoRA/FFT、Video Contrastive Decoding）**：微调容易在小样本上过拟合且需反向传播，推理时解码或任务分解则会增加额外延迟；MERIT 以离线黑盒搜索换取部署期零新增参数与零额外延迟，且在跨基准迁移上显著优于同数据量的 LoRA 和 FFT。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 问题定义清晰，「适应后推理退化→配对检查点层选择性自注意力恢复」的切入点精准且有说服力
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 3 个主流家族 + 14B 扩展、5 个视频基准与 1 个纯文本基准，且包含调参对照、模块消融、因果层屏蔽与帧级归因分析
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑递进严密，从现象诊断、方法形式化到机制验证环环相扣，图表与附录数据极为详尽
- 价值: ⭐⭐⭐⭐☆ 零额外推理开销、仅需 232 条诊断样本即可事后修复 VLM 推理退化，对开源 VLM 后处理具有很高实用与启发价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Temporal-Aware Reasoning Optimization for Video Temporal Grounding](../../ICML2026/vlm_reasoning/temporal-aware_reasoning_optimization_for_video_temporal_grounding.md)
- [\[CVPR 2026\] Learning Transferable Temporal Primitives for Video Reasoning via Synthetic Videos](../../CVPR2026/vlm_reasoning/learning_transferable_temporal_primitives_for_video_reasoning_via_synthetic_vide.md)
- [\[ICLR 2026\] GTR-Bench: Evaluating Geo-Temporal Reasoning in Vision-Language Models](../../ICLR2026/vlm_reasoning/gtr-bench_evaluating_geo-temporal_reasoning_in_vision-language_mod.md)
- [\[CVPR 2026\] Streaming Video Crime Anticipation with Spatio-Temporal Causal Reasoning](../../CVPR2026/vlm_reasoning/streaming_video_crime_anticipation_with_spatio-temporal_causal_reasoning.md)
- [\[NeurIPS 2026\] Temporal Backtracking Search for Test-time Generative Video Reasoning](../../NeurIPS2026/vlm_reasoning/temporal_backtracking_search_for_test-time_generative_video_reasoning.md)

</div>

<!-- RELATED:END -->
