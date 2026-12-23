---
title: >-
  [论文解读] What Drives Test-Time Adaptation for CLIP? A Controlled Empirical Study from an Update Perspective
description: >-
  [NeurIPS 2026][CLIP测试时自适应] 提出了统一评测基准 TTABC 并按测试时更新目标将现有 20+ 种 TTA4CLIP 方法划分为参数型、状态型与推理型三类范式，通过可控实验揭示出自适应收益主要源于测试时证据与可靠无监督代理，而非重度参数优化，且不同分布偏移场景下不存在普适最优范式。
tags:
  - "NeurIPS 2026"
  - "CLIP测试时自适应"
  - "视觉语言模型"
  - "分布偏移"
  - "经验性基准"
  - "无监督代理信号"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/what_drives_test-time_adaptation_for_clip_a_controlled_empirical_study_from_an_u/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/what_drives_test-time_adaptation_for_clip_a_controlled_empirical_study_from_an_u/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# What Drives Test-Time Adaptation for CLIP? A Controlled Empirical Study from an Update Perspective

**会议**: NeurIPS 2026  
**arXiv**: [2606.14299](https://arxiv.org/abs/2606.14299)  
**OpenReview**: [https://openreview.net/forum?id=jUrzOPgzZq](https://openreview.net/forum?id=jUrzOPgzZq)  
**代码**: [https://github.com/walawalagoose/TTABC](https://github.com/walawalagoose/TTABC)  
**领域**: 多模态VLM  
**关键词**: CLIP测试时自适应, 视觉语言模型, 分布偏移, 经验性基准, 无监督代理信号  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/what_drives_test-time_adaptation_for_clip_a_controlled_empirical_study_from_an_u/](https://papernotes.org/NeurIPS2026/multimodal_vlm/what_drives_test-time_adaptation_for_clip_a_controlled_empirical_study_from_an_u/)  

## 一句话总结
提出了统一评测基准 TTABC 并按测试时更新目标将现有 20+ 种 TTA4CLIP 方法划分为参数型、状态型与推理型三类范式，通过可控实验揭示出自适应收益主要源于测试时证据与可靠无监督代理，而非重度参数优化，且不同分布偏移场景下不存在普适最优范式。

## 研究背景与动机
CLIP 等视觉语言模型（VLM）凭借大规模图文对比预训练所构建的共享表征空间，在零样本开词表视觉识别任务中取得了巨大成功。然而，在实际部署场景中，下游测试数据不可避免地面临各式各样的分布偏移（如光照与风格变动的自然偏移、全新细粒度品类、常见图像退化以及非独立同分布的标签分布偏移），直接导致 CLIP 的零样本判别性能出现急剧下滑。为了在不依赖源域训练数据和真实标注的前提下恢复模型性能，学术界迅速将闭集视觉领域的测试时自适应（Test-Time Adaptation, TTA）技术拓展至多模态领域，催生了大量针对 CLIP 的轻量级自适应算法（TTA4CLIP）。

然而，当前该领域的算法进展与机制理解之间出现了严重的认知脱节。现有工作往往热衷于在有限的分布外测试集上刷榜或引入越来越复杂的自适应流水线，缺乏统一公平的评测基准与控制变量实验，导致若干底层机制问题悬而未决：测试时自适应带来的精度增益究竟来自于参数优化的梯度更新，还是测试阶段所挖掘的样本证据？在缺少昂贵反向传播的前提下能否实现同等甚至更优的性能？是否存在一种能够通吃所有分布偏移类型的银弹算法？

针对这些痛点，本文跳出单纯追求最高精度的局部竞争，首次从统一的更新视角（Update Perspective）出发，提出了开源基准平台 TTABC，集成了跨越三类更新范式的 20 余种代表性方法。**核心 idea：将 TTA4CLIP 解构为参数型、状态型与推理型三类更新目标，系统性证实测试时精度提升的主导因素在于测试时证据的数量与质量以及可靠的自监督代理，而非重度参数优化，且不同偏移类型呈现截然不同的范式偏好。**

## 方法详解

### 整体框架
本文首先将测试时自适应对 CLIP 预测的调整过程形式化为统一的更新规则与预测函数：
$$(\mathbf{s}_{t+1}, \boldsymbol{\phi}_{t+1}) = \mathcal{A}(\mathbf{s}_t, \boldsymbol{\phi}_t, \mathbf{x}_t; \boldsymbol{\theta}), \quad \hat{y}_t = g(\mathbf{s}_t, \boldsymbol{\phi}_t, \mathbf{x}_t; \boldsymbol{\theta})$$
其中 $\boldsymbol{\theta}$ 为预训练冻结参数，$\boldsymbol{\phi}_t$ 表示可更新模型参数（如 prompt 或 norm 层），$\mathbf{s}_t$ 表示外部维护状态（如 memory bank 或统计量）。依据测试时实际更新的目标变量，论文将现有 20+ 种 TTA4CLIP 方法提炼为三类核心范式：参数型方法（更新 $\boldsymbol{\phi}_t$）、状态型方法（更新 $\mathbf{s}_t$ 且保持 $\boldsymbol{\phi}_t \equiv \boldsymbol{\phi}_0$）与推理型方法（模型与状态均冻结，仅在前向传播中利用单样本多重视角聚合证据输出 $\hat{y}_t$）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入未标注测试流: 样本 x_t"] --> B["测试时证据挖掘与筛选<br/>多视角增强 / 历史时序流 / 局部 Patch"]
    B --> C{"更新目标三元分类判定"}
    C -->|参数更新: 梯度回传优化| D["参数型自适应: Prompt/残差/Norm更新<br/>依赖自监督代理损失反向传播"]
    C -->|状态更新: 无梯度读写| E["状态型自适应: 跨样本证据累积<br/>特征Cache/高斯分布/类别先验更新"]
    C -->|无更新: 纯前向重加权| F["推理型自适应: 单样本即时证据利用<br/>置信度投票/均值漂移/特征调制"]
    D --> G["分布偏移场景特异性预测输出"]
    E --> G
    F --> G
```

### 关键设计

**1. 基于更新目标的统一机制分类学：解构算法本质**
过去文献往往简单地将 TTA4CLIP 划分为单样本偶发自适应（episodic）与流式在线自适应（online），忽略了模型内部权值、外部记忆与推断前向过程的本质边界。本文建立了清晰的三范式正交框架：参数型方法（如 TPT、DiffTPT、TPS、PromptAlign）通过定义在未标注样本上的无监督损失反向传播更新提示词、类别原型残差或归一化层；状态型方法（如 TDA、BoostAdapter、DoTA、OnZeta、ECALP）冻结全部网络权重，通过读写规则维护特征队列、高斯类别均值/协方差或类别先验概率；推理型方法（如 ZERO、MTA、CALIP、Panda）完全免除显式更新，直接利用样本内多增强视角置信度投票或注意力机制修正输出。这一分类学直观揭示了不同算法算力开销与记忆开销的理论根源。

**2. 测试时参数更新的主导动因解构：证据与代理主导优化**
长期以来，学术界普遍假设参数型方法的精度提升源于对参数进行了更深入、更贴近测试样本分布的数值拟合。本文通过严格的控制变量实验否定了这一假设：增大优化步数（如从 1 步增加至 20 步）带来极具衰减的边际收益（TPT 带来不到 4% 的增益却需要付诸 15 倍的时间成本，TPS 在 1 步后性能几乎饱和），而调节学习率极易陷入性能剧烈波动的次优状态。相反，决定参数型自适应上限的是测试时证据的数量（增强视角数 $N$）与证据质量（基于置信度筛选掉低质视角的比例 $\rho$）。当视角数 $N$ 增加或引入顶层置信度过滤时，带来的精度提升直接超过多步梯度优化的整体收益。同时，对比伪标签交叉熵、InfoNCE 与强化学习奖励发现，无监督代理的具体函数形式并不敏感，只要其与真实分类正确率具备强相关性（熵最小化与最大 Softmax 概率 MSP 的相关系数分别达到 -0.929 与 0.916），便能有效引导测试时自适应。

**3. 轻量化与免优化自适应探索：跨样本状态记忆与残差调制**
针对传统提示词微调反向传播计算昂贵（TPT 单样本需 3.80 GiB 显存与 0.35 秒时延，DiffTPT 更需 21.01 秒）的问题，本文证明了无梯度与轻量级更新的可行性。一方面，状态型方法通过显式维护跨样本历史证据（如 TDA 维护高低置信度正负特征缓存，OnZeta 估计测试流类别分布），在不更新任何模型参数的条件下，在细粒度数据集上平均精度达到 66%~69%，全线超越所有重度参数微调方法。另一方面，若必须进行参数更新，将更新变量严格限定在网络主干外部的原型残差空间（如 TPS 仅更新 $K \times d$ 大小的类别原型残差偏移矩阵）可构建极佳的平衡点：仅需 0.94 GiB 显存即可在自然分布偏移上取得 63.01% 的领先平均准确率。此外，实验表明在持续在线流式场景下直接无休止累加参数更新会导致灾难性的表征崩溃（精度断崖式下跌至 3%），必须依赖周期性重置（Periodic Reset）或外部状态阻断误差累积。

**4. 偏移场景与范式匹配性定理：无普适银弹**
实验揭示了自适应范式的有效性与分布偏移的内在几何结构高度强相关：
- **自然分布偏移（Natural Shifts，如 ImageNet-A/R/V2/Sketch）**：标签空间保持一致，视觉语义保持良好，主要体现为风格与构图变化。此时轻量级原型更新（TPS 达到 63.01%）与推理型视角聚合表现最佳，能够在既有文本语义锚点附近敏捷校准。
- **细粒度分类偏移（Fine-grained Shifts，如 StanfordCars、Food101、Aircraft）**：引入了远离预训练分布的新颖领域特异类别，单样本增强无法补足缺失的全局类别先验。此时状态型方法（OnZeta 达 69.39%，ECALP 达 68.03%）全面霸榜，显著优于参数微调。
- **图像退化与噪声破坏（Corruption Shifts，ImageNet-C）**：高斯模糊、数字压缩等低层次退化直接干扰了浅层视觉特征统计分布。此时针对归一化层的自适应（如 DeYO 达 34.98%，SAR 达 31.62%，BATCLIP 达 30.91%）成为绝对主力，通过重新校准 Norm 层均值与方差实现特征对齐，而纯文本提示微调在此类场景下收效甚微。
- **时间相关标签偏移（Label Shifts）**：测试流中同类别连续密集出现时，传统方法难以利用动态先验，而具备在线类别先验估计与平滑校准的方法（如 StatA）能够将时序标签聚类转化为增益杠杆。

## 实验关键数据

### 主实验
基于 CLIP ViT-B/16 主干网络，在标准 ImageNet 及其 4 组自然偏移变体（I-V2, I-A, I-R, I-S）与 ImageNet-C 常见图像腐蚀下的性能对比：

| 范式分类 | 代表方法 | ImageNet (原域) | 自然偏移均值 (Nat. Avg) | 相对降幅 (↓) | ImageNet-C 腐蚀均值 (Corr. Avg) |
|---|---|---|---|---|---|
| 零样本基线 | Zero-Shot CLIP | 66.72% | 57.20% | 9.52% | 21.46% |
| 参数型 (Prompt) | TPT (NeurIPS'22) | 68.85% | 59.91% | 8.94% | 25.55% |
| 参数型 (Prompt) | DiffTPT (ICCV'23) | 68.17% | 59.12% | 9.05% | 26.07% |
| 参数型 (Prototype) | TPS (WACV'25) | 70.29% | 63.01% | 7.28% | 27.43% |
| 参数型 (Norm) | BATCLIP (ICCV'25) | 66.92% | 57.46% | 9.46% | 30.91% |
| 状态型 (Cache) | TDA (CVPR'24) | 68.43% | 58.50% | 9.94% | 27.86% |
| 状态型 (Graph) | ECALP (ICLR'25) | 70.18% | 60.21% | 9.97% | 29.76% |
| 状态型 (Distribution)| DoTA (NeurIPS'25) | 70.70% | 62.53% | 8.18% | 25.81% |
| 状态型 (Prior) | OnZeta (ECCV'24) | 71.12% | 59.86% | 11.26% | 29.38% |
| 推理型 (Voting) | ZERO (NeurIPS'24) | 68.94% | 60.93% | 8.01% | 22.95% |
| 推理型 (Mode-shift)| MTA (CVPR'24) | 69.02% | 60.77% | 8.25% | 25.42% |

在 11 个细粒度数据集（Caltech101、OxfordPets、StanfordCars、Flowers102、Food101、FGVC-Aircraft、SUN397、DTD、EuroSAT、UCF101 等）上的宏平均准确率对比：

| 范式分类 | 代表方法 | 细粒度全集均值 (Fine-grained Avg) | StanfordCars | Food101 | EuroSAT |
|---|---|---|---|---|---|
| 零样本基线 | Zero-Shot CLIP | 63.76% | 65.51% | 85.22% | 42.02% |
| 参数型 | TPT | 64.99% | 67.04% | 86.29% | 42.04% |
| 参数型 | TPS | 65.17% | 68.54% | 82.93% | 42.64% |
| 参数型 | DPE | 66.08% | 69.43% | 86.23% | 37.06% |
| 状态型 | TDA | 66.49% | 66.76% | 85.64% | 54.14% |
| 状态型 | BoostAdapter | 66.55% | 66.53% | 85.82% | 54.68% |
| 状态型 | ECALP | 68.03% | 68.47% | 87.14% | 55.19% |
| 状态型 | OnZeta | 69.39% | 70.68% | 87.59% | 57.95% |
| 推理型 | MTA | 64.86% | 67.59% | 86.07% | 42.49% |

### 消融与分析实验

**1. 证据筛选比例与代理类型对 ImageNet-A 准确率的影响（ViT-B/16）**：

| 筛选指标 | 评估方法 | p=1.0 (全部保留) | p=0.5 (前50%) | p=0.25 (前25%) | p=0.1 (前10%高置信) | 筛选带来净增益 |
|---|---|---|---|---|---|---|
| 预测熵 (Entropy) | TPT | 49.07% | 50.24% | 51.55% | 52.03% | +2.96% |
| 预测熵 (Entropy) | TPS | 50.75% | 54.51% | 57.17% | 58.47% | +7.72% |
| 最大概率 (MSP) | TPT | 49.07% | 50.16% | 51.00% | 51.72% | +2.65% |
| 最大概率 (MSP) | TPS | 50.75% | 53.23% | 55.61% | 56.89% | +6.14% |

**2. 优化步数（Adaptation Steps）扩展收益递减分析（ImageNet-A）**：

| 评估方法 | 指标项 | 1步 | 2步 | 5步 | 10步 | 20步 | 综合结论 |
|---|---|---|---|---|---|---|---|
| TPT | 准确率 (%) | 52.03% | 53.69% | 54.91% | 55.96% | 56.11% | 仅提升4.08% |
| TPT | 墙上时钟耗时 (s) | 1,546s | 2,733s | 6,285s | 12,142s | 23,943s | 算力暴涨15.5倍 |
| TPS | 准确率 (%) | 58.47% | 58.87% | 59.16% | 59.17% | 59.21% | 1步即饱和(增幅<0.8%) |
| TPS | 墙上时钟耗时 (s) | 1,263s | 1,265s | 2,262s | 4,428s | 8,756s | 首步效率极优 |

**3. 各范式硬件资源与显存占用对比（峰值 GiB）**：

| 范式分类 | 代表算法 | 显存消耗 (GiB) | 相比零样本 CLIP (0.75 GiB) 增幅 | 单样本推断耗时估计 |
|---|---|---|---|---|
| 参数型 | BATCLIP | 8.54 GiB | +7.79 GiB | 0.57s |
| 参数型 | TPT | 3.80 GiB | +3.05 GiB | 0.35s |
| 参数型 | TPS | 0.94 GiB | +0.19 GiB | 0.21s |
| 状态型 | DoTA | 1.99 GiB | +1.24 GiB | 0.12s |
| 状态型 | TDA | 1.34 GiB | +0.59 GiB | 0.11s |
| 状态型 | OnZeta | 1.31 GiB | +0.56 GiB | 0.10s |
| 推理型 | ZERO | 1.78 GiB | +1.03 GiB | 0.14s |
| 推理型 | MTA | 1.65 GiB | +0.90 GiB | 0.15s |

### 关键发现
- **证据质量压倒优化深度**：增加优化步数收益急剧饱和，而严格筛选高置信测试视角（保留前 10%）能带来多达 7.72% 的增益，表明自适应的根本驱动力在于发掘纯净的无监督证据。
- **细粒度分类下状态型方法完胜**：在 11 个细粒度数据集上，排名前五的算法全部被状态型方法包揽（OnZeta 以 69.39% 夺冠），印证了跨样本全局记忆对恢复稀有/未知类别结构的决定性意义。
- **低层图像退化具有独特的 Norm 偏好**：对于 ImageNet-C 这类像素与纹理受损的腐蚀偏移，专门调整归一化层的算法（DeYO 达 34.98%、SAR 达 31.62%）远胜复杂的提示词微调方法，因为 Norm 层参数能够直接重新校准畸变的特征均值与方差。
- **连续在线更新存在表征崩溃陷阱**：在流式在线测试中，无重置的参数型梯度累加会在前 2000 个样本内将模型精度迅速从正常水平击穿至 3% 左右，强烈的确认偏差要求实际部署中必须加入周期性重置或外部解耦状态。

## 亮点与洞察
- **分类学的范式重塑**：打破了过去仅按 episodic 与 online 区分测试时自适应的浅层视角，创新性地按“测试时实际更新的目标（参数、外部状态或无更新）”构建三元基准体系，为评估不同机制的算力、显存与性能权衡提供了清晰坐标。
- **破除深层参数微调迷信**：通过大量可控对比证明，在测试时盲目使用反向传播微调大型 VLM 往往费力不讨好，单步浅层原型残差调制（如 TPS）或免梯度的状态检索（如 TDA、OnZeta）以更低的计算延迟即可达到或超越深层参数微调的性能。
- **确立了偏移结构与适配范式的映射指引**：明确指出了不存在万能银弹，对于学术界设计面向未来的通用自适应算法提供了重要指导——应当根据测试环境究竟是风格扰动、未知类别注入还是低级图像破坏，动态选配自适应机制。

## 局限与展望
- **任务形式局限于图像分类**：目前 TTABC 基准主要覆盖了开词表图像分类任务，尚未涵盖目标检测、语义分割等稠密视觉预测任务以及多模态对话等自回归生成场景。
- **缺乏动态自适应范式路由机制**：尽管论文指明了不同偏移场景有其最优范式，但现实中部署环境的偏移类型往往混合且未知，如何在无人工标注的前提下在线自动判定偏移属性并切换对应的自适应范式仍是开放难题。
- **大尺寸主干网络覆盖**：实验核心基于 ViT-B/16 与 ResNet-50，对于数十亿参数规模的视觉语言大模型（如 InternVL、LLaVA）在极长时序推理下的自适应规律有待进一步验证。

## 相关工作与启发
- **vs TPT (Shu et al., NeurIPS 2022)**：TPT 开创了基于熵最小化的测试时提示词微调范式；本文则指出 TPT 的增益主要来自 AugMix 视角的置信度过滤而非梯度优化本身，且多步梯度更新性价比极低。
- **vs TDA (Karmanov et al., CVPR 2024) / OnZeta (Qian & Hu, ECCV 2024)**：以往状态型方法被视作参数微调的辅助变体；本文证明在细粒度分类偏移下，这类维护特征缓存或类别先验的无梯度范式在性能与显存效率上均系统性击败了参数更新方法。
- **vs DeYO (Lee et al., ICLR 2024) / Tent (Wang et al., ICLR 2021)**：传统闭集 TTA 聚焦于 Norm 层统计更新；本文发现尽管 Norm 层在自然偏移和细粒度数据集上逊色于 VLM 特有方法，但在 ImageNet-C 等低层次退化场景中依然具备无可替代的特征对齐优势。

## 评分
- 新颖性: ⭐⭐⭐⭐ [首次从更新目标视角提出 TTA4CLIP 的统一三元分类学，并系统性解构了自适应收益的真实驱动力]
- 实验充分度: ⭐⭐⭐⭐⭐ [构建了开源基准 TTABC，涵盖 20+ 种代表性算法、15 组数据集及 4 类分布偏移，实验变量控制极其严密]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑层层递进，从参数更新的局限深入至免优化与轻量化可能，再总结出偏移特异性结论，图文并茂]
- 价值: ⭐⭐⭐⭐⭐ [为多模态 VLM 测试时自适应领域澄清了长期存在的误区，提供了规范化评测基准与未来范式设计指南]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Adapting in the Dark: Efficient and Stable Test-Time Adaptation for Black-Box Models](https://papernotes.org/NeurIPS2026/others/adapting_in_the_dark_efficient_and_stable_test-time_adaptation_for_black-box_mod/)
- [\[ECCV 2026\] Multi-Hypothesis Test-Time Adaptation to Mitigate Underspecification](https://papernotes.org/ECCV2026/others/multi-hypothesis_test-time_adaptation_to_mitigate_underspecification/)
- [\[CVPR 2026\] Neural Collapse in Test-Time Adaptation](../../CVPR2026/others/neural_collapse_in_test-time_adaptation.md)
- [\[NeurIPS 2025\] Test-Time Adaptation by Causal Trimming](../../NeurIPS2025/others/test-time_adaptation_by_causal_trimming.md)
- [\[NeurIPS 2026\] Tail Cues, Principal Corrections: Plug-and-Play Rectification for Open-Set Test-Time Adaptation](https://papernotes.org/NeurIPS2026/learning_theory/tail_cues_principal_corrections_plug-and-play_rectification_for_open-set_test-ti/)

</div>

<!-- RELATED:END -->
