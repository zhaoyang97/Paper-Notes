---
title: >-
  [论文解读] MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting
description: >-
  [ICLR 2027][时间序列][多变量时间序列预测] 本文提出完全冻结预训练 MAE 视觉主干的依赖感知适配框架 MUSE，通过并行的变量上下文精炼模块（VCR）与时序-周期精炼模块（TPR）分别补齐跨变量交互和周期化图像的双向时序语义，经预测级门控融合后在 10 个真实数据集上取得 9 项 MSE 与 8 项 MAE 第一。
tags:
  - "ICLR 2027"
  - "时间序列"
  - "多变量时间序列预测"
  - "冻结视觉主干"
  - "掩码自编码器"
  - "跨变量依赖"
  - "时序周期建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/time_series/muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/time_series/muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting

**会议**: ICLR 2027  
**arXiv**: [2609.24441](https://arxiv.org/abs/2609.24441)  
**OpenReview**: [https://openreview.net/forum?id=TwkBJRhg4H](https://openreview.net/forum?id=TwkBJRhg4H)  
**代码**: [https://github.com/decisionintelligence/MUSE](https://github.com/decisionintelligence/MUSE)  
**领域**: 时间序列  
**关键词**: 多变量时间序列预测, 冻结视觉主干, 掩码自编码器, 跨变量依赖, 时序周期建模  
**网页版**: [https://papernotes.org/ICLR2027/time_series/muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/](https://papernotes.org/ICLR2027/time_series/muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/)  

## 一句话总结
本文提出完全冻结预训练 MAE 视觉主干的依赖感知适配框架 MUSE，通过并行的变量上下文精炼模块（VCR）与时序-周期精炼模块（TPR）分别补齐跨变量交互和周期化图像的双向时序语义，经预测级门控融合后在 10 个真实数据集上取得 9 项 MSE 与 8 项 MAE 第一。

## 研究背景与动机
近年大视觉模型（LVM）为多变量时间序列预测带来了跨模态迁移的新思路。代表工作 VisionTS 将预测任务转化为掩码图像重建，直接复用在 ImageNet 自然图像上预训练的 MAE，即便不做数值域微调也能展现不错的零样本能力；后续的 DMMV 与 VisionTS++ 则进一步刷新了基准表现。不过，一旦从单变量走向多变量场景，现有视觉时序方法在「变量怎么排进图像」这件事上陷入了两难：以 VisionTS、ViTime 和 DMMV 为代表的逐变量独立成像（channel-independent）为每个变量保留完整的视觉表征空间，但孤立前向导致变量间协同关系无法显式建模；而以 Time-VLM 和 VisionTS++ 为代表的联合视觉建模（channel-dependent）把多个变量塞进同一张图，虽能交互却迫使所有变量争抢有限的图像分辨率与表征容量。

除了变量组织上的容量与交互矛盾，自然图像与时序图像之间还存在根本的结构语义鸿沟。自然图像的横纵双轴编码的是各向同性的二维空间位置，而按周期折叠而成的时序图像两个轴承载着截然不同的时序含义：横轴刻画跨周期的长期演变，纵轴刻画单周期内部的相位结构。在 ImageNet 上预训练的 MAE 自注意力天生偏向二维空间局部与全局相关性，直接照搬到时序图像时并不区分这两个语义迥异的维度，难以充分捕获跨周期趋势与周期内首尾衔接的循环依赖。

基于这两点观察，作者希望在不解冻、不破坏预训练 MAE 视觉先验的前提下，同时解开「独立视觉空间 vs 跨变量依赖」和「二维空间先验 vs 时序-周期结构」两个死结。**核心 idea：保持每个变量独立成像与 MAE 主干完全冻结，并行挂载变量上下文精炼模块（VCR）与逐层轻量时序-周期精炼模块（TPR），分别在输入 token 层注入跨变量上下文、在编码器不同深度显式建模跨周期时序与周期内循环依赖，最后用可学习的预测级门控融合双分支输出。**

## 方法详解

### 整体框架
MUSE 沿用 VisionTS 的周期化前向成像流程：对历史多变量序列做逐变量标准化与周期对齐填充，将每个变量重塑为二维灰度图并扩展为三通道，经冻结的 Patch Embedding 与固定掩码后，仅保留历史区域对应的可见 patch token。这些历史 token 随后并行送入两条互补的依赖感知适配分支——VCR 分支负责汇总变量内共性并交互跨变量上下文，TPR 分支负责在冻结 MAE 编码器的不同深度精炼跨周期与周期内结构——两条分支各自通过共享的冻结 MAE 解码器重建未来掩码区域并还原为数值预测，最终由预测级门控加权输出。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["历史多变量时序"] --> B["周期化成像与冻结 Patch 嵌入<br/>每变量独立生成可见历史 Token"]
    B --> C["变量上下文精炼模块 (VCR)<br/>变量内聚合 + 跨变量交互 + 冻结 MAE"]
    B --> D["时序-周期精炼模块 (TPR)<br/>去公共分量 + 分阶段轴向注意力 + 冻结 MAE"]
    C --> E["预测级门控融合<br/>可学习标量门控加权"]
    D --> E
    E --> F["最终多变量预测"]
```

### 关键设计

**1. 变量上下文精炼模块 (VCR)：保留独立视觉空间的同时注入跨变量依赖**

逐变量独立成像虽然保住了每个变量的完整视觉分辨率，但不同变量的 patch token 从头到尾互不见面，丢掉了多变量系统的协同演化信号。受 TimeXer 启发，VCR 先将冻结 Patch Embedding 输出的历史 token 投影到低维特征空间（默认维度 192）得到 patch 记忆，同时保留原始高维视觉表征用于后续残差回写。接着引入一个跨变量共享的可学习通道 token，将其分别拼接到每个变量自己的历史 patch 记忆前，在变量内部做多头自注意力。这样每个变量的通道 token 就能把该变量所有历史 patch 中共享的时序模式浓缩成一个紧凑的变量级摘要。

拿到所有变量的紧凑摘要后，VCR 把它们拼成变量维度的序列，沿变量轴再做一次多头自注意力，使每个变量的通道 token 吸收来自其他变量的上下文信息。随后通过可学习的回写映射和线性投影把更新后的通道 token 投回 MAE 嵌入空间，得到每个变量专属的上下文修正量，并广播加到该变量全部历史 patch token 上，再拼接冻结 CLS token 送入冻结 MAE 编码器与解码器产出分支预测。由于跨变量交互只发生在紧凑摘要层、回写采用残差广播，原始 patch 级局部视觉结构得以完整保留，同时避免了多变量挤占同一张图的容量瓶颈。

**2. 时序-周期精炼模块 (TPR)：以低维瓶颈适配跨周期演变与周期内循环相位**

预训练 MAE 的自注意力把图像所有 patch 视作普通二维空间网格，缺乏对「跨周期时间轴」与「周期内相位轴」的显式区分。TPR 直接作用于原始历史 token，保持通道独立，并借鉴 AdaptFormer 的低维瓶颈思路对冻结 MAE 编码器的 12 个 Block 做分深度轻量适配：将 12 层划分为 1–4、5–8、9–12 三个阶段，每个阶段内 4 层共享一个独立的时序-周期适配器。

在每个冻结 Encoder Block 之后，TPR 保持 CLS token 不动，先将历史 patch token 恢复回二维的「周期行 × 历史列」网格，再执行**Patch 公共分量移除（PCR）**——计算该变量在所有历史 patch 上的均值表征并从每个 patch 中减去，把被共同基底掩盖的时序与周期变化凸显出来，随后经 LayerNorm 降维至紧凑瓶颈空间（默认维度 64）。在瓶颈空间内，模块依次执行两类轴向多头自注意力：先沿历史列轴对同一周期相位在不同周期间的演变做时序注意力，并引入带方向性的相对位置偏置；再沿周期行轴对同一历史周期内不同相位做周期注意力，并采用循环取模的相对位置偏置，以保留周期首尾相连的连续性。记行索引为 $r_i, r_j$、列索引为 $c_i, c_j$、单周期网格数为 $G$，两类注意力头 $h$ 的得分分别表示为：

$$\ell_{ij}^{t,(h)}=\frac{\langle \mathbf{q}_{i}^{t,(h)}, \mathbf{k}_{j}^{t,(h)}\rangle}{\sqrt{d_h}}+\mathbf{B}_t^{(h)}[c_i-c_j], \qquad \ell_{ij}^{p,(h)}=\frac{\langle \mathbf{q}_{i}^{p,(h)}, \mathbf{k}_{j}^{p,(h)}\rangle}{\sqrt{d_h}}+\mathbf{B}_p^{(h)}[(r_i-r_j)\bmod G]$$

完成双向结构精炼后，特征经升维投影回到 MAE 嵌入维度，乘以该层可学习的门控强度 $\operatorname{Sigmoid}(s_l)$ 后残差加回原网格表征，再展平并与 CLS token 拼接送入下一冻结 Block，最终通过共享的冻结 MAE 解码器输出分支预测。这种设计既不改动主干权重，又让不同深度的视觉特征逐级对齐时序图像的双向物理语义。

**3. 预测级门控融合：自适应权衡变量上下文与时序周期先验**

不同真实数据集对跨变量交互和单变量周期规律的依赖程度差异显著，强行在特征层拼接两条分支不仅容易互相干扰，还会破坏各自独立的表征分工。MUSE 让 VCR 与 TPR 各自独立输出完整预测 $\widehat{\mathbf{Y}}_{\mathrm{vcr}}$ 与 $\widehat{\mathbf{Y}}_{\mathrm{tpr}}$，再通过单个全局可学习标量参数 $a$ 控制的门控 $g=\operatorname{Sigmoid}(a)$ 在预测空间做加权融合：

$$\widehat{\mathbf{Y}}=g\,\widehat{\mathbf{Y}}_{\mathrm{vcr}}+(1-g)\,\widehat{\mathbf{Y}}_{\mathrm{tpr}}$$

这种解耦式融合使两个分支在训练中各自专注于擅长的依赖类型，测试时又能根据数据集特性自动分配权重。

### 损失函数 / 训练策略
模型使用 Adam 优化器与均方误差（MSE）损失端到端训练可学习适配参数，预训练 MAE 全程冻结。总目标由三项等权重的 MSE 损失相加构成：

$$\mathcal{L}=\mathcal{L}_{\mathrm{vcr}}+\mathcal{L}_{\mathrm{tpr}}+\mathcal{L}_{\mathrm{gate}}$$

其中 $\mathcal{L}_{\mathrm{vcr}}$ 和 $\mathcal{L}_{\mathrm{tpr}}$ 分别直接监督两条分支的独立预测，而 $\mathcal{L}_{\mathrm{gate}}$ 在计算时对两条分支的预测执行梯度截断（detach），确保门控只优化组合权重而不反向干扰分支本身的特征学习。初始化与学习率上，VCR 的回写映射采用零初始化，TPR 的升维投影采用 Xavier 均匀初始化且各层注入强度 $\operatorname{Sigmoid}(s_l)$ 初始设为 $0.05$，使训练初期平滑继承预训练 MAE 的原始行为；预测门控初始设为 $g=0.5$，并单独分组使用主学习率 10 倍的学习率以加快融合权重收敛。测试阶段严格遵循 TFB 规范，不使用 "Drop Last" 技巧。

## 实验关键数据

### 主实验
实验在 TFB 基准的 10 个多变量时间序列数据集上进行，统一评测 $H\in\{96,192,336,720\}$ 四个预测步长下的平均 MSE 与 MAE（越低越好）。下表汇总 MUSE 与代表性视觉/多模态、LLM 及数值时序基线的平均结果：

| 数据集 | 指标 | 本文 (MUSE) | DMMV-A | VisionTS | GPT4TS | PatchTST | DLinear | 相比最强基线提升 |
|--------|------|-------------|--------|----------|--------|----------|---------|------------------|
| ETTh1 | MSE / MAE | **0.384** / **0.405** | 0.395 / 0.414 | 0.388 / 0.414 | 0.418 / 0.421 | 0.413 / 0.431 | 0.423 / 0.437 | MSE -1.0% / MAE -2.2% |
| ETTh2 | MSE / MAE | **0.325** / **0.372** | 0.337 / 0.388 | 0.339 / 0.384 | 0.354 / 0.389 | 0.330 / 0.379 | 0.431 / 0.447 | MSE -1.5% / MAE -1.8% |
| ETTm1 | MSE / MAE | **0.330** / **0.362** | 0.340 / 0.371 | 0.338 / 0.367 | 0.363 / 0.378 | 0.351 / 0.381 | 0.357 / 0.379 | MSE -2.4% / MAE -1.4% |
| ETTm2 | MSE / MAE | **0.245** / **0.309** | 0.256 / 0.317 | 0.265 / 0.324 | 0.254 / 0.311 | 0.255 / 0.315 | 0.267 / 0.334 | MSE -3.5% / MAE -0.6% |
| Electricity | MSE / MAE | **0.157** / 0.251 | 0.158 / **0.248** | 0.164 / 0.257 | 0.170 / 0.263 | 0.162 / 0.253 | 0.166 / 0.264 | MSE -0.6% / MAE +1.2% |
| Wind | MSE / MAE | **1.018** / **0.735** | 1.140 / 0.751 | 1.121 / 0.760 | 1.220 / 0.768 | 1.120 / 0.765 | 1.077 / **0.735** | MSE -5.5% / MAE 持平 |
| Weather | MSE / MAE | **0.216** / 0.261 | 0.217 / 0.256 | 0.262 / 0.293 | 0.227 / **0.255** | 0.226 / 0.264 | 0.249 / 0.300 | MSE -0.5% / MAE +2.4% |
| AQWan | MSE / MAE | 0.805 / **0.494** | 0.804 / 0.528 | 0.826 / 0.507 | 0.819 / **0.494** | 0.812 / 0.499 | 0.818 / 0.512 | MSE +0.6% (vs Time-LLM 0.800) / MAE 持平 |
| ZafNoo | MSE / MAE | **0.494** / **0.432** | 0.507 / 0.450 | 0.538 / 0.452 | 0.547 / 0.456 | 0.512 / 0.465 | 0.496 / 0.451 | MSE -0.4% / MAE -4.2% |
| CzeLan | MSE / MAE | **0.211** / **0.264** | 0.226 / 0.294 | 0.241 / 0.290 | 0.248 / 0.271 | 0.227 / 0.290 | 0.285 / 0.343 | MSE -5.8% (vs TimesNet 0.224) / MAE -2.6% |
| **1st Count** | MSE / MAE | **9 / 8** | 0 / 1 | 0 / 0 | 0 / 2 | 0 / 0 | 0 / 1 | 40 项细分步长中获 34 MSE / 32 MAE 第一 |

### 消融实验
在 ETTh2、Weather、AQWan、ZafNoo 四个数据集上（$H=720$）逐一移除核心模块或替换注意力的结果如下（MSE / MAE，越低越好）：

| 配置 | ETTh2 | Weather | AQWan | ZafNoo | 平均 (MSE / MAE) | 说明 |
|------|-------|---------|-------|--------|------------------|------|
| 完整模型 | **0.373 / 0.416** | **0.299 / 0.326** | **0.883 / 0.526** | **0.564 / 0.468** | **0.530 / 0.434** | 全部四个数据集均最优 |
| w/o VCR | 0.380 / 0.422 | 0.309 / 0.330 | 0.899 / 0.535 | 0.571 / 0.471 | 0.540 / 0.440 | 去掉 VCR 后平均 MSE 退化最大（+0.010） |
| w/o TPR | 0.378 / 0.423 | 0.300 / 0.331 | 0.893 / 0.535 | 0.575 / 0.473 | 0.537 / 0.441 | 去掉 TPR 后平均 MAE 退化最大（+0.007） |
| w/o PCR | 0.374 / 0.418 | 0.300 / 0.328 | 0.888 / 0.532 | 0.565 / 0.469 | 0.532 / 0.437 | 去掉 Patch 公共分量移除后均出现稳定掉点 |
| Replace TP Attention | 0.388 / 0.430 | 0.301 / 0.327 | 0.887 / 0.529 | 0.565 / 0.470 | 0.535 / 0.439 | 替换为轴向均值池化后在 ETTh2 上退化显著 |

### 关键发现
- VCR 与 TPR 贡献互补且缺一不可：去掉 VCR 带来最大的平均 MSE 退化（0.530 → 0.540），在变量相关性强的 Weather 和 AQWan 上尤其明显；去掉 TPR 则导致最大的平均 MAE 退化（0.434 → 0.441），在 ZafNoo 上掉点突出。
- PCR 与自适应轴向注意力均有实质收益：仅仅去掉 Patch 公共分量移除，四数据集平均误差即从 0.530/0.434 恶化至 0.532/0.437；而用轴向均值池化替代时序-周期注意力在 ETTh2 上 MSE 骤增 0.015，说明非均匀的动态依赖权重至关重要。
- 适配维度鲁棒但回看窗口具数据集敏感性：VCR 投影维度 $D\in\{64,128,192,256\}$（默认 192 最优）与 TPR 瓶颈维度 $D_{\mathrm{tp}}\in\{16,32,64,128\}$（默认 64 最优）波动都很小；相比之下，回看窗口长度 $L$ 呈非单调变化，因为拉长 $L$ 虽增加历史信息，却会把更长时间跨度压缩进固定尺寸的视觉网格，需结合数据自身周期特性权衡。

## 亮点与洞察
- **摘要级跨变量交互解耦容量与依赖**：VCR 不把多变量硬塞进同一张图，而是先在各变量独立视觉空间内用通道 token 提炼摘要，再做变量间自注意力并残差广播回写。这一思路以极低代价打破了通道独立与通道依赖的二元对立，可直接迁移到任何「单通道视觉化 + 多通道协同」的传感器或医学信号建模任务。
- **周期轴循环相对位置偏置（Circular Bias）**：针对周期折叠图像首尾相位天然相邻的特点，TPR 用 $(r_i - r_j)\bmod G$ 定义周期注意力偏置，而非沿用自然图像的普通线性距离。这种把领域几何先验编码进轻量适配器的做法，为冻结视觉模型迁移到非自然二维结构（如频谱图、季节性矩阵）提供了清晰范式。
- **平滑冷启动的冻结主干适配**：VCR 回写零初始化、TPR 残差门控初值 0.05、预测门控以梯度截断方式加 10 倍学习率独立优化，三者配合保证训练起点紧贴预训练 MAE 的良好零样本先验，避免适配初期噪声冲毁冻结视觉表征。

## 局限与展望
- **双分支独立前向带来显存与推理开销**：作者在附录中明确指出，VCR 与 TPR 各自独立跑一遍完整的冻结 MAE 编码器与解码器，使显存占用和推理延迟近似翻倍；未来可探索单次前向共享编码或更紧凑的联合适配机制。
- **内部精炼机制的可解释性尚缺**：论文虽然验证了模块消融收益，但尚未对 VCR 学到的变量依赖图、TPR 各深度层的注入强度 $s_l$ 及最终门控值 $g$ 做可视化剖析，也未汇报具体的参数量与吞吐/延迟对比。
- **依赖固定周期折叠与静态图像网格**：前向成像依赖预先给定的固定周期 $F$ 将一维序列折叠为固定网格，对多周期叠加、非平稳漂移或变采样率序列的适配能力受限；将 TPR 扩展为多尺度或动态周期感知适配是值得推进的方向。

## 相关工作与启发
- **vs VisionTS (ICML 2025)**：VisionTS 首创用冻结 MAE 做逐变量零样本时序预测，保留了完整单变量视觉空间但完全缺失跨变量交互和时序轴向适配；MUSE 在不解冻 MAE 的前提下通过 VCR 与 TPR 补齐这两块短板，在全部 10 个数据集上一致大幅超越 VisionTS。
- **vs DMMV (NeurIPS 2025)**：DMMV 通过外挂一条独立的数值模态分支来弥补 VisionTS 的不足；MUSE 则完全留在视觉表示空间内做结构感知轻量适配，无需引入额外数值预测器，在 9/10 数据集的 MSE 上优于 DMMV-A，仅在 Electricity 和 Weather 的 MAE 上略逊。
- **vs Time-VLM / VisionTS++**：二者采用联合视觉建模，将多变量排布在同一张图像中以捕获跨变量关系，代价是单变量视觉分辨率被稀释；MUSE 保持逐变量独立成像并在 token 摘要层完成跨变量交互，兼得高容量表征与变量协同。

## 评分
- 新颖性: ⭐⭐⭐⭐ 问题剖析精准，针对冻结 MAE 适配时序图像的跨变量与双向语义两大痛点给出了干净且直觉的并行模块设计。
- 实验充分度: ⭐⭐⭐⭐ 在 TFB 10 个跨领域数据集与 4 个预测步长上覆盖全面、消融清晰，但缺少推理延迟/显存开销定量对比及门控/注意力可视化分析。
- 写作质量: ⭐⭐⭐⭐ 结构清晰、动机自然，方法公式与实现细节（含附录伪代码与初始化设置）交代完整。
- 价值: ⭐⭐⭐⭐ 为「冻结视觉基础模型 + 轻量领域结构适配」在多变量时间序列预测中的落地提供了强基线和可复用的设计范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] TimeVista: Exploring and Exploiting Vision-Language Models as Judges for Time Series Forecasting](timevista_exploring_and_exploiting_vision-language_models_as_judges_for_time_ser.md)
- [\[ICLR 2027\] WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting](whatif-bench_benchmarking_intervention-aware_time_series_forecasting.md)
- [\[ICLR 2026\] COSA: Context-aware Output-Space Adapter for Test-Time Adaptation in Time Series Forecasting](../../ICLR2026/time_series/cosa_context-aware_output-space_adapter_for_test-time_adaptation_in_time_series_.md)
- [\[CVPR 2026\] Towards Uncertainty-aware Unsupervised Domain Adaptation for Videos and Time-Series with Causal Optimal Transport](../../CVPR2026/time_series/towards_uncertainty-aware_unsupervised_domain_adaptation_for_videos_and_time-ser.md)
- [\[ICLR 2026\] CoRA: Boosting Time Series Foundation Models for Multivariate Forecasting through Correlation-aware Adapter](../../ICLR2026/time_series/cora_boosting_time_series_foundation_models_for_multivariate_forecasting_through.md)

</div>

<!-- RELATED:END -->
