---
title: >-
  [论文解读] AudioFM: Towards General Purpose Audio Representation Learning
description: >-
  [ICLR 2027][音频/语音][音频自监督学习] AudioFM 将互补时频掩码视图间的录音级全局对比与跨录音同坐标的掩码潜变量判别（MLD）及掩码感知时序邻域监督相结合，在仅用约 168 万条 AudioSet 音频预训练的条件下，于通用音频、生物声学、医学声学、语音情感识别及帧级声音事件检测等跨领域任务上全面刷新了音频自监督表征性能。
tags:
  - "ICLR 2027"
  - "音频/语音"
  - "音频自监督学习"
  - "音频基础模型"
  - "掩码潜变量判别"
  - "跨领域迁移"
  - "声音事件检测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/audio_speech/audiofm_towards_general_purpose_audio_representation_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/audio_speech/audiofm_towards_general_purpose_audio_representation_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AudioFM: Towards General Purpose Audio Representation Learning

**会议**: ICLR 2027  
**arXiv**: [2610.34183](https://arxiv.org/abs/2610.34183)  
**OpenReview**: [https://openreview.net/forum?id=7RpZD4ii4y](https://openreview.net/forum?id=7RpZD4ii4y)  
**领域**: 音频/语音  
**关键词**: 音频自监督学习, 音频基础模型, 掩码潜变量判别, 跨领域迁移, 声音事件检测  
**网页版**: [https://papernotes.org/ICLR2027/audio_speech/audiofm_towards_general_purpose_audio_representation_learning/](https://papernotes.org/ICLR2027/audio_speech/audiofm_towards_general_purpose_audio_representation_learning/)  

## 一句话总结
AudioFM 将互补时频掩码视图间的录音级全局对比与跨录音同坐标的掩码潜变量判别（MLD）及掩码感知时序邻域监督相结合，在仅用约 168 万条 AudioSet 音频预训练的条件下，于通用音频、生物声学、医学声学、语音情感识别及帧级声音事件检测等跨领域任务上全面刷新了音频自监督表征性能。

## 研究背景与动机
音频不仅承载语言内容，还包含环境场景、动物发声和人体生理状态等丰富信息。为每类场景单独标注并训练有监督模型成本高昂且依赖专业知识，因此音频自监督学习（SSL）试图从无标签录音中学习可迁移的通用基础表征。然而，现实音频往往同时包含持续背景、重叠声源与短暂瞬态事件：场景识别依赖整体声景上下文，而动物物种辨识、心音杂音或睡眠呼吸暂停分型则取决于细微的局部时频差异。现有的纯录音级对比方法（如 AudioMosaic）虽能对齐全局语义，却缺乏对局部时频块（patch）的显式监督；而早期局部对比方法（如 SSAST、MAE-AST、SPIRAL）通常从同一段录音内部抽取负样本，反而会强迫模型将同一录音中声学相似的背景或重复事件仅因位置不同而推开。

与此同时，现有音频 SSL 编码器究竟有多“通用”也缺乏系统证据。不同研究各自的评测覆盖面零散，且多依赖全量微调结果——这些分数高度受下游微调配方（如数据增强、学习率衰减）影响，难以把预训练表征本身的质量剥离出来。跨通用音频、生物声学、医学声学与语音情感的统一冻结编码器线性探测，以及模型容量与预训练数据规模的扩展规律，仍缺少一致的实证检验。

本文从表征粒度与负样本构造两个关键点切入：在保留互补时频掩码视图全局对比的同时，用动量教师的全视图特征为被掩码块提供连续潜变量目标，并严格跨录音在相同二维坐标处抽取负样本，再对同频带相邻时刻施加防抄近路的弱监督。**核心 idea：将录音级互补视图对比与跨录音同坐标的掩码潜变量判别（MLD）及掩码感知时序邻域监督联合优化，从而在单一 ViT 编码器中同时学到全局声景一致性与高判别力的局部时频表征。**

## 方法详解

### 整体框架
AudioFM 采用“共享学生编码器 + EMA 全视图教师编码器”的双分支联合自监督框架。对批内每条音频独立施加两次波形增强并转为 $128 \times 1024$ 的 log-Mel 频谱图，切分为不重叠的 $16 \times 16$ 二维时频块网格后，对两个视图分别施加互补的时域掩码和频域掩码。共享的 ViT-Base 学生编码器仅编码可见块与分类 token，输出后拆分为两条并行通路：全局分支做跨视图的录音级对比，局部分支通过轻量化 2D Transformer 预测器重建被掩码位置的潜变量，并与 EMA 教师在未掩码完整频谱图上提取的对应目标进行跨录音判别。预训练结束后仅保留学生编码器迁移至下游任务，预测器、投影头与教师网络全部丢弃。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始音频<br/>两次独立波形增强 + Log-Mel 切块"] --> B["互补时频结构化掩码<br/>视图1掩60%时间片 / 视图2掩40%频带"]
    A --> T["EMA 教师编码器（停止梯度）<br/>编码完整未掩码频谱图"]
    B --> S["共享 ViT-Base 学生编码器<br/>仅处理可见块 + CLS"]
    S --> G["互补时频结构化掩码与双视图全局对比<br/>全局投影 + 对称 NT-Xent 损失"]
    S --> L1["跨录音同坐标的掩码潜变量判别（MLD）<br/>回填掩码块 → 2D 预测器 → 跨录音同坐标 InfoNCE"]
    T --> L1
    L1 --> L2["掩码感知的时序邻域监督<br/>仅保留同被掩码的相邻时间偏移并重归一化加权"]
    G --> J["联合目标函数优化学生<br/>EMA 动量更新教师"]
    L2 --> J
    J --> O["下游迁移：仅保留学生编码器"]
```

### 关键设计

**1. 互补时频结构化掩码与双视图全局对比：建立对局部缺失鲁棒的录音级语义对齐**

为了在不依赖人工标签的情况下捕获整段录音的宏观声景，AudioFM 沿用互补结构化掩码构造正样本对：视图 1 在全部频带上随机遮蔽 60% 的时间片，视图 2 在全部时间步上随机遮蔽 40% 的频带。两个视图分别经学生编码器编码后，将池化特征送入共享的全局投影头并做 $\ell_2$ 归一化，得到 128 维录音级嵌入。

全局损失采用对称 NT-Xent 目标（温度 $\tau_g = 0.1$）：以同一录音的互补掩码视图互为正样本，批内其余录音的两个视图均作为负样本。由于一个视图缺失大段时序而另一个视图缺失大片频带，编码器必须学会从残缺的时域或频域线索中还原整段录音的共同语义，为下游场景级分类提供稳健的全局表征。

**2. 跨录音同坐标的掩码潜变量判别（MLD）：避免录音内假负样本的局部时频监督**

仅有全局对比无法显式约束单个时频块的局部表征；而若像 SSAST 或 SPIRAL 那样把同一录音的其他位置当负样本，持续背景音或重复发声会被错误推开。为此，AudioFM 引入掩码潜变量判别（MLD）：局部分支去掉分类 token，将学生编码后的可见块放回原始 $T \times F$ 网格坐标，在被掩码位置填入共享的可学习 mask token，随后送入一个 4 层 Pre-LN 的 2D Transformer 预测器（瓶颈维度 $D_{\mathrm{pred}}=384$，6 个注意力头，叠加轴分离的 2D 正余弦位置编码及视图专属掩码分支嵌入），再经两层带 LayerNorm 的 MLP 局部投影头（$768 \to 512 \to 128$）与 $\ell_2$ 归一化，输出被掩码位置的预测嵌入 $\mathbf{p}_{i,t,f}^{v}$。

教师编码器与教师局部投影头作为学生对应模块的指数移动平均（EMA，动量从 0.990 升至 0.9995），直接读取未掩码的完整频谱图并停止梯度，生成同坐标全视图目标 $\mathbf{q}_{i,t,f}^{v}$。对每个被掩码坐标 $(t,f)$，单位置跨录音对比损失定义为：

$$\ell_{i}^{v}(\mathbf{p}_{i,t,f}^{v};(t,f)) = -\log \frac{\exp\!\left((\mathbf{p}_{i,t,f}^{v})^{\top}\mathbf{q}_{i,t,f}^{v}/\tau_{p}\right)}{\sum_{j=1}^{B}\exp\!\left((\mathbf{p}_{i,t,f}^{v})^{\top}\mathbf{q}_{j,t,f}^{v}/\tau_{p}\right)}$$

其中局部温度 $\tau_p = 0.2$，分母仅在同批次其他录音 $j \neq i$ 的**相同网格坐标** $(t,f)$ 上收集负样本，彻底排除了录音内部的其他位置。不同录音在相同坐标处并无事件语义对齐，既能提供高难度的判别压力，又不会破坏同一录音内部的声学一致性。

**3. 掩码感知的时序邻域监督：在不引入复制捷径的前提下增强局部时序连贯性**

真实声音事件通常横跨多个连续时间块（在本文配置下每个时间块约 160 ms），仅监督单个中心块忽略了相邻时刻的连续性。AudioFM 在固定频率坐标 $f$ 的条件下，将目标扩展至时间半径 $K$ 的邻域窗口 $\mathcal{T}=\{-K,\dots,0,\dots,K\}$，对中心目标赋予主权重、对相邻偏移赋予较小的先验权重（默认 $K=1$，即 $\pm 160\text{ ms}$，先验权重为 $(0.1, 0.8, 0.1)$）。

然而，如果某个相邻位置 $(t+\delta, f)$ 在学生视图中恰好是可见的，2D 预测器就会直接“抄写”该可见邻居的观测特征，从而架空上下文推理。为此，作者设计了**掩码感知的邻居筛选规则**：只有当相邻位置落在网格内且在学生视图中**同样被掩码**时，才被纳入有效偏移集合 $\mathcal{V}_{i,t,f}^{v} = \{\delta \in \mathcal{T} : (t+\delta, f) \in \mathcal{M}_{i}^{v}\}$。具体来说，在频域掩码视图中，同一频带整条时间轴都被遮蔽，所有未越界的时间邻居均有效；而在时域掩码视图中，可见的时间邻居会被自动剔除。随后将有效偏移的先验权重重新归一化为 $\tilde{w}_{i,t,f,\delta}^{v}$（例如仅一侧邻居有效时中心与邻居权重为 $8/9$ 与 $1/9$），加权聚合各偏移处的跨录音 InfoNCE 损失：

$$\ell_{i,t,f}^{v} = \sum_{\delta \in \mathcal{V}_{i,t,f}^{v}} \tilde{w}_{i,t,f,\delta}^{v}\,\ell_{i}^{v}(\mathbf{p}_{i,t,f}^{v};(t+\delta,f))$$

该设计既防止了特征复制捷径，又将局部时序平滑先验自然融入判别目标中，对帧级声音事件定位尤为关键。

### 损失函数 / 训练策略
总预训练目标为全局对比损失与局部 MLD 损失的加权和：

$$\mathcal{L} = \mathcal{L}_{\mathrm{global}} + \lambda_{\mathrm{local}}\mathcal{L}_{\mathrm{MLD}}$$

其中默认 $\lambda_{\mathrm{local}} = 1.0$，$\mathcal{L}_{\mathrm{MLD}}$ 先在每个视图内对所有被掩码块取平均，再对两个视图等权平均。模型在无标签 AudioSet 子集（受 YouTube 视频失效影响，实际可用约 168 万条、约 4,665 小时音频，比多数基线常用的 191–200 万条少约 13%）上预训练，输入重采样至 16 kHz 单声道并截取 10.24 秒窗口。骨干采用 ViT-Base/16（预训练总参 94M，下游编码器 86M），在 Cloud TPU v4-128（64 芯片）上以 6,144 大批大小训练 125,000 步，使用 AdamW（权重衰减 0.05，峰值学习率 $6\times 10^{-4}$，2,500 步线性预热后半周期余弦衰减至 $10^{-6}$，梯度裁剪 1.0）。

## 实验关键数据

### 主实验

**1. 标准音频与语音基准全量微调对比（Table 2）**

AS-20K、AS-2M、FSD50K 指标为 mAP（%），ESC-50 与 Speech Commands V1/V2（SPC-1/2）为准确率（%）；AS-2M 给出“原论文报告 / 同评测子集重评”两项指标。

| 模型 | 预训练数据 | AS-20K | AS-2M（报告/重评） | FSD50K | ESC-50 | SPC-2 | SPC-1 |
|------|-----------|--------|-------------------|--------|--------|-------|-------|
| BEATs_iter3 | AS (~2M) | 38.0 | 48.0 / 46.7 | 57.6 | 95.6 | 98.3 | 97.7 |
| AudioMAE | AS (~2M) | 35.5 | 47.3 / 46.5 | 57.3 | 94.1 | 98.3 | 96.9 |
| EAT | AS (~2M) | 40.5 | 48.6 / 48.8 | 67.5 | 95.9 | 98.3 | - |
| SSLAM | AS (~2M) | 39.3 | 50.2 / 50.0 | 66.6 | 96.2 | 98.1 | 98.8 |
| BAT | AS (~2M) | 40.3 | 48.9 / - | 68.0 | 96.0 | 98.2 | 98.8 |
| AudioMosaic | AS (~2M) | 41.8 | 50.2 / 49.2 | 70.5 | 97.5 | 98.4 | 99.0 |
| **AudioFM（本文）** | **AS\* (1.68M)** | **42.3** | **50.2** | **71.4** | **98.2** | **98.5** | **99.1** |

**2. 四大声学领域 12 项任务冻结编码器线性探测（Table 3，三随机种子均值，%）**

在严格无归一化线性探测（Bare）下，AudioFM 在 12 项任务中有 10 项取得第一或并列第一；下表列出核心对比（展示 AudioFM 与强基线 BAT、AudioMosaic、AudioMAE）：

| 领域 | 数据集 | 指标 | AudioMAE (Bare/LN) | BAT (Bare/LN) | AudioMosaic (Bare/LN) | AudioFM (Bare/LN) |
|------|--------|------|-------------------|---------------|----------------------|-------------------|
| 通用音频 | AudioSet-20K | mAP | 13.9 / 11.9 | 18.1 / 28.5 | 28.7 / 33.4 | **31.2 / 35.0** |
| 通用音频 | FSD50K | mAP | 32.7 / 33.8 | 53.9 / 53.3 | 53.7 / 55.4 | **55.3 / 58.6** |
| 通用音频 | ESC-50 | Acc | 77.5 / 77.0 | 92.7 / 92.4 | 93.2 / 93.8 | **94.5 / 94.7** |
| 生物声学 | BEANS-Watkins | Acc | 81.9 / 70.7 | 57.1 / 82.2 | 88.9 / **89.3** | **89.1** / 85.9 |
| 生物声学 | BEANS-Dogs | Acc | 86.1 / 74.6 | 59.5 / 82.5 | **88.7** / 85.1 | 85.9 / 83.5 |
| 生物声学 | BirdSet-HSN | mAP | 12.4 / 9.6 | 5.0 / 9.4 | **13.1** / 11.8 | 11.7 / **11.9** |
| 医学声学 | PSG-Audio (Binary) | Bal. Acc | 71.8 / 69.7 | 75.1 / 77.5 | 77.2 / 75.6 | **79.1 / 78.1** |
| 医学声学 | PSG-Audio (Subtype) | Macro-F1 | 30.4 / 26.4 | 26.7 / 35.5 | 34.7 / 31.4 | **37.9 / 33.1** |
| 医学声学 | CirCor Murmur | Macro-F1 | 68.0 / 68.1 | 52.2 / 65.8 | 66.7 / 62.0 | **72.7 / 68.9** |
| 语音情感 | CREMA-D | Macro-F1 | 64.6 / 56.7 | 52.1 / **69.8** | 68.2 / 63.6 | **68.7** / 64.9 |
| 语音情感 | RAVDESS | Macro-F1 | 57.5 / 47.0 | 40.5 / **62.2** | 53.5 / 53.8 | **58.9** / 56.8 |
| 语音情感 | TESS | Macro-F1 | 99.0 / 91.2 | 84.1 / 99.1 | **99.8 / 99.5** | **99.8 / 99.5** |

此外，在 **AudioSet Strong** 冻结编码器帧级声音事件检测（SED）中，AudioFM 在 frame mAP、PSDS1 与 PSDS2 三项指标上均超过全部基线；在 **RealDESED** 跨数据集零样本事件标注上取得 **79.9% mAP** 排名第一；在跨语料（CREMA-D $\to$ RAVDESS/TESS）与跨说话人（TESS 青年/老年女性互迁）零样本情感迁移中取得 3 项第一、1 项第二。

### 消融实验
论文在图 4 与图 6 中通过 AS-20K 探测/微调和 AudioSet Strong 帧级检测系统验证了各关键设计（原文以曲线/柱状图呈现趋势，未单独列出全部精确数值）：

| 消融维度 | 对比配置 | 核心结果与结论 |
|----------|----------|----------------|
| 局部损失权重 $\lambda_{\mathrm{local}}$ | $0$（仅全局）vs 正权重（最优 $1.0$） | 所有正权重在 AS-20K 线性探测上均稳定优于纯全局对比，$\lambda_{\mathrm{local}}=1.0$ 表现最佳 |
| 时序邻域半径 $K$ | $K=0$（仅中心）vs $K=1$（默认）vs $K=2$ | $K=1$（$\pm 160\text{ ms}$，权重 $0.1/0.8/0.1$）在 AS-20K 分类与 AS-Strong 的 frame mAP/PSDS1/PSDS2 上均优于 $K=0$；扩大到 $K=2$ 后因远处偏移稀释主目标而性能回落 |
| 结构化掩码比例 $(r_t, r_f)$ | 围绕默认 $(0.60, 0.40)$ 单轴调节 | 提高时域掩码率 $r_t$ 性能几乎持平，降低 $r_t$ 则掉点；频域掩码率 $r_f$ 偏离 $0.40$（无论调高或调低）均导致掉点，过高时退化更明显 |
| 模型与数据扩展 | ViT-Small / Base / Large；1%–100% 预训练数据 | 在 AS-20K 微调上随编码器容量和数据量（横跨两个数量级）呈一致单调提升，验证了该联合目标的良好扩展性 |

### 关键发现
- **裸特征可分性显著占优**：在去掉下游 LayerNorm 的 Strict Bare Probing 下，EAT、SSLAM 等回归式模型在 AS-20K 上近乎失效（mAP 仅 0.9–1.1%），而 AudioFM 的裸特征直接取得 31.2% mAP，并在医学声学（PSG-Audio Subtype +3.2%、CirCor Murmur +4.7% Macro-F1）上大幅领先，说明对比式局部判别让特征尺度更规整、线性可分性更强。
- **医学声学的高效跨域迁移**：仅在通用音频 AudioSet 上预训练的 AudioFM，其冻结特征在睡眠呼吸暂停分型与儿科心音杂音检测中展现出清晰的类别结构（t-SNE 可视化中四类呼吸暂停亚型中心排列比 AudioMosaic 更分明），其中 CirCor 采用 4 kHz 原生采样直接送入 16 kHz 前端（$4\times$ 频移）将 20–600 Hz 心音能量映射到高分辨率 Mel 频带，是一个非常实用的工程技巧。
- **生物声学上仍有细分差异**：在 BEANS-Dogs 个体识别和 BirdSet-HSN 裸探测上，AudioFM 略低于纯全局对比的 AudioMosaic，表明对于强依赖声纹或极短高频鸟鸣的任务，全局与局部监督的权重配比仍有针对性优化空间。

## 亮点与洞察
- **跨录音同坐标负样本构造直击音频局部对比的根本痛点**：传统局部对比在同段音频内采负样本，天然与背景持续性、事件重复性冲突；AudioFM 改用批内其他录音在相同 $(t,f)$ 坐标的全视图教师目标作为负样本，既避免了录音内假负样本，又借助大 batch（6,144）提供了丰富且无语义重叠的负样本库。
- **掩码感知的时序邻域筛选巧妙堵住了预测器捷径**：在频域掩码视图中天然保留同频带全部时间邻居，而在时域掩码视图中自动屏蔽可见邻居并重归一化权重，这种与掩码形态严格耦合的动态加权机制，非常容易迁移到视频、生理时间序列（EEG/ECG）或雷达频谱等二维时空掩码预训练任务中。
- **评测维度扎实，真正把“通用性”落到了实处**：相比只刷 AudioSet/ESC-50 全量微调的同类工作，本文在统一的冻结线性探测流水线下横向覆盖 4 大领域 12 项任务，并补充帧级 SED、跨语料/跨说话人零样本迁移与规模扩展曲线，为社区提供了高参考价值的公平基准。

## 局限与展望
- **预训练语料与声道形态受限**：作者明确指出，当前预训练与扩展分析仅限于单声道 AudioSet 子集和有限的模型规模，尚未扩展到更大、更异构的音频语料库（如语音、音乐、临床专有库混合），也未保留多声道空间声学线索。
- **极端信道畸变与设备漂移未充分验证**：尽管评测了跨语料库与跨说话人迁移，但对强背景噪声、低码率压缩或不同麦克风/听诊器设备间的受控域偏移鲁棒性仍有待系统检验。
- **消融数值呈现偏粗且算力门槛高**：关键消融（图 4、图 6）仅给出图形趋势而缺少完整数值表，且默认预训练依赖 64 颗 Cloud TPU v4 与 6,144 大批大小，中小算力条件下跨录音同坐标负样本数量缩减后的性能退化情况尚未讨论，后续可结合队列/记忆库机制降低对超大 batch 的依赖。

## 相关工作与启发
- **vs AudioMosaic (Huang et al., 2026)**：AudioMosaic 仅在互补时频掩码视图间做录音级全局对比，缺乏局部块监督；AudioFM 在其双视图全局对比基础上叠加了跨录音同坐标 MLD 与掩码感知时序邻域监督，虽预训练数据少约 13%，但在 FSD50K（+0.9 mAP）、AS-2M 重评（+1.0 mAP）、医学声学探测及帧级 SED 上全面胜出。
- **vs EAT / SSLAM (Chen et al., 2024; Alex et al., 2025)**：EAT 与 SSLAM 同样采用全局+局部联合监督，但局部采用连续潜变量回归（MSE）而非对比判别；AudioFM 证明在冻结裸特征探测（Bare Probing）下回归式方法特征尺度极易失衡（AS-20K 仅 ~1% mAP，需加 LayerNorm 才恢复），而判别式 MLD 能学到开箱即用的高可分性表征。
- **vs SSAST / SPIRAL / ConMIM**：这批掩码对比方法从同一段录音或同一张图像的其他位置抽取负样本，容易引入声学相似区域的假负样本；AudioFM 改为跨录音同坐标采样，并引入掩码感知的时序邻域弱正监督，更贴合音频信号在时间轴上连续且背景平稳的物理特性。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将互补视图全局对比与跨录音同坐标 MLD、掩码感知时序邻域监督有机结合，问题切入精准且机制简洁有效。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 大声学领域 12 项冻结线性探测、6 项标准全量微调、帧级 SED、零样本跨域迁移及模型/数据扩展曲线，评测极其扎实。
- 写作质量: ⭐⭐⭐⭐☆ 结构清晰、动机自然、附录评测协议与复现细节详尽，仅消融部分未附完整数值表略显遗憾。
- 价值: ⭐⭐⭐⭐⭐ 为通用音频基础模型提供了兼顾全局语义与局部定位的强预训练范式，尤其在医学声学与帧级事件检测上展示了极高的实用迁移价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling](gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language.md)
- [\[CVPR 2026\] Unlocking Strong Supervision: A Data-Centric Study of General-Purpose Audio Pre-Training Methods](../../CVPR2026/audio_speech/unlocking_strong_supervision_a_data-centric_study_of_general-purpose_audio_pre-t.md)
- [\[ACL 2026\] Privacy-preserving Prosody Representation Learning](../../ACL2026/audio_speech/privacy-preserving_prosody_representation_learning.md)
- [\[CVPR 2026\] SAVE: Speech-Aware Video Representation Learning for Video-Text Retrieval](../../CVPR2026/audio_speech/save_speech-aware_video_representation_learning_for_video-text_retrieval.md)
- [\[ICLR 2026\] Physics-Informed Audio-Geometry-Grid Representation Learning for Universal Sound Source Localization](../../ICLR2026/audio_speech/physics-informed_audio-geometry-grid_representation_learning_for_universal_sound.md)

</div>

<!-- RELATED:END -->
