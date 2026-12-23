---
title: >-
  [论文解读] VTrajEmbed: Aligning Text with Video Object Trajectories via Spatiotemporal Embeddings
description: >-
  [ICLR 2027][视频理解][视频目标轨迹嵌入] 本文提出以视频目标轨迹为基本对齐单元的多模态嵌入模型 VTrajEmbed，通过 Slow-Fast 双分支时空编码器与基于人工验证关系掩码的双向对比学习，在自建基准 Text2Traj-Bench 上将文本到轨迹和轨迹到文本检索的 R@1 分别较 Qwen3-VL-Embedding-8B 提升 15.48 和 18.05 个百分点，并可迁移至 5 个全局视频检索数据集取得 49.48% 的平均 R@1。
tags:
  - "ICLR 2027"
  - "视频理解"
  - "视频目标轨迹嵌入"
  - "跨模态检索"
  - "Slow-Fast 编码"
  - "掩码引导对比学习"
  - "细粒度视频定位"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_understanding/vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_understanding/vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VTrajEmbed: Aligning Text with Video Object Trajectories via Spatiotemporal Embeddings

**会议**: ICLR 2027  
**arXiv**: [2610.22842](https://arxiv.org/abs/2610.22842)  
**OpenReview**: [https://openreview.net/forum?id=7kbo1DjUvJ](https://openreview.net/forum?id=7kbo1DjUvJ)  
**领域**: 视频理解  
**关键词**: 视频目标轨迹嵌入, 跨模态检索, Slow-Fast 编码, 掩码引导对比学习, 细粒度视频定位  
**网页版**: [https://papernotes.org/ICLR2027/video_understanding/vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/](https://papernotes.org/ICLR2027/video_understanding/vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/)  

## 一句话总结
本文提出以视频目标轨迹为基本对齐单元的多模态嵌入模型 VTrajEmbed，通过 Slow-Fast 双分支时空编码器与基于人工验证关系掩码的双向对比学习，在自建基准 Text2Traj-Bench 上将文本到轨迹和轨迹到文本检索的 R@1 分别较 Qwen3-VL-Embedding-8B 提升 15.48 和 18.05 个百分点，并可迁移至 5 个全局视频检索数据集取得 49.48% 的平均 R@1。

## 研究背景与动机
以 CLIP、SigLIP 以及 LanguageBind、InternVideo2、Qwen3-VL-Embedding 为代表的多模态嵌入模型，已经在图文与视频-文本全局检索中取得了显著进展。然而，这类通用视频嵌入模型默认将整段视频压缩为一个单一的全局语义向量，把画面中多个目标及其时空运动动态混杂在一起。当应用场景从“这段视频是否匹配这句话”转向自动驾驶、机器人操作和内容审核中的“场景里哪一个具体目标对应这段描述”时，全局表示的粒度瓶颈便暴露无遗。静态图像领域已有 FG-CLIP、ObjEmbed 等工作通过区域标注或目标级分解实现图像区域与文本的对齐，但它们无法处理视频中的跨帧外观变化、几何运动与时序上下文；而传统的时空视频定位（STVG）方法虽然引入了时空监督，却直接回归时空管（tube）边界，无法产出可复用的共享文本-轨迹嵌入空间来支持双向检索。

这一痛点背后的核心矛盾在于两方面。在表征侧，区分同一视频中外观相近但动作或交互不同的多个目标，既需要高时间密度的观测来刻画连续位移与姿态变化，又需要高空间分辨率的整帧上下文来捕捉周围环境与交互对象，但对所有帧都做高分辨率编码计算开销过高。在训练侧，视频目标级检索天然存在“多对多”与“未验证”关系：同一段描述可能对应同一目标的多个增强或跟踪轨迹，跨视频的不同目标也可能满足同一描述，简单把批内非对角线样本全部当负样本会引入大量假负样本，而缺乏人工核验的细粒度基准也使模型评测长期受制于候选框生成质量与排序能力纠缠在一起。

基于上述观察，本文将候选轨迹生成与语义排序解耦，把单个目标的完整轨迹作为嵌入对齐的基本单元。**核心 idea：用低分辨率密集 Fast 分支捕捉目标外观与几何运动、用语义剪枝后的高分辨率稀疏 Slow 分支补充以目标为条件的场景上下文，再结合由人工核验关系掩码驱动的组内+批级双向对比学习，把视频目标轨迹与文本映射到统一语义空间中。**

## 方法详解

### 整体框架
VTrajEmbed 采用“候选生成 + 嵌入排序”的两阶段检索流水线。在部署场景下，给定视频与自然语言查询，先由冻结的轻量查询解析器（Qwen3-0.6B）抽取出目标的外观实体提示（保留衣着、颜色等外观属性，剔除动作与交互描述），再驱动冻结的 SAM 3 分割跟踪器生成候选轨迹池；在 Text2Traj-Bench 的受控评测中，则改用固定类别提示提前生成并冻结的查询无关候选池，以剥离候选召回差异、专注衡量表示与排序能力。随后，每条候选轨迹独立送入 Slow-Fast 双分支编码器，融合有序的局部时空证据与稀疏的高分辨率场景上下文，输入共享语言模型骨干（Qwen3-VL-4B-Instruct 的语言部分）并通过专用视觉读出词元得到单位归一化的轨迹嵌入；文本查询则经同一语言骨干的独立纯文本前向过程得到文本嵌入，两端完全隔离，最终以带可学习对数温度缩放的余弦相似度完成检索排序。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["输入视频 + 文本查询"] --> PROP["候选轨迹生成<br/>冻结 Qwen3-0.6B 解析 + SAM 3 跟踪"]
    IN --> TXT["独立文本前向<br/>共享语言骨干 + 文本读出"]
    subgraph SF["Slow-Fast 轨迹编码"]
        direction TB
        FAST["Fast 分支<br/>低分密集采样 + ROI 外观 + 几何运动 + 分块重采样"]
        SLOW["Slow 分支<br/>语义剪枝高分稀疏帧 + 目标条件交叉注意力"]
        FUSE["门控残差融合<br/>注入场景上下文至各有效时间块"]
        FAST --> FUSE
        SLOW --> FUSE
    end
    PROP --> FAST
    PROP --> SLOW
    FUSE --> VLM["共享语言骨干聚合<br/>LoRA 适配 + 视觉读出"]
    VLM --> SIM["跨模态相似度检索<br/>与掩码引导对比学习"]
    TXT --> SIM
```

### 关键设计

**1. Slow-Fast 轨迹编码：用分辨率与采样密度分工同时兼顾高频运动与高分场景上下文**

为了在可控视觉编码预算下同时保留目标的细粒度时序运动和周围环境语义，编码器共享同一个冻结的 SigLIP2-Large 视觉塔（来自 Qwen3-VL-4B-Instruct），但在不同像素预算下运行 Fast 与 Slow 两条互补分支。Fast 分支面向高频运动与外观演变，从按时间戳排序的有效观测中均匀采样最多 32 帧，在低像素预算（$P_f = 65{,}536$）下编码整帧，提取第 12、18、24 层的空间特征，经冻结的 ObjEmbed-4B 多尺度 $7\times 7$ ROI Align 与投影器得到 2560 维目标外观特征。为了显式暴露框体运动而非仅靠外观猜测，Fast 分支进一步构造 8 维几何运动向量（归一化框中心、宽高、面积、相邻采样观测间的欧氏位移、对数面积变化比以及归一化原始时间戳），经可训练的几何 MLP 叠加到外观特征上，再按每 4 帧为一个连续时间块（最多 $K_{\max}=8$ 块），由共享的单潜变量注意力重采样器池化为有序块特征序列。

Slow 分支面向需要高空间细节的场景上下文与交互背景。它先从 Fast 观测中均匀预选最多 1–4 帧，利用冻结的辅助图像编码器计算单位归一化语义嵌入并按时间顺序扫描：保留首帧，后续帧只要与某个已保留代表帧的余弦相似度达到阈值 $\tau$ 就直接丢弃且不补帧，仅对保留下的 $m_s \le n_s$ 帧以高像素预算（$P_s = 200{,}704$）提取全帧视觉词元库。在每个保留时刻，由对应时刻的 Fast 外观特征作为查询、高分全帧词元库作为键值执行多头交叉注意力，再经 Slow 注意力重采样器聚合成单一上下文向量 $c$，通过初始化为零的可学习标量门控 $\alpha$ 以残差形式注入每个有效 Fast 时间块：

$$u_t = \operatorname{MHA}(W_q a_t, X_t^s, X_t^s), \qquad c = \operatorname{Resample}_s(\{u_t : t \in S\}), \qquad z_i = \operatorname{LN}(f_i + \alpha W_s c)$$

这里 $\alpha$ 零初始化保证训练起步时退化为纯 Fast 表示，避免未对齐的高分上下文在早期破坏时序特征；同时作者在引理 1 中给出了语义剪枝的理论扰动上界，显式刻画了预选误差、语义覆盖半径 $\sqrt{2(1-\tau)}$ 引起的特征替换误差以及去重后注意力重数变化项 $\varepsilon_{\mathrm{mult}}$，证明只要稠密参考的余弦间隔足够大，稀疏剪枝就能保持 Top-1 排序不变。最终，有效块特征写入语言骨干的轨迹步槽位并在 `<action_visual_readout>` 读取视觉嵌入，而文本查询经独立提示在 `<action_text_readout>` 读取文本嵌入，使轨迹嵌入可离线缓存复用。

**2. 掩码引导对比学习：在多正例与未核验关系并存时消除假负样本并联合优化局部与双向检索**

在目标级视频训练中，同一视频内的其他轨迹未必都与查询冲突，跨视频的轨迹更可能与当前查询语义匹配，直接采用标准批内 InfoNCE 会把潜在正例和不确定对强行推远。为此，VTrajEmbed 构建以查询为中心的训练组（每组 4 条轨迹记录：1 条干净真值、0–1 条加噪真值、1–2 条经身份核验且满足覆盖率 $C_{0.5}\ge 0.8$ 的原始跟踪正例，以及 1 条经确认的视频内负例），并在批级引入三值关系掩码 $M_{bp} \in \{1, 0, \bot\}$，分别表示已确认匹配、已确认不匹配和未核验关系。

训练目标联合优化视频内组判别损失 $L_{\mathrm{group}}$ 与批级掩码双向检索损失 $L_{\mathrm{bi}} = (L_{t\to v} + L_{v\to t})/2$。在组内损失中，分子汇总该查询组全部正例的指数得分，分母包含组内全部正例与已确认负例；在批级双向损失中，文本到轨迹行损失 $L_{t\to v}$ 与轨迹到文本列损失 $L_{v\to t}$ 均只把 $M_{bp}=1$ 的全部跨组已确认匹配放入分子和分母，把 $M_{bp}=0$ 的已确认不匹配放入分母，而将所有 $M_{bp}=\bot$ 的未核验对完全排除出计算：

$$L_{t\to v} = -\frac{1}{|\mathcal{B}|}\sum_{b\in\mathcal{B}}\log\frac{\sum_{p\in\mathcal{J}_b^+}\exp(s_{bp})}{\sum_{p\in\mathcal{J}_b}\exp(s_{bp})}, \qquad L = \lambda_g L_{\mathrm{group}} + \lambda_{\mathrm{bi}} L_{\mathrm{bi}}$$

其中 $\mathcal{J}_b^+=\{p:M_{bp}=1\}$，$\mathcal{J}_b=\{p:M_{bp}\neq\bot\}$，$L_{v\to t}$ 按列对称定义。引理 2 进一步证明，该多正例联合目标能够直接以确定性上界控制局部组、文本到轨迹行、轨迹到文本列三类比较的保守 Top-1 排序错误率加权和，且无需假设各比较对互不重叠。

**3. Text2Traj-Bench：模型辅助构建、人工逐条核验的受控轨迹检索基准**

为解决既有视频数据缺少轨迹级双向关系标注以及评测与候选质量混杂的问题，作者基于 HC-STVG、Kinetics-700、MammAlps 等来源视频构建了 Text2Traj-Bench，按“轨迹策展 → 核验描述 → 关系构建”三阶段执行，且先划分 train/dev/test 再分别构建以防止同源片段泄漏。轨迹策展阶段使用固定类别提示的冻结 SAM 3 生成查询无关候选池，由 3 名标注员独立投票（至少 2 票）筛选可用轨迹并仅合并确认冗余的重复轨迹，保留非冗余碎片与未决身份对，随后永久冻结候选池。

描述与查询阶段先让 VLM 基于有序裁剪图和带目标框的整帧上下文输出结构化外观与动作事实，经 3 人核验（最终版至少 2 票通过）形成人工批准事实库 $D_r^H$，再由 LLM 仅依据 $D_r^H$ 生成自然语言查询，避免幻觉谓词。关系构建阶段则对视频内每条候选轨迹做人工全矩阵核验，仅当查询在冻结池中唯一匹配目标轨迹且与其余所有候选确认不匹配时才准入基准；跨视频方向则结合分层挖掘（易负、难负、潜在匹配）与 LLM 预标注，对训练集中的潜在匹配与难负例做逐对人工核验、未核验对标为 $\bot$，而对开发集和测试集的轨迹到文本与目标中心视频检索评测库则逐条确认二值标签，确保评测阶段无未核验样本混入。

### 损失函数 / 训练策略
训练期间冻结视觉编码器（Qwen3-VL-4B-Instruct 的 SigLIP2-Large 视觉塔）、目标 ROI 投影器（ObjEmbed-4B）以及语言骨干原始权重与输出头，仅微调轻量时空模块（几何 MLP、Fast/Slow 重采样器、Slow 交叉注意力与门控、输入/输出投影、槽位与读出词元增量、对数温度尺度）以及插入在语言骨干最后 8 层查询与值投影上的 LoRA 适配器（秩 $r=8$，缩放系数 16，dropout 0.05）。损失权重设为 $\lambda_g=0.1$、$\lambda_{\mathrm{bi}}=1.0$，初始温度为 $0.05$（$\ell=\log 20$）。使用 fused AdamW 优化器，初始学习率 $5\times 10^{-5}$、线性衰减至 0、无 warmup、零权重衰减，在 8 张 A800 80GB GPU 上以有效批大小 32 训练 3 个 epoch。加噪真值增强默认开启，先移除约 10%–20% 的连续观测片段再以 0.1 概率随机丢帧，同时对保留框中心施加 $\pm 5\%$ 宽高偏移、对宽高施加 $[0.9, 1.1]$ 随机缩放。

## 实验关键数据

### 主实验
在 Text2Traj-Bench 的三项受控评测中，T2Traj（文本到轨迹）与 Traj2T（轨迹到文本）所有模型共享同一固定候选池，无原生目标输入的基线通过将目标框叠加到视频帧上独立编码每条轨迹；OCVR（目标中心视频检索）中常规基线使用整段视频全局嵌入，VTrajEmbed 则取视频内所有候选轨迹的最大文本-轨迹相似度 $S(e,V)=\max_{r\in\mathcal{R}_{\mathrm{bench}}(V)}s(e,r)$。

| 模型 | T2Traj R@1 | T2Traj R@3 | T2Traj mAP | Traj2T R@1 | Traj2T R@3 | Traj2T mAP | OCVR R@1 | OCVR R@3 | OCVR mAP |
|------|-----------|-----------|-----------|-----------|-----------|-----------|---------|---------|---------|
| Jina-v4 | 26.31 | 77.72 | 53.52 | 43.89 | 67.68 | 59.62 | 47.91 | 73.39 | 63.44 |
| BGE-VL | 60.66 | 92.73 | 76.79 | 39.56 | 57.31 | 53.93 | 60.85 | 84.08 | 73.88 |
| WeMM-4B | 46.61 | 87.20 | 67.59 | 21.46 | 38.83 | 37.20 | 44.13 | 62.38 | 57.41 |
| WeMM-9B | 46.76 | 86.81 | 67.56 | 18.09 | 33.92 | 33.52 | 45.26 | 62.86 | 58.36 |
| Qwen3E-2B | 44.79 | 86.56 | 66.01 | 43.66 | 57.54 | 51.53 | 65.86 | 84.58 | 76.35 |
| Qwen3E-8B | 54.19 | 89.57 | 72.24 | 48.29 | 61.54 | 55.21 | **69.65** | 87.32 | 79.28 |
| **VTrajEmbed-5B** | **69.67** | **98.51** | **83.72** | **66.34** | **94.65** | **80.27** | 68.04 | **95.21** | **81.43** |

为检验轨迹表示向传统全局视频-文本检索的迁移能力，作者在 5 个标准数据集的训练集上利用每段视频的多条轨迹嵌入做任务适配并在测试集评测 R@1（%）：

| 方法 | Breakfast | HMDB51 | UCF101 | MSVD | MSR-VTT | Avg. R@1 |
|------|-----------|--------|--------|------|---------|----------|
| WeMM-4B | 28.14 | **77.07** | **96.01** | 56.26 | **47.87** | **61.07** |
| WeMM-9B | 27.99 | 76.68 | 95.49 | **56.52** | 47.08 | 60.75 |
| Qwen3E-2B | 22.86 | 73.02 | 90.88 | 3.09 | 10.86 | 40.14 |
| Qwen3E-8B | 22.85 | 76.26 | 94.97 | 5.89 | 14.33 | 42.86 |
| **VTrajEmbed-5B** | **44.84** | 75.12 | 94.55 | 19.64 | 13.26 | 49.48 |

### 消融实验
在 T2Traj 任务上对 Slow-Fast 双分支架构、Fast 采样密度以及两项对比损失的消融结果如下（括号内为相对完整模型的百分点降幅）：

| 配置 | R@1 (%) | R@3 (%) | mAP (%) | 说明 |
|------|---------|---------|---------|------|
| Full model | **69.67** | **98.51** | **83.72** | 完整模型 |
| w/o Slow branch | 64.58 (-5.09) | 95.49 (-3.02) | 79.86 (-3.86) | 去掉高分稀疏场景上下文 |
| w/o Fast branch | 41.08 (-28.59) | 87.01 (-11.50) | 64.94 (-18.78) | 去掉低分密集运动与几何观测，掉点最大 |
| Fast observations: 32 -> 16 | 64.31 (-5.36) | 95.05 (-3.46) | 79.81 (-3.91) | 采样帧数减半削弱细粒度区分 |
| w/o $L_{\mathrm{bi}}$ (group only) | 49.29 (-20.38) | 93.55 (-4.96) | 71.10 (-12.62) | 仅保留视频内组判别，R@3 尚可但 R@1 大幅下滑 |
| w/o $L_{\mathrm{group}}$ (bidirectional only) | 48.06 (-21.61) | 81.45 (-17.06) | 66.27 (-17.45) | 仅保留批级双向损失，视频内细粒度排错能力明显变弱 |

### 关键发现
- **Fast 分支是轨迹表征的支柱，Slow 分支提供关键增量**：去掉 Fast 分支导致 T2Traj R@1 暴跌 28.59 个百分点（69.67% → 41.08%），说明有序目标外观、框体几何与连续运动是区分视频内相似目标的核心依据；去掉 Slow 分支或将 Fast 帧数从 32 减半至 16 则分别带来 5.09 和 5.36 个百分点的下降，验证了高分场景上下文与高时间密度采样均不可替代。
- **局部组判别与批级双向损失强烈互补**：单独去掉 $L_{\mathrm{bi}}$ 或 $L_{\mathrm{group}}$ 都会使 T2Traj R@1 骤降超过 20 个百分点（分别降至 49.29% 和 48.06%）。仅用组内损失时 R@3 仍能维持在 93.55%，说明它擅长拉大视频内候选间距，但缺乏跨视频的全局语义对齐；仅用双向损失则难以应对同场景内高度相似的干扰目标。
- **双向监督在 Traj2T 上释放更大收益**：相比 Qwen3E-8B，VTrajEmbed-5B 在 Traj2T 上 R@1 提升 18.05 点、R@3 暴增 33.11 点（61.54% → 94.65%）、mAP 提升 25.06 点，证明学到的轨迹嵌入不仅能在小候选池内做局部区分，也具备跨大文本库的稳定语义判别力。
- **最大相似度聚合与全局迁移的分化表现**：在 OCVR 上，仅凭最大轨迹相似度聚合即可在 R@3（+7.89）和 mAP（+2.15）上超越 Qwen3E-8B，但 R@1 略低 1.61 点，说明简单 `max` 聚合在第一名排序上不够稳健；在全局视频检索上，VTrajEmbed-5B 平均 R@1 高于同源骨干体系的 Qwen3E-8B（49.48% vs 42.86%，尤其在 Breakfast 上大涨 21.99 点），但整体仍显著落后于专门面向全局检索的 WeMM-4B（61.07%，尤其在 MSVD 和 MSR-VTT 上）。

## 亮点与洞察
- **解耦候选生成与独立双塔嵌入，兼顾可复用性与细粒度对齐**：通过独立的视觉/文本提示与掩码隔离，每条轨迹只需编码一次即可缓存复用，既避免了传统 STVG 模型每次查新文本都要重新跑一遍联合定位的开销，又支持文本↔轨迹的双向检索。
- **带理论扰动界与零初始化门控的 Slow-Fast 融合**：Slow 分支在语义剪枝后用 Fast 外观特征去查询高分全帧词元库，并通过 $\alpha=0$ 的残差门控平滑引入上下文；更有价值的是作者没有把“去重近似无损”当作理所当然，而是专门用引理 1 指出并量化了去重改变注意力重数带来的 $\varepsilon_{\mathrm{mult}}$ 误差项。
- **关系掩码显式区分“已确认不匹配”与“未核验”**：用 $\{1, 0, \bot\}$ 三值掩码配合多正例 log-sum-exp 目标，在存在多条正例变体和稀疏跨视频标注的场景下精准避免了假负样本惩罚，这一范式可直接迁移到图像区域检索、多文档多粒度 RAG 和开放词表目标检索中。
- **先冻结候选池再生成查询的基准构造纪律**：Text2Traj-Bench 在查询生成前固定查询无关候选池，并坚持“描述核验与查询生成分离”及“验证失败不改动候选池”，有效阻断了基准构造中常见的“为迎合查询而删掉难干扰项”的隐性数据泄漏。

## 局限与展望
- **受控评测未覆盖端到端候选生成误差**：主实验均建立在冻结候选池上，虽然隔离了排序能力，但尚未联合量化真实部署中查询解析器漏抽实体、SAM 3 漏检、轨迹断裂与身份切换对端到端检索准确率的影响。
- **Slow 分支缺少时序对齐与细粒度交互建模**：Slow 重采样器将保留帧上下文池化为置换不变的单一向量 $c$ 并广播到所有 Fast 时间块，且交叉注意力查询 $a_t$ 未融入显式几何位置，因此对微小目标、快速变化的高分辨率交互以及外观相似的近邻目标区分能力受限。
- **视频级聚合方式与全局检索短板**：OCVR 仅对单条轨迹相似度取最大值导致 R@1 略低于 Qwen3E-8B，未来可探索可学习的轨迹级注意力聚合或集合评分模块；同时，在 MSR-VTT、MSVD 等偏向场景级描述的全局基准上，VTrajEmbed-5B（13.26% / 19.64%）与 WeMM 系列（47.87% / 56.52%）差距明显，如何融合全局画面线索与局部轨迹表征仍需进一步研究。
- **基准规模与查询分布披露有限**：当前 Text2Traj-Bench 以人物为主且查询由 LLM 基于人工事实生成，尚未覆盖自然收集的真实用户查询与更广泛的开放物体类别；此外正文未给出基准具体视频/轨迹/查询数量统计及关系掩码消融结果，后续开源和扩展标注时值得补充。

## 相关工作与启发
- **vs Qwen3-VL-Embedding / WeMM-Embedding / InternVideo2**：这些通用视频嵌入模型将整段视频编码为单一全局向量，擅长片段级检索但无法直接区分同画面多目标；VTrajEmbed 复用 Qwen3-VL 骨干转向目标轨迹级嵌入，在轨迹检索上大幅领先，但在纯场景级全局检索上仍弱于 WeMM 等专用全局模型。
- **vs ObjEmbed / FG-CLIP**：它们在静态图像上实现了区域或目标级的多模态嵌入对齐；VTrajEmbed 直接复用了 ObjEmbed 的 ROI 投影器作为单帧外观底座，并将其推广到视频时空维度，补齐了几何运动、跨帧时序聚合与稀疏高分场景上下文。
- **vs OmniGround / ReferDINO / SAM 3 等时空定位与跟踪模型**：传统 STVG 和指代视频分割模型直接输出特定查询对应的掩码或时空管，耦合了检测跟踪与语言匹配；VTrajEmbed 将 SAM 3 作为冻结候选生成器，把语义匹配转化为可复用、支持双向检索的共享嵌入空间排序问题。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将 Slow-Fast 编码与三值关系掩码双向对比学习引入视频目标轨迹嵌入，清晰填补了静态图像目标嵌入与视频全局嵌入之间的空白。
- 实验充分度: ⭐⭐⭐⭐ 主实验覆盖三类目标中心检索与五套全局检索并配有完整分支/损失消融，但缺少端到端候选生成评测、掩码策略消融以及对基准数据规模的具体统计。
- 写作质量: ⭐⭐⭐⭐⭐ 结构严谨、符号与附录实现细节极度清晰，且两条引理的假设边界与局限交代诚实克制，没有过度吹嘘。
- 价值: ⭐⭐⭐⭐ 为自动驾驶、具身智能与视频内容理解中的细粒度对象检索提供了可复用的表示范式与高质量人工核验基准设计参考。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] DeSPITE: Exploring Contrastive Deep Skeleton-PointCloud-IMU-Text Embeddings for Action Recognition](../../ICCV2025/video_understanding/despite_exploring_contrastive_deep_skeleton-pointcloud-imu-text_embeddings_for_a.md)
- [\[ICLR 2027\] VEDJE: Video-Efficient Discriminative Joint Encoder for Scalable Video-Text Retrieval](vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri.md)
- [\[ICCV 2025\] Aligning Effective Tokens with Video Anomaly in Large Language Models](../../ICCV2025/video_understanding/aligning_effective_tokens_with_video_anomaly_in_large_language_models.md)
- [\[ICLR 2027\] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)
- [\[ICLR 2026\] What Happens Next? Anticipating Future Motion by Generating Point Trajectories](../../ICLR2026/video_understanding/what_happens_next_anticipating_future_motion_by_generating_point_trajectories.md)

</div>

<!-- RELATED:END -->
