---
title: >-
  [论文解读] Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation
description: >-
  [ICLR 2027][医学图像][3D医学图像分割] 本文提出多流架构 Flumina，彻底移除编码器-解码器跳跃连接，转而将多尺度结构特征作为持久状态在共享 Vision Transformer 骨干中以恒等残差路径维持并通过非对称动态读写门控交互，在 5 个 3D 医学分割基准上全面超越强卷积及 Transformer 基线。
tags:
  - "ICLR 2027"
  - "医学图像"
  - "3D医学图像分割"
  - "Transformer"
  - "多流网络"
  - "持久状态"
  - "跳跃连接"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/medical_imaging/structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/medical_imaging/structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation

**会议**: ICLR 2027  
**arXiv**: [2612.28922](https://arxiv.org/abs/2612.28922)  
**OpenReview**: [https://openreview.net/forum?id=U1IsCTzxjN](https://openreview.net/forum?id=U1IsCTzxjN)  
**代码**: [https://github.com/Hooorace-S/Flumina](https://github.com/Hooorace-S/Flumina)  
**领域**: 医学图像  
**关键词**: 3D医学图像分割, Vision Transformer, 多流网络, 持久状态, 跳跃连接  
**网页版**: [https://papernotes.org/ICLR2027/medical_imaging/structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/](https://papernotes.org/ICLR2027/medical_imaging/structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/)  

## 一句话总结
本文提出多流架构 Flumina，彻底移除编码器-解码器跳跃连接，转而将多尺度结构特征作为持久状态在共享 Vision Transformer 骨干中以恒等残差路径维持并通过非对称动态读写门控交互，在 5 个 3D 医学分割基准上全面超越强卷积及 Transformer 基线。

## 研究背景与动机
3D 医学图像分割作为典型的密集预测任务，同时依赖高层语义表征来识别解剖器官或病灶，以及细粒度空间结构来勾勒精确边界。在卷积时代，以 U-Net 及 nnU-Net 为代表的 U 形编解码范式通过跳跃连接将浅层高分辨率特征直连解码器，与 CNN 局部、层级化的归纳偏置高度契合，成为该领域的事实标准。然而进入 Vision Transformer（ViT）时代后，尽管 TransUNet、SwinUNETR、UNETR、SegMamba 等方法纷纷把序列建模模块嵌入 U 形架构，它们相比强卷积基线的提升往往十分有限。

作者将这一反常现象归结为“表征—结构两难”（representation–structure dilemma）。在保留跳跃连接的 U 形 Transformer 中，解码器可以直接读取浅层编码器特征，预测结果对深层 Transformer 表征的依赖度大幅下降，导致 Transformer 实际上只起到微调作用，特征在各层间几乎不发生实质演进。近期以 Primus 和 Primus-V2 为代表的无跳跃连接方案试图强迫 ViT 承担表征学习重任，但彻底去掉跳跃连接后又缺乏显式维持多尺度结构细节的载体，在跨任务、跨模态基准上仍难以稳定压倒强 CNN。

本文的关键洞见在于：这一两难并非医学分割任务固有，而是因为 U 形范式把两件本可分离的事情绑在了一起——“必须保留并传递多尺度结构信息”是密集预测的任务需求，而“通过跳跃连接传递”只是 U-Net 的特定架构选择。把二者解耦，就出现了第三条路。**核心 idea：将多尺度结构特征建模为共享 ViT 骨干内部的并行持久状态（structure as state, not skip），以恒等残差路径无损维持各尺度状态，再通过非对称动态读写机制让共享 Transformer 块负责跨尺度语义表征学习与信息交换。**

## 方法详解

### 整体框架
Flumina（拉丁语意为“溪流”）取消了所有编码器到解码器的旁路跳跃连接，将整条前向通路组织为“多尺度状态初始化 → 共享 ViT 多流交互 → 渐进状态解码”三个阶段。输入 3D 体数据先经轻量级四阶段迭代分词器（iterative tokenizer）与投影器映射到统一的步幅 8 词元网格，初始化 4 条尺度各异的并行状态；随后这些状态穿过共享的现代化 ViT 骨干，每个子层通过细粒度特征级读取将 4 条状态融合成单条序列送入注意力或前馈网络，再经词元级动态写入将更新写回各条状态，同时靠恒等残差路径维持各状态沿深度的独立性；最终，4 条演化完成的状态各自经转置卷积恢复到原始分辨率，由轻量级解码器自粗到细融合并输出体素级分割结果。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["3D 医学体数据输入"] --> B["多尺度状态初始化<br/>轻量 CNN 分词器 + 步幅投影 + RMSNorm"]
    B --> C["非对称动态读写与共享 ViT 交互<br/>特征级读入 → 共享 Attention / FFN → 词元级写回"]
    C --> D["恒等残差映射<br/>无混合直通路径维持 4 条持久状态"]
    D -->|逐层迭代 T 个 ViT 块| C
    D --> E["多尺度状态渐进解码<br/>转置卷积恢复分辨率 + 自粗到细融合"]
    E --> F["体素级分割掩码"]
```

### 关键设计

**1. 多尺度状态初始化：打破流对称性并统一各尺度量级**

现有如 Hyper-Connections（HC）和 mHC 等多流网络通常将同一份初始特征复制 $k$ 份来初始化多条流，这种初始对称性容易引发流坍缩，也无法为密集预测提供天然的尺度分工。Flumina 改用极轻量的四阶段残差 CNN 迭代分词器，通道数刻意限制在 $(32, 64, 128, 256)$，每阶段仅含一个双 $3\times3\times3$ 卷积残差块（配通道级 LayerNorm 与 GELU），刻意削弱编码器自身的语义提取能力，从而把表征学习的重担交给后续 ViT。四阶段输出分辨率依次减半，再分别经卷积核与步幅为 $p_i = 8/2^{i-1}$（即 $8,4,2,1$）的单层卷积投影器映射到同一 $(D/8)\times(H/8)\times(W/8)$ 词元网格。选用步幅 8 而非传统 ViT 的步幅 16，既能保留更精细的初始空间细节，又缩小了初始词元的感受野，留给 Transformer 更充分的上下文建模空间。

一个容易忽视的工程陷阱是：不同步幅的单层卷积投影会将原本量级相近的四层特征映射到均方根幅值相差悬殊的初始状态（浅层高步幅投影幅值显著偏大）。若不加处理，后续 ViT 子层产生的更新相对浅层状态微乎其微，导致浅层状态在深度方向上几乎停滞。因此 Flumina 在展平前对每条投影状态独立施加 RMSNorm，再叠加共享的可学习位置编码，使四条状态以相近量级进入主干网络并各自保留清晰的尺度语义。

**2. 非对称动态读写与共享 ViT 交互：单序列计算开销下的细粒度跨尺度融合**

如果直接把 $k=4$ 条状态拼接成 $4L$ 长序列送入自注意力，计算量会暴涨 $k^2=16$ 倍。Flumina 在每个子层（注意力与 SwiGLU FFN 各自拥有独立的读写参数）外围设计了一对刻意非对称的动态读写门控。读取阶段对四条状态分别做 RMSNorm 后沿通道拼接，经瓶颈宽度为 $C/8$ 的无偏置低秩 MLP 预测细粒度的特征级读门控 $\bm{\alpha}_t^{(i)} \in (0, 1)$，加权平均后汇聚成单条长度为 $L$ 的序列 $\bm{y}_t$。这样自注意力依然只在 $L$ 个词元上执行，保持标准 Transformer 的 $\mathcal{O}(LC^2 + L^2C)$ 复杂度——以 Flumina-B 在 $128^3$ 输入（$L=4096, C=480$）为例，每块中两次读与两次写仅分别占总 MACs 的 $6.42\%$ 与 $0.21\%$。

写入阶段则无需通道级细粒度调制，而是将当前拼接状态 $\bm{Z}_{t-1}$ 经联合 RMSNorm 和单层线性投影映射到每词元 $k$ 个标量写门控 $\bm{\beta}_t^{(i)} \in (0, 2)$（通道共享，带可学习缩放因子 $\lambda_t$ 与状态偏置），按词元动态控制共享子层输出 $f_t(\bm{y}_t)$ 写入每条状态的强度：

$$\bm{y}_t = \frac{1}{k}\sum_{i=1}^{k} \bm{\alpha}_t^{(i)} \odot \operatorname{RMSNorm}\!\left(\bm{X}_{t-1}^{(i)}\right), \qquad \bm{X}_t^{(i)} = \bm{X}_{t-1}^{(i)} + \bm{\beta}_t^{(i)} \odot f_t(\bm{y}_t)$$

共享骨干本身采用现代化 ViT 块：在 Q/K 上沿深度、高度、宽度三轴均分维度施加 3D RoPE 以感知三维相对位移；用 SwiGLU 替代普通 MLP；在每个子层输入与输出投影前均添加 RMSNorm（extra-normalization）并配合 LayerScale 与随机深度，保证从头训练的优化稳定性。

**3. 恒等残差映射：解耦状态维持与跨状态交互**

在广义多流更新 $\bm{X}_t = \bm{H}_t^{\mathrm{res}}\bm{X}_{t-1} + \bm{\Delta}_t$ 中，HC 使用无约束混合矩阵 $\bm{H}_t^{\mathrm{res}}$ 易导致深层信号爆炸或不稳定；mHC 将其约束为双随机矩阵，虽然保证谱范数不超过 1、稳定了前反向传播，但论文在附录 C 中从 Dobrushin 收缩系数严格证明：只要矩阵元素一致严格为正（Sinkhorn–Knopp 归一化天然满足），反复双随机混合会使状态直径以 $(1-k\delta)^T$ 的速率指数收缩，将携带项 $\bm{P}_{T:1}\bm{X}_0$ 拉向四条初始状态的均值，从而抹平多尺度差异。

Flumina 直接将所有深度的残差映射固定为单位矩阵 $\bm{H}_t^{\mathrm{res}} = \bm{I}_k$，使深度 $T$ 处的状态展开为 $\bm{X}_T = \bm{X}_0 + \sum_{t=1}^T \bm{\Delta}_t$。这一极简选择不仅天然满足单位增益且严格保持状态直径不变（$\operatorname{diam}(\bm{P}_{T:1}\bm{X}_0) = \operatorname{diam}(\bm{X}_0)$），还省去了 mHC 的 Sinkhorn–Knopp 迭代开销；更重要的是，它把“无损维持多尺度结构”完全交给恒等路径，把“跨尺度语义交互”完全交给共享 ViT 的读写更新 $\bm{\Delta}_t$。

**4. 多尺度状态渐进解码：无跳跃连接的轻量级高分辨率重建**

经过最后一个 ViT 块后，4 条状态各自经过 RMSNorm 并重塑为 3D 特征图，再由独立的转置卷积（卷积核与步幅同对应投影器一致）恢复到各自原始分词器分辨率与 $(32, 64, 128, 256)$ 通道数。解码器从最粗尺度出发，每级先做三线性上采样与 $1\times1\times1$ 通道对齐，与下一更细尺度的恢复状态逐元素相加，再经单个 $3\times3\times3$ 卷积（配通道级 LayerNorm 与 GELU）细化，最终经 $1\times1\times1$ 预测头输出体素分割 logits。整个解码过程不接受任何来自编码器的跳跃特征，迫使所有边界与语义信息都必须经由 ViT 状态传递。此外，作者针对 BF16 混合精度推理编写了融合三线性插值与 BF16 写回的 Triton 核，避免落盘庞大的 FP32 中间张量，将推理峰值显存降低 $46.6\%\text{--}57.6\%$ 并带来 $1.10\times\text{--}1.23\times$ 整例加速。

### 损失函数 / 训练策略
所有模型均在无预训练条件下从头训练，使用 Dice Loss 与加权交叉熵的复合损失函数。每个数据集统一训练 1,000 个 epoch（每 epoch 250 步，共 250,000 次迭代），批大小为 2，开启 BF16 AMP 与 PyTorch 原生 SDPA。Flumina 的 S/B/M/L 四个规格（嵌入维度 288/480/792/864，层数 8/12/12/16，参数量 27.3M–213.5M）共用同一套超参：AdamW 优化器（基础学习率 $3\times10^{-4}$，权重衰减 $0.05$，$\beta_1=0.9,\beta_2=0.98$），前 5%（12,500 步）线性预热自 $10^{-5}$，随后余弦退火至 $10^{-6}$，全局梯度 $\ell_2$ 范数裁剪至 1。测试阶段采用 50% 重叠率的高斯加权（$\sigma = \text{window}/8$）滑动窗口推理。

## 实验关键数据

### 主实验
作者在 5 个涵盖 CT 与 MRI、从大器官到微小病灶的公开 3D 基准（AMOS-22、LiTS、KiTS-23、BraTS-25-GLI、MAMA-MIA）上与 12 个代表性基线（3 个随机种子均值）对比，表 1 汇总了核心 Dice（DSC %）与复杂度对比（完整 IoU 与 HD95 见原文附录 G）：

| 模型 | Params (M) | MACs (T) | AMOS-CT | AMOS-MRI | LiTS | KiTS-23 | BraTS-25 | MAMA-MIA | 四肿瘤集均值 |
|------|------------|----------|---------|----------|------|---------|----------|----------|--------------|
| U-Net (3D) | 90.3 | 1.91 | 86.57 | 82.21 | 80.77 | 82.68 | 80.95 | 74.17 | 79.64 |
| SwinUNETR | 62.2 | 0.77 | 82.80 | 78.96 | 79.53 | 81.61 | 81.49 | 74.60 | 79.31 |
| MedNeXt | 10.5 | 0.17 | 87.29 | 82.46 | 83.88 | 84.14 | 81.67 | 76.24 | 81.48 |
| SegMamba-V2 | 138.8 | 1.87 | 87.09 | 82.71 | 80.37 | 82.74 | 80.70 | 74.84 | 79.66 |
| Primus-V2 | 149.6 | 1.15 | 87.58 | 83.48 | 84.17 | 84.88 | 80.96 | 75.58 | 81.40 |
| Flumina-S | 27.3 | 0.42 | 88.18 | 83.59 | 84.89 | 85.57 | 81.80 | 76.31 | 82.14 |
| Flumina-B | 66.1 | 0.69 | 88.55 | **84.56** | 85.69 | 85.82 | 82.05 | 76.45 | 82.50 |
| Flumina-M | 147.9 | 1.15 | 88.50 | 84.26 | 86.40 | 85.81 | 81.88 | 76.55 | 82.66 |
| Flumina-L | 213.5 | 1.56 | **88.66** | 83.65 | **86.62** | **86.25** | **82.12** | **76.83** | **82.95** |

在边界指标上，四肿瘤数据集平均 HD95 随规模从 S 到 L 单调下降（28.59 → 27.18 → 24.77 → **22.78 mm**），大幅优于最强基线 Primus-V2（33.07 mm）与 MedNeXt（36.64 mm）。与带数据集自适应规划的 nnU-Net 对比（附录 G.4，六子集均值），nnU-Net 为 81.49%，而 Flumina-S/B/M/L 分别达到 83.39% / 83.85% / 83.90% / **84.02%**。全部四个 Flumina 规格在汇总样本的 DSC、IoU、HD95 上均相对全部 12 个基线达到统计显著（双侧 Wilcoxon 符号秩检验，$p < 0.05$）。

### 消融实验
以下消融在单随机种子下于 5 个数据集上评测平均 DSC（%），分别验证架构范式（原表 4）与多状态微设计（原表 5）：

| 配置 | 5 数据集均值 DSC (%) | 相对完整模型 | 说明 |
|------|----------------------|--------------|------|
| Flumina（完整模型：迭代分词器 + 多状态，无跳跃） | **83.79** | 0.00 | 多尺度持久状态 + 恒等残差 + 动态读写 |
| 仅将 Flumina 的 ViT 块替换为恒等映射（Tr. → Id.） | 75.99 | -7.80 | 证明 ViT 真正承担核心表征学习 |
| 语义编码器 + 跳跃连接 + ViT（单状态，类 TransUNet） | 81.08 | -2.71 | 把 ViT 换成恒等映射反而升至 81.33%，说明 ViT 被绕过 |
| 迭代分词器 + 无跳跃 + 单状态 | 81.45 | -2.34 | 去掉多状态后全面掉点；加回跳跃连接更降至 80.76% |
| Flumina + 额外编码器-解码器跳跃连接 | 82.76 | -1.03 | 给 Flumina 强加跳跃连接在全部 5 个数据集上均掉点 |
| 复制初始化（均值复制为 4 流） | 82.28 | -1.51 | 失去尺度特异性，LiTS 单独大跌 -4.30 pp |
| 早期融合（4 尺度先融合成单流） | 81.49 | -2.30 | 过早混合削弱结构保持 |
| 残差映射改用无约束 HC / 双随机 mHC | 82.75 / 83.32 | -1.04 / -0.47 | 混合矩阵削弱各状态差异，恒等映射最优且最省算力 |
| 去掉投影器 RMSNorm | 82.82 | -0.97 | 浅层状态幅值过大导致 ViT 更新失效 |
| 均匀读取（去特征级读门控） / 固定写系数为 1 | 82.89 / 83.21 | -0.90 / -0.58 | 细粒度读门控贡献略大于动态写门控 |

### 关键发现
- **跳跃连接会“抢走”ViT 的表征任务**：在语义编码器 + 跳跃连接变体中，把所有 Transformer 块换成恒等映射反而让均值从 81.08% 微升至 81.33%；而在 Flumina 上额外加上跳跃连接会让全部 5 个数据集均值下降 1.03 pp。推理期逐块移除实验（附录 I）同样表明，保留跳跃连接会使移除全部 Transformer 块后的掉点幅度从 46.81 pp 骤降至 28.44 pp，直接印证旁路分流削弱了模型对 ViT 的依赖。
- **多尺度持久状态与恒等映射缺一不可**：单状态无跳跃变体只有 81.45%，升级为多尺度持久状态直接抬升 +2.34 pp；若将初始状态改为复制初始化或提前融合，分别损失 1.51 pp 与 2.30 pp；而把恒等残差换成 HC 或 mHC 则损失 1.04 pp 与 0.47 pp。
- **全局自注意力在现代核函数下并不慢**：在 RTX 5090（BF16）上结合 SDPA / FlashAttention-4 / SageAttention2++ 与 Triton 融合上采样后，Flumina-S 整例推理速度达 U-Net 的 $1.70\times\text{--}1.92\times$，Flumina-B 亦达 $1.30\times\text{--}1.42\times$；即便是 213.5M 的 Flumina-L 也全面快于线性复杂度的 SegMamba-V2。
- **规模扩展呈现收益递减**：从 S 扩到 B 在全部 5 个基准上稳步提升，但继续扩到 M 和 L 后，肿瘤类任务继续受益（尤其 LiTS 肿瘤 DSC 从 73.78% 升至 77.29%），而 AMOS-MRI 反而以 Flumina-B（84.56%）最佳，说明在数据规模与解剖模式重复度受限时盲目堆参数未必单调受益。

## 亮点与洞察
- **对 U-Net 范式的本质拆解**：本文没有在“加注意力跳跃连接”上继续内卷，而是精准区分了“保留多尺度结构（任务需求）”与“使用跳跃连接（历史实现）”，用“结构即状态”给出一条概念极简、逻辑闭环的替代路径。
- **理论上反直觉却简洁的恒等残差设计**：在多流网络普遍追求更复杂可学习混合矩阵（HC、mHC）的背景下，作者通过 Dobrushin 收缩界证明双随机混合反而会抹平多尺度初始差异，果断退回到 $\bm{H}_t^{\mathrm{res}}=\bm{I}_k$，既拿到了更高精度又免去了 Sinkhorn–Knopp 计算。
- **低成本接入多流的非对称读写**：通过特征级读门控把 $k$ 条流折叠进单条长度为 $L$ 的序列再进注意力，避免了 $k^2$ 倍二次方复杂度爆炸，这一“多态存储 + 单态交互”范式可直接迁移到 2D 密集预测、遥感分割、深度估计以及需要长期保持高分辨率空间细节的视频理解任务中。
- **直面并解决步幅投影的量级失配**：发现单卷积步幅投影会放大浅层状态 RMS 幅值从而“淹没”ViT 残差更新，并仅靠一层投影后 RMSNorm 解决问题（+0.97 pp），是非常扎实的工程洞察。

## 局限与展望
- **大模型扩展收益趋于饱和**：作者坦承从 Flumina-B 扩展到 M/L 时，部分数据集（如 AMOS-22 MRI）并未获得单调提升，推测与医学影像中重复解剖模式较多、标注样本量有限有关；未来结合自监督预训练或潜在视觉推理（latent visual reasoning）或许是打破数据瓶颈的关键。
- **纯监督从头训练设定下的验证边界**：全文所有对比均在从头训练的监督设定下完成，尚未检验“结构即状态”在大规模 3D 医学基础模型预训练与下游微调（以及跨中心零样本/少样本迁移）中是否依然优于 U 形微调范式。
- **步幅 8 词元化对超大视野体数据的显存压力**：虽然 $128^3$ 裁剪块仅产生 4096 个词元且在 RTX 5090 上表现高效，但若临床部署需要更大上下文窗口（如 $256^3$ 产生 32,768 词元），全局自注意力的二次方开销仍将成为瓶颈，需要结合分块或稀疏注意力进一步优化。

## 相关工作与启发
- **vs U 形混合架构（TransUNet / SwinUNETR / UNETR / SegMamba）**：这些方法在 CNN 或层级序列编码器外保留经典编码器-解码器跳跃连接；Flumina 证明这类旁路会让解码器绕过深层 Transformer，改用骨干内多尺度持久状态后既保住了边界细节，又释放了 ViT 的全局语义建模能力。
- **vs 无跳跃连接 ViT（Primus / Primus-V2）**：Primus 系列通过移除跳跃连接强制使用 Transformer，但单状态瓶颈削弱了多尺度结构保持；Flumina 在保留步幅 8 与轻量解码思路的同时引入 4 条尺度锚定的持久状态，在相同计算预算下（如 Flumina-M vs Primus-V2 均为 1.15T MACs）四肿瘤集均值高出 +1.26 pp，HD95 从 33.07 mm 降至 24.77 mm。
- **vs 通用多流网络（Hyper-Connections / mHC）**：HC 与 mHC 将同一特征复制为多流并用可学习/双随机矩阵跨层混合以扩容残差通道；Flumina 则面向密集预测以不同尺度特征初始化各流，并将残差矩阵固定为单位阵以避免双随机收缩破坏尺度特异性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 精准拆解 3D 医学分割的“表征—结构两难”，提出“结构即状态而非跳跃”的新范式并给出清晰的理论支撑。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 个多模态基准、12 个强基线外加 nnU-Net、3 随机种子统计检验、详尽消融及真实 GPU 推理速度实测。
- 写作质量: ⭐⭐⭐⭐⭐ 动机层层递进，表征演化可视化与理论推导相互印证，结构清晰且可读性极强。
- 价值: ⭐⭐⭐⭐⭐ 为纯 ViT 骨干在密集预测任务中替代 U-Net 跳跃连接提供了简洁高效、易于复用的架构蓝本。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] GeoSemba: Reconstructing State Space Model for Cross Paradigm Representation in Medical Image Segmentation](../../CVPR2026/medical_imaging/geosemba_reconstructing_state_space_model_for_cross_paradigm_representation_in_m.md)
- [\[CVPR 2026\] AD-GBC: Anisotropic Granular-Ball Skip-Connection Refiner for UNet-Based Medical Image Segmentation](../../CVPR2026/medical_imaging/ad-gbc_anisotropic_granular-ball_skip-connection_refiner_for_unet-based_medical_image_seg.md)
- [\[CVPR 2026\] Sketch2CT: Multimodal Diffusion for Structure-Aware 3D Medical Volume Generation](../../CVPR2026/medical_imaging/sketch2ct_multimodal_diffusion_for_structure-aware_3d_medical_volume_generation.md)
- [\[NeurIPS 2025\] Mamba Goes HoME: Hierarchical Soft Mixture-of-Experts for 3D Medical Image Segmentation](../../NeurIPS2025/medical_imaging/mamba_goes_home_hierarchical_soft_mixture-of-experts_for_3d_medical_image_segmen.md)
- [\[ICML 2026\] SEMIR: Semantic Minor-Induced Representation Learning on Graphs for Visual Segmentation](../../ICML2026/medical_imaging/semir_semantic_minor-induced_representation_learning_on_graphs_for_visual_segmen.md)

</div>

<!-- RELATED:END -->
