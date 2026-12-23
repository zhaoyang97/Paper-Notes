---
title: >-
  [论文解读] SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing
description: >-
  [ICLR 2027][物理/科学计算][勘探地震处理] 本文提出面向勘探地震处理的多任务评测基准 SPBench，在 6 类代表性任务、10 个数据集和 43 个标准化设定下复现了 24 种监督学习方法并引入信号分量分解诊断 SCoRE 与无参考脊线曲率指标 $\mathrm{RC}_{\mathrm{norm}}$，系统揭示了合成与实测排序差异及退化敏感性规律。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "勘探地震处理"
  - "多任务基准评测"
  - "领域感知指标"
  - "合成到实测一致性"
  - "地震波形重建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing

**会议**: ICLR 2027  
**arXiv**: [2609.28925](https://arxiv.org/abs/2609.28925)  
**OpenReview**: [https://openreview.net/forum?id=NIDeTGy867](https://openreview.net/forum?id=NIDeTGy867)  
**论文**: [SPBench Project Page](https://seismicprocessingbenchmark.github.io/SPBench/)  
**领域**: 物理/科学计算  
**关键词**: 勘探地震处理, 多任务基准评测, 领域感知指标, 合成到实测一致性, 地震波形重建  
**网页版**: [https://papernotes.org/ICLR2027/physics/spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/](https://papernotes.org/ICLR2027/physics/spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/)  

## 一句话总结
本文提出面向勘探地震处理的多任务评测基准 SPBench，在 6 类代表性任务、10 个数据集和 43 个标准化设定下复现了 24 种监督学习方法并引入信号分量分解诊断 SCoRE 与无参考脊线曲率指标 $\mathrm{RC}_{\mathrm{norm}}$，系统揭示了合成与实测排序差异及退化敏感性规律。

## 研究背景与动机
勘探地震处理是地下成像、反演与地质解释的前置基石，其数据质量直接决定了油气与矿产勘探中的下游决策。近年来，卷积网络、Transformer、GAN、扩散模型及物理约束网络被广泛引入地震去噪、插值、面波压制、多次波压制、混叠分离与初至拾取等环节。然而，作者对 2018 至 2026 年间 368 篇主流地球物理与遥感期刊上的监督深度学习地震处理论文进行了系统调研，发现整个领域存在严重的可比性断层：绝大多数研究依赖私有数据或生成细节缺失的难复现合成数据，且 368 篇论文中仅有 25 篇提供了公开代码链接。这种封闭生态使得研究者很难判断一篇论文报告的指标提升究竟来自模型架构本身，还是来自数据划分、预处理与评测脚本的差异。

尽管地球物理社区已陆续推出 OpenFWI、E-FWI、FaultSeg3D、CIG-Bench 等公开基准，但它们主要集中在全波形反演（直接由波场估计地下速度模型）或地震解释（针对偏移后成像体做断层与构造识别），仅有 HardPicks 和 Swell-noise 覆盖了单一的初至拾取或涌浪去噪任务。对于直接服务于成像前准备的地震数据处理管线，社区不仅缺乏跨任务的统一评测协议，还长期缺失面向多次波压制、混叠分离与面波压制的公开配对数据集。此外，现有论文普遍依赖 SNR、PSNR、MAE 等全局标量指标：这些指标容易被强反射能量主导，掩盖不同频段与弱信号区域的保真度退化；在初至拾取任务上，逐道独立计算误差则完全忽略了同工区近炮检距地震道应满足的走时空间连续性先验。

基于上述空白，作者借助公开的 SEG 开源数据目录、物理正演模拟（声波与各向同性弹性波方程）以及硬岩实测初至基准，构建了一套端到端可审计的开源评测基础设施。**核心 idea：将 6 类勘探地震处理任务统一到共享退化算子与固定划分协议下，新建并开放多次波、混叠与面波配对数据集，配合 24 个统一复现的监督基线与物理感知诊断指标（SCoRE 与无参考 $\mathrm{RC}_{\mathrm{norm}}$），把地震处理方法比较从“单设定全局分”推进到“跨数据域、跨退化强度与跨物理维度的条件化评测”。**

## 方法详解

### 整体框架
SPBench 的整体工作流分为数据与任务标准化、统一协议下的基线复现评测、以及双轨诊断评估三个阶段。系统以 10 个合成与实测地震数据集为输入，围绕统一的波场退化数学形式构造 6 大任务的 43 个标准化设定；所有 24 种监督学习方法在固定炮集/道集划分与 3 个随机种子下独立训练与验证，产出 495 组模型-设定配置与逾 1,000 组公开权重；最后，评测模块在输出常规全局指标的同时，分别通过 SCoRE 诊断重建结果的频带与能量区间保真度、通过无参考指标 $\mathrm{RC}_{\mathrm{norm}}$ 评估初至拾取的空间几何连续性，进而支撑合成-实测一致性与退化鲁棒性等跨条件分析。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["公开与新建地震数据源<br/>10 个合成与实测数据集"] --> B["统一退化建模与多任务协议<br/>6 类任务 / 43 个标准设定"]
    B --> C["物理正演配对数据集构建<br/>面波 / 多次波 / 混叠分离"]
    C --> D["统一协议基线复现与评测<br/>24 种方法 / 495 组配置 / 3 种子"]
    D --> E1["信号分量分解评测 SCoRE<br/>FB-FRE 频段与 EB-FE 能量分箱"]
    D --> E2["无参考初至脊线曲率指标<br/>RC_norm 偏移-走时连续性"]
    E1 --> F["跨条件诊断分析<br/>合成-实测排序 / 退化稳定性 / 指标一致性"]
    E2 --> F
```

### 关键设计

**1. 统一退化建模与多任务协议：消除跨论文数据划分与任务定义碎片化**

针对地震处理文献中各自为战的实验设定，SPBench 将 6 类核心处理任务抽象为统一的观测退化形式：给定干净炮集记录 $x$，观测输入 $\tilde{x}=\mathcal{C}_t(x)$ 由任务特定的退化算子生成：

$$\tilde{x}=\mathcal{C}_{t}(x),\qquad \mathcal{C}_{t}(x)\in\{\,x+n,\;\;M\odot x,\;\;x+\alpha g,\;\;x+m,\;\;\bm{B}x\,\}$$

其中 $n$ 为指定输入 SNR（$-5, 0, 5$ dB）的高斯或泊松随机噪声，$M\odot x$ 为随机缺失（30%/50%/70%）、均匀缺失（50%/75%）或连续缺失（20/30/40 道）的插值掩码，$\alpha g$ 为按 5 个幅度倍率（L1–L9）缩放的弹性面波，$m$ 为非一次反射的多次波分量，$\bm{B}x$ 为带随机激发时延的共检波点混叠算子；初至拾取则直接使用实测记录并预测逐道二值阶跃掩码，在 0 到 1 跳变处读取初至时间 $t^*$。对于面波与多次波压制，网络直接预测噪声/干扰分量 $\hat{y}$ 并通过 $\hat{x}=\tilde{x}-\hat{y}$ 恢复有效反射，其余重建任务直接输出干净信号。

在评测纪律上，所有数据划分严格在炮集（shot）或野外文件号（FFID）层面执行以防止道间信息泄漏，缺失掩码和噪声实现均在划分固定后由确定性种子生成。全基准共 43 个设定（插值 16、随机去噪 12、面波压制 6、混叠分离 4、初至拾取 4、多次波压制 1），其中 4 个任务成对提供合成与实测设定，3 个任务提供多级退化梯度。这种设计将原本难以横向对比的零散任务收束到同一套可审计的配置体系中。

**2. 物理正演配对数据集构建：填补面波、多次波与混叠分离的公开数据空白**

随机去噪、插值与初至拾取已有公开基础数据（SEG C3、Mobil AVO Viking Graben Line 12 与 HardPicks 的 Brunswick/Halfmile/Lalor 工区），但面波压制、多次波压制与混叠分离长期缺乏带真实物理标签的开源配对数据。为此，SPBench 基于波动方程正演构建并公开了三套新数据集。面波数据集以 SEG C3 几何为基础，先用声波方程模拟干净反射，再用含自由表面边界条件的各向同性弹性波方程正演面波；随后按炮检距排序并利用反射波视速度高于面波的物理特性切除反射，获得纯净面波标签并按多倍率叠加，同时配套提供经专家处理的实测陆上炮集。

多次波数据集基于 SEAM 速度模型开展双波场正演：含自由表面的正演得到包含一次波、鬼波、表面相关多次波和直达波的总波场，而不含自由表面的参考一次波则通过镜像震源/检波器方法将四次声波模拟叠加（$p = p_1 + p_4 - p_2 - p_3$）合成，去除直达波后两者相减即可得到精确对齐的表面相关多次波标签。混叠数据集则由三维声波正演生成 270 炮×386 检波点单炮记录，在共检波点域按递推随机激发时延叠加合成三种混叠强度（$bf \in \{0.2, 0.4, 0.6\}$），并额外在真实 Mobil AVO 数据上构造半合成实测混叠设定。三套数据直接补齐了地震处理基准链条中最难构造物理真值的环节。

**3. 统一协议基线复现与评测：建立跨架构可追溯的公开参照系**

为避免“只对比弱基线”或“超参不透明”的问题，SPBench 在统一代码框架下复现了 24 种监督深度学习方法。其中包含 4 个跨全部任务共享的经典骨干架构（U-Net、ResUNet、DnCNN、Attention U-Net，并含通道加宽的 `-L` 变体），以及 20 个面向特定任务的代表性方法，涵盖残差密集与反馈网络（CBD-RDN、FBResNet）、改进 U-Net 与注意力网络（U-Net++、QUNet、CA-Unet、SANet、Enhanced Atten-UNet、DSU-Net、HUNet）、Swin Transformer 混合架构（SCRN、STUNet）、生成对抗网络（Pix2Pix cGAN、SAGAN）、条件扩散模型（cDDPM）以及融合 POCS 或解析滤波的物理约束网络（SPNet、Physics CNN）。每个模型-设定组合均独立运行 3 个随机种子，验证集仅用于模型选择与早停，所有数据划分、归一化方式、优化器、早停规则与逐种子结果均随配置公开，总计形成 495 组评测配置与超 1,000 组参数检查点。

**4. 信号分量分解评测 SCoRE：拆解全局 SNR 掩盖的频带与弱能量保真度**

全局 SNR 和 RMSE 按平方误差加权，天然由高振幅强反射主导，模型即便把高频细节连同噪声一起抹平、或在弱反射区域严重失真，全局分数仍可能看起来很高。SPBench 提出信号分量分解评测（SCoRE），在参考信号的不同物理子空间 $\mathcal{S}$ 上分别计算分区信噪比：

$$\mathrm{SNR}_{\mathcal{S}}=10\log_{10}\frac{\|r_{\mathcal{S}}\|_{2}^{2}}{\|p_{\mathcal{S}}-r_{\mathcal{S}}\|_{2}^{2}+\varepsilon}$$

SCoRE 包含两个互补实例。其一是频段分箱保真度评估（FB-FRE）：先沿时间轴做实值傅里叶变换估计参考平均功率谱，以峰值功率的 $10^{-3}$ 为阈值确定有效频带 $[f_{\min}, f_{\max}]$，按 $(0.20, 0.30, 0.30, 0.20)$ 的相对宽度划分为低、中、高、极高四个子带，通过频域掩码与逆变换分别计算分区 SNR，从而直接暴露“保低频、损高频”的过平滑现象。其二是能量分箱保真度评估（EB-FE）：对参考信号平方做高斯平滑开方构造局部能量图 $E_i=\sqrt{\mathrm{gaussian\_filter}(r_i^2, \sigma)}$，剔除零值样本后按排序百分位划分为极弱（5–20%）、弱（20–40%）、中（40–70%）、强（70–100%）四个区间，使模型在中等与弱能量区的表现不再被强反射遮蔽。

**5. 无参考初至脊线曲率指标 $\mathrm{RC}_{\mathrm{norm}}$：利用炮检距-走时几何先验实现无标签排序**

在实测初至拾取中，大量地震道缺少可靠的人工标注，而传统的 MAE、RMSE 与容差命中率 $\mathrm{H@}k$ 不仅强依赖参考标签，还逐道独立打分——将同一组逐道误差沿炮检距重排，所有传统误差指标保持不变，却会彻底破坏走时的空间连续性。利用同一工区内相近炮检距的地震道应具有平滑连续走时脊线的物理先验，SPBench 提出无参考归一化脊线曲率指标 $\mathrm{RC}_{\mathrm{norm}}$：先按绝对炮检距排序有效拾取点，等宽划分为 $B$ 个区间并取各区间拾取时间的中位数以抑制孤立野值，经空区间线性插值、$0.07B$ 窗口滑动平均与中位残差归零后得到平滑脊线 $\{(\tilde{x}_j, \tilde{t}_j)\}_{j=1}^B$，进而计算归一化离散二阶导数：

$$\mathrm{RC}_{\mathrm{norm}}=\frac{X_{\mathrm{range}}^{2}}{T_{\mathrm{range}}}\cdot\frac{1}{B-2}\sum_{j=3}^{B}\lvert c_{j}\rvert,\qquad c_{j}=\frac{d_{j}-d_{j-1}}{\tilde{x}_{j}-\tilde{x}_{j-1}},\qquad d_{j}=\frac{\tilde{t}_{j}-\tilde{t}_{j-1}}{\tilde{x}_{j}-\tilde{x}_{j-1}}$$

其中前置因子 $X_{\mathrm{range}}^2 / T_{\mathrm{range}}$ 消除空间与时间尺度量纲，使指标满足尺度不变性。理想仿射直线的曲率为 0，局部剧烈抖动会显著抬高得分；该指标无需任何人工标签，但对全局常量时间偏移不敏感，因此定位为与 MAE/命中率互补的几何诊断辅助指标。

## 实验关键数据

### 主实验

下表汇总主文 Table 2 与 Table 3 中 6 类代表性设定的领先方法对比（均为 3 个随机种子的均值±标准差；重建任务按输出 SNR 排序，初至拾取按 MAE 排序）。

| 任务与设定 | 排名 | 方法 | 参数量 | 主指标 (SNR dB / MAE) | FB-FRE Mid / VHigh 或 $\mathrm{RC}_{\mathrm{norm}}$ | EB-FE Med / Strong 或 H@5 / H@9 |
|---|---|---|---|---|---|---|
| 随机去噪 (SEG C3, G0) | 1 | SCRN | 0.43M | 14.38 ± 0.01 | 16.60 / 4.29 | 2.19 / 16.92 |
| 随机去噪 (SEG C3, G0) | 2 | DnCNN | 0.56M | 14.10 ± 0.06 | 16.40 / 3.93 | 1.91 / 16.67 |
| 随机去噪 (SEG C3, G0) | 3 | CBD-RDN | 1.49M | 13.58 ± 0.45 | 15.92 / 3.53 | 1.67 / 16.02 |
| 插值 (SEG C3, R50) | 1 | DnCNN-L | 0.56M | 16.56 ± 0.01 | 21.25 / 10.59 | 11.88 / 19.62 |
| 插值 (SEG C3, R50) | 2 | CA-Unet | 7.79M | 16.55 ± 0.11 | 20.96 / 10.73 | 11.84 / 19.76 |
| 插值 (SEG C3, R50) | 3 | WRDL | 35.83M | 16.54 ± 0.46 | 21.51 / 10.49 | 12.22 / 20.10 |
| 面波压制 (SPBench, L5) | 1 | Attention UNet | 7.85M | 21.96 ± 1.06 | 24.22 / 17.55 | 11.97 / 22.96 |
| 面波压制 (SPBench, L5) | 2 | UNet-L | 31.04M | 20.39 ± 0.13 | 22.12 / 14.49 | 10.81 / 21.25 |
| 面波压制 (SPBench, L5) | 3 | Attention UNet-L | 31.39M | 20.23 ± 0.33 | 21.92 / 14.21 | 11.09 / 20.98 |
| 多次波压制 (SPBench) | 1 | UNet-L | 31.04M | 22.75 ± 0.64 | 23.68 / 18.18 | -8.37 / 27.51 |
| 多次波压制 (SPBench) | 2 | SAGAN | 32.34M | 22.44 ± 1.46 | 23.75 / 16.42 | -9.08 / 26.89 |
| 多次波压制 (SPBench) | 3 | Attention UNet-L | 31.39M | 22.33 ± 0.46 | 23.23 / 18.53 | -8.94 / 27.44 |
| 混叠分离 (SPBench, mod) | 1 | SCRN | 0.43M | 19.36 ± 0.04 | 20.16 / 13.12 | 11.93 / 19.94 |
| 混叠分离 (SPBench, mod) | 2 | DnCNN | 0.56M | 17.40 ± 0.05 | 18.48 / 10.60 | 9.97 / 18.19 |
| 混叠分离 (SPBench, mod) | 3 | cDDPM | 33.30M | 17.24 ± 0.23 | 19.50 / 11.60 | 8.80 / 19.51 |
| 初至拾取 (Lalor) | 1 | STUNet | 71.55M | 2.27 ± 0.31 | $\mathrm{RC}_{\mathrm{norm}}$ 18.78 ± 0.94 | 0.869 / 0.962 |
| 初至拾取 (Lalor) | 2 | DSU-Net | 1.99M | 5.69 ± 0.72 | $\mathrm{RC}_{\mathrm{norm}}$ 21.85 ± 4.43 | 0.885 / 0.949 |
| 初至拾取 (Lalor) | 3 | Attention UNet | 7.85M | 13.18 ± 0.83 | $\mathrm{RC}_{\mathrm{norm}}$ 31.88 ± 0.44 | 0.860 / 0.920 |

### 诊断与一致性分析

作为基准分析论文，SPBench 用跨条件排序相关性（Kendall $\tau$）检验了三个核心科学问题：合成与实测的排序一致性、退化强度增长时的排序稳定性，以及无参考指标 $\mathrm{RC}_{\mathrm{norm}}$ 与有标签评测的对齐程度（数据来自 §4.2、§4.3 与 Table 4/8）。

| 分析维度 | 评测对象 / 对比对 | Kendall $\tau$ / 关键量化结果 | 核心结论 |
|---|---|---|---|
| 合成 vs 实测排序 (§4.2) | 随机去噪 / 插值 / 面波 / 混叠 | $\tau = 0.73$ / $0.49$ / $0.38$ / $0.24$ | 合成排序仅部分预测实测排序；插值前三名在实测上完全换血，70% 去噪方法在实测上降幅超 1 dB |
| 退化强度稳定性 (§4.3) | 高斯噪声 / 混叠 / 面波 (弱→强) | $\tau = 0.75$ / $0.87$ / $0.42$ | 随机类干扰下排序较稳定，而相干面波增强时发生剧烈重排（ResUNet 从第 1 跌至第 7，cDDPM 跌至 0.4 dB） |
| 无参考 $\mathrm{RC}_{\mathrm{norm}}$ vs MAE | Brunswick / Halfmile / Lalor | $0.778$ / $0.911$ / $0.956$（均值 **0.881**） | 无需人工标签即可高一致追踪 MAE 排序；炮集宏平均与道数加权聚合相关性达 **0.970** |
| $\mathrm{RC}_{\mathrm{norm}}$ 容差扫描 | vs $1-\mathrm{H@1}$ → $1-\mathrm{H@9}$ | $0.244 \to 0.511 \to 0.803 \to 0.847 \to 0.862$ | 随容差放宽单调逼近 MAE 相关性，印证其对全局常量时间偏移不敏感的理论边界 |
| SCoRE 分区 vs 全局 SNR | FB-FRE VHigh / EB-FE Med (跨任务) | 最低仅 $0.489$（混叠 VHigh）与 $0.505$（插值 Med） | 高频与中等能量区排序明显偏离全局 SNR，说明全局指标会遗漏精细信号保真差异 |

### 关键发现
- **经典轻量化架构依然极具竞争力**：在统一协议下，参数仅 0.43M 的 SCRN 在随机去噪和混叠分离上全面领先；0.56M 的 DnCNN 在全部 3 个合成混叠设定中均位列前三；U-Net 及其变体在 16 个插值设定中领跑 9 个，且在面波和多次波压制中占据榜首。相比之下，高参数量的扩散模型 cDDPM（33.3M）在强面波（L9）下会从 13.5 dB 骤降至 0.4 dB。
- **合成榜单不能直接外推到实测场景**：即便每个模型都在各自设定内独立训练，合成与实测的排序一致性也高度依赖任务。随机去噪与混叠分离的榜首同为 SCRN，但混叠分离整体排序相关性低至 $\tau=0.24$；插值任务在 Mobil AVO 实测集上不仅所有方法中位跌幅达 2.7 dB，前三名也完全易主。
- **相干干扰与随机干扰的模型选择维度不同**：在同源 SEG C3 干净炮集背景上，高斯随机噪声与共检波点混叠噪声（表现为非相干垂直脉冲）增强时，各模型曲线近似平行下降；但面波属于低频、高幅、频散的相干干扰，增强后模型容量优势反转（UNet-L 在 L1 落后 UNet 1.8 dB，L3 追平，L9 反超 0.7 dB）。
- **全局 SNR 隐藏了极高频与弱能量区的严重失真**：例如多次波压制中，榜首 UNet-L 全局 SNR 高达 22.75 dB、强能量区达 27.51 dB，但中等能量区 EB-FE 仅为 -8.37 dB；在 Lalor 初至拾取中，STUNet 以 2.27 的超低 MAE 夺冠，但最严容差 H@1 仅 0.236，远低于 Attention UNet-L 的 0.672，呈现出明显的“宏观脊线极稳、微观单样点偏置”特征。

## 亮点与洞察
- **以 368 篇文献审计立题，直击行业复现痛点**：作者没有停留在泛泛批评，而是通过跨 9 大英文期刊与中文期刊的 368 篇论文统计，把“仅有 25 篇开源代码、普遍依赖私有数据”的现状量化呈现，使 SPBench 的建设必要性具备极强说服力。
- **SCoRE 与 $\mathrm{RC}_{\mathrm{norm}}$ 将地球物理先验编码进评测指标**：FB-FRE 按有效功率谱自适应划分四频段、EB-FE 按局部平滑能量百分位分箱，拆解了传统 SNR 的强事件掩蔽效应；$\mathrm{RC}_{\mathrm{norm}}$ 则用无量纲二阶离散曲率量化炮检距-走时脊线平滑度，并诚实给出全局时移盲区的反例与容差扫描验证，方法论非常严谨。
- **把“条件化优势”转化为可迁移的科学机器学习评测范式**：论文将基准分析拆解为“跨数据域（合成→实测）”“跨退化强度（随机→相干）”与“跨指标维度（全局→分区/无参考）”三个正交切面，这一分析框架可直接迁移到气象降尺度、医学影像重建、声学去混响等同样存在“仿真-实测鸿沟”和“强弱分量混叠”的科学计算基准中。

## 局限与展望
- **任务与维度覆盖仍有边界**：作者明确指出，当前 SPBench 聚焦于二维地震道集上的监督深度学习方法，尚未纳入工业界广泛使用的经典信号处理流程（如 $f$-$x$ 去噪、Radon/SRME 多次波压制、稀疏反演插值）、自监督/无监督方法、地震基础模型，以及更贴近实际生产的三维采集几何。
- **部分实测参考标签并非理想物理真值**：实测面波数据集的参考标签来自人工专家处理而非真实无面波记录，实测混叠数据是对 Mobil AVO 施加合成时移得到的半合成数据，这使绝对 SNR 差距混杂了参考构造难度与真实域偏移；此外，合成-实测实验采用“域内各自训练”而非“合成训练、实测零样本测试”，衡量的是架构排序一致性而非直接跨域泛化能力。
- **后续改进方向**：引入传统地球物理基线以标定深度学习的真实增益、增设隐藏测试集防止榜单过拟合、增加跨工区零样本/少样本迁移评测，以及把 $\mathrm{RC}_{\mathrm{norm}}$ 与波形一致性或局部信噪比约束结合以克服其全局时移盲区，都是极具价值的演进方向。

## 相关工作与启发
- **vs OpenFWI / E-FWI / OpenSeisML**：前者聚焦全波形反演（直接由地震波场反演地下速度或弹性参数场），而 SPBench 专注于反演与成像之前的预处理管线（去噪、插值、面波/多次波压制、混叠分离、初至拾取），二者处于勘探地球物理工作流的上下游互补位置。
- **vs FaultSeg3D / CIG-Bench**：CIG-Bench 等多任务基准面向偏移成像后的地质解释（断层、层位、岩相等），已假设输入数据完成预处理；SPBench 补齐了前端波形处理层的标准化评测，并新增了前者未提供的频段/能量分解与无参考物理几何诊断指标。
- **vs HardPicks / Swell-noise**：HardPicks 与 Swell-noise 分别是初至拾取和海洋涌浪去噪的优质单任务资源；SPBench 直接复用并扩展了 HardPicks 的三个矿区工区，在其上构建了无参考指标 $\mathrm{RC}_{\mathrm{norm}}$，同时将评测范围拓展到 6 大任务与 24 个统一复现基线。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首个系统覆盖 6 大勘探地震处理任务的开源多任务基准，SCoRE 与无参考 $\mathrm{RC}_{\mathrm{norm}}$ 紧密结合地震物理先验。
- 实验充分度: ⭐⭐⭐⭐⭐ 10 个数据集、43 个设定、24 种方法、495 组 3 种子配置与详尽的跨条件排序相关性分析，工程量与严谨度极高。
- 写作质量: ⭐⭐⭐⭐⭐ 面向机器学习读者专门提供波动方程与地震采集科普附录，对指标边界与失败模式坦诚剖析，行文克制清晰。
- 价值: ⭐⭐⭐⭐⭐ 填补了勘探地球物理 ML 领域长期缺失的公共评测底座，对后续模型选型、公平对比与物理感知评估具有长期参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] The Seismic Wavefield Common Task Framework](../../ICLR2026/physics/the_seismic_wavefield_common_task_framework.md)
- [\[ICLR 2027\] RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling](rainatlas_a_multi-continental_dataset_for_precipitation_downscaling.md)
- [\[CVPR 2026\] SIGMA: A Physics-Based Benchmark for Gas Chimney Understanding in Seismic Images](../../CVPR2026/physics/sigma_a_physics-based_benchmark_for_gas_chimney_understanding_in_seismic_images.md)
- [\[CVPR 2025\] GeoChemAD: Benchmarking Unsupervised Geochemical Anomaly Detection for Mineral Exploration](../../CVPR2025/remote_sensing/geochemad_benchmarking_unsupervised_geochemical_anomaly_detection_for_mineral_ex.md)
- [\[ICLR 2027\] Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting](symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona.md)

</div>

<!-- RELATED:END -->
