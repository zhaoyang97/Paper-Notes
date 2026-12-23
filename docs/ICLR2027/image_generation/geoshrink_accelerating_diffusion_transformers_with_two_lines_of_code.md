---
title: >-
  [论文解读] GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code
description: >-
  [ICLR 2027][图像生成][Transformer] GeoShrink 是一种完全工作在求解器接口层、无需训练的扩散 Transformer 加速方法：它保留原始稠密采样网格，只在按几何间距排布的稀疏锚点步做真实前向计算，其余跳过步则依据最近三次精确输出的转向角与预测跨度自适应收缩最新变化量来补全输出，在约 $5\times$ 加速下将 FLUX.1-dev 与 HunyuanVideo 的 PSNR 分别提升 3.10 dB 和 5.44 dB。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "Transformer"
  - "免训练推理加速"
  - "求解器接口预测"
  - "几何收缩"
  - "几何锚点调度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code

**会议**: ICLR 2027  
**arXiv**: [2609.33723](https://arxiv.org/abs/2609.33723)  
**OpenReview**: [https://openreview.net/forum?id=JPPvmnym2h](https://openreview.net/forum?id=JPPvmnym2h)  
**领域**: 图像生成  
**关键词**: 扩散 Transformer, 免训练推理加速, 求解器接口预测, 几何收缩, 几何锚点调度  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/](https://papernotes.org/ICLR2027/image_generation/geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/)  

## 一句话总结
GeoShrink 是一种完全工作在求解器接口层、无需训练的扩散 Transformer 加速方法：它保留原始稠密采样网格，只在按几何间距排布的稀疏锚点步做真实前向计算，其余跳过步则依据最近三次精确输出的转向角与预测跨度自适应收缩最新变化量来补全输出，在约 $5\times$ 加速下将 FLUX.1-dev 与 HunyuanVideo 的 PSNR 分别提升 3.10 dB 和 5.44 dB。

## 研究背景与动机
扩散 Transformer（DiT）已成为图像（SD3.5、FLUX.1-dev）、视频（HunyuanVideo）、人体动作（HY-Motion）、音频（TangoFlux、ACE-Step）与 3D 生成（TRELLIS、Hunyuan3D-2）的通用骨干，但多步采样需要反复调用庞大的神经网络，推理开销居高不下。现有的免训练加速方法主要分为两类：直接减少采样步数（或改用高阶数值求解器），以及在去噪步间复用或外推模型内部特征（如 DeepCache、FORA、TeaCache、ToCa、TaylorSeer、SpeCa、ResilPhase）。前者在激进压缩 NFE 时会破坏原始求解器网格的积分精度，后者则深度耦合具体网络的内部表示，迁移到新架构时必须重新挑选缓存层位、token 比例、复用间隔或验证机制。

这一现状背后的核心矛盾在于：数值求解器每步实际消费的只是模型输出的速度场（或噪声预测），并不需要任何中间隐藏层特征；但在跳过模型前向、仅凭历史精确输出预测当前输出时，如何决定复用多少「最新观测到的变化量」并不显而易见。实验表明，复用系数过小会浪费轨迹惯性，而完全复用甚至外推（$\omega > 1$）又会迅速放大色彩、对比度与结构漂移；同时，若无法控制相邻两次精确查询之间的间隔膨胀，未来轨迹一旦转向，跳过步上的预测风险便会失控。

本文选择彻底绕开模型内部特征，直接在求解器接口完成稀疏查询与输出预测：保留原始稠密求解器网格不变，仅缓存最近三次精确前向输出，把「预测高维新特征」转化为「评估已知变化方向有多可靠」。**核心 idea：用连续两次精确输出变化量之间的锐角和归一化预测跨度计算无参数的几何收缩系数来缩放最新变化量，并以最小化最坏相邻间隔膨胀为目标导出唯一连续解——几何锚点调度，从而把「复用多少」与「何时重算」统一在两行核心逻辑之中。**

## 方法详解

### 整体框架
GeoShrink 不改动预训练模型，也不改变原有求解器 $\mathcal{D}_t$ 和原始稠密噪声网格 $\{\sigma_t\}_{t=0}^T$。给定总步数 $T$ 和精确模型评估预算 $B$，方法在采样前先通过几何锚点调度确定 $B$ 个精确查询步（包含起始的连续三次引导步与终点步）；采样循环按原始网格逐步从 $t=T$ 推进到 $t=1$：遇到锚点步就执行一次真实的模型前向并更新最近三次精确输出队列，遇到非锚点步则直接通过几何收缩预测器算出近似输出并送入原求解器完成状态更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：噪声 x_T、网格 {σ_t}、总步数 T、预算 B"] --> B["几何锚点调度<br/>最小化最大相邻间隔比，投影到离散网格"]
    B --> C["按原始网格逐步循环 t = T → 1"]
    C -->|t 属于锚点集| D["真实模型前向 V_θ(x_t, σ_t, c)<br/>更新最近三次精确输出缓存"]
    C -->|t 为跳过步| E["几何收缩预测<br/>由转向角 θ 与跨度 ρ_t 计算 ω_t 并补全 v_t"]
    D --> F["原求解器更新 x_{t-1} = D_t(x_t, v_t)"]
    E --> F
    F -->|循环结束| G["输出最终样本 x_0"]
```

### 关键设计

**1. 几何锚点调度：以最小化最坏间隔膨胀分配精确查询预算**

由于推理过程中无法预知未来轨迹何时会急剧转向，跳过步上的预测风险只能通过相邻锚点间隔的相对膨胀来约束。设前向进度坐标下相邻锚点的间隔为 $h_j$，引理 1 指出：在间隔 $h_j$ 之后的下一个区间内，任何跳过步的归一化预测跨度都不会超过相邻间隔比 $h_{j+1}/h_j$。如果把所有相邻间隔比都压在 $\Gamma$ 以内，那么每一步的几何风险 $R_t$ 都被封顶在 $\Gamma^2$，收缩系数 $\omega_t$ 也拥有无模型依赖的下界 $(1+\Gamma^2)^{-1}$。

在固定总预算 $B$、总跨度 $T-1$ 以及前两次步长为 $1$（满足 $h_1=h_2=1$，确保从第 3 次精确查询后即可算出两个连续变化量）的条件下，最小化最大相邻间隔比 $\max_{2\le j\le B-2} h_{j+1}/h_j$ 存在唯一的连续最优解——等比数列：

$$h_j = r_\star^{\max(j-2, 0)},\quad j=1,\dots,B-1,\qquad \sum_{j=1}^{B-1} r_\star^{\max(j-2,0)} = T-1,\quad r_\star \ge 1$$

直觉上，初期去噪方向变化快且需要引导观测，锚点排布最密；随着步数推进，间隔按恒定公比 $r_\star$ 平滑放大，避免任何单个跳过区间突然拉得过长而引发误差爆炸。落地到离散求解器网格时，算法对连续锚点位置做保序整数投影 $\Pi_{\mathrm{grid}}$（固定首三步 $0,1,2$ 与末步 $T-1$，中间节点用偶舍入并夹紧在上下界之间），保证严格产生 $B$ 个互异的整数锚点。

**2. 几何收缩预测：用观测轨迹的转向角与跨度自适应保留最新变化量**

在任意非锚点步 $t$，系统只保存最近三次精确查询步 $t^{(3)}>t^{(2)}>t^{(1)}>t$ 的输出，由此构造最近一次变化量 $\Delta v = v_t^{(1)} - v_t^{(2)}$ 与前一次变化量 $\Delta v^- = v_t^{(2)} - v_t^{(3)}$。GeoShrink 将跳过步的预测限制在有界一维族 $v_t(\omega) = v_t^{(1)} + \omega \Delta v$（$0\le \omega \le 1$）内：相比直接线性外推（$\omega>1$），将系数限制在 $[0,1]$ 内可防止方向偏折时误差被放大；相比直接复用上一步输出（$\omega=0$），保留一部分最新变化量能沿轨迹惯性推进。

为无参数地确定 $\omega_t$，作者把 $\Delta v$ 与 $\Delta v^-$ 的单位方向视为射影直线，用二者夹角 $\theta\in[0,\pi/2]$ 的正弦平方 $\sin^2\theta = \|P_{\Delta v^-}^{\perp}\Delta v\|_2^2 / \|\Delta v\|_2^2$ 度量近期转向强度，并引入以当前更新区间中点 $\mu_t=(\sigma_t+\sigma_{t-1})/2$ 定义的归一化预测跨度 $\rho_t = (\mu_t - \sigma_t^{(1)}) / (\sigma_t^{(1)} - \sigma_t^{(2)})$。沿单位球面上的弦切方向将当前方向外推 $\rho_t$ 倍并归一化得到新方向 $\widetilde{u}_t$，再把 $\Delta v$ 先正交投影到 $\widetilde{u}_t$ 所在直线、再投影回可缓存的 $\Delta v$ 直线，这两次往返投影的唯一解恰好给出无参数收缩规则：

$$v_t = v_t^{(1)} + \frac{v_t^{(1)} - v_t^{(2)}}{1 + \rho_t^2 \sin^2\theta},\qquad \omega_t = \frac{1}{1 + \rho_t^2 \sin^2\theta}$$

这个公式把两个物理直觉直接耦合进分母的几何风险 $R_t = \rho_t^2\sin^2\theta$ 中：轨迹越直（$\sin^2\theta \approx 0$）或离最近锚点越近（$\rho_t$ 较小），$\omega_t$ 越接近 $1$，大胆沿最新变化方向前进；一旦观测到明显转向或跨越较远，$\omega_t$ 自动回落，平滑退化为更保守的零阶复用。附录进一步证明，该系数同时也是带转向惩罚的二次变分目标的唯一极小值点，且可无跨块耦合地自然推广到多模态或分组输出空间。

### 一个完整示例
以 50 步原始网格（$T=50$）配 10 次精确查询预算（$B=10$，约 $5\times$ 加速）的 FLUX.1-dev 或 HunyuanVideo 采样为例：算法首先解方程 $1 + \sum_{k=0}^{7} r_\star^k = 49$ 得到几何公比 $r_\star$，并经保序离散投影得到 10 个精确锚点，其中前 3 个锚点固定在最开始的三步（$t=50,49,48$），最后一个锚点固定在终点步（$t=1$），中间 6 个锚点间距由密到疏呈几何级数拉大。采样从 $t=50$ 启动，前三步连续执行真实前向，填满三次精确输出缓存并首次算得 $\Delta v$ 与 $\Delta v^-$；进入 $t=47$ 等跳过步时，不再调用 DiT，仅按当前步中点到最近锚点的跨度 $\rho_t$ 与两次变化量的夹角正弦平方 $\sin^2\theta$ 算出 $\omega_t \in (0,1]$，一行向量加法合成 $v_t = v_t^{(1)} + \omega_t \Delta v$，再交由原求解器按细粒度步长更新 $x_{t-1}$。每遇到下一个锚点步，模型重新精确评估一次并刷新缓存，及时校正累积偏差，直到走完完整 50 步网格输出 $x_0$。

## 实验关键数据

### 主实验
所有实验在 NVIDIA A100 上以 5 个随机种子重复评测，速度比基于不含编解码的采样延迟、以对应全步参考为基准计算。

| 模型 | 基准 | 方法 | 加速比 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 任务指标 ↑ |
|------|------|------|--------|--------|--------|---------|------------|
| SD3.5 Medium (28步) | Pick-a-Pic | TeaCache ($l=0.4$) | 2.66× | 20.872 | 0.7616 | 0.2942 | 0.7671 (ImageReward) |
| SD3.5 Medium (28步) | Pick-a-Pic | SpeCa ($\tau_0=7, \beta=0.3$) | 2.40× | 20.759 | 0.7743 | 0.2704 | 0.7873 (ImageReward) |
| SD3.5 Medium (28步) | Pick-a-Pic | ResilPhase ($\mathcal{N}=3, O=1$) | 2.76× | 18.483 | 0.7451 | 0.2921 | 0.7813 (ImageReward) |
| SD3.5 Medium (28步) | Pick-a-Pic | **GeoShrink ($B=10$)** | **2.80×** | **24.744** | **0.8450** | **0.2078** | **0.7924** (ImageReward) |
| FLUX.1-dev (50步) | Pick-a-Pic | TeaCache ($l=1.4$) | 4.82× | 18.0757 | 0.6850 | 0.4123 | 0.9207 (ImageReward) |
| FLUX.1-dev (50步) | Pick-a-Pic | ResilPhase ($\mathcal{N}=6, O=1$) | 4.97× | 18.5211 | 0.7083 | 0.3499 | 0.9219 (ImageReward) |
| FLUX.1-dev (50步) | Pick-a-Pic | **GeoShrink ($B=10$)** | **4.98×** | **21.6227** | **0.7903** | **0.2552** | **0.9468** (ImageReward) |
| HunyuanVideo (50步) | ChronoMagic-150 | TeaCache ($l=0.4$) | 4.62× | 17.620 | 0.6706 | 0.3492 | 41.1334 (MTScore) |
| HunyuanVideo (50步) | ChronoMagic-150 | ResilPhase ($\mathcal{N}=6, O=1$) | 4.98× | 19.881 | 0.6854 | 0.2878 | 42.7770 (MTScore) |
| HunyuanVideo (50步) | ChronoMagic-150 | **GeoShrink ($B=10$)** | **4.99×** | **25.317** | **0.8202** | **0.1699** | **42.9833** (MTScore) |
| HunyuanVideo (50步) | VBench | ResilPhase ($\mathcal{N}=6, O=1$) | 4.98× | 18.920 | 0.6709 | 0.3341 | 79.78 (VBench) |
| HunyuanVideo (50步) | VBench | **GeoShrink ($B=10$)** | **4.99×** | **22.8045** | **0.7925** | **0.1930** | **80.18** (VBench) |

在跨模态同 NFE 对比（GeoShrink vs. 直接减步 Direct）中，保留原始稠密求解器网格同样带来大幅收益：

| 模态 / 模型 / 基准 | 评测预算 (NFE) | 对比方法 | 核心指标对比（Direct → GeoShrink） |
|--------------------|----------------|----------|------------------------------------|
| 音视频 / MiniMax-H3 / ChronoMagic-150 | 10（原始 30 步） | Direct vs. GeoShrink | PSNR 17.49 → **24.21**；LPIPS 0.363 → **0.168**；SI-SDR -0.28 → **1.51** |
| 人体动作 / HY-Motion-1.0 / SSAE-100 | 10（原始 50 步） | Direct vs. GeoShrink | RA-MPJPE 120.62 → **5.30**；Global MPJPE 501.16 → **26.01**；VelErr 7.33 → **0.69** |
| 3D 生成 / TRELLIS / T3Bench-300 | 10（SLAT 25 步） | Direct vs. GeoShrink | Center CD2 $2.01\times 10^{-6}$ → **$1.01\times 10^{-6}$**；LPIPS 0.0094 → **0.0042** |
| 3D 生成 / Hunyuan3D-2 / GSO-100 | 25（原始 50 步） | Direct vs. GeoShrink | Surface CD2 $3.75\times 10^{-4}$ → **$1.80\times 10^{-4}$**；Normal 6.55° → **6.19°** |
| 音频生成 / TangoFlux / AudioCaps-100 | 20（原始 40 步） | Direct vs. GeoShrink | LSD 8.01 → **4.85**；MS-STFT 0.332 → **0.090**；SI-SDR 6.92 → **18.52** |
| 音乐生成 / ACE-Step / MusicCaps-100 | 30（原始 40 步） | Direct vs. GeoShrink | LSD 7.33 → **6.95**；MS-STFT 0.285 → **0.229**；SI-SDR 9.18 → **11.30** |

### 消融实验
在 SD3.5 Medium（$4\times$ 加速）上对「几何锚点调度（Geo）」与「几何收缩插值（Shrink）」做正交拆解：

| 配置 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ImageReward ↑ | 说明 |
|------|--------|--------|---------|---------------|------|
| Fixed-Linear | 9.882 | 0.4048 | 0.7023 | -1.2556 | 固定间距 + 线性外推，严重发散崩溃 |
| Geo-Linear | 15.457 | 0.6213 | 0.4148 | 0.2786 | 仅换几何锚点调度，PSNR 提升 +5.58 dB |
| Fixed-Shrink | 19.556 | 0.6923 | 0.3883 | 0.5594 | 仅换几何收缩，PSNR 提升 +9.67 dB，贡献最大 |
| **GeoShrink** | **19.851** | **0.7355** | **0.3606** | **0.6192** | 两者结合在全部 4 项指标均达最优 |

### 关键发现
- **收缩机制是防崩溃的第一主力，几何锚点负责进一步提质**：消融表中仅把线性外推换成几何收缩（Fixed-Linear → Fixed-Shrink）就让 PSNR 暴涨 9.67 dB、ImageReward 从 -1.2556 拉回 +0.5594；叠加几何锚点调度后，SSIM 再涨 0.0432、ImageReward 再涨 0.0598，验证了「限制外推风险」与「控制间隔膨胀」的互补性。
- **图像与视频保真度大幅领先内部缓存方案**：在约 $5\times$ 加速下，GeoShrink 在 FLUX.1-dev 上比最强保真基线 ResilPhase 高 3.10 dB PSNR，在 HunyuanVideo ChronoMagic-150 上高 5.44 dB PSNR，同时 VBench、MTScore 和 ImageReward 也全面领先，说明无须侵入模型内部特征也能取得更优的保真-速度帕累托前沿。
- **强时序/物理约束模态收益最惊人，部分复杂模态存在细微波动**：人体动作（HY-Motion）在 10–40 NFE 下关节与速度误差比直接减步下降数十到上百倍（40 NFE 时 RA-MPJPE 25.69 → 0.10），说明动作轨迹对删减中间求解器步高度敏感；而在 Hunyuan3D-2（如 15 NFE）和 ACE-Step 音乐生成（如 25 NFE 的 MS-STFT/SI-SDR）上，个别预算的单项指标略逊于直接减步，表明不同生成模态对输出空间插值的敏感度仍有差异。

## 亮点与洞察
- **彻底解耦骨干架构的「求解器接口」范式**：与主流特征缓存/预测（TeaCache、TaylorSeer、SpeCa）需要针对不同 DiT 逐层适配不同，GeoShrink 只读最近三次模型输出和噪声时间表，核心预测与调度逻辑几乎只有两行公式，天然可即插即用地迁移到图像、视频、音视频、动作、音频和 3D 扩散模型。
- **将高维预测降维为标量方向可信度估计**：论文用射影直线间的弦切传输与往返投影把「预测未知高维速度场」转化为「估计已有变化方向 $\Delta v$ 的保留比例 $\omega_t$」，无需任何可学习参数或校准数据集，且在理论分析中诚实指出了光滑性本身无法唯一确定未来系数（Proposition 4–5）以及与时间缩放外推的区别（Appendix C.9）。
- **由误差上界自然导出的几何锚点网格**：以往缓存调度多依赖启发式均匀间隔或经验阈值，而本文从控制最坏归一化跨度 $\max h_{j+1}/h_j$ 出发，严格证明了带引导步的等比网格是唯一连续极小极大解，这一调度思想可直接迁移到其他基于历史差分的多步 ODE/流匹配加速框架中。

## 局限与展望
- **理论假设与非单调/切向加速场景的盲区**：附录 C.9 指出，射影夹角 $\sin^2\theta$ 只对法向转向敏感，对纯切向加速（如 $g(t)=b(t)v$）完全盲视；同时 GeoShrink 故意不做时间尺度缩放（不使用 $\lambda_{q,n}\Delta v$），因此在理想仿射轨迹上并不满足仿射精确性（仅当步长相等时精确）。
- **缺少对超大压缩比下语义质量与极少步蒸馏模型的考察**：论文主要对比了与全步参考的保真度（PSNR/SSIM/LPIPS）以及同预算下的免训练缓存基线，对本身只需 4–8 步的蒸馏模型（如少步一致性/流匹配蒸馏模型）适用空间有限（因方法至少需要前 3 步引导精确查询）。
- **跨模态局部波动与自适应块级收缩的落地空间**：Hunyuan3D-2 与 ACE-Step 在少数预算下存在单项指标小幅反转，虽然附录 C.8 理论上给出了分块直和（Blockwise GeoShrink）扩展，但主实验尚未系统验证按模态（如音视频分离）或按空间/频段分块计算独立 $\omega_b$ 是否能进一步消除这些波动。

## 相关工作与启发
- **vs TeaCache / FORA / ToCa（内部特征缓存）**: 它们通过复用 DiT 内部注意力或 MLP 中间特征省计算，需要按架构定制缓存位置、阈值或 token 比例；GeoShrink 完全停留在求解器接口层，零模型侵入、零缓存显存膨胀（仅存 3 份输出），在约 $5\times$ 加速下保真度显著更高。
- **vs TaylorSeer / SpeCa / ResilPhase（内部特征预测）**: 这类方法用历史内部特征做泰勒展开、推测验证或相位外推，虽然能跨越更大步距，但仍绑定内部层结构且超参较多；GeoShrink 放弃预测完整新特征，只对输出层最新变化量做无参数几何收缩，实现极简却在 FLUX.1-dev 与 HunyuanVideo 上反超。
- **vs DPM-Solver++ / UniPC / Align Your Steps（快速数值求解器与直接减步）**: 它们通过缩短网格、改用高阶积分或优化时间表来减少 NFE，在强约束模态（如人体动作、高帧率视频）上容易因步长过大丢失细节；GeoShrink 证明「保留细粒度求解器网格 + 稀疏精确评估」往往比直接缩短网格更有效，且二者思路正交，理论上可与现有高阶求解器组合使用。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 跳出内部特征缓存定式，在求解器接口层用几何收缩与极小极大几何锚点统一免训练加速，简洁且富有几何洞察。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨图像、视频、音视频、人体动作、音频、音乐和 3D 共 7 类生成任务与 10 个主流 DiT 模型，对比和消融扎实且诚实呈现了部分指标波动。
- 写作质量: ⭐⭐⭐⭐⭐ 主文凝练直观、公式一目了然，附录对变分等价性、连续极限、边界反例和误差传播的推导严谨坦诚。
- 价值: ⭐⭐⭐⭐⭐ 真正做到「两行核心代码」即插即用、零训练且跨模态通用，对扩散 Transformer 推理部署有很高的直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] DiffSparse: Accelerating Diffusion Transformers with Learned Token Sparsity](../../ICLR2026/image_generation/diffsparse_accelerating_diffusion_transformers_with_learned_token_sparsity.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)
- [\[ICLR 2027\] AReA: Adaptive Receptive-Field Attention for Efficient High-Resolution Diffusion Transformers](area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_.md)
- [\[ICLR 2026\] Generation then Reconstruction: Accelerating Masked Autoregressive Models via Two-Stage Sampling](../../ICLR2026/image_generation/generation_then_reconstruction_accelerating_masked_autoregressive_models_via_two.md)
- [\[ICLR 2027\] Distilling Drifting Transformers with Representation Autoencoders](distilling_drifting_transformers_with_representation_autoencoders.md)

</div>

<!-- RELATED:END -->
