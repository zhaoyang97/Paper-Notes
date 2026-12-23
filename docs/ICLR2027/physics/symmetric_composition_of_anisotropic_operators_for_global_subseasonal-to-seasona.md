---
title: >-
  [论文解读] Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting
description: >-
  [ICLR 2027][物理/科学计算][次季节到季节预报] 针对现有次季节到季节（S2S）气候预报模型未能显式区分并组织纬向与经向各向异性交互的问题，本文提出无注意力机制的 AnisoCast 架构，将纬圈整体嵌入与受 Strang 算子分裂启发的权重共享对称算子组合（$\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$）相结合，在 ERA5 全球 S2S 基准上全面刷新预测精度并实现 2 倍至 5 倍以上的推理加速。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "次季节到季节预报"
  - "各向异性动力学"
  - "算子分裂"
  - "傅里叶谱混合"
  - "气候预测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting

**会议**: ICLR 2027  
**arXiv**: [2602.15040](https://arxiv.org/abs/2602.15040)  
**OpenReview**: [https://openreview.net/forum?id=tU0NdZmxRD](https://openreview.net/forum?id=tU0NdZmxRD)  
**代码**: [https://github.com/zhouziyu02/AnisoCast](https://github.com/zhouziyu02/AnisoCast)  
**领域**: 物理/科学计算  
**关键词**: 次季节到季节预报, 各向异性动力学, 算子分裂, 傅里叶谱混合, 气候预测  
**网页版**: [https://papernotes.org/ICLR2027/physics/symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/](https://papernotes.org/ICLR2027/physics/symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/)  

## 一句话总结
针对现有次季节到季节（S2S）气候预报模型未能显式区分并组织纬向与经向各向异性交互的问题，本文提出无注意力机制的 AnisoCast 架构，将纬圈整体嵌入与受 Strang 算子分裂启发的权重共享对称算子组合（$\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$）相结合，在 ERA5 全球 S2S 基准上全面刷新预测精度并实现 2 倍至 5 倍以上的推理加速。

## 研究背景与动机
全球次季节到季节（Subseasonal-to-Seasonal, S2S）气候预报致力于提前数周（2–6 周）预测全球大气状态，对能源调度、农业规划与防灾减灾至关重要。尽管数据驱动模型（如 PanguWeather、GraphCast、GenCast）在两周以内的中期天气预报中已逼近甚至超越业务数值天气预报（NWP）系统，但在进入 S2S 尺度后性能往往急剧退化：初始大气状态携带的可预报信息已大幅衰减，而海洋变化等慢变地球系统过程又尚未完全主导大气演化。为应对长时效预报挑战，近期 S2S 模型纷纷引入球面几何归纳偏置，例如 CirT 的环形分块、EIMP 的球面网格等变消息传递、TelePiT 的球谐函数遥相关建模以及 TianQuan-S2S 的傅里叶嵌入。

然而，仅仅编码球面几何结构，并不能自动规定模型应该如何分别处理并组织真实大气的各向异性动力学。全球大气环流由两类物理机制和几何属性截然不同的正交过程耦合驱动：纬向（东西向）以大尺度行星波（如 Rossby 波）传播为主，经度方向首尾相接、天然具有周期性；经向（南北向）以热量和动量的局地输运为主，纬度方向有界且非周期。现有方法采用的二维分块、等变消息传递或球谐聚合本质上仍是各向同性或隐式混合的处理方式，没有在网络骨干中显式区分两类方向操作，更没有处理二者因不可交换（$\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$）而在长时效叠加中引发的次序偏差与误差累积问题。

本文的切入角度是将计算物理中的对称算子分裂思想引入潜空间架构设计，把「保留纬圈完整性」与「方向解耦的对称交互」统一起来。**核心 idea：先通过各向异性嵌入将每条完整纬圈压缩为一个独立 token，再在骨干网络中堆叠受 Strang 分裂启发的权重共享回文结构 $\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$，用频域纬向算子建模全局波动、用门控卷积经向算子建模相邻纬圈输运，配合无均值中心化的 RMSNorm 保留背景气候态信息，从而以线性于纬度数的复杂度实现高精度全球 S2S 直接预报。**

## 方法详解

### 整体框架
AnisoCast 面向全球双周平均态直接 S2S 预报任务：给定初始时刻 $t_0$ 的全球大气状态张量 $\bm{X}_{t_0} \in \mathbb{R}^{K \times H \times W}$（涵盖 $K$ 个气象变量、$H$ 条纬线与 $W$ 个经度格点），模型在单次前向传播中直接输出第 3–4 周（第 15–28 天）和第 5–6 周（第 29–42 天）的双周平均预报场 $(\hat{\bm{Y}}_{15:28}, \hat{\bm{Y}}_{29:42})$。整体流程分为三个阶段：首先由**各向异性嵌入**将每条完整纬圈编码为一个纬圈 token，得到长度仅为 $H$ 的序列；随后送入 $L$ 层堆叠的 **Aniso Block**，在每一层内部通过**纬向与经向算子**及**权重共享对称组合**交替演化潜表示，并全程使用 **RMSNorm** 保留潜通道均值；最后由轻量级线性解码器将各纬圈的通道特征重新映射回经度维度，还原出双周目标气象场。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["初始全球大气状态<br/>K × H × W"] --> AE["各向异性嵌入<br/>Conv(1×W) 压缩整条纬圈 → H × C"]
    subgraph AB["L 层堆叠 Aniso Block（权重共享对称组合）"]
        direction TB
        Z1["纬向算子 Z<br/>通道维 FFT 复数谱混合"] --> M1["经向算子 M<br/>纬度维门控 1D 卷积"]
        M1 --> Z2["纬向算子 Z（与前层共享权重）<br/>配合 RMSNorm + LayerScale 残差"]
        Z2 --> FFN["RMSNorm + FFN 残差更新"]
    end
    AE --> AB
    AB --> DEC["线性解码器<br/>C → 2 × K × W 并 Reshape"]
    DEC --> OUT["双周平均预报场<br/>Weeks 3–4 与 Weeks 5–6"]
```

### 关键设计

**1. 各向异性嵌入：保留完整纬圈周期上下文并解耦经纬维度**

传统视觉类气象模型（如 ClimaX、FourCastNet）采用局部二维 patch 划分，不仅人为割裂了东西向跨经度边界（$-180^\circ$ 与 $180^\circ$ 实为同一子午线）的连续波动结构，还会产生数量与 $H \times W$ 成正比的 token，使后续全局交互承受巨大的计算开销。受 CirT 环形分块启发，AnisoCast 使用核尺寸为 $(1, W)$ 的二维卷积 `Conv_{1×W}` 直接扫描整条纬圈，将所有 $W$ 个经度格点与 $K$ 个变量的联合信息整体压缩进 $C$ 维潜通道，经展平与 RMSNorm 后得到形状为 $H \times C$ 的纬圈 token 序列：

$$\bm{E}^{(0)} = \mathrm{RMSN}\left(\mathrm{Flat}\left(\mathrm{Conv}_{1 \times W}(\bm{X}_{t_0})\right)\right) \in \mathbb{R}^{H \times C}$$

这一设计把经度维度的周期性结构完全内化到每个 token 的特征通道中，而把序列维度严格保留给有界的经向（纬度）空间。由此，每个纬圈 token 从第一层起就具备跨越经度边界的完整全局纬向视野，同时将骨干网络的序列长度从二维网格压缩至一维纬度数 $H$。

**2. 纬向与经向算子：面向物理特性的方向专属混合机制**

将经纬维度在表示层面解耦后，AnisoCast 在每个 Aniso Block 中分别设计了两个形态迥异的潜空间算子，而非使用通用的二维卷积或全局自注意力。针对已编码进 $C$ 维通道的纬向信息，**纬向算子** $\mathcal{Z}$ 沿通道维执行一维快速傅里叶变换，与初始化在单位值附近的可学习复数权重 $\bm{W}_{\mathcal{Z}} \in \mathbb{C}^C$ 做逐元素乘积（同时调制幅值与相位），再通过逆变换回到特征空间：

$$\mathcal{Z}(\bm{E}^{(l-1)}) = \mathrm{iFFT}\left(\bm{W}_{\mathcal{Z}} \odot \mathrm{FFT}(\bm{E}^{(l-1)})\right)$$

这种全局谱混合使每个输出通道都能以 $\mathcal{O}(C \log C)$ 的代价捕获整条纬圈内的长程波状依赖。与之互补，**经向算子** $\mathcal{M}$ 沿纬度序列维度 $H$ 滑动，采用两个核大小为 $k$（默认 $k=7$）的一维卷积构造门控结构，并经线性投影矩阵 $\bm{W}_{\mathrm{proj}}$ 输出：

$$\mathcal{M}(\bm{E}^{(l-1)}) = \left(\mathrm{Conv}(\bm{E}^{(l-1)}) \odot \sigma(\mathrm{Conv}_{\mathrm{gate}}(\bm{E}^{(l-1)}))\right)\bm{W}_{\mathrm{proj}}$$

Sigmoid 门控能够根据不同纬度带的动力学状态自适应调节相邻纬圈间的信息输运强度。由于两个算子彻底弃用了纬圈间的两两自注意力，单层骨干的计算复杂度降至 $\mathcal{O}(H(C^2 + C\log C + Ck))$，严格线性于纬度数 $H$ 且与经度分辨率 $W$ 无关。

**3. 权重共享对称组合：借鉴 Strang 分裂抑制不可交换误差累积**

大气演化可抽象为纬向动力学 $\mathcal{A}$ 与经向输运 $\mathcal{B}$ 的耦合流 $\partial \mathbf{u}/\partial t = (\mathcal{A}+\mathcal{B})\mathbf{u}$。在离散化线性近似下，两类算子通常不可交换（$\mathbf{A}\mathbf{B} - \mathbf{B}\mathbf{A} \neq \mathbf{0}$）。若像一阶 Lie-Trotter 分裂那样简单顺序串联，单步局部截断误差为 $\mathcal{O}(\tau^2)$，且在长时效多次复合下易引入系统性次序偏差。相比之下，二阶对称的 Strang 分裂 $\exp(\frac{\tau}{2}\mathbf{A})\exp(\tau\mathbf{B})\exp(\frac{\tau}{2}\mathbf{A})$ 保持时间反演对称性，将单步局部误差压缩至 $\mathcal{O}(\tau^3)$。受此启发，Aniso Block 在潜空间构造了外层纬向算子**共享权重**的回文对称组合，再接标准前馈网络（FFN）与 LayerScale 残差缩放：

$$\bm{E}' = \bm{E}^{(l-1)} + \bm{\gamma}_1 \odot \left(\mathcal{Z} \circ \mathrm{RMSN} \circ \mathcal{M} \circ \mathrm{RMSN} \circ \mathcal{Z}\right)\left(\mathrm{RMSN}(\bm{E}^{(l-1)})\right)$$

$$\bm{E}^{(l)} = \bm{E}' + \bm{\gamma}_2 \odot \mathrm{FFN}\left(\mathrm{RMSN}(\bm{E}')\right)$$

将两次 $\mathcal{Z}$ 的参数强制共享，一方面在结构上对应对称分裂中前后两半步使用同一生成元，消除了方向次序偏差并减少了参数冗余；另一方面通过消融实验也证实，权重共享不仅优于非共享的 $\mathcal{Z}_1 \circ \mathcal{M} \circ \mathcal{Z}_2$，且 $\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$ 的外纬内经排布稳定优于反向对称的 $\mathcal{M} \circ \mathcal{Z} \circ \mathcal{M}$。

**4. 全程采用 RMSNorm 替代 LayerNorm：保留零频背景态信息**

尽管主流 S2S Transformer 架构普遍采用 LayerNorm，但作者在附录 C 中从通道频谱视角指出：LayerNorm 的减均值操作会精确抹除潜表示离散傅里叶谱中的零频分量（$\mathcal{F}(\mathrm{LN}_0(\bm{z}))_0 = 0$），而对于依赖大尺度背景场与慢变均态的 S2S 气候预报而言，每个纬圈 token 的通道均值往往携带关键的背景气候态信息。RMSNorm 仅按均方根缩放特征而不做均值中心化，从而以统一的正常数因子完整保留了包括零频在内的全部通道谱系数。在嵌入层与 Aniso Block 内外全程采用 RMSNorm，显著提升了长时效预报精度。

### 损失函数 / 训练策略
AnisoCast 采用端到端直接预测范式，通过单层线性解码器将最终潜表示 $\bm{E}^{(L)} \in \mathbb{R}^{H \times C}$ 映射至 $2 \times K \times W$ 并重塑为两个双周目标场，直接最小化第 3–4 周与第 5–6 周的纬度加权均方误差之和：

$$\mathcal{L} = \frac{1}{2KHW}\left(\left\|\hat{\bm{Y}}_{15:28} - \bm{Y}_{15:28}\right\|_{\mathcal{L}_2}^2 + \left\|\hat{\bm{Y}}_{29:42} - \bm{Y}_{29:42}\right\|_{\mathcal{L}_2}^2\right)$$

其中纬度权重为 $w_h = \cos(\varphi_h)$ 以校正球面经纬网格向两极收敛造成的面积畸变。实现细节上，最终配置选取 $L=7$ 层 Aniso Block、潜维度 $C=256$、经向卷积核 $k=7$、解码器深度 1、MLP 扩展比 4.0、dropout 0.1，总参数量约 16.58M。模型在 8 张 NVIDIA H20 80G GPU 上以全局 batch size 256 训练 20 个 epoch，使用 AdamW 优化器（权重衰减 $10^{-5}$、梯度裁剪 1.0）与余弦退火学习率（$10^{-3} \to 10^{-4}$）；训练开启 FP16 混合精度，但纬向算子内的 FFT 运算强制使用 FP32 以保障数值稳定性。

## 实验关键数据

### 主实验
实验基于 ERA5 再分析数据集（重采样至 $1.5^\circ$ 分辨率即 $121 \times 240$ 网格，包含 10 层等压面共 60 个高空变量与 3 个地表变量，总计 $K=63$），采用 1979–2016 年训练、2017 年验证、2018 年测试的标准时间划分（附录 F.2 另扩展至 2018–2019 两年测试）。下表摘录表 1 中代表性基线与 AnisoCast 在 7 个核心变量上的纬度加权 RMSE（越低越好）对比：

| 模型 | 时效 | z500 (gpm) | z850 (gpm) | t500 (K) | t850 (K) | t2m (K) | u10 (m/s) | v10 (m/s) |
|------|------|-----------|-----------|----------|----------|---------|-----------|-----------|
| ECMWF (NWP) | Weeks 3–4 | 63.674 | 42.349 | 2.067 | 2.391 | **3.232** | N/A | N/A |
| PanguWeather | Weeks 3–4 | 66.224 | 37.959 | 2.271 | 2.569 | N/A | 2.431 | 1.984 |
| CirT | Weeks 3–4 | 55.505 | 34.345 | 1.931 | 2.265 | 5.478 | 2.253 | 1.873 |
| TelePiT | Weeks 3–4 | 59.772 | 35.199 | 2.035 | 2.448 | 4.002 | 2.122 | 1.746 |
| TianQuan-S2S | Weeks 3–4 | 53.212 | 34.662 | 1.898 | 2.232 | 3.286 | 2.022 | 1.885 |
| OmniCast | Weeks 3–4 | 54.423 | 35.561 | 1.992 | 2.341 | 3.366 | 2.213 | 1.903 |
| **AnisoCast (本文)** | **Weeks 3–4** | **51.956** | **33.453** | **1.824** | **2.145** | 3.255 | **1.994** | **1.621** |
| ECMWF (NWP) | Weeks 5–6 | 68.116 | 45.330 | 2.177 | 2.511 | 4.080 | N/A | N/A |
| CirT | Weeks 5–6 | 55.214 | 33.940 | 1.920 | 2.265 | 5.652 | 2.251 | 1.826 |
| TelePiT | Weeks 5–6 | 58.770 | 35.164 | 1.953 | 2.451 | 4.056 | 2.120 | 1.750 |
| TianQuan-S2S | Weeks 5–6 | 54.623 | 35.551 | 1.991 | 2.368 | 3.446 | 2.121 | 1.908 |
| OmniCast | Weeks 5–6 | 55.522 | 36.015 | 1.991 | 2.340 | 3.347 | 2.326 | 1.912 |
| **AnisoCast (本文)** | **Weeks 5–6** | **52.268** | **33.437** | **1.830** | **2.156** | **3.231** | **1.993** | **1.606** |

在异常相关系数（ACC）上，AnisoCast 在两个预测窗口的全部 7 个变量上均取得第一（例如 Weeks 3–4：z500 达 0.982、t2m 达 0.982、u10 达 0.872、v10 达 0.783；Weeks 5–6：z500 达 0.982、u10 达 0.873、v10 达 0.786）。效率方面，在 batch size 1、隐藏维 256 的统一测试下，AnisoCast 的 FLOPs 最低，推理速度相比 CirT 提升超 $2\times$，相比 ClimaX 提升超 $5\times$。

### 消融实验
下表整理自附录表 7（Weeks 3–4 与 Weeks 5–6 关键变量 RMSE，越低越好），定量验证各组件与排布选择的贡献：

| 配置 | W3–4 z500 | W3–4 t2m | W3–4 v10 | W5–6 z500 | W5–6 t2m | 说明 |
|------|-----------|----------|----------|-----------|----------|------|
| **Full AnisoCast ($\mathcal{Z}\circ\mathcal{M}\circ\mathcal{Z}$)** | **51.956** | **3.255** | **1.621** | **52.268** | **3.231** | 完整模型 |
| w/o AE（经度平均池化替代） | 57.088 | 6.801 | 2.531 | 56.368 | 5.033 | 丢失经度相关结构，地表温度误差翻倍 |
| w/o ZO（改为 $\mathcal{M}\circ\mathcal{M}$） | 61.207 | 4.061 | 3.441 | 61.543 | 3.889 | 缺失纬向谱混合，高空与风场大幅退化 |
| w/o MO（改为 $\mathcal{Z}\circ\mathcal{Z}$） | 64.218 | 4.119 | 3.121 | 62.872 | 3.771 | 缺失经向跨纬交互，z500 掉点最严重 |
| w/ unshared ZO（$\mathcal{Z}_1\circ\mathcal{M}\circ\mathcal{Z}_2$） | 54.124 | 3.421 | 1.822 | 55.213 | 3.501 | 破坏对称权重共享，所有指标均变差 |
| w/o RN, w/ LN（替换为 LayerNorm） | 62.948 | 4.047 | 3.302 | 63.318 | 4.107 | 均值中心化抹除零频，退化幅度接近去算子 |
| $\mathcal{M}\circ\mathcal{Z}\circ\mathcal{M}$（反向对称） | 52.366 | 3.292 | 1.790 | 54.447 | 3.341 | 同样对称但弱于 $\mathcal{Z}\circ\mathcal{M}\circ\mathcal{Z}$ |

### 关键发现
- **方向互补性与 RMSNorm 贡献最突出**：去掉经向算子（w/o MO）导致 Weeks 3–4 的 z500 RMSE 从 51.956 飙升至 64.218；去掉纬向算子（w/o ZO）使 v10 RMSE 翻倍至 3.441；令人意外的是，仅将 RMSNorm 换回常规 LayerNorm 就使 z500 RMSE 恶化至 62.948，直接印证了零频背景信息在 S2S 预测中的关键作用。
- **对称权重共享与直接预测范式均具显著增益**：不共享外层纬向算子权重（w/ unshared ZO）在所有变量上均劣于共享版本，而直接预测双周均值相比自回归滚动平均（附录表 8，AR 的 Weeks 3–4 z500/t2m RMSE 为 56.122/5.881）大幅减少了长时效误差累积。
- **跨分辨率、跨年份与高纬度稳健性**：在 $5.625^\circ$、$1.5^\circ$ 与 $0.25^\circ$ 三种网格分辨率下 AnisoCast 均居首位（附录表 6）；剔除 $|\phi| > 60^\circ$ 高纬极区后仍全面领先 CirT、EIMP 与 TelePiT（附录 F.6），且在 2018–2019 跨年测试集、总降水量 TCC 及极端事件指标（CSI/SEDI）上均保持最优。

## 亮点与洞察
- **用对称算子分裂指导神经网络块结构**：将 Strang 分裂的 $\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$ 转化为共享权重的回文块，不仅在物理直觉上呼应纬向波动与经向输运的非对易耦合，还以极简结构避免了自注意力的二次复杂度。
- **从频谱角度揭示 RMSNorm 在气候建模中的本质优势**：作者指出 LayerNorm 的减均值操作等价于将潜通道 DFT 的零频系数强制置零，而气候长时效预报高度依赖背景均态，这一洞察对所有需要保留绝对基线或背景场信息的物理时空预测模型都具有直接迁移价值。
- **跨维度正交建模范式的可迁移性**：先将周期维度整体投影进通道并用 FFT 混合、再沿有界维度做局地门控卷积的设计，可直接迁移到海洋环流预测、圆柱/环形几何物理仿真（如等离子体或旋转流体）以及具有显著周期-非周期双轴特征的时空场预测任务中。

## 局限与展望
- **确定性回归缺乏概率不确定性建模**：作者在附录 I 中明确指出，当前模型采用确定性 MSE 目标，无法输出集合离散度或概率预报技巧评分，而 S2S 尺度受大气混沌主导，未来需结合扩散模型或集合框架量化不确定性。
- **缺乏过程导向的气候动力学诊断**：当前评估集中在网格级 RMSE、ACC、TCC 与极端事件指标，尚未对 Madden-Julian 振荡（MJO）传播技巧、阻塞高压或具体遥相关模态保真度进行系统诊断。
- **未引入海-陆-冰慢变外强迫与复杂边界条件**：模型当前仅以 63 个大气变量作为输入，未显式耦合海温（SST）、土壤湿度或海冰等 S2S 核心可预报性来源，在更长季节尺度上仍有明显扩展空间；此外，直接预测双周平均无法在单次前向中同时给出高时间分辨率的逐日演化（需单独训练逐日模型）。

## 相关工作与启发
- **vs CirT**：两者都将整条纬圈压缩为单个 token 以契合球面周期边界，但 CirT 在纬圈序列上使用 $\mathcal{O}(H^2 C)$ 的全局自注意力且未按方向解耦算子；AnisoCast 用频域纬向算子与门控经向卷积替代注意力，在精度更高的同时取得超 $2\times$ 推理加速。
- **vs TelePiT & EIMP**：TelePiT 结合球谐函数与神经 ODE 建模遥相关，EIMP 借助球面网格等变消息传递约束旋转对称性，但二者均未在网络骨干中显式构造纬向-经向的对称算子分裂组合；AnisoCast 证明显式方向解耦在 S2S 基准上更简单高效且误差更低。
- **vs TianQuan-S2S & OmniCast**：TianQuan-S2S 引入气候态先验与噪声注入，OmniCast 采用潜空间掩码扩散统一多时间尺度预报；AnisoCast 仅凭纯架构层面的各向异性归纳偏置，无需外部气候态输入或昂贵扩散采样，即可在双周 S2S 指标上取得全面优势。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将大气物理中的非对易算子分裂自然转化为轻量级权重共享对称神经网络块，并给出 RMSNorm 零频保留的清晰谱解释。
- 实验充分度: ⭐⭐⭐⭐⭐ 在统一协议下全面对比业务 NWP 与 9 个数据驱动基线，覆盖多随机种子、跨年、分月、多分辨率、去极区、频谱残差、极端事件及详尽消融。
- 写作质量: ⭐⭐⭐⭐⭐ 物理动机与架构设计一一对应，行文克制诚实（明确区分潜空间类比与严格物理积分，并透明交代基线复现差异）。
- 价值: ⭐⭐⭐⭐⭐ 以 16.58M 参数和线性复杂度树立了全球 S2S 预报新标杆，其各向异性算子组合与归一化分析对科学机器学习具有普遍启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] PhyOceanCast: Global Ocean Forecasting with Physics-Informed Diffusion](../../CVPR2026/physics/phyoceancast_global_ocean_forecasting_with_physics-informed_diffusion.md)
- [\[ICML 2026\] Scaling Laws of Global Weather Models](../../ICML2026/physics/scaling_laws_of_global_weather_models.md)
- [\[NeurIPS 2025\] A Probabilistic U-Net Approach to Downscaling Climate Simulations](../../NeurIPS2025/physics/a_probabilistic_unet_approach_to_downscaling_climate_simulat.md)
- [\[ICLR 2026\] GeoFAR: Geography-Informed Frequency-Aware Super-Resolution for Climate Data](../../ICLR2026/physics/geofar_geography-informed_frequency-aware_super-resolution_for_climate_data.md)
- [\[ICLR 2027\] SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing](spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing.md)

</div>

<!-- RELATED:END -->
