---
title: >-
  [论文解读] AReA: Adaptive Receptive-Field Attention for Efficient High-Resolution Diffusion Transformers
description: >-
  [ICLR 2027][图像生成][高分辨率图像生成] 本文提出免训练的自适应感受野注意力机制 AReA，让 DiT 的注意力范围随去噪进程从全局粗粒度池化平滑过渡到内容自适应的局部收缩窗口，在不修改 RoPE 且无额外参数的情况下，在 $6144^2$ 分辨率下实现最高 $3.2\times$ 加速并显著提升高分辨率生成质量与结构一致性。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "高分辨率图像生成"
  - "扩散模型"
  - "自适应感受野注意力"
  - "免训练推理"
  - "Transformer"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AReA: Adaptive Receptive-Field Attention for Efficient High-Resolution Diffusion Transformers

**会议**: ICLR 2027  
**arXiv**: [2610.17227](https://arxiv.org/abs/2610.17227)  
**OpenReview**: [https://openreview.net/forum?id=Jn2Vq1iyPC](https://openreview.net/forum?id=Jn2Vq1iyPC)  
**项目页**: [https://rajabi2001.github.io/area/](https://rajabi2001.github.io/area/)  
**领域**: 图像生成  
**关键词**: 高分辨率图像生成, 扩散模型, 自适应感受野注意力, 免训练推理, 扩散 Transformer  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_/](https://papernotes.org/ICLR2027/image_generation/area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_/)  

## 一句话总结
本文提出免训练的自适应感受野注意力机制 AReA，让 DiT 的注意力范围随去噪进程从全局粗粒度池化平滑过渡到内容自适应的局部收缩窗口，在不修改 RoPE 且无额外参数的情况下，在 $6144^2$ 分辨率下实现最高 $3.2\times$ 加速并显著提升高分辨率生成质量与结构一致性。

## 研究背景与动机
文本到图像扩散 Transformer（DiT，如 FLUX.1、Qwen-Image）在原生训练分辨率上表现出色，但直接外推到更高分辨率时，生成速度急剧下降，且画面频繁出现布局崩塌、主体重复和细节模糊。现有免训练高分辨率生成方法主要分为两派：一派采用多阶段引导（如 HiFlow、I-Max、ScaleDiff），先在低分辨率生成再上采样精修，但最终细节与构图受限于低分辨率锚点，本质上接近生成式超分；另一派尝试单阶段端到端外推（如 DyPE、UltraImage、SigMa、SEGA），通过缩放旋转位置编码（RoPE）频率把超长距离映射回训练区间，但这类方法强绑定 RoPE 架构，且依然在每一步执行全图全局注意力，计算开销依然是二次方的。

作者指出，高分辨率生成的低效与伪影其实是同一个根源：在所有去噪步上机械地使用均匀全图注意力。当图像边长扩大 $k$ 倍时，全图注意力从两个维度把模型推出训练分布——一是查询与键的相对距离超出训练范围，二是每个查询关注的键数量暴增 $k^2$ 倍，导致 softmax 权重被严重稀释。RoPE 外推方法只解决了距离维度，对键数量膨胀束手无策。更关键的是，作者在 FLUX.1 上的统计表明，去噪过程天然是从粗到细的：主导注意力（$\ge 1/4$ 最大权重）的加权平均查询-键距离在去噪后期收缩了 $5.5\times$。早期步骤需要全局视野来确定构图，后期步骤只需局部邻域来打磨纹理，每步都做全图注意力既浪费算力又破坏分布一致性。

基于这一观察，本文不再去魔改位置编码，而是直接让注意力机制的感受野顺应去噪的粗到细规律动态演化。**核心 idea：将高分辨率 DiT 的去噪过程按噪声水平划分为两阶段——早期用跨尺度粗注意力对下采样 KV 建立全局构图，后期用逐步收缩、结合小波内容拆分、边界 Halo 与全局 KV 桥接的局部窗口注意力精修细节，从源头上同时压低距离与键数量的分布外暴露和二次方计算成本。**

## 方法详解

### 整体框架
AReA 是一种免训练、即插即用的 DiT 注意力调度机制，输入目标分辨率的噪声潜变量与文本条件，全程不执行全分辨率全图注意力，也不修改 RoPE 频率。模型以噪声水平 $\sigma^\star$（而非固定步数，以适配不同采样器与噪声调度）作为阶段切换点：前 $S_c$ 步（噪声高于 $\sigma^\star$）运行阶段 I 的跨尺度粗注意力，用全分辨率查询关注逐步细化的池化 KV，以原生训练分辨率的坐标尺度建立全局布局；后 $S_d = S - S_c$ 步运行阶段 II 的自适应窗口细注意力，在成本预算约束下让局部窗口从大到小几何收缩，并用 DWT 细节图拆分平滑区窗口、用随机宽度 Halo 消除接缝、用全局 KV 桥接防止跨窗口主体重复。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["目标高分辨率噪声潜变量<br/>+ 文本条件"] --> B["跨尺度粗注意力（阶段 I）<br/>全分辨率 Q 关注 f×f 中心池化 KV<br/>f 随步数线性递减至 2"]
    B -->|"噪声降至 σ*"| C
    subgraph C["自适应窗口细注意力（阶段 II）"]
        direction TB
        C1["成本受限的几何收缩窗口<br/>随机平移边界 + 中心加权融合"] --> C2["基于 DWT 细节图的内容自适应拆分<br/>平滑区一分为四，高细节区保留原尺寸"]
        C2 --> C3["边界 Halo 与全局 KV 桥接<br/>扩展随机邻域环与高区分度全局寄存器"]
    end
    C --> D["高分辨率生成图像"]
```

### 关键设计

**1. 跨尺度粗注意力（阶段 I）：在原生训练分布内低成本建立全局构图**

高分辨率去噪早期必须让每个 token 看到全图以确定布局，但直接做全分辨率全局注意力会同时触发 $O(N^2)$ 算力爆炸与相对位置越界。AReA 保持查询 $Q$ 处于全分辨率（因此输出天然全分辨率，无需上采样），仅将图像键 $K$ 和值 $V$ 按 $f \times f$ 分块池化，文本 token 保持不变。与常见的均值池化不同，作者发现直接平均块内多个键会保留所有 token 的公共分量、却按比例压扁区分不同区域的特异性分量，导致注意力变糊；因此 AReA 采用无内容偏置的块中心采样，直接抽取每个 $f \times f$ 块中心位置的真实 $(K, V)$ 对。同时，为了不让池化后的键保留超纲坐标，AReA 将池化键放在 $(W/f) \times (H/f)$ 的粗网格上，并把全分辨率查询坐标同步缩放 $1/f$，让 RoPE 相对距离严格落在训练区间内。

池化因子 $f$ 的取值同样存在两难：固定在匹配原生分辨率的 $f_0$（例如 $4096^2$ 下 $f_0=4$）虽在分布内，但过粗的 $64 \times 64$ 网格无法分辨物体边界；一开始就用 $f=2$ 则让布局在超原生尺度上形成，引发主体重复。因此 AReA 引入线性递减的池化斜坡，从初始 $f_0$（满足 $\max(H,W)/f_0 \le P$ 的最小网格公约数，$P=64$）逐步降至下限 $f_{\min}=2$：

$$\tilde{f}_t = f_0 + \frac{t - 1}{S_c - 1}(f_{\min} - f_0), \qquad t = 1, \dots, S_c$$

每步将 $\tilde{f}_t$ 对齐到不超过上一步且能整除网格高宽的最近公约数（如 $4096^2$ 时为 $[4,4,4,4,2,2,2,2]$）。早期先在原生尺度锁定整体构图，随后在更细网格上勾勒物体轮廓，既把阶段 I 的注意力成本压到全图注意力的 $1/f_t^2$，又为阶段 II 交接清晰的结构基底。

**2. 成本受限的几何收缩窗口（阶段 II 基础调度）：顺应注意力局部化并避免窗口重叠反噬**

当噪声降至 $\sigma^\star$（FLUX.1 为 0.89，前 8 步；Qwen-Image 为 0.86，前 20 步）后，全局构图已定型，继续池化会抹掉局部纹理。阶段 II 转入局部窗口注意力，但如果一开始就用 $64 \times 64$ 小窗口，相邻区域缺乏协调会碎裂；而盲目缩小窗口也未必省算力，因为窗口数 $N(w) = \lceil H/w \rceil \times \lceil W/w \rceil$ 是阶跃函数，一旦 $w$ 跨过整除点，多出的一行一列重叠窗口会让相对计算量 $C(w) = N(w) w^4 / (HW)^2$ 不降反升（例如 $256^2$ 网格上 $w=127$ 的开销是 $w=128$ 的两倍多，而 $w \ge 182$ 甚至比全图注意力更贵）。

为此，AReA 首先挑选满足 $C(w) < 1$ 且 $N(w) > 1$ 的最大窗口作为起始尺寸 $w_{\text{start}}$（方形网格上约为边长的 $70\%$，如 $256^2$ 上为 181），随后在剩余 $S_d$ 步中按几何级数收缩到原生训练尺寸 $w_{\min} = 64$：

$$w_t = w_{\text{start}} \left(\frac{w_{\min}}{w_{\text{start}}}\right)^{\frac{t - 1}{S_d - 1}}, \qquad t = 1, \dots, S_d$$

取整后额外施加三条硬约束：单步成本不超过首步 $C(w_{\text{start}})$、尺寸严格递减、且为后续步预留足够整数空间。重叠区域的 token 输出采用偏向窗口中心的加权平均，并在每步随机平移内部窗口边界，避免在固定位置累积接缝。

**3. 基于 DWT 细节图的内容自适应拆分：把算力从平滑背景挪向复杂前景**

均匀窗口平铺对天空、纯色背景和复杂人脸一视同仁，造成了明显的空间冗余。AReA 在每个阶段 II 步骤对当前隐状态计算 3 层可分离 Haar 离散小波变换（DWT）：先取各 patch 跨通道的标准差（避免均值抵消正负边缘响应）再减去空间均值，随后在三层小波上累加高频细节能量 $|D_v| + |D_h| + |D_d|$，并按 $2^{-\ell}$ 加权上采样以优先精确定位精细边缘，归一化后得到细节图 $E$。

为了不在早期噪声尚均匀时误拆分，AReA 用细节图在 $w_t/2$ 粒度上的变异系数 $u = \mathrm{std}(\bar{E})/\mathrm{mean}(\bar{E})$ 做门控，将最多 $\lfloor \alpha N(w_t) \rfloor$ 个得分处于最低一半且严格低于均值的平滑窗口各拆分为 4 个半边长象限，而高细节窗口保持原尺寸 $w_t$。拆分前会校验包含文本 token 在内的总成本 $(T + n_k)^2$ 不超过基础平铺预算（只要窗口内图像 token 数 $n > 2T$，拆分即可显著省算力），并对重叠度超过 $80\%$ 的相邻拆分象限做贪心合并，防止冗余计算。

**4. 边界 Halo 与全局 KV 桥接：极低开销消除窗口接缝与跨区重复**

局部窗口注意力存在两个经典顽疾：一是窗口边缘 token 看不到边界另一侧，即便加权融合仍会在天空等平滑区留下隐约接缝；二是不同窗口彼此隔离，可能在不同角落重复画出相似小物体。AReA 通过只扩展 $K, V$、不改变 $Q$ 的非对称设计一次性解决这两个问题：

针对接缝，**边界 Halo** 为每个窗口的键和值向外扩展一圈宽度为 $\delta$ 的邻域 token。为了防止固定宽度只是把断层往外平移，每步每个窗口从 $\{0, \dots, \delta_{\max}\}$（默认 $\delta_{\max}=8$）中随机采样 $\delta$；由于邻域只作键值不作查询，其计算开销仅为 $w^2(w+2\delta)^2$，远低于直接放大窗口的 $(w+2\delta)^4$。针对主体重复，**全局 KV 桥接**在每个阶段 II 步骤用未旋转键偏离全图均值的平方距离 $s_i = \|k_i - \bar{k}\|_2^2$ 衡量区分度，在覆盖全图的 $8 \times 8$ 空间网格内均匀挑选窗口外的高分真实 token（保留其原始 RoPE 旋转后的 $K$ 和未旋转的 $V$），按窗口尺寸比例 $R = (\rho w_t)^2$（默认 $\rho=0.5$）追加进同一 softmax 中。窗口内的每个查询因此可以在单次注意力内自适应权衡局部细节与全局上下文，若扩展后某步开销超过全图注意力则自动缩减 Halo 与桥接数量，严格守住加速底线。

### 一个完整示例
以 FLUX.1 生成 $4096 \times 4096$ 图像（patch 网格 $256 \times 256$，共 65,536 个图像 token，总步数 28 步）为例：前 8 步处于阶段 I，池化因子按 $[4,4,4,4,2,2,2,2]$ 变化——前 4 步所有 65K 查询只关注 $64 \times 64$（4K 个）原生尺度池化键，后 4 步关注 $128 \times 128$（16K 个）池化键，8 步总注意力成本仅相当于 1.25 次全图注意力；噪声降至 $\sigma^\star=0.89$ 后进入 20 步阶段 II，窗口边长从 181 逐步收缩至 64（$181 \to 171 \to \dots \to 64$），纯窗口总成本约 6.61 次全图注意力。随着后期 DWT 门控打开，平滑区窗口被一分为四、最多砍掉 $35\%$ 的键数量，恰好抵消全局 KV 桥接（约 $+25\%$）和 Halo 的增量，全程任意查询关注的图像键数始终不超过 40K，端到端耗时从全图注意力的 314 秒降至 151 秒。

## 实验关键数据

### 主实验
在 Aesthetic-4K（195 条提示词）上对比 FLUX.1 和 Qwen-Image 的直接高分辨率推理基线（部分代表分辨率，完整数据见原文 Table 1）：

| 模型与分辨率 | 方法 | Latency (s) $\downarrow$ | ImageReward $\uparrow$ | Aesthetic $\uparrow$ | CLIP $\uparrow$ | PickScore $\uparrow$ | FID $\downarrow$ | $\text{FID}_p$ $\downarrow$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FLUX.1 $4096 \times 4096$ | Base | 314 | -0.7177 | 5.80 | 25.72 | 20.34 | 179.8 | 112.0 |
| FLUX.1 $4096 \times 4096$ | DyPE | 314 | 1.1070 | 6.32 | 28.98 | 22.79 | 155.2 | 95.4 |
| FLUX.1 $4096 \times 4096$ | SEGA | 319 | 1.2702 | 6.31 | 29.16 | 23.16 | 150.6 | 71.8 |
| FLUX.1 $4096 \times 4096$ | **AReA (本文)** | **151** | **1.3250** | **6.37** | **29.71** | **23.31** | **148.5** | **58.2** |
| FLUX.1 $5120 \times 5120$ | Base | 685 | -1.8620 | 5.15 | 19.32 | 18.68 | 252.7 | 212.5 |
| FLUX.1 $5120 \times 5120$ | SEGA | 693 | 1.1143 | 6.25 | 29.16 | 22.86 | 155.7 | 85.0 |
| FLUX.1 $5120 \times 5120$ | **AReA (本文)** | **269** | **1.2319** | **6.29** | **29.34** | **22.94** | **152.1** | **63.3** |
| Qwen-Image $4096 \times 4096$ | Base | 902 | -0.1313 | 5.95 | 27.20 | 20.84 | 167.9 | 77.2 |
| Qwen-Image $4096 \times 4096$ | SEGA | 906 | 1.4548 | 6.47 | **29.83** | **23.65** | 147.4 | 65.6 |
| Qwen-Image $4096 \times 4096$ | **AReA (本文)** | **487** | **1.4847** | **6.49** | 29.62 | 23.53 | **147.3** | **55.3** |
| Qwen-Image $5120 \times 5120$ | SEGA | 2020 | 1.4192 | 6.42 | **29.90** | **23.72** | 149.2 | 63.4 |
| Qwen-Image $5120 \times 5120$ | **AReA (本文)** | **862** | **1.4540** | **6.50** | 29.80 | 23.27 | **146.7** | **55.8** |

在作者新构建的 1,000 条复杂场景基准 HRGen-1K（FLUX.1 $4096 \times 4096$）上，AReA 全面领先所有基线：ImageReward 达 **0.6001**（次优 SEGA 为 0.4422），IS 达 **13.90**（SEGA 为 11.99），CLIP / PickScore / HPSv2 均居第一。在 $6144 \times 6144$ 极端分辨率下，AReA 在 FLUX.1 和 Qwen-Image 上分别达到 **$3.2\times$** 和 **$2.9\times$** 推理加速。

### 消融实验
在 FLUX.1 $4096 \times 4096$（Aesthetic-4K）上的系统消融（原文 Table 3 & Table 4）：

| 配置 | Latency (s) $\downarrow$ | ImageReward $\uparrow$ | Aesthetic $\uparrow$ | MUSIQ $\uparrow$ | CLIP $\uparrow$ | FID $\downarrow$ | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| **AReA (完整模型)** | 151 | **1.32** | 6.37 | 45.22 | 29.71 | **148.50** | 速度与质量最佳平衡 |
| w/o 阶段 I（改全图注意力） | 201 | -0.41 | 5.85 | 38.06 | 26.63 | 171.42 | 构图崩塌，掉点最大 |
| 阶段 I 固定 $f=2$ | 165 | 1.23 | 6.27 | 46.67 | 29.13 | 152.08 | 早期超分布导致主体重复 |
| 阶段 I 固定 $f=4$（无斜坡） | 142 | 1.27 | 6.38 | 44.72 | 29.63 | 154.21 | 边界过粗，物体易粘连 |
| 阶段 I 改均值池化（替代中心采样） | — | 1.23 | 6.30 | 44.93 | 29.28 | 152.78 | 键方向趋同，细节发糊 |
| w/o 阶段 II（改全图注意力） | 248 | 1.10 | 6.35 | 40.67 | 28.78 | 155.44 | 速度大降且局部细节变糊 |
| 阶段 II 固定小窗口 ($w=64$) | 123 | 1.26 | 6.43 | 45.26 | 29.78 | 152.15 | 画面碎裂成不一致区块 |
| w/o 全局 KV 桥接 | 133 | 1.32 | 6.25 | 45.38 | 29.11 | 161.25 | 跨区重复严重，FID 恶化 12.75 |
| w/o Halo | 145 | 1.32 | 6.34 | 45.28 | 29.64 | 148.76 | 定量接近，但平滑区出现接缝 |
| w/o DWT 拆分 | 187 | 1.31 | 6.35 | 45.06 | 29.53 | 149.63 | 质量略降且耗时增加 24% |

### 关键发现
- **阶段 I 对全局构图起决定性作用**：去掉阶段 I 后 ImageReward 从 1.32 暴跌至 -0.41、FID 飙升至 171.42，说明没有原生尺度的全局构图锚定，后期局部窗口会各自为政。
- **阶段 II 不仅为了提速，还能提升局部锐度**：去掉阶段 II 改用全图注意力后，不仅耗时从 151s 涨到 248s，MUSIQ 也从 45.22 跌至 40.67，印证了后期全图注意力会因键数量过多稀释权重而模糊细节。
- **分布外暴露定量分析（Appendix G）揭示了 RoPE 外推的盲区**：在 $4096^2$ 上，SEGA 几乎完全消除了距离越界，但键数量暴露仍为 1.0；AReA 将距离和键数量两项暴露同步压低约 60%（降至 0.37 和 0.39），生成分布与原生分辨率输出的 FID 在所有尺度下最低且几乎不随分辨率漂移。
- **多阶段对比（Appendix F）**：即便把阶段 I 替换为低分辨率生成+潜空间上采样的 `AReA-Bootstrap`，其速度（126s）和多数质量指标也优于 HiFlow / I-Max / ScaleDiff，而完整端到端 AReA 在全部 9 项质量与对齐指标上均排名第一。

## 亮点与洞察
- **用“双轴分布外暴露”统一解释效率与质量**：作者把高分辨率失真拆解为“相对距离越界”和“softmax 键数量膨胀”两个独立维度，一针见血地指出为何仅做 RoPE 频率外推仍会在超大分辨率下漂移，从而自然导出“缩小感受野即同时治本”的思路。
- **反直觉但严谨的窗口成本模型**：证明了在重叠平铺下“窗口更小未必更省算力”（$w=127$ 比 $w=128$ 贵两倍多），并据此推导出带成本上限的几何收缩调度与文本 token 感知的 DWT 拆分预算，工程落地非常扎实。
- **抽真实 token 替代均值池化的底层洞察**：在阶段 I 池化和阶段 II 全局 KV 桥接中，作者都通过实验验证了“键存在强公共分量，平均会抹平区分度”的现象，统一用真实 token 采样保持键向量几何结构；这一 trick 同样适用于长视频扩散和长上下文稀疏注意力。

## 局限与展望
- **阶段切换阈值 $\sigma^\star$ 仍需按骨干模型经验标定**：虽然改用噪声水平 $\sigma^\star$ 比步数更稳健，但不同噪声调度模型仍需少量验证（FLUX.1 0.89、Qwen-Image 0.86、FLUX.2 0.94、Ideogram 4 0.91），未来可探索基于注意力局部度或隐状态频谱的自适应切换。
- **仅利用了空间冗余，尚未结合时间冗余**：作者在结论中指出，相邻去噪步之间存在显著时间冗余，AReA 与特征缓存或步数蒸馏结合有望进一步释放推理加速空间。
- **全局 KV 桥接引入少量超距位置**：桥接寄存器保留原始 RoPE 坐标，在极端超长宽比或更大分辨率下仍引入少量未见距离；且在 Qwen-Image 上 CLIP / PickScore 略低于 SEGA，说明在极强语义对齐需求下，稀疏全局上下文的选择策略仍有优化空间。

## 相关工作与启发
- **vs SEGA / DyPE / SigMa / UltraImage**：它们通过动态缩放 RoPE 频率解决超距问题，但强耦合 RoPE 且仍执行 $O(N^2)$ 全图注意力、无法缓解键数量稀释；AReA 无需改动 RoPE、跨骨干泛化性强（已验证 FLUX.1/2、Qwen-Image、Ideogram 4），且在提速 $2\text{--}3\times$ 的同时质量更优。
- **vs HiFlow / I-Max / ScaleDiff**：这类多阶段方法依赖原生分辨率先行生成，构图被锁死在低分辨率且流程复杂；AReA 端到端在目标分辨率直接成形，细节密度与构图自由度更高，同时其阶段 II 也可单独作为即插即用的多阶段精修器（AReA-Bootstrap）。
- **vs HiDiffusion / ResDiT**：同样尝试在推理期引入窗口或双路注意力，但 HiDiffusion 面向 U-Net 特征图缩放，ResDiT 需并行跑全局与局部两路注意力再频谱融合（计算更重）；AReA 按去噪时序串行切换粗细两阶段，避免双路冗余，在单一 softmax 内通过少量 Halo 与桥接寄存器补齐跨窗交互。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 跳出 RoPE 外推思维定式，从“距离 + 键数量”双轴 OOD 暴露和去噪局部化规律出发，提出简洁统一的两阶段自适应感受野注意力。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 FLUX.1、Qwen-Image、FLUX.2、Ideogram 4 多骨干、多长宽比至 $6144^2$、直接/多阶段两类基线，并开源 1,000 提示词的 HRGen-1K 基准与详尽的 OOD 暴露分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、直觉清晰，正文精炼且附录对窗口成本阶跃、均值池化退化、DWT 门控和 OOD 归因的推导极其透彻。
- 价值: ⭐⭐⭐⭐⭐ 免训练、零额外参数、不绑定 RoPE，同时带来最高 $3.2\times$ 推理加速与 SOTA 级高分辨率保真度，实用与启发价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] EDiT: Efficient Diffusion Transformers with Linear Compressed Attention](../../ICCV2025/image_generation/edit_efficient_diffusion_transformers_with_linear_compressed_attention.md)
- [\[NeurIPS 2026\] PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers](../../NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers.md)
- [\[NeurIPS 2026\] SEGA: Spectral-Energy Guided Attention for Resolution Extrapolation in Diffusion Transformers](../../NeurIPS2026/image_generation/sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)
- [\[ICLR 2027\] GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code](geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code.md)

</div>

<!-- RELATED:END -->
