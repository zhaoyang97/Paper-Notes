---
title: >-
  [论文解读] SALD: Self-Referenced Advantage Learning for Diffusion Models
description: >-
  [ICLR 2027][图像生成][扩散模型] SALD 在不引入外部教师模型或额外可训练参数的前提下，让同一扩散模型在低噪声与高噪声两条路径上评估同一个图文对，通过样本级相对优势加权（AGD）、跨训练步的噪声间隔记忆（TAM）和频谱残差门控加权（SAD），在 SANA、PixArt-$\Sigma$ 和 FLUX.2 Klein 四个架构及七个基准上稳定降低 FID 并提升图文对齐质量。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "扩散模型"
  - "流匹配"
  - "自参考学习"
  - "课程学习"
  - "频谱偏置"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/sald_self-referenced_advantage_learning_for_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/sald_self-referenced_advantage_learning_for_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SALD: Self-Referenced Advantage Learning for Diffusion Models

**会议**: ICLR 2027  
**arXiv**: [2610.01496](https://arxiv.org/abs/2610.01496)  
**OpenReview**: [https://openreview.net/forum?id=gIL85FnRcA](https://openreview.net/forum?id=gIL85FnRcA)  
**代码**: [https://github.com/arya-domain/SALD](https://github.com/arya-domain/SALD)  
**领域**: 图像生成  
**关键词**: 扩散模型, 流匹配, 自参考学习, 课程学习, 频谱偏置  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/sald_self-referenced_advantage_learning_for_diffusion_models/](https://papernotes.org/ICLR2027/image_generation/sald_self-referenced_advantage_learning_for_diffusion_models/)  

## 一句话总结
SALD 在不引入外部教师模型或额外可训练参数的前提下，让同一扩散模型在低噪声与高噪声两条路径上评估同一个图文对，通过样本级相对优势加权（AGD）、跨训练步的噪声间隔记忆（TAM）和频谱残差门控加权（SAD），在 SANA、PixArt-$\Sigma$ 和 FLUX.2 Klein 四个架构及七个基准上稳定降低 FID 并提升图文对齐质量。

## 研究背景与动机
扩散模型与流匹配（Flow Matching）模型已经成为高分辨率图像生成的标准架构，但标准的均方误差目标在样本、时间步和潜空间元素上大多采用均匀平均。随着后训练推进，不同图文对的难易程度差异很大——背景干净的人像往往很快收敛，而包含遮挡、反光和细小文字的复杂场景长期维持较高误差；与此同时，神经网络固有的频谱偏置（spectral bias）会使低频全局结构先于高频纹理被学到，均匀训练持续把梯度预算花在已经学好的样本和频段上。

现有改进手段各自只覆盖了问题的一角：Min-SNR、EDM 等时间步加权对同一噪声层级的所有样本施加相同规则；难样本挖掘与 DRO 只看单个噪声状态下的绝对损失大小，容易把样本固有难度与噪声采样波动混为一谈；经典课程学习则依赖静态排序，无法随模型能力演化动态调整每个样本的噪声难度。另一边，大语言模型领域近期兴起的自蒸馏（如 SDFT、SDPO）虽然证明了单一模型可以通过构造内部参考来产生更丰富的训练信号，但它们依赖专家示范或自生成反馈分布，在扩散模型的连续加噪过程中并不存在直接对应的上下文示范或输出分布。

既然扩散模型天然拥有由噪声水平决定的难度轴，同一个图文对在较低噪声下的表现就可以充当较高噪声下的内部参考。本文没有强行让高噪声路径去蒸馏低噪声路径的预测输出，而是把两者误差的差值转化为相对难度信号。**核心 idea：用共享参数的同一扩散模型对每个图文对同时执行无梯度的低噪声参考路径与带梯度的高噪声训练路径，从两条路径的误差增量与残差功率谱差异中提取自参考优势，统一驱动样本级重加权、个体化噪声间隔课程和频谱衍生潜空间加权。**

## 方法详解

### 整体框架
SALD 面向基于流匹配（Flow Matching）的潜空间扩散模型，输入为冻结 VAE 编码后的图像潜变量与对应文本条件，输出仍为原模型预测的速度场，推理流程完全不变。在每个训练步中，系统先依据基础课程进度和每张图像的历史难度记忆，为样本决定一个低噪声时间步与高噪声时间步之间的间隔，再以独立高斯噪声构造低噪声易路径与高噪声难路径，分别送入同一模型完成前向计算。易路径在无梯度状态下仅作为内部参考，难路径保留完整计算图用于反向传播；两条路径的标量损失差与频域残差功率谱差分别经由三个协同模块转化为样本权重、历史难度更新和潜空间逐元素权重，最终拼合成统一的训练损失更新模型参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：图像潜变量 + 文本条件"] --> B["时序优势记忆（TAM）<br/>按历史 EMA 难度调制噪声间隔"]
    B -->|低噪声时间步 + 独立噪声| C["易路径前向（无梯度参考）<br/>计算残差与标量损失"]
    B -->|高噪声时间步 + 独立噪声| D["难路径前向（保留梯度）<br/>计算残差与标量损失"]
    C --> E["频谱优势分解（SAD）<br/>比较 2D FFT 残差功率谱生成潜空间权重"]
    D --> E
    C --> F["优势引导扩散（AGD）<br/>计算损失增量并归一化为批内样本权重"]
    D --> F
    F -->|数值回写 EMA 缓存| B
    E --> G["统一 SALD 损失<br/>批内样本加权 × 频谱衍生元素加权"]
    F --> G
    G --> H["反向传播更新共享模型参数"]
```

### 关键设计

**1. 时序优势记忆（TAM）：为每张图像维护自适应的易-难噪声间隔课程**

单次迭代中的优势信号受高斯噪声随机采样影响较大，而且如果全程固定易-难噪声间隔，训练早期容易因跨度过大导致优势估计失稳，后期又无法针对顽固难样本持续加压。TAM 为训练集中的每张图像（同一图像的多个 caption 共享条目）维护一个初始化为零的非可训练标量记忆，用来记录该样本的历史相对难度。在训练步的前 $K$ 步预热期内，基础间隔从 $1$ 线性递增至最大允许间隔 $\Delta_{\max}$；预热结束后，基础间隔从 $\{1, \dots, \Delta_{\max}\}$ 中均匀采样。

在当前样本构造两条路径之前，TAM 用该样本存储的记忆值对基础间隔进行有界调制并截断到合法范围：

$$\delta_i = \operatorname{clip}\!\left(\operatorname{round}\!\left[\delta_{\mathrm{base}}(s)\bigl(1+\lambda\tanh(m_i)\bigr)\right], 1, \Delta_{\max}\right)$$

其中 $m_i$ 为图像对应的历史记忆，$\lambda \ge 0$ 控制调制强度。随后在离散噪声表上为低噪声路径采样索引，并加上 $\delta_i$ 得到高噪声路径索引。前向结束后，系统用当前样本优势的纯数值（不建计算图）以指数移动平均 $m_i \leftarrow \alpha m_i + (1-\alpha)\operatorname{sg}(A_i)$ 更新记忆。长期呈现正优势的难样本会自动获得更大的噪声间隔，而已经学好的样本则会缩小间隔，从而在无需外部先验的前提下形成连续的个体化课程。

**2. 优势引导扩散（AGD）：将双路径相对损失增量转化为可微的批内样本权重**

标准流匹配损失对同一批次内的所有样本赋予相同系数，而直接按绝对损失重加权又容易受噪声步长和图像本身复杂度干扰。AGD 通过比较同一图文对在难路径与易路径上的时间加权均方误差，定义自参考优势 $A_i = \ell_{\mathrm{h},i} - \operatorname{sg}(\ell_{\mathrm{e},i})$。这里非常关键的一点是只对易路径损失施加停止梯度（stop-gradient），难路径保留完整梯度，因此优势本身关于模型参数可微。当高噪声下的预测误差相对低噪声显著放大时，说明该图文对在缺少视觉线索时高度依赖文本条件却尚未学透，应获得更高关注。

为了在不改变整体梯度尺度的前提下重新分配批次内的优化预算，AGD 将每个样本的优势经温度 $\tau$ 缩放后过 sigmoid，再在大小为 $B$ 的 mini-batch 内做均值归一化：

$$q_i = \operatorname{sigmoid}(A_i/\tau), \qquad \omega_i = \frac{B\,q_i}{\sum_{j=1}^{B} q_j}$$

归一化保证了批次平均权重恒为 $1$，且分母将批内所有样本耦合在一起。由于权重 $\omega_i$ 没有被 detach，反向传播除了按 $\omega_i$ 缩放难路径损失梯度外，还会通过 $\omega_i$ 自身产生二阶调节梯度，促使高误差样本向低误差样本靠拢。作者在附录的受控实验中也验证了这一相对信号的含义：固定图像和噪声步后，样本身份解释了 $73.3\%$ 的优势方差；逐步截断 caption 词数会使优势单调上升，表明 AGD 捕捉的正是文本条件欠定带来的真实生成难度。

**3. 频谱优势分解（SAD）：基于残差功率谱差异构造频谱衍生的潜空间元素权重**

AGD 只为整张图像分配一个标量权重，无法区分同一潜变量内部哪些频率成分仍未学好。受神经网络频谱偏置启发，SAD 对易路径和难路径的速度预测残差逐通道做正交归一化的二维实数快速傅里叶变换（2D real FFT），分别计算两者的残差功率谱，再以停止梯度后的易路径功率谱为参考求得频谱优势 $S_i = P_{\mathrm{h},i} - \operatorname{sg}(P_{\mathrm{e},i})$。凡是难路径残差能量高于易路径的频点，其频谱优势为正。

接着，SAD 将频谱优势通过温度为 $\tau_s$ 的 sigmoid 门控映射为 $(0,1)$ 之间的有界门控图，经逆傅里叶变换取模长回到潜空间坐标，并按潜空间总元素数 $D = CHW$ 归一化至均值约为 $1$：

$$G_i = \operatorname{sigmoid}(S_i / \tau_s), \qquad \widetilde{M}_i = \left|\mathcal{F}_r^{-1}(G_i)\right|, \qquad M_i = \frac{D\,\widetilde{M}_i}{\sum_{p=1}^{D}\widetilde{M}_{i,p} + \varepsilon_m}$$

与 AGD 一致，权重 $M_i$ 仅停止了易路径功率谱的梯度，关于难路径残差保持可微。作者明确指出，因为功率谱丢弃了编码空间位置的傅里叶相位，$M_i$ 是由频率差异构造的零相位加权核（frequency-derived latent weight），而不是定位到具体像素误差位置的局部热力图；即便如此，对比单路径功率谱门控的消融证明，引入易路径参考能把高于 $0.5$ 的门控频点从几乎全部频段收敛到真正恶化的 $38\%\text{--}50\%$ 频段，显著提升高频细节与纹理保真度。

### 损失函数 / 训练策略
SAD 首先对每个样本难路径的逐元素平方残差做加权，再由 AGD 的批内归一化权重汇总为统一的 SALD 目标函数：

$$\ell_i^{\mathrm{SAD}} = \frac{w(t_{\mathrm{h},i})}{D}\sum_{p=1}^{D} M_{i,p}\, r_{\mathrm{h},i,p}^2, \qquad \mathcal{L}_{\mathrm{SALD}}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\omega_i\,\ell_i^{\mathrm{SAD}}$$

训练过程中仅易路径参考（$\ell_{\mathrm{e},i}$ 与 $P_{\mathrm{e},i}$）断开梯度，$\omega_i$ 与 $M_i$ 均保留梯度回传；TAM 记忆仅作数值状态更新，不跨时间步反传。所有主实验在 NVIDIA RTX A6000 上使用 AdamW 与 bf16 混合精度微调官方预训练权重 $10\text{k}$ 步（全局批大小 $B=8$），默认超参数为 $\tau=0.5$、$\tau_s=0.5$、$\alpha=0.90$、$\Delta_{\max}=250$。额外的一次无梯度易路径前向带来约 $25\%$ 的单步训练时间开销，但在等墙钟时间对比（基线多跑 $25\%$ 步数至 $12.5\text{k}$ 步）下 SALD 仍保持优势，且推理阶段零额外开销。

## 实验关键数据

### 主实验
论文在 4 个架构（SANA 0.6B/1.6B、PixArt-$\Sigma$、FLUX.2 Klein Base 4B）、7 个图文数据集和 2 种分辨率（$512\times 512$ 与 $1024\times 1024$）上对比了均匀流匹配微调（Base）以及 SpeeD、Temporal Diff、SRA 等近期训练加速/引导基线（均微调 $10\text{k}$ 步）。下表汇总核心代表性结果：

| 模型与分辨率 | 数据集 | 指标 | 本文（SALD） | 之前 SOTA / 基线最优 | 相对基线最优提升 |
|---|---|---|---|---|---|
| SANA 1.6B ($512$) | COCO 2017 | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **22.76** / **26.88** / **0.7391** | 25.38 (SpeeD) / 26.87 / 0.7405 | FID -2.62 |
| SANA 1.6B ($512$) | MultiGen-20M | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **23.86** / **26.29** / **0.7533** | 26.05 (SRA) / 26.29 / 0.7539 | FID -2.19 |
| SANA 1.6B ($512$) | CUB-200 | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **18.16** / **26.29** / **0.7537** | 20.72 (Temp. Diff) / 26.28 / 0.7722 | FID -2.56 |
| SANA 1.6B ($512$) | Oxford 102 Flowers | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **27.37** / **26.57** / **0.7781** | 32.04 (SpeeD) / 26.54 / 0.7781 | FID -4.67 |
| SANA 0.6B ($512$) | COCO 2017 | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **29.31** / **27.06** / **0.7374** | 31.26 (SRA) / 27.06 / 0.7397 | FID -1.95 |
| PixArt-$\Sigma$ ($512$) | CUB-200 | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **20.50** / **29.55** / **0.7452** | 22.14 (Temp. Diff) / 25.48 / 0.7452 | FID -1.64 |
| SANA 0.6B ($1024$) | DALL$\cdot$E 3 1M | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **11.98** / **31.06** / **0.7826** | 13.84 (Temp. Diff) / 30.73 / 0.7839 | FID -1.86 |
| FLUX.2 Klein 4B ($1024$) | MAGICK | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **31.63** / **25.49** / **0.7591** | 35.05 (SRA) / 24.93 / 0.7803 | FID -3.42 |
| FLUX.2 Klein 4B ($1024$) | DALL$\cdot$E 3 1M | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **10.85** / **31.84** / **0.7585** | 13.44 (SRA) / 31.82 / 0.7618 | FID -2.59 |

此外，在附录的组合式生成基准 GenEval（SANA 0.6B，MultiGen-20M 训练）上，SALD 总体得分达到 **63.20%**，显著高于 Base（54.42%）、Min-SNR（58.45%）和最强重加权基线 DRO（60.20%），其中计数（56.56% vs. 最高 49.69%）与颜色属性绑定（41.75% vs. 最高 38.25%）提升最大。

### 消融实验
下表汇总 SANA 0.6B 在 COCO 2017（$512\times 512$）和 MAGICK（$1024\times 1024$）上的关键消融结果（来自正文 Table 3 与附录 Table 13）：

| 配置 | COCO FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | MAGICK FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | 说明 |
|---|---|---|---|
| Base（均匀训练） | 31.59 / 26.80 / 0.7408 | 38.59 / 26.68 / 0.7470 | 标准流匹配微调基线 |
| 仅 AGD | 30.95 / 26.30 / 0.7462 | 37.75 / 26.73 / 0.7354 | 单模块中 COCO FID 降幅最大 |
| 仅 TAM | 30.98 / 26.50 / 0.7474 | 37.35 / 26.74 / 0.7323 | 单模块中 MAGICK FID 降幅最大 |
| 仅 SAD | 31.02 / 26.49 / 0.7427 | 37.86 / 26.70 / 0.7314 | 单模块中 LPIPS 最低，侧重感知细节 |
| AGD + TAM（无 SAD） | 30.78 / 26.60 / 0.7529 | 37.34 / 26.72 / 0.7396 | 缺少频谱加权导致 LPIPS 退化 |
| TAM + SAD（无 AGD） | 30.36 / 26.86 / 0.7391 | 37.23 / 26.78 / 0.7389 | 两两组合中最强，但仍全面弱于完整模型 |
| 用绝对损失 $\|\ell_{\mathrm{h},i}\|$ 替代 $A_i$ | 30.23 / 26.70 / 0.7409 | 37.42 / 26.34 / 0.7463 | 去掉双路径相对对比后 FID 与 CLIP 均明显下降 |
| 跨批次优势（Cross-Batch） | 30.18 / 26.92 / 0.7386 | 37.57 / 26.75 / 0.7434 | 同样本双噪声对比优于跨样本对比 |
| 断开 $\omega_i$ 梯度（普通重加权） | 29.94 / 26.66 / 0.7416 | — | 说明可微权重提供的额外梯度路径有正向作用 |
| 取消易路径 stop-gradient | 30.05 / 26.85 / 0.7390 | 37.43 / 26.67 / 0.7445 | 模型可通过操纵参考路径刷低权重，必须截断易路径梯度 |
| 推理步数减至 12 步 | 30.63 / 26.68 / 0.7472 | 37.85 / 26.62 / 0.7476 | 仅用 12 步即优于 20 步的 Base 基线 |
| 完整 SALD（AGD + TAM + SAD） | **29.31** / **27.06** / **0.7374** | **36.74** / **26.85** / **0.7230** | 三模块互补，全部六项指标最优 |

### 关键发现
- **三模块分工互补**：单独启用 AGD、TAM 或 SAD 都只能获得局部提升（AGD 最利 COCO FID，TAM 最利高分辨率 MAGICK FID，SAD 最利 LPIPS），任意两两组合仍落后完整模型，在 COCO 上完整 SALD 比最强双模块组合（TAM+SAD）再降 1.05 FID。
- **梯度路径与参考对比的设计都很关键**：取消易路径的 `stop-gradient` 会让模型“投机”操纵权重；而把 $\omega_i$ 或 $M_i$ 整体 detach 成普通静态加权也会让 COCO FID 分别反弹至 29.94 和 29.86，说明“仅停止易路径、保留难路径权重梯度”的设计是性能来源之一。
- **超参数呈清晰的 U 型敏感度**：AGD 温度 $\tau=0.5$、TAM 衰减 $\alpha=0.90$、最大间隔 $\Delta_{\max}=250$ 均为最优拐点。$\tau$ 过小（0.1）会过度聚焦极端样本损伤 LPIPS，过大（2.0）则退化为均匀训练；$\Delta_{\max}=500$ 会把易路径推向近无噪区间导致高估难度，在 $512$ 分辨率下对 COCO FID 负面影响明显（升至 31.96）。
- **大数据集上 TAM 记忆的触发边界**：附录 Table 12 显示，在 CUB-200、Flowers、Flickr8k 等中小数据集上每张图在 $10\text{k}$ 步内会被重访 $7\text{--}10$ 次，个体记忆充分生效（CUB-200 上关闭记忆 $\lambda=0$ 会让 FID 从 23.70 升至 24.04）；但在 MultiGen-20M 上单步访问量相对数据集规模极小，$100\text{k}$ 步内几乎无图像重访，此时 TAM 自动退化为基础间隔课程，性能增益主要由 AGD、SAD 与课程表贡献。

## 亮点与洞察
- **把“自蒸馏”改写为“自参考优势学习”**：不强迫高噪声路径拟合低噪声路径的预测值，而是用易路径误差作为标尺衡量难路径的相对退化。这既避开了扩散模型缺乏外部示范或教师输出分布的难题，又保留了原始流匹配的精确速度预测目标，不会引入教师偏差。
- **诚实且严谨的频谱加权解释**：作者在正文与附录中反复强调，由于功率谱丢弃了傅里叶相位，经 IFFT 得到的 $M_i$ 是频谱衍生的零相位核权重而非空间像素误差定位图，并用可视化与对比实验验证了易路径参考如何将门控选择性从全频段压缩到 $38\%\text{--}50\%$ 的真正困难频段。
- **可迁移的“同样本双难度对比”范式**：这种用同一模型在低难度状态（无梯度）和高难度状态（带梯度）构造样本级与频域级相对优势的思路，无需改架构或推理器，可直接迁移至视频扩散、3D 生成乃至掩码自编码器（不同掩码率作为易/难路径）的后训练优化。

## 局限与展望
- **训练开销增加约 25%**：每次迭代需额外执行一次无梯度的易路径前向与 FFT 运算；尽管等墙钟时间实验显示其收敛优势足以抵消开销，进一步降低参考路径计算成本（如探索低成本代理或低频刷新）仍有实用价值。
- **逐图记忆在超大数据集上稀疏失效**：TAM 为每张训练图像维护独立标量，在 MultiGen-20M 等 web 级单遍或低重复数据上几乎无法触发重访；未来可改为按语义聚类、caption 主题或潜空间原型维护组级难度记忆。
- **验证范围局限于流匹配微调**：论文仅在预训练流匹配模型的后训练（$10\text{k}$ 步为主）上做了实验验证；虽然附录给出了 DDPM $\epsilon$-prediction 的理论扩展，但尚未在 DDPM、从头预训练（from-scratch）以及视频/3D 扩散上做实证检验。
- **理论收敛条件较强**：Theorem 1 对停止易路径梯度后的随机梯度做了无偏性假设（附录明确承认该无偏性并非自动成立），同时在线 TAM 记忆分析假定预热结束后的独立批采样与有界残差。

## 相关工作与启发
- **vs 时间步重加权（EDM / P2 / Min-SNR）**：它们按时间步或信噪比定义全局静态权重，同一噪声级下所有图像一视同仁；SALD 在此之上引入样本级相对难度（AGD）与个体噪声间隔课程（TAM），在 512 和 1024 分辨率上均显著优于 Min-SNR（如 MultiGen-20M 上 FID 29.15 vs. 31.34）。
- **vs 难样本挖掘与 DRO**：传统难样本加权和 DRO 仅依据单次前向的绝对损失大小赋权，容易混淆样本固有复杂度与随机噪声波动；SALD 通过同样本易-难双路径做差，剥离了基线误差偏置，在 3 个随机种子上的 COCO 对比显示 SALD（$29.30 \pm 0.02$）稳定优于纯难路径损失加权（$30.26 \pm 0.08$）。
- **vs 语言模型自蒸馏（SDFT / SDPO）与扩散自引导（SRA）**：语言模型自蒸馏依赖示范或反馈条件下的输出分布，且常需 EMA 教师副本；SRA 侧重内部表征对齐。SALD 不需要额外参数副本，也不改变预测目标，仅以易路径作为标量与频谱优势的内部参考，更轻量且与现有架构完全正交。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将自参考优势同时落到样本、时序课程与频谱三个维度，且保持单模型无教师和推理零改动，构思凝练。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 个主流架构、7 个基准、两种分辨率以及等墙钟时间、GenEval、多种子与梯度路径消融，验证扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 数学表述清晰，且对 SAD 非空间定位属性、TAM 在超大数据集上不重访、定理假设边界均坦诚交代。
- 价值: ⭐⭐⭐⭐☆ 作为即插即用的流匹配后训练目标，工程侵入性极低且在 4B 大模型和高分辨率下收益明显，具备较强实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] RefAny3D: 3D Asset-Referenced Diffusion Models for Image Generation](../../ICLR2026/image_generation/refany3d_3d_asset-referenced_diffusion_models_for_image_generation.md)
- [\[ICLR 2026\] TreeGRPO: Tree-Advantage GRPO for Online RL Post-Training of Diffusion Models](../../ICLR2026/image_generation/treegrpo_tree-advantage_grpo_for_online_rl_post-training_of_diffusion_models.md)
- [\[CVPR 2025\] Image Referenced Sketch Colorization Based on Animation Creation Workflow](../../CVPR2025/image_generation/image_referenced_sketch_colorization_based_on_animation_creation_workflow.md)
- [\[ICLR 2027\] NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning](normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear.md)
- [\[ICLR 2027\] From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models](from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode.md)

</div>

<!-- RELATED:END -->
