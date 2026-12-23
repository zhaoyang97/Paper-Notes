---
title: >-
  [论文解读] Generative Refocusing: Flexible Defocus Control from a Single Image
description: >-
  [ICLR 2027][图像恢复][单图重对焦] 本文提出两阶段扩散框架 Generative Refocusing（GenRefocus），将单图重对焦解耦为全清晰去模糊（DeblurNet）与可控散景合成（BokehNet），并通过补全真实散景数据集的缺失监督信号，在去模糊、散景合成和重对焦基准上全面领先，同时支持自定义光圈形状编辑。
tags:
  - "ICLR 2027"
  - "图像恢复"
  - "单图重对焦"
  - "离焦去模糊"
  - "散景合成"
  - "扩散模型"
  - "光圈形状控制"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_restoration/generative_refocusing_flexible_defocus_control_from_a_single_image/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_restoration/generative_refocusing_flexible_defocus_control_from_a_single_image/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Generative Refocusing: Flexible Defocus Control from a Single Image

**会议**: ICLR 2027  
**arXiv**: [2512.16923](https://arxiv.org/abs/2512.16923)  
**OpenReview**: [https://openreview.net/forum?id=zEc0veD3LJ](https://openreview.net/forum?id=zEc0veD3LJ)  
**论文**: [Project Page](https://generative-refocusing.github.io/)  
**领域**: 图像恢复  
**关键词**: 单图重对焦, 离焦去模糊, 散景合成, 扩散模型, 光圈形状控制  
**网页版**: [https://papernotes.org/ICLR2027/image_restoration/generative_refocusing_flexible_defocus_control_from_a_single_image/](https://papernotes.org/ICLR2027/image_restoration/generative_refocusing_flexible_defocus_control_from_a_single_image/)  

## 一句话总结
本文提出两阶段扩散框架 Generative Refocusing（GenRefocus），将单图重对焦解耦为全清晰去模糊（DeblurNet）与可控散景合成（BokehNet），并通过补全真实散景数据集的缺失监督信号，在去模糊、散景合成和重对焦基准上全面领先，同时支持自定义光圈形状编辑。

## 研究背景与动机
景深与焦点控制是摄影构图的核心手段，但现实拍摄中想要一步到位拿到理想焦平面和散景效果，往往依赖昂贵镜头或反复重拍。单图后期重对焦试图打破这一限制，允许用户在拍摄完成后自由移动焦点和调整光圈大小，但现有方法始终卡在三个瓶颈上：其一，BokehMe、BokehDiff 等主流散景渲染方法假设输入必须是全清晰图像（All-in-Focus, AIF）并依赖准确深度图，一旦输入本身已带有离焦模糊，单目深度估计就会失效并引发错误的模糊分配；其二，DiffCamera 等基于扩散的重对焦方法依赖纯合成渲染数据训练，虽能提供焦平面与光圈大小的联合变化，却不可避免地继承仿真器的光学伪影，且因显式坐标条件化被锁死在 $512 \times 512$ 固定分辨率；其三，Learn2Refocus、Bokehlicious 等依赖真实数据的方法受限于真实数据集的采集方式——真实数据往往只包含单一维度的焦平面扫描或光圈扫描，无法提供联合调控焦平面与光圈强度所需的分布，且几乎都不支持自定义光圈形状。

这一困境背后的核心矛盾在于：单图重对焦同时耦合了「从模糊区域恢复高频细节」和「按物理光学规律向清晰区域施加可控散景」两个互逆过程，端到端直接预测不仅会因模糊图的深度失真而损失控制精度，还无法针对去模糊和散景渲染两个子任务分别利用形态各异的真实数据集。与此同时，真实相机拍摄的散景照片虽然蕴含仿真器难以模拟的真实镜头像差与过渡质感，但要么缺少配对的全清晰图（如 ITW 单图集），要么缺少 EXIF 参数来量化散景强度（如 LFDOF 和 RealBokeh），导致长期难以直接用于可控散景模型的训练。

本文的切入角度是先用显式两阶段解耦打通任意对焦状态的输入，再通过辅助模型与仿真器闭环校准把真实数据集里缺失的监督信号「补齐」，让模型同时吸收合成数据的几何可控性与真实镜头的光学质感。**核心 idea：将单图重对焦拆解为基于 FLUX 统一序列条件化的 DeblurNet（离焦去模糊）与 BokehNet（离焦图驱动散景合成），通过 EXIF 物理公式估算和仿真器闭环 SSIM 校准补全多源真实散景数据的缺失条件信号，并以冻结主干 LoRA、新增独立形状 LoRA 的方式实现自定义光圈形状编辑。**

## 方法详解

### 整体框架
GenRefocus 将单张任意对焦状态的输入图像转化为可自由调控的「虚拟相机」，整个推理流程分为两阶段：第一阶段由 DeblurNet 将模糊输入重建为全清晰图像 $I_{\text{aif}}$；第二阶段利用现成单目深度估计器 Depth Pro 从清晰图 $I_{\text{aif}}$ 提取可靠深度图 $D$，结合用户指定的焦平面深度 $D_{\text{focus}}$ 和散景强度 $K$ 计算离焦图 $D_{\text{def}}$，最后交由 BokehNet 结合可选的光圈形状条件 $A$ 合成目标重对焦图像 $I_{\text{out}}$。两阶段均基于 FLUX-1-dev 骨干网络，采用无坐标依赖的统一 token 序列条件化方案，天然适配任意长宽比，并可在超高分辨率下借助重叠分块推理避免显存溢出。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["任意对焦输入图像"] --> D1["DeblurNet 全清晰重建<br/>统一序列去模糊，可选预去模糊先验"]
    D1 --> Sub["深度估计与离焦图<br/>Depth Pro + 焦平面与强度 K"]
    Sub --> D2["BokehNet 离焦图驱动合成<br/>统一序列融合全清晰图与离焦图"]
    D3["真实数据信号补全与混合训练<br/>合成预训练 + ITW/RealBokeh 补全微调"] -.->|离线监督训练| D2
    D4["光圈形状感知增量微调<br/>PointLight-1K + 冻结主 LoRA 新增形状 LoRA"] -.->|可选光圈形状 A| D2
    D2 --> Out["重对焦输出图像<br/>支持高分辨率分块推理"]
```

### 关键设计

**1. DeblurNet 全清晰重建：解除全清晰输入假设并为深度估计提供清晰几何基础**

单图重对焦若直接从模糊图像估计深度，离焦边缘会导致深度图严重失真，进而破坏后续的焦平面定位。DeblurNet 借鉴 OminiControl 的条件注入方式，在扩散去噪的每一步将带噪潜变量 token 与预训练 VAE 编码器提取的模糊输入潜变量直接拼接成统一序列：

$$\mathbf{S}_t = \bigl[\,X_t\,;\,\mathcal{E}(I_{\text{in}})\,\bigr]$$

经过 DiT 迭代去噪和 VAE 解码后输出全清晰图像 $I_{\text{aif}}$。为应对极端严重离焦导致的语义歧义（如高度模糊的文字），作者还探索了一个可选的预去模糊变体：将非生成式去模糊模型 DRBNet 的输出一同拼入条件序列，利用其虽偏平滑但忠实于原始结构的特点为扩散模型提供结构锚点。相比固定分辨率的坐标条件方法，这种序列拼接完全不依赖图像绝对坐标，配合受 MultiDiffusion 启发的重叠分块融合推理策略，可在 4K 等超高分辨率下保持原始纵横比和细节保真度。

**2. BokehNet 离焦图驱动合成：以显式物理离焦图解耦焦平面与光圈强度控制**

拿到全清晰图像 $I_{\text{aif}}$ 后，BokehNet 不再依赖难以泛化的离散焦栈或隐式像素坐标，而是先用 Depth Pro 估计清晰的场景深度图 $D$，再按用户给定的焦平面深度 $D_{\text{focus}}$ 与散景强度系数 $K$ 构造连续的物理离焦图：

$$D_{\text{def}} = K \cdot \left|D - D_{\text{focus}}\right|$$

随后沿用与第一阶段一致的统一 token 序列设计，将 $I_{\text{aif}}$ 和 $D_{\text{def}}$ 的编码 token 与带噪潜变量拼接，由 BokehNet 迭代去噪生成目标散景图像 $I_{\text{out}}$。由于深度是在清晰图而非模糊图上估计的，物体遮挡边界与焦平面位置都更准确，且同一套 $D_{\text{def}}$ 参数化方式即可统一支持任意点击对焦、连续光圈调节以及复合控制（同时改变焦平面和光圈大小）。

**3. 真实数据信号补全与混合训练：融合合成几何一致性与真实镜头光学特性**

训练 BokehNet 需要完整的三元组 $(I_{\text{aif}}, I_{\text{out}}, D_{\text{def}})$，但纯合成数据存在仿真器伪影，真实数据集又普遍残缺。本文设计了三路互补的数据构建管线来补齐缺失信号：首先用约 70K 组 BokehMe 渲染的合成数据预训练，让模型掌握离焦图 $D_{\text{def}}$ 对弥散圆大小的几何调制规律；接着引入两类共约 26K 张真实散景数据进行微调以学习真实镜头像差。

对于有 EXIF 但缺少配对全清晰图的 ITW 单图集（13K 张），先用训练好的 DeblurNet 反推出 $I_{\text{aif}}$，用 BiRefNet 提取前景合焦掩码 $M$ 并取掩码内深度中位数作为焦平面 $D_{\text{focus}} = \mathrm{median}(D[M])$，再利用 EXIF 中的焦距 $f$、光圈值 $F$ 和传感器像素比近似计算散景强度 $K \approx \frac{f^2 D_{\text{focus}}}{2F(D_{\text{focus}}-f)} \times \text{pixel\_ratio}$。对于有真实配对但缺少 EXIF 的 LFDOF 与 RealBokeh 数据集（13K 张），则对复杂场景的 BiRefNet 初始掩码进行轻量人工修正（单张 4–8 秒，总计约 8 小时，避免丢弃困难样本），随后采用仿真器闭环校准，在 $(K_{\min}, K_{\max})$ 范围内搜索与真实散景图结构相似度最高的强度值作为伪标签：

$$K^{\star} = \operatorname*{argmax}_{K \in (K_{\min},\,K_{\max})} \operatorname{SSIM}\!\big(R(I_{\text{aif}}, D;\,D_{\text{focus}}, K),\,I_{\text{real}}\big)$$

仅保留高于 SSIM 阈值的样本参与训练。这种「先合成预训练、再补全真实信号微调」的策略不仅让模型习得真实光学散景，而且在 ITW 路线中故意用 DeblurNet 输出的带噪 $I_{\text{aif}}$ 训练 BokehNet，天然对齐了推理时的两阶段误差分布，提升了整条管线的鲁棒性。

**4. 光圈形状感知增量微调：借助点光源数据与独立 LoRA 解锁创意光斑**

现有学习型散景方法均无法控制光圈形状，直接用普通自然图像仿真形状散景又会因为场景缺乏强点光源而导致形状信号过弱、模型难以响应。为此，作者专门构建了 PointLight-1K 数据集：先从 Flickr 挖掘带「night」「bokeh」标签的关键词，经 GPT-4o 扩写提示词并用抗模糊微调的 FLUX.1-dev 生成夜景图，再经 DeblurNet 去除残留模糊得到 1K 张含显著点光源的清晰夜景图；同时扩展经典 BokehMe 渲染器使其支持按任意二值/栅格点扩散函数（PSF）核散射，从而批量生成心形、三角形、星形等形状配对数据。在微调阶段，将光圈形状图像 $A$ 的 token 追加到统一序列中，同时冻结 BokehNet 原有的全部 LoRA 权重，仅训练一个新增的专属形状 LoRA，从而在不退化原有真实散景合成质量的前提下解锁任意光圈形状编辑。

### 损失函数 / 训练策略
两阶段模型均以 FLUX-1-dev 为骨干，采用标准扩散/流匹配去噪目标结合 LoRA 微调：DeblurNet 使用 LoRA rank $r=128$，在 3.5K 真实配对数据（DPDD 官方训练集 + 从 RealBokeh\_3MP 按拉普拉斯方差筛选出的前 3,000 张最清晰样本）上训练 60K 步；BokehNet 使用 LoRA rank $r=64$，分两阶段训练——先在约 70K 合成数据上预训练 40K 步，再在约 26K 真实数据（ITW + LFDOF + RealBokeh）上微调 60K 步。所有训练在 4 张 RTX A6000 GPU 上完成，单卡 batch size 为 11，梯度累积 8 步。推理阶段每阶段执行 28 步去噪；不启用分块策略时，单张图像在单卡 RTX A6000 上约需 40 GB 显存和 50 秒耗时。

## 实验关键数据

### 主实验
作者在离焦去模糊（RealDOF、DPDD）、散景合成（自建 200 张光场数据集 LF-Bokeh）和单图重对焦（自建 400 组源-目标对 LF-Refocus）三项任务上进行了系统评测。对于散景合成与重对焦，遵循先前工作对每张图做 $K$ 值二分搜索以最大化 SSIM，并用 LVCorr（不同 $K$ 值与图像拉普拉斯方差变化趋势的皮尔逊相关系数）衡量物理模糊可控性。

| 任务 / 数据集 | 方法 | LPIPS ↓ | DISTS ↓ | CLIP-I ↑ | CLIP-IQA ↑ | MUSIQ ↑ | LVCorr ↑ |
|---|---|---|---|---|---|---|---|
| 去模糊 / RealDOF | Bokehlicious | **0.2080** | **0.1070** | - | 0.4281 | 42.2314 | - |
| 去模糊 / RealDOF | DRBNet | 0.2550 | 0.1312 | - | 0.3889 | 38.9014 | - |
| 去模糊 / RealDOF | DiffCamera | 0.4523 | 0.2140 | - | 0.3861 | 37.9951 | - |
| 去模糊 / RealDOF | **GenRefocus (Ours)** | 0.2408 | 0.1126 | - | **0.4595** | **43.5222** | - |
| 去模糊 / DPDD | Bokehlicious | 0.1598 | 0.0918 | - | 0.4322 | 47.6057 | - |
| 去模糊 / DPDD | Restormer | 0.1762 | 0.1204 | - | 0.4332 | 47.9872 | - |
| 去模糊 / DPDD | **GenRefocus (Ours)** | **0.1440** | **0.0772** | - | **0.4755** | **49.4122** | - |
| 散景合成 / LF-Bokeh | BokehMe | 0.1228 | 0.0744 | 0.9511 | - | - | **0.9940** |
| 散景合成 / LF-Bokeh | DiffCamera | 0.1429 | 0.0780 | 0.9441 | - | - | 0.5632 |
| 散景合成 / LF-Bokeh | BokehDiff | 0.1708 | 0.0933 | 0.9192 | - | - | 0.8976 |
| 散景合成 / LF-Bokeh | **GenRefocus (Ours)** | **0.0833** | **0.0487** | **0.9713** | - | - | 0.9368 |
| 重对焦 / LF-Refocus | DiffCamera | 0.1426 | 0.0782 | 0.9401 | 0.4669 | 40.5869 | - |
| 重对焦 / LF-Refocus | Learn2Refocus | 0.1706 | 0.0967 | 0.9322 | 0.4709 | 38.3440 | - |
| 重对焦 / LF-Refocus | **GenRefocus (Ours)** | **0.1324** | **0.0759** | **0.9571** | **0.5803** | **52.9706** | - |

此外，在严格对齐 DiffCamera 原生 $512 \times 512$ 中心裁剪且关闭分块推理的 DPDD 公平对比中（附录表 7），GenRefocus 仍以 LPIPS 0.1285 vs. 0.2833、DISTS 0.1045 vs. 0.1793、MUSIQ 47.2070 vs. 43.2997 大幅领先。

### 消融实验

| 实验维度 | 配置 | LPIPS ↓ | DISTS ↓ | CLIP-I ↑ | 说明 |
|---|---|---|---|---|---|
| 管线设计（LF-Refocus） | Direct refocusing（单阶段直接重对焦） | 0.1723 | 0.0976 | 0.9345 | 模糊图估计深度失真且无法分别利用真实数据 |
| 管线设计（LF-Refocus） | **Deblurring then bokeh synthesis (Ours)** | **0.1324** | **0.0759** | **0.9571** | 两阶段解耦后 LPIPS 下降 0.0399 |
| 训练数据（LF-Bokeh） | 仅 (a) 合成数据 | 0.1289 | 0.0738 | 0.9461 | 具备基础可控性但受限于仿真器域差 |
| 训练数据（LF-Bokeh） | (a) 合成 + (b) ITW | 0.1156 | 0.0665 | 0.9529 | 引入单图真实散景与 DeblurNet 补全后稳定提升 |
| 训练数据（LF-Bokeh） | (a) 合成 + (c) LFDOF & RealBokeh | 0.0972 | 0.0560 | 0.9666 | 真实配对 + 仿真器闭环校准带来最大单项收益 |
| 训练数据（LF-Bokeh） | **(a) + (b) + (c) 全部组合（完整模型）** | **0.0833** | **0.0487** | **0.9713** | 三源互补达到最优保真度与光学真实感 |

### 关键发现
- **两阶段解耦收益显著**：在相同合成数据与骨干网络下，先去模糊再合成散景比单阶段直接重对焦将 LF-Refocus 的 LPIPS 从 0.1723 降到 0.1324。原因在于模糊输入上的深度估计本身就不可靠，且单阶段设计堵死了分别引入真实去模糊和真实散景数据的通道。
- **真实数据补全对散景保真度贡献最大**：在 LF-Bokeh 消融中，从纯合成数据（LPIPS 0.1289）逐步加入 ITW 和 LFDOF/RealBokeh 后，LPIPS 一路降至 0.0833（降幅 35.4%）。其中带真实配对和闭环 $K$ 校准的 LFDOF & RealBokeh 单项收益最大，而 ITW 进一步补充了多样化相机硬件与镜头分布，三者叠加效果最佳。
- **生成式先验与可控性的权衡**：在散景合成中，GenRefocus 在全部保真度指标上大幅领先，LVCorr（0.9368）在所有扩散类方法中最高，仅次于内嵌经典物理渲染器的 BokehMe（0.9940）；相比之下，DiffCamera 因必须缩放至 $512 \times 512$ 导致 LVCorr 骤降至 0.5632，而 Bokeh Diffusion 依赖文本反演（textual inversion）既耗时又损失高频细节（LPIPS 0.4999）。
- **跨分布泛化优势明显**：尽管在 RealDOF 上 Bokehlicious 的参考指标（LPIPS/DISTS）略好，但 GenRefocus 在三项无参考感知指标（CLIP-IQA、MANIQA、MUSIQ）均居第一，且在历史黑白老照片和野外失焦照片上能忠实恢复文字和结构，避免了 Bokehlicious 的明显伪影和 VLM（如 Gemini 3 Nano Banana Pro）容易篡改人物面部表情的问题。

## 亮点与洞察
- **用辅助模型与仿真器闭环「盘活」残缺真实数据集**：真实摄影数据往往只满足一半监督条件（缺全清晰图或缺光圈元数据），本文没有放弃这些数据，而是用 DeblurNet + BiRefNet + EXIF 公式补全 ITW，用人工微调掩码 + 仿真器 SSIM 搜索校准 LFDOF/RealBokeh。这种「以模型补输入、以仿真器校参数」的数据工程范式可直接迁移到重打光、曝光调节、运动模糊编辑等缺乏全配对真值的计算摄影任务。
- **以推理误差分布反哺训练的隐式对齐**：在 ITW 数据路线上，BokehNet 接收的不是完美的全清晰真值，而是由 DeblurNet 实际预测出的 $I_{\text{aif}}$。这让第二阶段在训练时就适应了第一阶段可能残留的轻微去模糊伪影和深度噪声，显著降低了两阶段级联常见的误差累积问题。
- **冻结主 LoRA + 新增专属形状 LoRA 的增量可控扩展**：为了在不破坏真实散景分布的前提下引入纯合成的光圈形状控制，作者既构造了强点光源激励数据集 PointLight-1K 解决弱信号问题，又用独立 LoRA 隔离形状学习与基础光学特性。这一思路非常适合在已对齐真实分布的图像编辑扩散模型上外挂稀缺属性的合成控制。

## 局限与展望
- **深度估计误差向离焦图的传播**：方法强依赖单目深度估计器 Depth Pro；在透明玻璃、镜面反射等深度估计天然失效的场景中，模型往往只预测前景玻璃深度而忽略其后的背景，导致聚焦前景时无法正确虚化透过的背景区域。
- **极端模糊下的生成式幻觉风险**：当输入图像存在极度严重的离焦模糊、原始高频信息几乎完全丢失时，基于 FLUX 的扩散去模糊可能编造出看似合理但与真实物体不符的纹理或字符，因此不适用于科学成像、医学或安全敏感等高精度场景。
- **推理开销与复杂光圈泛化受限**：两阶段各需 28 步 FLUX 去噪，单卡 RTX A6000 上单图耗时约 50 秒、显存约 40 GB，距离移动端或交互式实时修图仍有较大差距；同时，光圈形状控制仍依赖仿真数据覆盖的有限模板，未来结合少步蒸馏（如流匹配/一致性蒸馏）与用户手绘任意光圈 PSF 的泛化能力是值得推进的方向。

## 相关工作与启发
- **vs BokehMe / BokehDiff**：这类方法假设输入已是全清晰图，无法直接处理已带有离焦模糊的真实照片；GenRefocus 通过前置 DeblurNet 放宽了输入限制，且通过真实数据微调在 LF-Bokeh 保真度上显著超越二者（LPIPS 0.0833 vs. 0.1228 / 0.1708），代价是单图推理延迟更高，物理相关性 LVCorr 略低于显式混合渲染的 BokehMe。
- **vs DiffCamera**：DiffCamera 采用纯合成数据与显式焦点坐标条件，受限于 $512 \times 512$ 固定分辨率并继承仿真器伪影；GenRefocus 通过无坐标依赖的统一序列条件化与真实-合成混合训练，支持任意分辨率/长宽比并在 LF-Refocus 及 $512 \times 512$ 公平裁剪对比中全面胜出。
- **vs Learn2Refocus**：Learn2Refocus 借助视频扩散在真实数据上生成离散焦平面栈，既无法调节光圈大小，也难以精准对齐用户的任意目标焦点；GenRefocus 通过连续物理离焦图 $D_{\text{def}}$ 同时实现任意点对焦、连续光圈强度调节和自定义光圈形状。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 两阶段解耦与统一序列条件化清晰务实，真正出彩的是补全残缺真实散景数据的混合训练方案与点光源形状微调设计。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖去模糊、散景合成、重对焦三大基准及新构建的光场评测集，消融实验和失败案例剖析都非常扎实。
- 写作质量: ⭐⭐⭐⭐☆ 问题拆解、数据管线图和实验对比逻辑清楚，但在方法公式与附录细节（如部分数字排版）上略有精简空间。
- 价值: ⭐⭐⭐⭐⭐ 兼具高实用性与可迁移的数据补全方法论，为单图计算摄影与可控扩散编辑提供了很强的参考基线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] UniPhys: Unified Planner and Controller with Diffusion for Flexible Physics-Based Character Control](../../ICCV2025/image_restoration/uniphys_unified_planner_and_controller_with_diffusion_for_flexible_physics-based.md)
- [\[CVPR 2026\] Rectifying Latent Space for Generative Single-Image Reflection Removal](../../CVPR2026/image_restoration/rectifying_latent_space_for_generative_single-image_reflection_removal.md)
- [\[ICLR 2027\] LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems](lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble.md)
- [\[CVPR 2025\] Proximal Algorithm Unrolling: Flexible and Efficient Reconstruction Networks for Single-Pixel Imaging](../../CVPR2025/image_restoration/proximal_algorithm_unrolling_flexible_and_efficient_reconstruction_networks_for_.md)
- [\[CVPR 2026\] ExpoCM: Exposure-Aware One-Step Generative Single-Image HDR Reconstruction](../../CVPR2026/image_restoration/expocm_exposure-aware_one-step_generative_single-image_hdr_reconstruction.md)

</div>

<!-- RELATED:END -->
