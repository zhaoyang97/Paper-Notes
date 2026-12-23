---
title: >-
  [论文解读] LensErase: A Foundation Model for Erase Anything
description: >-
  [ICLR 2027][图像生成][图像擦除] 本文提出通用掩码擦除基础模型 LensErase，依托亿级五类场景数据集 LensErase-100M、零额外 token 的 Mask-Aware RoPE 双分支流匹配架构、契约引导强化学习与 TraceFusion 后处理，在六个公开基准和 LensErase-Bench 上大幅刷新 SOTA（HiFi Removal 达 82.80%，远超最强基线 42.80%）。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "图像擦除"
  - "物体移除"
  - "掩码感知位置编码"
  - "扩散模型强化学习"
  - "流匹配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/lenserase_a_foundation_model_for_erase_anything/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/lenserase_a_foundation_model_for_erase_anything/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LensErase: A Foundation Model for Erase Anything

**会议**: ICLR 2027  
**arXiv**: [2610.18072](https://arxiv.org/abs/2610.18072)  
**OpenReview**: [https://openreview.net/forum?id=LqgBCd5zmO](https://openreview.net/forum?id=LqgBCd5zmO)  
**领域**: 图像生成  
**关键词**: 图像擦除, 物体移除, 掩码感知位置编码, 扩散模型强化学习, 流匹配  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/lenserase_a_foundation_model_for_erase_anything/](https://papernotes.org/ICLR2027/image_generation/lenserase_a_foundation_model_for_erase_anything/)  

## 一句话总结
本文提出通用掩码擦除基础模型 LensErase，依托亿级五类场景数据集 LensErase-100M、零额外 token 的 Mask-Aware RoPE 双分支流匹配架构、契约引导强化学习与 TraceFusion 后处理，在六个公开基准和 LensErase-Bench 上大幅刷新 SOTA（HiFi Removal 达 82.80%，远超最强基线 42.80%）。

## 研究背景与动机
图像物体擦除是摄影修图、平面设计与视觉内容生产中的核心能力：给定源图像与用户指定的二值掩码，模型需要理解擦除意图、彻底清除目标及其关联视觉效应，并在空缺处重建与周围场景在几何、语义和纹理上高度一致的内容，同时保持非目标区域原封不动。然而，真实场景中的擦除需求横跨极宽的尺度与形态——从面积不足 1% 的微小瑕疵到占据近半画面的前景主体，从需要精细去笔画的文字和 Logo、半透明叠加的水印，到空间分散的多目标以及超出掩码边界的阴影和倒影。现有开源擦除模型（如 SmartEraser、ObjectClear、OSOR、OmniPaint、RORem）通常只在 10 万至 100 万级数据上训练，往往偏向自然图像单目标，在跨场景、多目标或复杂关联效应上频频出现残留、伪影或误改背景。

构建真正“万物皆可擦”的基础模型面临三重交织的瓶颈。首先是数据与先验瓶颈：直接用编辑模型做“移除”来合成训练对很容易自带残留和模糊，而把强文生图模型改造成擦除模型时，常规通道拼接或额外掩码 token 序列既增加开销又容易破坏预训练生成先验，且直接将目标区域置零会丢掉识别阴影和恢复半透明水印底图的线索。其次是随机采样稳定性瓶颈：即便大规模监督训练赋予了模型广泛能力，同一输入在不同采样下仍会出现有的干净、有的留残影或误改邻近物体的波动，且像素重建损失难以对齐“彻底清除优先”的语义目标。最后是保真度瓶颈：VAE 编解码不可避免地给未编辑区域引入微小色偏或纹理漂移，而简单的掩码内回贴又会截断掩码外的阴影与倒影清除效果。

本文的切入角度是沿着“数据规模与真实分布对齐 → 最小侵入的视觉先验适配 → 契约级语义奖励优化 → 残差感知融合”整条链路系统重设计。**核心 idea：用反向“先添加再反转”与分域合成构建亿级真实目标分布数据集 LensErase-100M，通过将双分支均初始化为预训练图像分支并用 3D Mask-Aware RoPE 无开销注入完整源图与掩码，再结合基于源图擦除契约的门控强化学习与残差驱动的 TraceFusion 推理融合，在彻底清除目标及关联效应的同时无损保留未编辑背景。**

## 方法详解

### 整体框架
LensErase 以源图像与二值选择掩码为唯一条件输入，输出清除目标及关联效应后的高保真图像。系统由五个紧密衔接的环节构成：首先构建覆盖 5 大场景、共 1.0107 亿三元组的预训练数据集 LensErase-100M（以及 14 万精选 SFT 数据和 1.9 万 RL 任务）；接着基于文生图 MMDiT 模型 Lens，将图像分支与条件分支全部初始化为预训练图像分支，用 Mask-Aware RoPE 在位置编码层直接标记源图掩码，经两阶段冻结-解冻区域加权流匹配预训练与 LoRA SFT 得到强监督基座；随后引入契约引导强化学习，为每个源图-掩码先生成候选无关的擦除契约并用移除感知门控奖励做 DiffusionNFT 优化；最后在推理阶段用 20 步 Euler 采样生成图像，并通过 TraceFusion 基于源图与输出残差自适应估计有效编辑区，将区域外的未编辑内容无损还原为源图。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：源图像 + 二值擦除掩码"] --> B["LensErase-100M 分域数据构建<br/>5类场景 1.01亿三元组 + SFT/RL 精选集"]
    B --> C["双分支视觉初始化与 Mask-Aware RoPE<br/>完整源图条件 + 3D 位置编码注入掩码"]
    C --> D["两阶段区域加权流匹配与 LoRA SFT<br/>先冻图像主干再联合训练，掩码区 5 倍加权"]
    D --> E["契约引导与移除门控强化学习<br/>源图契约 + 五维奖励 + 0.5^n0 门控 + DiffusionNFT"]
    E --> F["TraceFusion 残差自适应推理融合<br/>多尺度残差 + Gamma 暗部检测 + 线性 RGB 羽化"]
    F --> G["输出：干净且背景无损的擦除图像"]
```

### 关键设计

**1. LensErase-100M 分域数据构建：用真实目标分布与分场景管线突破规模和覆盖瓶颈**

现有物体移除数据集规模仅在 100K–1M 量级，且直接用编辑模型执行“移除”来构造伪真值容易把残留与伪影带进监督信号。作者观察到通用编辑模型做“添加”远比做“移除”可靠，因此对占比最大的常规数据（77.6M）采用反向构造：基于 15 个粗类分层词表与动态类别均衡，让 GPT-4.1 根据原图和描述生成合理的新增物体指令，用编辑模型将物体插入真实图像作为擦除输入，而把未经修改的真实原图作为干净目标；随后联合低频 DCT 与 DINOv3 特征差异提取正负点提示，交给 SAM2 生成精细掩码。这样既把监督信号牢牢锚定在真实图像分布上，又自然保留了插入物体带来的阴影与接触效应。

针对单一路径难以覆盖的长尾场景，作者额外设计了四条专用管线：水印数据（9.99M）通过程序化随机字体、透明度、旋转与平铺布局做 Alpha 合成，掩码精确无噪；大掩码数据（4.02M）用白底前景生成 + BiRefNet 抠图 + YOLOE 避障粘贴补足超大目标覆盖；视觉文字数据（1.44M）用 PaddleOCR 前后对比叠加 SSIM 过滤并做泊松融合消除色缝，确保未选中文字与载体不受影响；海报数据（8.02M）显式建模带 z-order 遮挡关系的图层渲染，删除部分图层后按实际可见像素导出掩码。后续 SFT（140K）剔除合成大掩码并改用专业设计师真海报与 GPT-5.6 Sol 质检，RL（19K）则专门挖掘 SFT 失败案例中的 Hard/Extreme 难例。

**2. 双分支视觉初始化与 Mask-Aware RoPE：保留完整源图且零额外 token 注入掩码**

将文生图 MMDiT（Lens）改造成擦除模型时，条件输入不再是文本而是“完整源图像 + 二值掩码”。如果沿用预训练的文本分支权重，条件流缺乏视觉归纳偏置，实验显示会导致重建彻底崩溃（HiFi Removal 跌至 0%）；如果把掩码区域直接抹零，模型会丢失定位关联阴影和还原半透明水印底图的视觉线索。因此 LensErase 丢弃文本权重，将条件分支和图像分支全部初始化为 Lens 预训练图像分支，并把未挖空的完整源图隐特征送入条件分支，噪声目标隐特征送入图像分支。

为了不引入额外掩码 token 序列或修改潜空间通道，作者提出 Mask-Aware RoPE，将 2D 空间 RoPE 扩展为 3D（通道在模态、高、宽三轴按 8/28/28 分配）。具体而言，先将二值掩码通过自适应最大池化下采样到源图 token 网格并按 0.5 二值化，直接把每个源图 token 的模态坐标设为掩码值（1 表示待擦除区域，0 表示未选中区域），同时给图像分支的噪声目标 token 统一赋予代理模态坐标 2：

$$\mathbf{p}^{\mathrm{cond}}_{i}=(m_{i},h_{i},w_{i}), \qquad \mathbf{p}^{\mathrm{img}}_{i}=(2,h_{i},w_{i})$$

由于 RoPE 仅作用于每个 MMDiT 块的 Query 和 Key、不改动 Value，模型在几乎零计算开销下就能在全局注意力中精确区分“待擦除源图区域”“待保留源图区域”和“待生成的目标画面”。

**3. 两阶段区域加权流匹配与 LoRA SFT：保护生成先验并聚焦小面积编辑区**

直接端到端解冻微调会把刚改造的条件分支的早期梯度噪声灌入图像主干，破坏预训练生成先验。作者采用两阶段冻结-解冻预训练：第一阶段冻结图像主干的所有专属参数，仅训练条件分支、共享时间步嵌入及输出归一化/投影层，让条件流先学会对齐掩码语义；第二阶段再解冻图像主干联合微调。此外，擦除目标往往只占画面一小部分，均匀的流匹配损失会被大片不变背景稀释。为此，训练将原始掩码在像素空间做 31×31 膨胀并池化到 token 网格得到监督区域，给区域内 token 赋予 $\lambda=5$ 的权重，并用总权重归一化以消除不同掩码面积带来的梯度尺度漂移：

$$\mathcal{L}_{\mathrm{FM}}=\mathbb{E}_{I_{\text{input}},I_{\text{output}},M,t,\epsilon}\!\left[\frac{\sum_{i=1}^{N}\omega_{i}\lVert v_{\theta,i}(z_{t},t,z_{\text{src}};M)-v_{i}^{\star}\rVert_{2}^{2}}{\sum_{i=1}^{N}\omega_{i}}\right], \qquad \omega_i = 1 + (\lambda - 1)\tilde{M}_i$$

预训练完成后，在 14 万高分辨率精选 SFT 集上固定主干与 VAE，对双分支注意力投影层接入 rank-64 LoRA 继续以同一区域加权目标微调，进一步提升高分辨率排版、纹理与细节质量。

**4. 契约引导与移除门控强化学习：抑制随机采样波动并杜绝“高保真但没擦干净”**

SFT 模型在不同随机种子下表现仍有方差，且若直接对候选输出打综合分，模型很容易靠“不改动画面来拿高保真/高背景保留分”钻空子。作者为每个源图-掩码先构建候选无关的**擦除契约** $\mathcal{K}=(\mathcal{T},\mathcal{E},\mathcal{O})$：在看到任何生成结果之前，由 GPT-5.6 Sol 结合源图、掩码及局部放大视图明确列出待清除主体 $\mathcal{T}$、归属该主体的关联效应 $\mathcal{E}$（阴影、倒影、水痕等）以及周边必须保护的独立物体 $\mathcal{O}$。同一条件下的 16 个随机采样共享这份固定契约，保证组内打分标准严格一致。

奖励由五部分构成：VLM 评判的 Removal、Reconstruction、Preservation、Cleanliness 四个语义分，加上在预期不变区域计算源图与候选图 PSNR（经平滑步函数与组内相对分融合）得到的 Outside Fidelity。针对海报、水印和文字，还引入了确定性参考图分或弱参考分。最关键的机制在于**移除感知门控**：先按权重加权得到基础奖励 $b$，再统计 Removal 各项适用子指标中得 0 分的个数 $n_0$，每出现一项彻底未擦除，总奖励乘以 $0.5$：

$$r = 0.5^{\,n_0} \sum_{p \in \mathcal{P}} \lambda_p P_p$$

这种指数衰减门控既防止高背景保真度掩盖擦除失败，又避免单一项硬清零导致梯度消失。随后基于组内方差自适应缩放的优势值，采用 DiffusionNFT 策略优化更新新的 rank-64 LoRA 适配器，并用固定 SFT 参考模型施加 KL/速度正则。

**5. TraceFusion 残差自适应推理融合：消除 VAE 背景漂移同时放行掩码外阴影清除**

即使生成结果语义完美，VAE 编解码也会在未编辑区域引入肉眼可察的细微模糊或色偏；但若直接用输入掩码做硬粘贴，又会把模型在掩码之外成功擦掉的阴影、倒影重新贴回原图。TraceFusion 在推理后通过残差分析自动圈定真正的有效编辑区：先对生成图与源图之差做高斯平滑，并减去膨胀掩码外部的逐通道中位数以抵消全局重建偏置，得到残差幅值 $d(x)$；在 0–255 尺度上用低阈值 4 提取连通分量，仅保留面积达标且包含足够多高于高阈值 10 像素的分量，从而滤除碎小噪声同时保留掩码外的真实关联效应变动。

由于暗部区域的阴影变动在原亮度空间残差偏弱，TraceFusion 额外对源图和生成图施加统一的 $\gamma=0.75$ 提亮变换后重复检测，但仅接纳与主编辑支撑连通且大部分像素亮度不高于 96 的暗部补充分量。最后对合并支撑区域外侧做归一化欧氏距离羽化得到混合权重 $\alpha$，并在**线性 RGB 空间**完成源图与生成图的融合：

$$\hat{I}_{\text{output}}^{\mathrm{TF}}=\mathcal{C}^{-1}\!\left[\alpha\odot\mathcal{C}(\hat{I}_{\text{output}})+(1-\alpha)\odot\mathcal{C}(I_{\text{input}})\right]$$

### 损失函数 / 训练策略
- **预训练**：基于 48 层 MMDiT（24 头 × 64 维，步长 16）与 Lens 图像分支双路初始化，在 96 张 NVIDIA A100 上训练约 2 周；分辨率桶覆盖 512–1440，9 种宽高比（1:2 至 2:1）。
- **SFT**：16 张 GPU 训练约 3 天，rank-64 LoRA（$\alpha=64$，dropout=0）注入双流注意力 Q/K/V/O 投影，5,000 步，学习率 $2\times 10^{-5}$ 余弦退火，分辨率扩展至 512–1792。
- **RL（DiffusionNFT）**：合并 SFT LoRA 作为固定参考，挂新 rank-64 LoRA 在 16 张 GPU 训练约 5 天，AdamW 学习率 $5\times 10^{-5}$，每组 16 采样（至少 12 个有效奖励才更新），单次 collection 不混域，$\beta=0.5, A_{\max}=5, \lambda_{\mathrm{ref}}=10^{-4}$，共 100 次有效策略更新，采样策略以动量 $\eta_k=\min(0.001k,0.5)$ 滑动更新。
- **推理**：20 步确定性 Euler 采样，输入按 16 倍数填充后裁回原尺寸，全程固定同一组 TraceFusion 超参。

## 实验关键数据

### 主实验
论文在 6 个带真值的公开基准（对比 12 个开源方法，下表列各基准综合排名最高的最强基线）以及自建 500 例无参考基准 LensErase-Bench 上进行了系统评测。

| 基准数据集 | 指标 | 本文 (LensErase) | 之前 SOTA | 提升 |
|-----------|------|------------------|-----------|------|
| OBER-Test | PSNR↑ / LPIPS↓ / FID↓ | **34.96** / **0.0256** / **16.97** | 33.05 / 0.0338 / 19.16 (ObjectClear) | +1.91 dB / -0.0082 / -2.19 |
| RORD-Val-343 | PSNR↑ / LPIPS↓ / FID↓ | **28.23** / **0.0601** / **20.53** | 26.21 / 0.1037 / 25.42 (ObjectClear/OSOR) | +2.02 dB / -0.0436 / -4.89 |
| RemovalBench | PSNR↑ / LPIPS↓ / FID↓ | **28.16** / **0.1125** / **33.67** | 25.99 / 0.1935 / 43.25 (ObjectClear/OSOR/OmniPaint) | +2.17 dB / -0.0810 / -9.58 |
| OmniPaint-Bench (captured) | PSNR↑ / LPIPS↓ / FID↓ | **26.22** / **0.1257** / **33.29** | 26.02 / 0.1336 / 37.52 (OSOR) | +0.20 dB / -0.0079 / -4.23 |
| AnimeEraseBench | PSNR↑ / LPIPS↓ / FID↓ | **30.50** / **0.0527** / **17.20** | 27.96 / 0.0967 / 24.45 (OSOR) | +2.54 dB / -0.0440 / -7.25 |
| TextEraseBench | PSNR↑ / LPIPS↓ / FID↓ | **36.88** / **0.0339** / **13.51** | 32.04 / 0.0728 / 18.52 (OSOR) | +4.84 dB / -0.0389 / -5.01 |
| LensErase-Bench | Overall↑ / HiFi Removal(%)↑ | **95.22** / **82.80%** | 73.59 / 42.80% (OmniPaint) | +21.63 / +40.00 pp |

在 LensErase-Bench 的四个子维度上，LensErase 的 Removal / Inpainting / Preservation / Cleanliness 分别达到 **95.15 / 92.40 / 96.35 / 97.05**，远高于代表性基线 OSOR（73.85 / 60.45 / 75.55 / 73.55）和 OmniPaint（69.20 / 66.15 / 80.20 / 83.20）。

### 消融实验

**阶段级消融（表 3，公开基准为 6 基准均值）：**

| 配置 | Removal↑ | Inpainting↑ | Preservation↑ | Overall↑ | HiFi Removal(%)↑ | 公开基准 PSNR↑ | 公开基准 LPIPS↓ |
|------|----------|-------------|---------------|----------|------------------|----------------|-----------------|
| Pre-Training | 82.35 | 84.65 | 91.05 | 86.51 | 65.80 | 28.03 | 0.0855 |
| +SFT | 88.65 | 87.15 | 92.05 | 89.91 | 70.80 | 28.14 | 0.0826 |
| +RL | 94.95 | **92.65** | 93.35 | 94.41 | 81.60 | 28.70 | 0.0816 |
| +TraceFusion (Full) | **95.15** | 92.40 | **96.35** | **95.22** | **82.80** | **30.82** | **0.0684** |

**预训练架构与策略消融（表 4 & 表 7，均在预训练 raw 输出下评测）：**

| 配置 | Overall↑ | HiFi Removal(%)↑ | 公开基准 PSNR↑ | 公开基准 LPIPS↓ | 说明 |
|------|----------|------------------|----------------|-----------------|------|
| Mask-Aware RoPE (Stage 2) | **86.51** | **65.80** | **28.03** | **0.0855** | 完整预训练方案 |
| Channel Concat | 84.32 | 58.80 | 27.84 | 0.0869 | Preservation 骤降至 82.90 |
| Token Concat | 80.78 | 51.40 | 27.41 | 0.0965 | 额外 token 序列且效果明显下滑 |
| Text initialization | 36.42 | 0.00 | 10.71 | 0.7420 | 保留文本分支权重导致重建崩溃 |
| No freeze（直接联合训练） | 81.27 | 55.80 | 26.76 | 0.1020 | 早期梯度破坏生成先验，掉 10 pp |
| Always freeze（全程冻图像主干） | 83.59 | 58.60 | 27.66 | 0.0864 | 表达受限，掉 7.2 pp |

### 关键发现
- **RL 带来最大的语义跃升，TraceFusion 带来最大的像素保真跃升**：在表 3 中，RL 将 HiFi Removal 从 70.80% 一举拉升至 81.60%（+10.80 pp），Removal 从 88.65 提升到 94.95；而 TraceFusion 在不损伤擦除完整度的前提下，将 6 基准平均 PSNR 从 28.70 推高到 30.82 dB（+2.12 dB）、LPIPS 从 0.0816 降至 0.0684。
- **移除奖励与门控是 RL 防作弊的命门**：附录表 17 的奖励消融表明，去掉 Removal 项及其门控后，模型虽然把 Preservation 刷到 98.70，但 Removal 从 94.95 断崖式暴跌至 43.35、HiFi Removal 跌至 38.80%；单独去掉 Outside Fidelity 则导致 PSNR 从 28.70 降至 26.69 dB。
- **视觉初始化与两阶段解冻缺一不可**：用文生图模型原有的文本分支权重初始化条件流虽然 Removal 表面高，但 Inpainting 仅 1.30、HiFi Removal 为 0%；而不经 Stage 1 冻结适配直接联合训练会让 HiFi Removal 掉 10 个百分点。
- **跨领域泛化强**：在动漫（AnimeEraseBench）和文字（TextEraseBench）上分别取得 +2.54 dB 和 +4.84 dB 的 PSNR 领先，验证了分域亿级数据的泛化收益。

## 亮点与洞察
- **反向“先添加再反转”数据范式**：巧妙利用图像编辑模型“加物体比删物体稳”的不对称性，把真实原图留作擦除目标，从源头杜绝伪真值残影并天然带入阴影/接触光影，这一思路可直接迁移至视频去物、去遮挡等其他逆向编辑任务。
- **3D Mask-Aware RoPE 的极简条件注入**：把二值掩码直接编码成 RoPE 的第 3 维模态坐标，不加新 token、不改 latent 通道、不增计算量，却比通道拼接和 token 拼接高出 7–14 个百分点 HiFi Removal，对所有需要空间区域条件控制的多模态 DiT 任务（局部重绘、区域风格化）极具启发。
- **候选无关擦除契约 + 指数门控奖励**：先看源图定契约再评候选，消除了 VLM 评判漂移；$0.5^{n_0}$ 门控干净利落地解决了多目标 RL 中“靠高背景保真弥补擦除失败”的 reward hacking 问题。
- **TraceFusion 的“残差+暗部 Gamma”自适应融合**：超越了传统掩码硬回贴，在修复 VAE 轻度背景退化的同时还能把模型擦掉的掩码外阴影和倒影完整保留下来，是一个即插即用、零训练成本的后处理技巧。

## 局限与展望
- **超高清（如 4K）训练数据构建受限**：作者明确指出，当前亿级常规数据依赖通用图像编辑模型执行物体插入，而现有编辑模型在 4K 等超高分辨率上稳定性仍不足，制约了模型向超高清专业修图场景的直接扩展。
- **强依赖闭源大模型生态**：从数据筛选、SFT 质检、RL 擦除契约构建、RL 在线奖励打分到 LensErase-Bench 评测，全链路深度依赖 GPT-4.1 与 GPT-5.6 Sol，开源复现成本高，且评测与训练奖励共享同一 VLM 家族（GPT-5.6 Sol）存在潜在的评测偏好耦合风险。
- **训练与算力门槛高且缺少视频维度**：预训练耗时 96×A100 两周，当前也仅支持单张静态图像。未来可探索开源轻量奖励模型替代闭源 VLM、面向 4K 的分块/局部高频数据合成，以及将 Mask-Aware RoPE 与 TraceFusion 推广至时序一致的视频擦除。

## 相关工作与启发
- **vs ObjectClear / SmartEraser**：两者主要围绕自然图像物体移除与关联效应设计（数据量级在 100K–1M，常需注意力引导或特定掩码引导策略）；LensErase 将数据规模推进到 1 亿级并显式覆盖文字、水印、海报与大掩码，同时用 Mask-Aware RoPE + 契约 RL 统一解决，在 OBER-Test 和 LensErase-Bench 上均大幅领先。
- **vs OmniPaint / OSOR**：OmniPaint 通过成对与无配对数据兼顾物体移除与插入，OSOR 探索一步/高效擦除并提出 AnimeEraseBench 和 TextEraseBench；但二者在复杂多目标与高保真要求下 HiFi Removal 仅为 42.80% 和 32.60%，LensErase 凭借流匹配强先验、契约门控 RL 与 TraceFusion 将其提升至 82.80%。
- **vs BrushNet / 传统局部重绘**：传统 inpainting 模型通常先抹除掩码内像素再补全，无法利用目标外观推断掩码外阴影或还原半透明水印底层纹理；LensErase 保留完整源图并用 3D RoPE 区分区域，从根本上适配了“擦除”而非单纯“填洞”的物理需求。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ Mask-Aware RoPE、契约引导门控 RL 与 TraceFusion 每一环都切中擦除任务痛点，系统集成度极高。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 6 个公开基准（12 个基线）+ 自建 500 例多维基准，阶段、架构、初始化、训练策略与奖励消融非常完整。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事清晰紧凑，主文与附录细节（超参、公式、数据比例、prompt 准则）交代极扎实。
- 价值: ⭐⭐⭐⭐⭐ 建立了通用“Erase Anything”基础模型的完整数据-架构-后训练-推理范式，工程与研究参考价值都很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] You Only Erase Once: Erasing Anything without Bringing Unexpected Content](../../CVPR2026/image_generation/you_only_erase_once_erasing_anything_without_bringing_unexpected_content.md)
- [\[CVPR 2026\] CoD: A Diffusion Foundation Model for Image Compression](../../CVPR2026/image_generation/cod_a_diffusion_foundation_model_for_image_compression.md)
- [\[ICML 2025\] GRAM: A Generative Foundation Reward Model for Reward Generalization](../../ICML2025/image_generation/gram_a_generative_foundation_reward_model_for_reward_generalization.md)
- [\[CVPR 2025\] Visual Persona: Foundation Model for Full-Body Human Customization](../../CVPR2025/image_generation/visual_persona_foundation_model_for_full-body_human_customization.md)
- [\[CVPR 2025\] CustAny: Customizing Anything from A Single Example](../../CVPR2025/image_generation/custany_customizing_anything_from_a_single_example.md)

</div>

<!-- RELATED:END -->
