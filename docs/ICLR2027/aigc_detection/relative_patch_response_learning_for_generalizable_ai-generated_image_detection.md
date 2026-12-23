---
title: >-
  [论文解读] Relative Patch Response Learning for Generalizable AI-Generated Image Detection
description: >-
  [ICLR 2027][AIGC检测][AI生成图像检测] 本文针对 ViT 混合视图中自注意力引发的上下文偏移问题，提出相对块响应学习（PRL），通过比较同一图像块在两个对齐混合视图间的得分变化并以未变源图像块作为内部参考，在 8 个标准基准和 3 个真实野外基准上分别以 96.40% 和 93.74% 的平均平衡准确率领先此前最优方法 4.3% 和 5.9%。
tags:
  - "ICLR 2027"
  - "AIGC检测"
  - "AI生成图像检测"
  - "相对块响应学习"
  - "上下文偏移"
  - "对齐图像对"
  - "跨生成器泛化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/aigc_detection/relative_patch_response_learning_for_generalizable_ai-generated_image_detection/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/aigc_detection/relative_patch_response_learning_for_generalizable_ai-generated_image_detection/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Relative Patch Response Learning for Generalizable AI-Generated Image Detection

**会议**: ICLR 2027  
**arXiv**: [2610.11876](https://arxiv.org/abs/2610.11876)  
**OpenReview**: [https://openreview.net/forum?id=N1PhdtojjK](https://openreview.net/forum?id=N1PhdtojjK)  
**代码**: [https://github.com/wittyuu/Relative-Patch-Response-Learning](https://github.com/wittyuu/Relative-Patch-Response-Learning)  
**领域**: AIGC检测  
**关键词**: AI生成图像检测, 相对块响应学习, 上下文偏移, 对齐图像对, 跨生成器泛化  
**网页版**: [https://papernotes.org/ICLR2027/aigc_detection/relative_patch_response_learning_for_generalizable_ai-generated_image_detection/](https://papernotes.org/ICLR2027/aigc_detection/relative_patch_response_learning_for_generalizable_ai-generated_image_detection/)  

## 一句话总结
本文针对 ViT 混合视图中自注意力引发的上下文偏移问题，提出相对块响应学习（PRL），通过比较同一图像块在两个对齐混合视图间的得分变化并以未变源图像块作为内部参考，在 8 个标准基准和 3 个真实野外基准上分别以 96.40% 和 93.74% 的平均平衡准确率领先此前最优方法 4.3% 和 5.9%。

## 研究背景与动机
AI 生成图像检测的核心难题在于跨生成器泛化与真实网络环境下的后处理鲁棒性。早期检测器依赖频谱统计、像素残差等手工取证特征，或基于 CLIP、DINO 等视觉基础模型（VFM）提取表征，但它们通常使用独立收集的真实图像与生成图像进行训练。这类非对齐数据在语义内容、存储格式与分辨率上存在系统性差异，检测器极易学到与生成痕迹无关的捷径特征。为了消除内容偏差，DRCT、AlignedForensics、B-Free 和 DDA 等方法开始通过扩散模型或 VAE 重建构造内容对齐的「真实-生成」图像对；然而，这些方法仅在数据构造阶段利用了对齐关系，训练时仍把成对图像拆成独立样本施加图像级标签，图像间的细粒度对应关系被白白浪费。

为了更充分地挖掘对齐图像对，近期方法（如 PPL）将真实图像的部分图像块（patch）替换为对齐重建图像中的对应块，构成混合视图并对每个块直接施加「真实或生成」的逐块源标签。但本文指出，这种逐块绝对标签在 Vision Transformer 架构下存在本质缺陷：自注意力机制允许所有 token 在整张视图内交互，替换进来的生成块会把生成痕迹扩散到周围的真实块中，而真实块也会稀释生成块的信号。结果，即使某个真实块自身的像素输入丝毫未变，它在混合视图中的特征与预测得分仍会随周围上下文一起漂移。作者将这一现象定义为**上下文偏移（contextual shift）**。此时每个块的特征同时混杂了「自身来源痕迹」与「全局上下文偏移」，只标注块来源的绝对标签无法区分二者，强行把整个特征推向单一类别反而污染了局部取证监督。

面对这一矛盾，本文不再试图给混合视图中的每个块指定绝对标签，而是转向监督同一位置在两个不同混合视图之间的得分变化——即「块响应（patch response）」。**核心 idea：从同一对齐图像对构造生成面积一大一小的两个混合视图，以两视图间来源未变的图像块响应作为上下文偏移的直接参照，通过相对响应监督扣除非局部偏移、以参考组一致性稳固参照基准，并辅以生成面积排序约束，从而在不依赖逐块绝对标签的情况下提取纯净且泛化的生成痕迹。**

## 方法详解

### 整体框架
PRL 基于冻结的 DINOv3 ViT-L/16 主干并引入 LoRA 微调，在训练阶段接收一对内容对齐的真实图像与合成图像，输出用于测试时单图判别的端到端检测器。整个流程分为两条协同路径：首先通过对齐区域混合，用两个生成面积不同的随机矩形掩码构造「小视图」与「大视图」，并按位置来源是否变化将所有图像块划分为两组变化集和两组参考集；接着两个视图经共享编码器得到最终层 patch token，由线性打分头计算每个块在两视图间的得分差（块响应），并联合施加相对响应、参考组一致性和生成面积排序三项响应损失，同时由门控 MLP 检测头汇总 token 输出图像级真伪概率。推理阶段无需成对输入或掩码，仅需将单张测试图送入编码器与门控检测头即可完成判定。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["对齐图像对<br/>真实图像 + VAE重建合成图像"] --> B["对齐区域混合与四分区构建<br/>双掩码生成小/大混合视图并划分四集合"]
    B --> C["共享 ViT 编码器<br/>冻结 DINOv3 ViT-L/16 + LoRA"]
    C --> D["相对块响应监督<br/>线性打分头求块响应并扣除参考偏移"]
    C --> E["参考组一致性约束<br/>压缩同源未变参考组的响应方差"]
    C --> F["生成面积排序与门控图像判定<br/>视图级面积排序 + 门控MLP二分类"]
    D --> G["联合优化 LoRA / 打分头 / 门控头<br/>推理时单图走编码器+门控头输出真伪"]
    E --> G
    F --> G
```

### 关键设计

**1. 对齐区域混合与四分区构建：制造受控的局部来源变化与天然偏移参照**

直接对单张混合视图打逐块标签之所以失效，是因为单个视图里无法观测「仅改变上下文、不改变自身像素」所引起的特征漂移。PRL 在编码器的 $21 \times 21$ 块网格（共 $P=441$ 个不重叠块）上对对齐图像对采样两个二值矩形掩码，分别构造生成块数量较少的小视图和较多的大视图（要求两视图的生成比例严格不同，比例均匀采样自 $[0.1, 0.9]$，长宽比对数均匀采样自 $[0.5, 2]$）。

由此，网格上的每个位置按其在小视图与大视图中的来源自然落入四个互斥集合：始终为真实的参考集 $\mathcal{S}^{\mathrm{r,r}}$、始终为合成的参考集 $\mathcal{S}^{\mathrm{s,s}}$、由真变假的变化集 $\mathcal{S}^{\mathrm{r,s}}$ 以及由假变真的变化集 $\mathcal{S}^{\mathrm{s,r}}$。由于图像对在空间和内容上严格对齐，每个位置在两视图间的差异完全脱离了语义内容干扰；更重要的是，参考集内的块在两视图中像素完全一致，它们的得分变化纯粹由其他位置的替换所触发，直接暴露了当前图像对下的上下文偏移量。

**2. 相对块响应监督：以同源参考组为基线抵消自注意力上下文偏移**

对于共享编码器输出的小视图和大视图 patch token，PRL 用一个共享线性打分头 $\bm{w}$ 将每个块映射为标量合成证据分，并定义位置 $p$ 的块响应为大视图得分减去小视图得分，即 $\Delta_p = z_p^{\mathrm{large}} - z_p^{\mathrm{small}}$。由于变化集中的块响应同时包含「自身来源翻转」和「全局上下文偏移」，PRL 将每个变化集与其在小视图中来源相同的参考集配对——用 $\mathcal{S}^{\mathrm{r,s}}$ 对比 $\mathcal{S}^{\mathrm{r,r}}$，用 $\mathcal{S}^{\mathrm{s,r}}$ 对比 $\mathcal{S}^{\mathrm{s,s}}$。每一对集合从相同初始来源出发、暴露于相同的全局视图变化，仅在自身是否翻转上存在差异，因此参考组的平均响应可作为该变化组上下文偏移的估计。

基于此，PRL 计算两组相对响应，要求由真变假的块响应高于真实参考组、由假变真的块响应低于合成参考组，并在参考组均值上施加停止梯度（$\operatorname{sg}$）防止该损失反推参考组移动：

$$\tau^{\mathrm{r}} = \frac{1}{|\mathcal{S}^{\mathrm{r,s}}|}\sum_{p\in\mathcal{S}^{\mathrm{r,s}}}\Delta_p - \operatorname{sg}\!\left(\frac{1}{|\mathcal{S}^{\mathrm{r,r}}|}\sum_{p\in\mathcal{S}^{\mathrm{r,r}}}\Delta_p\right), \qquad \tau^{\mathrm{s}} = \operatorname{sg}\!\left(\frac{1}{|\mathcal{S}^{\mathrm{s,s}}|}\sum_{p\in\mathcal{S}^{\mathrm{s,s}}}\Delta_p\right) - \frac{1}{|\mathcal{S}^{\mathrm{s,r}}|}\sum_{p\in\mathcal{S}^{\mathrm{s,r}}}\Delta_p$$

$$\mathcal{L}_{\mathrm{rel}} = \frac{1}{2}\big[\operatorname{softplus}(-\tau^{\mathrm{r}}) + \operatorname{softplus}(-\tau^{\mathrm{s}})\big]$$

若某一配对中的集合为空，则仅计算另一项。通过「减参考」而非「押绝对标签」，模型既容忍自注意力带来的全局偏移，又能精准把梯度聚焦到真正发生来源翻转的局部生成痕迹上。

**3. 参考组一致性约束：保证未变源参考组作为整体平稳漂移**

用参考组的均值去估计变化组的上下文偏移有一个隐含前提：同一参考组内的各个块必须具有相近的偏移量。如果参考组内部响应高度离散（例如靠近替换边界的块剧烈波动、远离边界的块几乎不动），那么组均值就无法准确代表变化组所受的上下文偏移。

为此，PRL 引入参考组一致性损失 $\mathcal{L}_{\mathrm{coh}}$，对两个参考集 $\mathcal{S}^{\mathrm{r,r}}$ 和 $\mathcal{S}^{\mathrm{s,s}}$ 内每个位置相对各自组均值的平方偏差求平均：

$$\mathcal{L}_{\mathrm{coh}} = \frac{1}{|\mathcal{S}^{\mathrm{r,r}}|+|\mathcal{S}^{\mathrm{s,s}}|}\left[\sum_{p\in\mathcal{S}^{\mathrm{r,r}}}\left(\Delta_p - \bar{\Delta}^{\mathrm{r,r}}\right)^2 + \sum_{p\in\mathcal{S}^{\mathrm{s,s}}}\left(\Delta_p - \bar{\Delta}^{\mathrm{s,s}}\right)^2\right]$$

关键在于，这一损失只约束组内方差而不把均值强行压向零：它允许参考块随着自注意力上下文整体平移，但要求所有未变源块步调一致，从而为相对响应监督提供低噪声、可信赖的参照锚点。

**4. 生成面积排序与门控图像判定：建立视图级单调约束与单图推理头**

仅靠相对响应和参考一致性只能约束局部块之间的相对关系，无法保证整张视图的全局得分随合成区域扩大而单调上升。由于大视图比小视图多出 $|\mathcal{S}^{\mathrm{r,s}}| - |\mathcal{S}^{\mathrm{s,r}}| > 0$ 个合成块，PRL 增加面积排序损失 $\mathcal{L}_{\mathrm{rank}}$，要求两视图的全局响应总和 $\sum_{p=1}^P \Delta_p$ 为正，并将总增益除以新增合成块数以衡量「每增加一个合成块带来的平均得分增益」，同时在外部乘以面积差占比 $\frac{|\mathcal{S}^{\mathrm{r,s}}| - |\mathcal{S}^{\mathrm{s,r}}|}{P}$ 保持梯度在任意面积差下有界：

$$\mathcal{L}_{\mathrm{rank}} = \frac{|\mathcal{S}^{\mathrm{r,s}}| - |\mathcal{S}^{\mathrm{s,r}}|}{P}\,\operatorname{softplus}\!\left(-\frac{\sum_{p=1}^P \Delta_p}{|\mathcal{S}^{\mathrm{r,s}}| - |\mathcal{S}^{\mathrm{s,r}}|}\right)$$

在图像级分类端，PRL 采用一个门控 MLP 检测头，为每个最终层 patch token 预测归一化权重、加权池化后再映射到单图真伪 logit，并以真实图标签为 0、凡含合成块的图像标签为 1 进行二元交叉熵（$\mathcal{L}_{\mathrm{img}}$）训练。响应损失通过线性打分头反向传播塑造主干 token 的局部取证敏感度，门控检测头则能在测试时自动聚焦于关键区域——这也是 PRL 无需额外篡改训练数据就能直接迁移到局部篡改检测的原因。

### 损失函数 / 训练策略
总体训练目标为图像级二元交叉熵与三项响应损失的加权和：

$$\mathcal{L} = \mathcal{L}_{\mathrm{img}} + \lambda_{\mathrm{rel}}\mathcal{L}_{\mathrm{rel}} + \lambda_{\mathrm{coh}}\mathcal{L}_{\mathrm{coh}} + \lambda_{\mathrm{rank}}\mathcal{L}_{\mathrm{rank}}$$

其中默认权重 $(\lambda_{\mathrm{rel}}, \lambda_{\mathrm{coh}}, \lambda_{\mathrm{rank}}) = (0.3, 0.3, 0.1)$，图像级损失在批次内对真实图与合成图等权平均。训练数据直接复用 DDA 的 MSCOCO 真实图与 Stable Diffusion 2.1 VAE 重建对齐对；对每对样本以 0.5 概率送入「真实图 + 两个混合视图」，其余情况送入「真实图 + 完整合成图」。所有图像统一中心裁剪至 $336 \times 336$（当宽高均超过 1,024 时改为整图缩放至 $336 \times 336$），并对成对图像同步施加相同的随机 JPEG 压缩、高斯模糊与色彩抖动以保持对齐。LoRA 秩为 8、缩放系数 $\alpha=1$，注入每个 Transformer 块的注意力 Q/K/V/O 及两层 MLP 投影；使用 Adam 优化器、学习率 $10^{-4}$，在两张 A100 GPU 上以每卡 16 对样本的批大小训练。

## 实验关键数据

### 主实验
作者在 8 个涵盖 GAN、扩散模型和自回归模型的标准基准，以及 3 个包含未知生成器与社交平台后处理的真实野外基准上，使用官方权重对比了 11 个主流检测器（对存在无损/JPEG 格式偏差的基准统一施加质量 96 的 JPEG 压缩以去偏）。此外，作者还把此前最优方法 DDA 迁移到相同的 DINOv3 ViT-L/16 + LoRA 主干上进行公平对照。

| 方法 | 标准基准均值 (8 个) | 野外基准均值 (3 个) | Chameleon | SynthWildX | WildRF | 11 基准总均值 | AutoSplice (局部篡改均值) |
|------|---------------------|---------------------|-----------|------------|--------|---------------|---------------------------|
| UnivFD (CVPR'23) | 59.48% | 52.69% | 50.71% | 52.27% | 55.08% | 57.63% | 59.95% |
| DRCT (ICML'24) | 68.56% | 72.54% | 68.93% | 74.47% | 74.22% | 69.65% | 64.59% |
| AlignedForensics (ICLR'25) | 71.90% | 76.48% | 68.04% | 79.21% | 82.20% | 73.15% | 50.42% |
| Effort (ICML'25) | 72.54% | 63.41% | 58.76% | 58.53% | 72.95% | 70.05% | 58.07% |
| GAPL (CVPR'26) | 92.09% | 80.51% | 69.30% | 86.23% | 86.01% | 88.93% | 80.06% |
| DDA (NeurIPS'25, DINOv2) | 89.66% | 87.83% | 82.41% | 90.87% | 90.20% | 89.16% | 71.62% |
| DDA (同主干 DINOv3 + LoRA) | 93.78% | 91.67% | 91.82% | 89.01% | 94.17% | 93.20% | — |
| **PRL (Ours, DINOv3 + LoRA)** | **96.40%** | **93.74%** | **90.01%** | **93.60%** | **97.59%** | **95.67%** | **83.85%** |

注：标准基准与野外基准均值按原文 Table 1 与 Table 13 各列算术平均核算；EvalGEN 无真实图对照，以合成图准确率计入标准基准均值。在 DailyBench 的 ManipulationBench 局部编辑子集上，PRL 亦取得 68.32% 的最高均值（DDA 为 66.88%，FPD 为 63.41%）。

### 消融实验
在 GenImage、AIGCDetect、Chameleon 与 WildRF 四个代表性基准上，保持相同的 DINOv3 + LoRA 主干与对齐训练对，验证不同监督范式及三项响应损失各自的贡献（原文 Table 12）：

| 配置 | GenImage | AIGCDetect | Chameleon | WildRF | 均值 | 说明 |
|------|----------|------------|-----------|--------|------|------|
| 对齐对 + 图像级 BCE | 94.58% | 96.06% | 85.89% | 94.06% | 92.65% | 仅独立图像级监督 |
| + 混合视图，图像级 BCE | 97.33% | 97.38% | 82.84% | 93.17% | 92.68% | 均值几乎不变，Chameleon 降 3.05% |
| + 混合视图，逐块绝对标签 | 97.45% | 96.92% | 79.29% | 93.62% | 91.82% | 忽略上下文偏移，Chameleon 再降 3.55% |
| **PRL (完整模型)** | 96.83% | **97.75%** | **90.01%** | **97.59%** | **95.55%** | 比图像级 +2.90%，比逐块标签 +3.73% |
| w/o $\mathcal{L}_{\mathrm{rel}}$ | 96.32% | 96.77% | 83.20% | 95.82% | 93.03% | 掉点最大（-2.52%），Chameleon 降 6.81% |
| w/o $\mathcal{L}_{\mathrm{coh}}$ | 96.05% | 96.43% | 86.83% | 96.89% | 94.05% | 均值降 1.50%，参考组失稳 |
| w/o $\mathcal{L}_{\mathrm{rank}}$ | 95.72% | 97.05% | 86.61% | 97.20% | 94.14% | 均值降 1.41%，缺少视图级排序约束 |

### 关键发现
- **收益来自「如何监督」而非「混合视图本身」**：仅加入混合视图并维持图像级标签对均值几乎无帮助（92.65% → 92.68%），且让 Chameleon 下降 3.05%；若再套用逐块绝对标签，Chameleon 进一步暴跌至 79.29%，反而弱于不加块监督，直接印证了上下文偏移对逐块标签的破坏。
- **相对响应损失 $\mathcal{L}_{\mathrm{rel}}$ 贡献最大**：移除三项损失中的任意一项都会导致均值下降 1.4%–2.5%、Chameleon 下降 3.2%–6.8%，其中移除 $\mathcal{L}_{\mathrm{rel}}$ 掉点最惨（Chameleon 掉 6.81%）。此外，各损失权重在 $[0.1, 0.5]$ 范围内变化时均值波动不超过 1.5%，对超参不敏感。
- **超越主干升级红利与跨架构泛化**：将 DDA 换到相同 DINOv3 主干后，其 11 基准均值从 89.16% 升至 93.20%，但 PRL 仍以 95.67% 领先 2.47%，且在 ForenSynths（GAN/CNN 生成器）上达到 92.57%，大幅超越同用 VAE 重建对训练的 DDA（81.41%）与 AlignedForensics（51.47%）。
- **强弱场景分化清晰**：PRL 在去偏 GenImage 的 14 项后处理鲁棒性测试中均值最高（92.1%），尤其抗上采样（2 倍放大仍 >95%）、中度模糊（$\sigma \le 1.5$ 仍 >90%）和轻度压缩（JPEG $\ge 80$）；但在 0.5 倍重度下采样与 JPEG 质量低于 80 时落后于 GAPL 和 DDA，且在 ForenSynths 的 DeepFake 人脸替换子集上仅 55.26%，在 DDA-COCO 的 SD3.5/Flux 重建子集上约为 85.2%。

## 亮点与洞察
- **精准诊断 ViT 逐块监督的「上下文偏移」病灶**：以往工作直觉上认为对齐混合视图给出了精确的逐块真值，却忽视了自注意力跨块信息传播会改变未替换块的表征。本文用训练后检测器的响应热力图直观证实了这一点，并从「绝对标签」切换到「双视图相对响应」，属于从根因出发的干净解法。
- **参考组止梯度 + 组内方差最小化的双层配合**：相对响应损失用 `stop-gradient` 保护参考组均值不被错误拉偏，同时用参考组一致性损失仅压方差而不压均值，既尊重 ViT 固有的全局交互特性，又让内部参照稳定可信，设计非常克制。
- **可迁移的「双混合视图对照」范式**：在任何基于 Transformer 的密集篡改定位、异常检测或局部伪造识别任务中，只要能构造内容对齐的成对样本，都可以用「两套不同掩码 + 同源未变区域作偏移基线」的相对响应监督，避免全局上下文泄漏污染局部标签。

## 局限与展望
- **对极端低质退化与换脸类伪造仍偏弱**：在 0.5 倍下采样与 JPEG 质量低于 80 的重度退化下，PRL 表现落后于 GAPL 和 DDA；同时在 DeepFake 换脸（55.26%）以及非生成类的低光/超分图像（SITD 84.72%、SAN 88.81%）上存在明显短板，说明仅靠 SD2.1 VAE 重建对学到的取证线索尚难覆盖人脸融合边界与极低频失真。
- **训练依赖强空间对齐的图像对**：四分区参照严格要求同一位置在两视图间内容对齐，因此只能借助 VAE 重建等像素级对齐方式构造训练对，无法直接纳入大规模无配对的真实/多样化生成器图像（例如 GAPL 所用的数千生成器数据）。
- **同主干对比中的细节差异与改进方向**：在相同 DINOv3 主干下，DDA-DINOv3 在 Chameleon（91.82% vs 90.01%）和 GenImage（97.93% vs 96.83%）上略高于 PRL，说明 DDA 的频域去偏与像素级混合对部分分布仍有互补价值；后续可将多 VAE/多生成器重建对与重度压缩增强融入 PRL，或探索利用块响应图在测试时直接输出局部篡改掩码。

## 相关工作与启发
- **vs DDA (NeurIPS'25) / AlignedForensics (ICLR'25)**：它们通过 VAE 重建与频域对齐构造无内容捷径的图像对，但训练时仍把真假图当作独立样本做图像级分类；PRL 复用相同的对齐数据，进一步通过双混合视图的块响应把成对对应关系转化为细粒度监督，在相同 DINOv3 主干上将 11 基准均值再抬高 2.47%，并显著改善对 GAN 类的跨架构泛化。
- **vs PPL (ICLR'26)**：PPL 同样在对齐图像对上替换局部块构造混合视图，但它直接给每个块分配绝对真假标签，忽略了 ViT 自注意力导致的上下文偏移；PRL 证明逐块绝对标签在野外基准 Chameleon 上反而掉点 6.6%，改用扣除同源参考偏移的相对响应后大幅逆转。
- **vs GAPL (CVPR'26)**：GAPL 走「数据规模扩张」路线，在数千个生成器上用生成器感知原型微调 CLIP，在标准基准上表现强劲但在野外基准大幅下滑（Chameleon 仅 69.30%）；PRL 仅用单一 SD2.1 VAE 重建对即可在野外基准领先 13.2%，凸显了高质量局部监督信号比单纯堆叠生成器数量更具泛化性价比。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 准确识别 ViT 混合视图中的上下文偏移问题，用双视图相对块响应与内部参考组替代逐块绝对标签，构思简洁而深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 8 个标准基准、3 个野外基准、2 个局部篡改基准、14 项后处理鲁棒性测试及同主干公平消融，证据链完整扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定清晰、可视化直观、数学形式克制且自洽，读来顺畅。
- 价值: ⭐⭐⭐⭐⭐ 仅凭单一 VAE 重建对即取得全面领先的跨生成器与野外泛化能力，且零样本迁移至局部篡改检测，实用与启发价值都很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] PPM-CLIP: Probabilistic Prompt Modeling for Generalizable AI-Generated Image Detection](../../CVPR2026/aigc_detection/ppm-clip_probabilistic_prompt_modeling_for_generalizable_ai-generated_image_dete.md)
- [\[ICLR 2026\] All Patches Matter, More Patches Better: Enhance AI-Generated Image Detection via Panoptic Patch Learning](../../ICLR2026/aigc_detection/all_patches_matter_more_patches_better_enhance_ai-generated_image_detection_via_.md)
- [\[ICLR 2027\] MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text](meld_multi-task_equilibrated_learning_detector_for_ai-generated_text.md)
- [\[CVPR 2026\] Fine-grained Image Aesthetic Assessment: Learning Discriminative Scores from Relative Ranks](../../CVPR2026/aigc_detection/fine-grained_image_aesthetic_assessment_learning_discriminative_scores_from_rela.md)
- [\[ICLR 2027\] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)

</div>

<!-- RELATED:END -->
