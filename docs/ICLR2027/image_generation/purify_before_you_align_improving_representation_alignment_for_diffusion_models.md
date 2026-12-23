---
title: >-
  [论文解读] Purify Before You Align: Improving Representation Alignment for Diffusion Models
description: >-
  [ICLR 2027][图像生成][扩散模型] 本文提出局部外观提纯（LAP），通过从预训练教师特征中减去可由干净潜变量局部外观预测的分量并仅对齐残差，显著提升了 MAE、AIMv2、CLIP 等编码器的扩散模型表示对齐效果（ImageNet-256 上 SiT-B/2 的 MAE 对齐 FID 从 53.1 降至 42.3），同时给出可在训练前预测提纯收益的闭式常数读出指标 $C_0$。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "扩散模型"
  - "表示对齐"
  - "局部外观提纯"
  - "变分信息下界"
  - "常数读出诊断"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/purify_before_you_align_improving_representation_alignment_for_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/purify_before_you_align_improving_representation_alignment_for_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Purify Before You Align: Improving Representation Alignment for Diffusion Models

**会议**: ICLR 2027  
**arXiv**: [2610.20761](https://arxiv.org/abs/2610.20761)  
**OpenReview**: [https://openreview.net/forum?id=xOhoguIa2K](https://openreview.net/forum?id=xOhoguIa2K)  
**代码**: [https://github.com/yingheng-wang/LAP](https://github.com/yingheng-wang/LAP)  
**领域**: 图像生成  
**关键词**: 扩散模型, 表示对齐, 局部外观提纯, 变分信息下界, 常数读出诊断  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/purify_before_you_align_improving_representation_alignment_for_diffusion_models/](https://papernotes.org/ICLR2027/image_generation/purify_before_you_align_improving_representation_alignment_for_diffusion_models/)  

## 一句话总结
本文提出局部外观提纯（LAP），通过从预训练教师特征中减去可由干净潜变量局部外观预测的分量并仅对齐残差，显著提升了 MAE、AIMv2、CLIP 等编码器的扩散模型表示对齐效果（ImageNet-256 上 SiT-B/2 的 MAE 对齐 FID 从 53.1 降至 42.3），同时给出可在训练前预测提纯收益的闭式常数读出指标 $C_0$。

## 研究背景与动机
以 REPA 为代表的表示对齐方法，通过让扩散模型或流匹配去噪器的中间层特征去匹配冻结视觉编码器（如 DINOv2）的表示，大幅加速了训练收敛并提升了生成质量。然而，究竟什么样的预训练表示才适合作为对齐目标，至今仍主要依赖经验试错。一个尤为突出的反常现象发生在 MAE 身上：按直觉，扩散模型的任务是从噪声中重建干净图像，因此保留了大量重建信息的 MAE 应该非常适合做对齐教师；实验也确实表明 MAE 特征预测干净潜变量块的能力远强于 DINOv2（线性探针 $R^2$ 高达 0.72，而 DINOv2 仅为 0.33），但在标准 REPA 训练下，MAE 带来的生成收益却微乎其微，几乎退化回无对齐基线。

为了排除跨编码器比较中架构、数据和预训练目标混杂的干扰，作者在固定 DINOv2 编码器的前提下做了两组受控干预，揭示了这一现象背后的核心矛盾：去噪损失本身已经提供了极强的像素与潜变量重建信号，因此表示对齐的价值并不在于向去噪器重复灌输重建信息，而在于提供超出局部重建之外的互补约束。具体而言，当在对齐表示上额外施加辅助速度预测损失、将其预测去噪目标的 $R^2$ 从 0.11 拉高到 0.53 时，ImageNet-256 上的 FID-50K 反而从 41.75 恶化到 46.79；反过来，若把 DINOv2 特征分解为“可由干净潜变量块线性预测的分量”和“残差”，仅对齐前者的 FID 恶化至 56.71（甚至差于无对齐的 53.92），而仅对齐残差就能以 41.47 完整保住 REPA 的收益。更深层的原因在于，包含大量局部可预测内容或共享偏置方向的特征极易被投影头“偷懒”匹配，去噪器无需真正学习有用的隐状态即可刷高余弦相似度。

基于这一洞察，本文的目标是在不更换预训练编码器、不改动去噪架构与推理流程的前提下，直接改造对齐目标本身，把“无用甚至有害的局部可预测成分”剥离干净。**核心 idea：提出局部外观提纯（Local Appearance Purification, LAP），用线性或非线性局部预测器从干净潜变量块预测教师特征并减去该预测，让扩散模型只对齐提纯后的残差；同时从变分信息下界出发推导出闭式常数读出得分 $C_0$，在扩散训练前即可精准识别哪些教师编码器最需要提纯。**

## 方法详解

### 整体框架
LAP 沿用标准潜空间流匹配与 REPA 的训练管线：冻结的 VAE 将输入图像编码为干净潜变量，加噪后送入 SiT 去噪器预测速度场，同时第 $l$ 层隐状态经可训练投影头映射到教师特征空间计算余弦对齐损失。与 REPA 唯一的不同在于对齐目标的构造：在计算余弦损失之前，先通过局部预测器从分块后的干净潜变量中估计教师特征里的局部可预测成分，对其取停止梯度后从原始教师特征中相减，仅以残差作为最终对齐目标。提纯模块完全不接收扩散训练的梯度，推理阶段也会直接丢弃，因此零推理开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["输入图像 I"] --> VAE["冻结 VAE 编码<br/>得到干净潜变量 X"]
    I --> T["冻结视觉编码器 f<br/>提取原始特征 z"]
    VAE --> Noise["加噪得 x_t<br/>SiT 去噪器预测速度"]
    VAE --> LP["局部外观提纯<br/>线性 LAP-L 或卷积 LAP-N"]
    T --> Sub["特征作差并停止梯度<br/>生成残差目标 y_pure"]
    LP --> Sub
    Noise --> Proj["第 l 层隐状态经投影头<br/>输出对齐特征 a_t"]
    Proj --> Loss["流匹配损失 + 残差余弦对齐<br/>变分条件信息下界最大化"]
    Sub --> Loss
    T -.训练前诊断.-> C0["常数读出测试 C_0<br/>评估共享方向与提纯潜力"]
```

### 关键设计

**1. 局部外观提纯：剥离局部可预测内容，仅对齐残差目标**

标准 REPA 直接拿原始教师特征当作对齐目标，导致 MAE、AIMv2 等重建或自回归编码器中占主导的局部外观信息与共享偏置掩盖了真正有用的高层语义与非局部结构。LAP 将“局部可预测内容”定义为可由干净潜变量局部块预测的教师特征部分：先拟合一个以分块干净潜变量为输入、以原始教师特征为回归目标的预测器，再在对齐时减去其输出并截断梯度。由此得到的残差目标直接替换 REPA 公式中的原始特征，扩散模型的网络结构、速度预测损失和采样过程均保持不变。

$$
\mathcal{L}_{\mathrm{pred}} = \mathbb{E}\left\|z - d_{\phi}(X_p)\right\|^2, \qquad y^{\mathrm{pure}} = \mathrm{sg}\!\left[z - d_{\phi}(X_p)\right]
$$

围绕预测器容量与拟合方式，本文给出两个互补变体。线性提纯（LAP-L）在每个 mini-batch 内直接用最小二乘求解从单个干净潜变量块到对应教师 token 的仿射映射（含截距项）并减去预测值，无需任何预训练步骤，也天然消除了每个 batch 内的均值偏置与低秩线性外观成分。非线性提纯（LAP-N）则在扩散训练前预先拟合一个轻量 3 层卷积网络（首个 $k\times k$ 卷积在 $16\times 16$ 潜变量网格上聚合局部邻域，接两层 $1\times 1$ 卷积与 GELU，在单张 A100 上仅需约 2 小时），训练完成后冻结复用；其感受野 $k\in\{1,3,5\}$ 通过留出集类别线性探针可行性规则挑选，既能剔除更复杂的非线性局部纹理（对 MAE 移除了 35% 的留出集方差），又确保残差中的类别判别信息不降反升（dev-200 上 MAE 池化线性探针精度从 66.1% 升至 68.7%）。

**2. 变分信息视角：将提纯后的余弦对齐刻画为条件互信息下界**

为什么在余弦相似度空间做残差对齐能改变隐状态编码的内容？作者将余弦对齐重新解释为在单位超球面上用 von Mises–Fisher（vMF）解码器根据去噪器隐状态预测归一化后的教师特征方向。在固定集中度参数下，最小化余弦对齐损失严格等价于最大化该方向解码器的期望对数似然。进一步套用 Barber–Agakov 变分界，标准 REPA 实质上是在最大化隐状态与原始教师特征之间互信息 $\mathcal{I}(h; z)$ 的下界；而当采用固定局部预测器的 LAP-N 时，最小化残差对齐损失转而最大化逐 token 条件互信息之和的下界，每一项都以该 token 对应的干净潜变量局部邻域 $S_i$ 为条件：

$$
\sum_{i=1}^{N} \mathcal{I}\big(h;\, z^{(i)} \mid S_i\big) \;\ge\; c'_{\sigma} - \kappa N\,\mathcal{L}_{\mathrm{align}}^{(t)}\!\left(y^{\mathrm{pure}}\right)
$$

这一视角清楚区分了“原始对齐”与“提纯对齐”的优化导向：原始对齐允许模型通过复述局部外观轻松抬高似然，而提纯对齐将每个 token 的局部邻域作为已知条件扣除，迫使去噪器的全局隐状态去编码那些仅凭局部外观无法推断的跨区域语义与上下文结构。

**3. 常数读出测试：训练前零成本诊断教师编码器的提纯收益**

高余弦对齐分数并不必然意味着隐状态学到了丰富的图像信息。如果教师编码器的绝大多数 token 都指向一个相近的共享方向，那么一个完全无视隐状态、对任意图像和位置都输出同一常向量的“懒惰读出头”就能拿到极高的余弦分数。为量化这种捷径，作者推导出在所有单位向量中，最优常数读出所能达到的闭式期望余弦得分：

$$
C_0(y) = \max_{\|\mu\|=1} \mu^{\top} m_y = \|m_y\|, \qquad m_y = \mathbb{E}\!\left[\frac{1}{N}\sum_{i=1}^{N} \hat{y}^{(i)}\right]
$$

其中 $\hat{y}^{(i)}$ 为单位归一化后的目标 token。计算 $C_0$ 无需启动扩散训练，只需在少量图像上提取教师特征、归一化求均值再取范数即可完成。以 MAE 为例，其原始特征的 $C_0$ 高达 0.93，几乎逼近完整训练后投影头的余弦得分 0.957，说明大部分对齐分数根本没用到隐状态；经过 LAP-L 或 LAP-N 提纯后，$C_0$ 骤降至 0.01–0.02。在相同 vMF 解码器下，训练后读出分数超出 $C_0$ 的增量还对应预测性 $\mathcal{V}$-信息，为理解为何高 $C_0$ 教师更受益于线性提纯提供了理论支撑。

### 损失函数 / 训练策略
扩散模型沿用 SiT 的潜空间流匹配训练目标，在中间层（基线为 SiT-B/2 第 8 块，亦验证了第 4 块）加入权重 $\lambda_a=0.5$ 的余弦对齐损失：$\mathcal{L} = \mathcal{L}_{\mathrm{flow}} + \lambda_a \mathcal{L}_{\mathrm{align}}(a_t, y^{\mathrm{pure}})$。基线实验在 ImageNet-1k（$256\times 256$）上使用 SD-VAE、batch size 64 训练 400K 步，并扩展至 800K 步、batch size 256 以及 SiT-L/2 和 SiT-XL/2。LAP-N 预测器在扩散训练前用 MSE 损失、AdamW（学习率 $10^{-3}$、余弦退火、500 步 warmup）以 batch size 256 训练 20K 步后冻结；扩散训练期间每个 batch 仅以 FP32 无梯度前向一次预测器。

## 实验关键数据

### 主实验
在 ImageNet-256（SiT-B/2，batch 64，400K 步，无 CFG，ADM 评估协议，双随机种子均值 $\pm$ 样本标准差）上，LAP 在 5 类视觉教师上均带来提升，且原始 $C_0$ 越高的教师收益越大（表 1）。

| 教师编码器 | 原始 $C_0$ | 方法 | FID-50K $\downarrow$ | IS $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ |
|-----------|-----------|------|---------------------|--------------|----------------------|-------------------|
| 无对齐 | — | Baseline | $53.92 \pm 0.03$ | $25.34 \pm 0.16$ | $0.435 \pm 0.002$ | $0.602 \pm 0.006$ |
| MAE ViT-L | 0.93 | REPA | $53.05 \pm 0.90$ | $26.30 \pm 0.45$ | $0.438 \pm 0.004$ | $0.599 \pm 0.001$ |
| MAE ViT-L | 0.93 | +LAP-L | $45.15 \pm 0.48$ | $31.44 \pm 0.25$ | $0.480 \pm 0.005$ | $0.617 \pm 0.003$ |
| MAE ViT-L | 0.93 | **+LAP-N** | **$42.30 \pm 1.08$** | **$33.85 \pm 0.44$** | **$0.496 \pm 0.006$** | **$0.622 \pm 0.010$** |
| AIMv2 ViT-L | 0.66 | REPA | $47.97 \pm 0.15$ | $29.88 \pm 0.01$ | $0.464 \pm 0.000$ | $0.615 \pm 0.007$ |
| AIMv2 ViT-L | 0.66 | **+LAP-L** | **$44.31 \pm 0.13$** | **$32.67 \pm 0.32$** | **$0.484 \pm 0.000$** | **$0.622 \pm 0.006$** |
| CLIP ViT-L | 0.61 | REPA | $44.74 \pm 0.01$ | $32.21 \pm 0.13$ | $0.481 \pm 0.003$ | $0.615 \pm 0.007$ |
| CLIP ViT-L | 0.61 | **+LAP-N** | **$42.21 \pm 0.16$** | **$34.38 \pm 0.23$** | **$0.495 \pm 0.001$** | **$0.624 \pm 0.009$** |
| DINOv3 ViT-B | 0.52 | REPA | $42.73 \pm 0.86$ | $34.25 \pm 1.01$ | $0.486 \pm 0.004$ | $0.623 \pm 0.003$ |
| DINOv3 ViT-B | 0.52 | **+LAP-L** | **$42.07 \pm 1.63$** | **$34.91 \pm 1.14$** | **$0.490 \pm 0.011$** | **$0.633 \pm 0.000$** |
| DINOv2 ViT-B | 0.22 | REPA | $41.75 \pm 0.56$ | $35.50 \pm 0.62$ | $0.492 \pm 0.001$ | $0.630 \pm 0.005$ |
| DINOv2 ViT-B | 0.22 | **+LAP-L** | **$41.47 \pm 1.21$** | **$35.53 \pm 1.07$** | **$0.495 \pm 0.010$** | $0.621 \pm 0.002$ |

### 消融实验
下表汇总了本文机制干预（DINOv2 固定编码器对照）、不同对齐管线与分词器组合（MAE 教师），以及模型规模扩展（SiT-XL/2，batch 256）的关键对比数据（均为 ImageNet-256 无 CFG 的 FID-50K 双种子均值）。

| 配置 | 教师 / 分词器 | FID-50K $\downarrow$ | IS $\uparrow$ | 说明 |
|------|--------------|---------------------|--------------|------|
| REPA（原始目标） | DINOv2 / SD-VAE | 41.75 | 35.50 | 标准基线 |
| REPA + 辅助速度预测损失 | DINOv2 / SD-VAE | 46.79 | 29.99 | 速度 $R^2$ 升至 0.53，但 FID 恶化 5.04 |
| 仅对齐局部可预测分量 | DINOv2 / SD-VAE | 56.71 | 24.37 | 差于无对齐（53.92），证实局部成分有害 |
| iREPA $\rightarrow$ iREPA + LAP-N | MAE / SD-VAE | 43.06 $\rightarrow$ **41.32** | 33.23 $\rightarrow$ **34.70** | 与空间标准化和卷积头互补 |
| REG $\rightarrow$ REG + LAP-N | MAE / SD-VAE | 52.92 $\rightarrow$ **41.65** | 26.33 $\rightarrow$ **34.31** | 改善 11.27 FID |
| sREPA $\rightarrow$ sREPA + LAP-N | MAE / SD-VAE | 50.43 $\rightarrow$ **38.46** | 27.41 $\rightarrow$ **36.89** | 改善 11.97 FID，超越基线 DINOv2 REPA |
| REPA $\rightarrow$ LAP-N（EQ-VAE） | MAE / EQ-VAE | 52.41 $\rightarrow$ **40.01** | 26.31 $\rightarrow$ **35.24** | 强分词器下原始 MAE 仍无效，LAP 降 12.40 |
| REPA $\rightarrow$ LAP-N（REPA-E VAE） | MAE / REPA-E VAE | 33.74 $\rightarrow$ **27.56** | 39.32 $\rightarrow$ **47.43** | 原始 MAE 差于无对齐（32.30），LAP 逆转 |
| SiT-XL/2（batch 256, 400K） | MAE Raw / LAP-N / DINOv2 | 13.65 / **9.67** / 8.10 | — | 恢复约 84% 的 REPA 收益（无对齐 17.86） |

### 关键发现
- **$C_0$ 高度预测线性提纯收益**：在 13 个编码器的匹配评估中，原始目标 $C_0$ 与 LAP-L 带来的 FID 提升在 100K 步时 Spearman 相关系数高达 $\rho = 0.94$（$p \approx 3.0\times 10^{-6}$），400K 步时为 $0.79$（$p = 0.0010$）；即使控制原始 FID 后偏秩相关仍保持 0.83 与 0.69。反例检验中，PE-Core-L 虽原始 FID 很差（82.0），但 $C_0$ 偏低（0.40），提纯收益果然为 0。
- **非共享局部成分同样关键**：对 MAE 而言，LAP-L 与 LAP-N 都将 $C_0$ 压到 0.01–0.02，但 LAP-N 仍比 LAP-L 低 2.85 FID（42.30 vs. 45.15），且跨图像按位置去均值的 LAP-P 也仅达 44.32，说明去除与图像相关的非线性局部外观内容带来了额外增益。
- **跨模型深度、CFG 与域外场景均稳健**：将对齐层从第 8 块移至第 4 块后，MAE、AIMv2 和 CLIP 的 LAP 收益进一步扩大（分别降 11.7、4.6 和 3.7 FID）；在 CFG=1.5 下，MAE LAP-N 达到 17.90，几乎追平 DINOv2 REPA 的 17.82；在遥感航拍数据集 RESISC45 与 AID 上，提纯后的 ImageNet MAE 均击败无对齐与域外 DINOv2 REPA（RESISC45 降至 61.47，AID 降至 60.13）。
- **去噪器对对齐子空间的耦合下降但语义可读性增强**：虽然训练中从未接触 DINOv2，用 LAP-N（MAE）对齐的模型在留出集上对 DINOv2 特征的线性探针 $R^2$ 从无对齐的 0.130 升至 0.178（填补了与显式 DINOv2 对齐 0.207 之间 63% 的差距），同时对齐表示对速度预测的线性 $R^2$ 和子空间消融依赖度反而降低。

## 亮点与洞察
- **固定编码器的受控因果干预**：以往讨论“哪个视觉编码器适合 REPA”往往受限于不同编码器在数据、架构和损失上的混杂差异，本文在固定 DINOv2 内部做“加辅助速度预测”和“线性拆分局部可预测分量 vs. 残差”两组干预，直接证伪了“重建预测越强、对齐越好”的直觉。
- **极简的常数读出诊断 $C_0$**：只需对特征 token 归一化求均值再取范数，就能在零扩散训练成本下暴露出 MAE（$C_0=0.93$）这类“看似余弦很高、实则靠共享方向作弊”的病灶，而且与 vMF 解码器下的 $\mathcal{V}$-信息无缝衔接。
- **对垂直领域扩散模型的迁移价值**：在医学影像、科学成像或遥感等领域，往往缺乏像 DINOv2 这样强泛化的判别式视觉教师，但容易在领域数据上自监督训练 MAE 等重建编码器；LAP 提供了一种即插即用、零推理开销的方案，把重建编码器转化为高效对齐教师。
- **与既有对齐改进正交**：LAP 只动对齐目标，天然可叠加在空间归一化（iREPA）、时间步加权（VA-REPA）、CLS 纠缠（REG）、结构对齐（sREPA）以及更强 VAE 分词器之上，在 sREPA + MAE 上甚至反超基线 DINOv2 REPA。

## 局限与展望
- **实验规模与统计覆盖仍有限**：核心评测集中在 ImageNet-256 与 SiT 家族，多数配置仅跑了两个随机种子；航拍数据集实验步数较短（50K 步），尚不足以完全确立域外科学影像场景的普适结论。
- **未能保证残差绝对“纯语义”，且存在一定天花板差距**：局部块本身可能携带局部语义，受限的卷积预测器也无法穷尽所有局部外观；在 SiT-L/2 与 SiT-XL/2 等更大模型上，提纯后的 MAE 虽恢复了 76%–84% 的 REPA 收益，但在 FID 与 IS 上仍落后 DINOv2 REPA 一截。
- **诊断指标与计算成本细节**：$C_0$ 能较好排序 LAP-L 的相对收益，但无法给出校准后的绝对 FID 改善预测，也无法解释 LAP-N 相对 LAP-L 的额外收益；此外，LAP-N 需额外约 2 A100-小时预训练预测器并在扩散训练时每步无梯度前向一次，论文未给出等墙钟时间（wall-clock）下的总算力对比。
- **可改进方向**：探索面向多模态、视频或科学数据的通用提纯器（例如结合频域滤波或自适应感受野），并将 $C_0$ 扩展到能同时度量图像条件局部可预测性的训练前指标。

## 相关工作与启发
- **vs REPA / VA-REPA / REG / sREPA**：这些工作主要改进对齐的时机权重、引入额外 CLS token 或加入 token 间结构损失，但均直接使用原始教师特征；本文正交地聚焦于“对齐目标本身该保留什么信息”，实验证明将 LAP 叠加到上述全部方法上都能继续降 FID。
- **vs iREPA**：iREPA 通过比较 27 个编码器指出空间结构比全局分类精度更关键，并提出每图内部空间标准化与卷积投影头；本文则从“局部可预测性”和跨图像共享方向 $C_0$ 切入。两者在 MAE 上存在部分功能重叠（均能削弱易匹配的共享分量），但在全量 ImageNet 上组合 iREPA + LAP-N 仍能把 MAE 的 FID 从 43.06 进一步降到 41.32。
- **vs 线性概念擦除（LEACE / INLP）与特征蒸馏**：概念擦除旨在按显式线性准则移除特定属性，而 LAP 将类似的“减去可预测分量、保留残差”思想迁移至扩散表示对齐，以操作性的局部潜变量预测残差替代手工标注属性，且通过非线性卷积扩展到局部邻域。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 问题切入精准，局部外观提纯简单有效，常数读出测试 $C_0$ 兼具理论解释力与实用诊断价值。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 5 类主教师、13 编码器预指定扫描、4 种 REPA 变体、3 种分词器、SiT-B/L/XL 扩展、CFG 与遥感域外验证，控制变量极严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑层层递进，对统计显著性、两粒种子的局限以及理论边界的表述非常克制诚实。
- 价值: ⭐⭐⭐⭐☆ 对理解扩散表示对齐机制和在缺乏强判别教师的垂直领域复用 MAE 等重建编码器有很强的实践启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Align Images Before You Generate](../../CVPR2026/image_generation/align_images_before_you_generate.md)
- [\[ICLR 2027\] SALD: Self-Referenced Advantage Learning for Diffusion Models](sald_self-referenced_advantage_learning_for_diffusion_models.md)
- [\[ICLR 2027\] From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models](from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode.md)
- [\[ICLR 2027\] Scaling Transformer Energy-Based Models for High Quality Image Synthesis](scaling_transformer_energy-based_models_for_high_quality_image_synthesis.md)
- [\[ICLR 2027\] A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models](a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_.md)

</div>

<!-- RELATED:END -->
