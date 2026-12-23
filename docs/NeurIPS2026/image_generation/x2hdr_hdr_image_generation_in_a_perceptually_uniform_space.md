---
title: >-
  [论文解读] X2HDR: HDR Image Generation in a Perceptually Uniform Space
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][图像生成][高动态范围图像生成] X2HDR 用 PU21 编码 HDR/RAW 图像；在配对帧实验中，冻结的 LDR VAE 重建 PU21 编码 HDR 的保真度接近、但不等同于 LDR。该框架只微调去噪器的 LoRA，分别实现文本到 HDR 生成和单张 RAW 到 HDR 重建。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "高动态范围图像生成"
  - "感知均匀编码"
  - "PU21"
  - "扩散变换器"
  - "RAW图像重建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# X2HDR: HDR Image Generation in a Perceptually Uniform Space

**会议**: NeurIPS 2026  
**arXiv**: [2602.04814](https://arxiv.org/abs/2602.04814)  
**OpenReview**: [https://openreview.net/forum?id=xjyKFJeXLL](https://openreview.net/forum?id=xjyKFJeXLL)  
**论文**: [https://arxiv.org/abs/2602.04814](https://arxiv.org/abs/2602.04814)  
**代码**: [https://X2HDR.github.io/](https://X2HDR.github.io/)  
**领域**: 图像生成  
**关键词**: 高动态范围图像生成, 感知均匀编码, PU21, 扩散变换器, RAW图像重建  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/](https://papernotes.org/NeurIPS2026/image_generation/x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/)  

## 一句话总结
X2HDR 用 PU21 编码 HDR/RAW 图像；在配对帧实验中，冻结的 LDR VAE 重建 PU21 编码 HDR 的保真度接近、但不等同于 LDR。该框架只微调去噪器的 LoRA，分别实现文本到 HDR 生成和单张 RAW 到 HDR 重建。

## 研究背景与动机
高动态范围（HDR）图像与显示设备能够精确还原真实物理世界的辐射亮度与色彩层次，提供远优于传统低动态范围（LDR）图像的视觉沉浸感。然而在实际应用中，HDR 真实内容的采集极其繁琐：传统的多曝光括号曝光（exposure bracketing）方法在动态场景中极易产生运动伪影与鬼影，而专用 HDR 传感器由于高昂的制造成本难以广泛普及。与此同时，以 Stable Diffusion 和 FLUX 为代表的文本到图像（T2I）扩散生成模型已展现出前所未有的视觉合成能力，但受限于大规模成对 HDR 训练数据的稀缺，主流模型仍被严格束缚在 LDR/sRGB 输出空间中。

为了打破这一瓶颈，近期如 LEDiff 和 Bracket Diffusion 等代表性工作尝试模仿经典多曝光合成流程，先让扩散模型生成多张不同曝光的 LDR 括号图像，再通过传统反向色调映射或曝光融合算法合并为 HDR 输出。然而，这种多曝光合成范式引入了显著的架构与算法复杂度：LEDiff 必须分别训练高光幻觉网络与暗部恢复网络，并重训 VAE 解码器；Bracket Diffusion 则需要在多曝光潜空间中执行联合去噪，导致单张推理耗时高达数百秒并消耗巨额显存，且曝光间极易出现暗部裁切或融合伪影，难于迁移到更新更大的扩散骨干中。

本文指出，上述复杂度的根源在于 LDR 与 HDR 数据之间的**表征空间失配**。现有扩散模型是在数十亿张经过非线性显示伽马压缩的 sRGB 图像上预训练的，而原生 HDR 和 RAW 数据存在于线性光强度空间。由于人眼视觉系统对暗部亮度微小变化的敏感度远高于高光区域，线性空间的亮度和色彩统计分布与 LDR 模型习得的隐空间严重脱节。本文的切入视角是直接消除这种表征鸿沟：通过感知均匀转换重塑 HDR 亮度分布，使冻结的 LDR 预训练 VAE 天然具备重建 HDR 的能力。**核心 idea：将 HDR 与 RAW 数据映射到感知均匀空间（PU21），保持预训练 VAE 完全冻结，仅通过 LoRA 微调扩散降噪骨干，以无括号合成的极简架构实现高质量 Text-to-HDR 生成与单张 RAW-to-HDR 联合重建。**

## 方法详解

### 整体框架

X2HDR 直接生成一张 HDR 图像，不在推理时合成并融合多张曝光图。训练时，PU21 编码把参考 HDR 变成冻结 VAE 可处理的输入；文本由冻结文本编码器处理，重建分支再加入 RAW 条件。两种任务各训练一套去噪器 LoRA。推理从噪声潜变量出发，沿学到的流积分，最后由冻结 VAE 和逆 PU21 变换输出线性 HDR RGB。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    H["参考 HDR · 仅训练"] --> P["PU21 编码"] --> V["冻结 VAE 编码<br/>目标潜变量"]
    R["单张 RAW · 重建"] --> C["RAW 条件<br/>去马赛克 → PU21 → 图像 token"]
    V -.->|训练：加噪与速度监督| D["去噪器 LoRA<br/>按任务分别适配"]
    C --> D
    T["冻结编码器处理文本"] --> D
    N["高斯噪声潜变量"] -->|推理起点| D
    D -->|推理：积分结束| O["冻结 VAE 解码<br/>逆 PU21 → 线性 HDR"]
```

### 关键设计

**1. PU21 编码：让暗部差异不再挤在狭小的数值区间**

线性 RGB 用等幅数值变化记录等幅光强变化，但人眼在暗部更容易察觉同样的绝对亮度增量。线性归一化会让大量暗部层次挤在编码区间的一端，与 VAE 预训练所见的非线性 LDR 图像不同。X2HDR 先整体缩放参考 HDR，使峰值亮度对应 $4000\ \mathrm{cd/m^2}$，再逐通道应用 PU21 的对数二次近似；$L$ 是绝对线性 RGB 通道值，不是逐像素单独计算的亮度：

$$
V = a(\log_2 L - L_{\min})^2 + b(\log_2 L - L_{\min}),\qquad L_{\min}=\log_2(0.005).
$$

论文给出的近似定义域是 $L\in[0.005,10000]$，$a=0.001908$、$b=0.0078$。该区间上变换单调，解码后可用原文式 (2) 的解析逆变换回到线性 RGB；这不等于 VAE 无损，也不能恢复原场景绝对曝光。表 1 的配对帧实验中，冻结 VAE 对 PU21 HDR 的 JOD 为 9.44，接近 LDR 的 9.86，高于线性 HDR 的 8.54；这是特定 VAE 和数据上的测量，不是跨模型保证。

**2. RAW 条件：用单张传感器测量约束去噪**

RAW 保留近似线性的传感器测量，但暗部有噪声，饱和区域已丢失信息。本文将 RAW 去马赛克后，与训练用参考 HDR 分别作峰值缩放和 PU21 编码。支持变长序列的 DiT 把 RAW 图像 token $c_{\mathrm{RAW}}$ 与文本 token $c_p$、加噪的目标潜变量 token 拼接；实现采用 EasyControl 的注意力掩码、位置编码复制和条件 LoRA。RAW 只提供条件，并不是采样起点。暗部可以利用尚存测量降噪，高光补全则是依靠生成先验的推断，不是恢复被裁掉的真实像素。

**3. 去噪器 LoRA：让冻结表示学会生成 HDR**

冻结 VAE 能重建编码后的 HDR，不代表原有去噪器已经学会生成这种潜变量。以 FLUX.1-dev 为例，训练令 $z=(1-t)x_0+t\epsilon$，其中 $x_0$ 是参考 HDR 的潜变量，$t\in[0,1]$，$\epsilon$ 为标准高斯噪声。流匹配用平方误差回归路径速度 $\epsilon-x_0$，文本生成使用 $c_p$ 条件，RAW 重建还使用 $c_{\mathrm{RAW}}$ 条件。注意力投影等线性层保持原权重，只学习低秩增量 $W'=W+\frac{\alpha}{r}BA$。推理以噪声为起点，沿学到的速度场积分，不需要参考 HDR，也无需多曝光融合。

### 损失函数 / 训练策略

- **Text-to-HDR（FLUX.1-dev）**：3,278 张 HDR 图像提供 32,200 个 512×512 裁块和 6,714 个 1024×1024 裁块，保留至少 5 档有效动态范围的样本。LoRA 秩与 $\alpha$ 均为 32，使用 `[PU21]` 触发词。上述两种分辨率的单卡批大小分别为 8 和 2，梯度累积 4 步，4 块 GPU 上训练约 3,000 步。
- **RAW-to-HDR（FLUX.1-dev）**：517 个场景提供 22,160 对 512×512 裁块，训练参考由多曝光 RAW 合成；推理只使用单张 RAW。LoRA 秩与 $\alpha$ 均为 128，4 块 GPU 上以批大小 2 训练 8 个 epoch，训练时以 50% 概率置空文本。两套 FLUX LoRA 的学习率均为 $10^{-4}$。

## 实验关键数据

### 主实验

Q-Eval-100K 用偏好 LDR 输入的视觉语言模型，对 PU21 编码后的生成图像给出 $[0,1]$ 的图像质量和图文对齐分数。附录 D.11 发现它对配对 LDR 图像仍有偏好，因此作者不把混合 LDR/HDR 输出的分数放在一起比较。有效动态范围以曝光档计：先对亮度作 $\sigma=3$ 像素的高斯平滑，再计算 $\text{DR}_{\text{stops}}=\log_2(\tilde L_{99.5}/\tilde L_{0.5})$，下标为百分位。范围较大不保证亮度分布自然。重建用有参考的 ColorVideoVDP JOD（越高越好），以及经逆显示模型作曝光优化的 $Q^*$ 指标；这些 JOD 不应与下文人类偏好实验的 JOD 直接比较。

**表 1：Text-to-HDR 文本生成 HDR 图像定量对比（100 个由 ChatGPT 生成的多样化场景提示词，512×512 输出）**

| 方法 | 图像质量 $\uparrow$<br/>(Q-Eval-100K) | 图文对齐度 $\uparrow$<br/>(Q-Eval-100K) | 动态范围 (Stops) $\uparrow$<br/>($\text{DR}_{\text{stops}}$) | 推理耗时 (s) $\downarrow$ | 显存占用 (GB) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LEDiff (CVPR 2025) | 0.488 | 0.623 | 4.3 | 7.4 | 8.6 |
| Bracket Diffusion (2025) | 0.524 | 0.671 | 11.1 | 557.5 | 38.0 |
| **X2HDR (Ours, SD-1.5 骨干)** | 0.568 | 0.672 | **14.4** | **2.2** | **2.9** |
| **X2HDR (Ours, FLUX.1-dev 骨干)** | **0.668** | **0.831** | 14.2 | 11.2 | 33.0 |

**表 2：RAW-to-HDR 单帧传感器 RAW 图像重建性能对比（SI-HDR 独立测试集 96 个场景，512×512 分辨率）**

| 方法 | JOD $\uparrow$<br/>(ColorVideoVDP) | $Q^*_{\mathrm{PSNR}}$ (dB) $\uparrow$ | $Q^*_{\mathrm{SSIM}}$ $\uparrow$ | $Q^*_{\mathrm{LPIPS}}$ $\downarrow$ | $Q^*_{\mathrm{DISTS}}$ $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| RawHDR (ICCV 2023) | 6.58 | 19.3 | 0.591 | 0.282 | 0.133 |
| LEDiff (CVPR 2025) | 6.74 | 19.7 | 0.570 | 0.319 | 0.151 |
| Bracket Diffusion (2025) | 7.08 | 21.6 | 0.727 | 0.282 | 0.148 |
| **X2HDR (Ours)** | **7.57** | **22.5** | **0.741** | **0.174** | **0.089** |

文本生成对比使用共同的 512×512 输出分辨率：FLUX 版的图像质量和图文对齐分数最高，但 SD-1.5 版动态范围略高、用时更短；FLUX 版比 LEDiff 更慢且更占显存。RAW 测试从每个场景排除最暗与最亮曝光后随机选一张，能接收文本的模型用空提示词。LEDiff 和 Bracket Diffusion 接收的是由 RAW 转换得到的 sRGB；Bracket Diffusion 在图像条件下以 256×256 运行再上采样。因此表 2 比较的是这些适配后的系统，不是相同输入接口下的受控对比。

主观实验（§7）对每项任务各抽取 20 个刺激来源，26 位观察者在峰值实测为 1,987 cd/m² 的 HDR 显示器上进行自然度两两比较；刺激中位亮度对齐至 8 cd/m²，文本生成试验不显示提示词。Thurstone Case V 拟合的评分分别设定零点：文本生成以各方法均值为零（FLUX 1.81、SD-1.5 0.90 JOD）；RAW 重建以输入 RAW 为零（X2HDR 1.87、Bracket Diffusion −0.60 JOD），X2HDR 接近参考 HDR。两套评分不直接横比，也不验证图文对齐。

### 消融实验

**表 3：输入编码表征在 Text-to-HDR 与 RAW-to-HDR 任务中的消融对比**

| 实验任务 | 表征配置与训练设置 | 图像质量 / JOD $\uparrow$ | 图文对齐 / $Q^*_{\mathrm{PSNR}}$ $\uparrow$ | 动态范围（档）$\uparrow$ / $Q^*_{\mathrm{LPIPS}}$ $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: |
| **Text-to-HDR** | HDR (线性归一化) + LoRA 微调 | 0.578 | 0.744 | 5.5 stops |
| | HDR (SMPTE PQ 编码) + LoRA 微调 | 0.661 | 0.822 | **14.5 stops** |
| | **HDR (PU21 编码) + LoRA 微调 (默认)** | **0.668** | **0.831** | 14.2 stops |
| **RAW-to-HDR** | HDR (线性归一化) + LoRA 微调 | 5.60 | 12.9 dB | 0.551 |
| | HDR (SMPTE PQ 编码) + LoRA 微调 | 7.48 | 22.3 dB | 0.178 |
| | **HDR (PU21 编码) + LoRA 微调 (默认)** | **7.57** | **22.5 dB** | **0.174** |

**表 4：预训练 VAE 独立重建保真度对比（512 对严格时间对齐的蓝光影视 LDR/HDR 图像，FLUX.1-dev VAE）**

| 编码设置 | JOD (ColorVideoVDP) $\uparrow$ | $Q^*_{\mathrm{PSNR}}$ (dB) $\uparrow$ | $Q^*_{\mathrm{SSIM}}$ $\uparrow$ | $Q^*_{\mathrm{LPIPS}}$ $\downarrow$ | $Q^*_{\mathrm{DISTS}}$ $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 原生 LDR (sRGB) | 9.86 | 38.8 | 0.961 | 0.026 | 0.008 |
| HDR (线性光直接输入) | 8.54 | 27.9 | 0.867 | 0.129 | 0.067 |
| **HDR (PU21 感知编码)** | **9.44** | **35.6** | **0.965** | **0.020** | **0.010** |

### 关键发现
1. **收益并非 PU21 独有**：在均做去噪器微调的对比中，PQ 的有效动态范围略高于 PU21（14.5 对 14.2 档），PU21 的图像质量、图文对齐和 RAW 重建指标更好。线性编码只有 5.5 档。直接对未微调的文本生成输出应用逆 PU21 也会出现对比度过强和裁切；§6.4 对这一设置给的是定性证据，不是表 3 中的数值对比。
2. **VAE 自身保真度不等于下游效果**：附录 D.4 用 60,399 个 HDR 样本微调 VAE，独立 HDR 重建平均 JOD 从 9.44 升到 9.72，但下游 RAW 重建从 7.57 降到 7.34，只有 $Q^*_{\mathrm{SSIM}}$ 从 0.741 升到 0.759。潜变量分布偏移是作者提出的可能解释，不是已验证的因果机制；结论只适用于所测微调设置。
3. **范围更宽不一定可用**：图 6 中，Bracket Diffusion 偶尔把大片暗部压到接近零，即使有效动态范围指标仍较高。X2HDR 的示例在 EV −4 下区分亮部发光体，在 EV +4 下显示暗部细节；这些是曝光调整后的可视化，而不是模型合成的多曝光输入。

## 亮点与洞察
- **抓住表征失配的物理本质**：没有盲目跟随工业界与学界繁复的“多曝光生成-融合”惯性思维，而是精准切中“线性物理光强 vs 人眼感知非线性”的矛盾根源，用极其优雅的 PU21 预处理拉齐了数据分布。
- **跨骨干的初步证据**：作者在 FLUX.1-dev 和 SD-1.5 上验证了文本生成的 PU21 加 LoRA 方案；这不是任意 LDR 骨干都可无改动迁移的保证。
- **从生成到修补的多功能统一**：不仅攻克了纯文本生成 HDR 的空白，还利用强大生成先验解决单张 RAW 图像在极端光照下的降噪与高光外推难题，为计算摄影 ISP 的端到端重构提供了极具实用价值的全新范式。

## 局限与展望
- **作者承认的局限**：
  1. 领域外艺术风格泛化受阻：当前训练集主要由真实世界的物理风光与室内摄影 HDR 构成，面对动漫、手绘等非常规风格文本生成时，输出画质和真实感存在退化。
  2. 极端曝光区域的幻觉偏差：在 RAW-to-HDR 任务中，若大面积画面遭受绝对过曝或暗部无信号截断，模型偶发不符合客观物理真相的结构幻觉或局部纹理不连续。
  3. 显示器属性无关性：当前生成目标固定对应峰值 4000 cd/m² 空间，未显式根据目标特定显示设备的实际亮度上限、局部调光分区与色域边界进行自适应约束。
- **自身分析与改进方向**：
    - 附录 D.10 报告，使用 BF16 推理时约有 2/100 张文本生成图像在平滑暗部出现色阶断层；FP32 缓解了所展示的样例。面向显存受限的推理，可探索考虑视觉敏感度的量化感知训练。
    - 附录 E 提出把这套方法扩展到视频，并用时序约束缓解帧间曝光闪烁。

## 相关工作与启发
- **vs LEDiff (CVPR 2025)**：LEDiff 分别适配高光补全和暗部恢复去噪器，并微调 VAE 解码器。X2HDR 不做多曝光融合；文本生成对比中，两种 X2HDR 骨干的动态范围都更宽，但只有 SD-1.5 版显存低于 LEDiff。
- **vs Bracket Diffusion (2025)**：Bracket Diffusion 强制约束跨曝光潜在表征的语义一致性，单张生成耗时近 10 分钟，且易诱发暗部过饱和或大面积死黑。X2HDR 在感知空间内直接表征 HDR，将推理时间缩短数十倍，且暗部自然连续。
- **vs RawHDR (ICCV 2023)**：RawHDR 从零训练轻量 U-Net，严重缺乏通识世界的结构生成先验，面对高光过曝天空仅能做平滑模糊插值且极易偏色。X2HDR 借助数十亿级预训练 DiT 的生成先验，实现了逼真合理的暗部去噪与高光纹理外推。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐（用感知编码替代多曝光生成，并实测冻结 LDR VAE 的重建保真度）
- 实验充分度: ⭐⭐⭐⭐⭐（涵盖两类核心任务、严格的蓝光成对真实数据 VAE 验证、全方位客观指标与HDR 显示器上的成对偏好实验）
- 写作质量: ⭐⭐⭐⭐⭐（问题剖析一针见血，数学公式凝练严谨，图表完备详实）
- 价值: ⭐⭐⭐⭐⭐（为 HDR 生成与 RAW 增强提供了兼具理论自洽性与工程落地可行性的极简范式）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Parallel Rollout Approximation for Pixel-Space Autoregressive Image Generation](https://papernotes.org/NeurIPS2026/image_generation/parallel_rollout_approximation_for_pixel-space_autoregressive_image_generation/)
- [\[NeurIPS 2026\] Structured State-Space Regularization for Generation-Friendly Image Tokenization](https://papernotes.org/NeurIPS2026/image_generation/structured_state-space_regularization_for_generation-friendly_image_tokenization/)
- [\[NeurIPS 2026\] Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation](uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re.md)
- [\[CVPR 2025\] LEDiff: Latent Exposure Diffusion for HDR Generation](../../CVPR2025/image_generation/lediff_latent_exposure_diffusion_for_hdr_generation.md)
- [\[ECCV 2026\] Flow Straight to Reality: Perceptually Consistent Flow Matching for Efficient Image Restoration](https://papernotes.org/ECCV2026/image_generation/flow_straight_to_reality_perceptually_consistent_flow_matching_for_efficient_ima/)

</div>

<!-- RELATED:END -->
