---
title: >-
  [论文解读] WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation
description: >-
  [ICLR 2027][视频生成][多人图像动画] 本文提出多人图像动画框架 WeLike2Party (WL2P)，无需推理时提取姿态或网格，直接将参考图像与驱动视频作为上下文输入视频扩散 Transformer，并借助参考非对称旋转位置编码 (RARC)、身份绑定监督 (IBS) 与 14.4K 跨身份合成视频对数据集 MotionTwin，在多人严重遮挡场景下显著提升主体视觉保真度与身份-运动绑定准确率。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "多人图像动画"
  - "上下文运动迁移"
  - "Transformer"
  - "身份绑定监督"
  - "旋转位置编码"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/welike2party_in-context_motion_transfer_for_multi-human_image_animation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/welike2party_in-context_motion_transfer_for_multi-human_image_animation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation

**会议**: ICLR 2027  
**arXiv**: [2609.36937](https://arxiv.org/abs/2609.36937)  
**OpenReview**: [https://openreview.net/forum?id=Na7wmY7P95](https://openreview.net/forum?id=Na7wmY7P95)  
**领域**: 视频生成  
**关键词**: 多人图像动画, 上下文运动迁移, 视频扩散 Transformer, 身份绑定监督, 旋转位置编码  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/welike2party_in-context_motion_transfer_for_multi-human_image_animation/](https://papernotes.org/ICLR2027/video_generation/welike2party_in-context_motion_transfer_for_multi-human_image_animation/)  

## 一句话总结
本文提出多人图像动画框架 WeLike2Party (WL2P)，无需推理时提取姿态或网格，直接将参考图像与驱动视频作为上下文输入视频扩散 Transformer，并借助参考非对称旋转位置编码 (RARC)、身份绑定监督 (IBS) 与 14.4K 跨身份合成视频对数据集 MotionTwin，在多人严重遮挡场景下显著提升主体视觉保真度与身份-运动绑定准确率。

## 研究背景与动机
人体图像动画旨在将驱动视频中的动作迁移到参考图像中的人物身上，同时保持参考人物的外观与身份。现有主流方法（如 Animate Anyone、MagicAnimate、MimicMotion、Champ 及近期的 MultiAnimate 等）通常先用现成估计器从驱动视频中提取 2D 骨骼或 3D 参数化人体网格作为显式运动条件，借此在同一视频内构造自监督训练对。然而在多人交互场景下，这种显式中间表示极易成为瓶颈：当多人发生近距离遮挡或交叉换位时，姿态估计器会出现关节漏检与错配，网格追踪会发生跨帧身份切换，而且紧凑的骨骼本身丢失了细粒度交互几何，导致上游估计误差直接传播到生成视频中，引发人物融合、身份互换或动作失真。

为了绕开显式姿态估计的信息瓶颈，近期部分工作（如 Wan-Animate 2、SCAIL-2、DreamActor-M2）开始探索直接以驱动视频作为上下文条件输入扩散 Transformer (DiT)。但这条路线面临两重核心矛盾：一是缺少真实世界中「动作与相机轨迹完全一致、仅人物身份与场景不同」的跨身份配对训练数据，已有方法依赖姿态驱动模型合成训练对，反而把显式姿态的误差带回训练集；二是朴素的上下文拼接在多人场景下会丢失每个人物的高频外观细节（尤其是人脸和手部），且标准流匹配损失不会显式约束「哪一个参考身份绑定到哪一条运动轨迹」，在遮挡和换位时依然容易出现身份漂移，或像 SCAIL-2 那样被迫在推理阶段额外输入逐人掩码。

本文从数据与模型两端同时破局：数据端直接用 Unreal Engine 5 将同一 3D 动作重定向到不同虚拟人物与场景中，构造精确同步的跨身份视频对和实例掩码；模型端在冻结主干其余部分、仅微调自注意力的前提下，让高分辨率参考图留在预训练位置编码分布内，并只在训练阶段用实例掩码监督注意力归属。**核心 idea：构建大规模精确同步的跨身份合成数据集 MotionTwin 以支持无显式姿态的上下文视频条件化，并结合参考非对称旋转位置编码 (RARC) 保留高频细节、身份绑定监督 (IBS) 在训练期约束目标到参考的注意力归属，实现推理零额外掩码的高保真多人运动迁移。**

## 方法详解

### 整体框架
WeLike2Party (WL2P) 基于开源图生视频扩散 Transformer Wan2.1-I2V-14B 构建，整体流程包含离线数据构造与在线上下文去噪两部分。在训练准备阶段，MotionTwin 管线将同一段过滤后的 SMPL-X 多人动作与相机轨迹渲染为外观、体型和背景各异的驱动视频与目标视频，并同步导出标准站姿参考图和逐人实例掩码。在生成阶段，参考图像、含噪目标视频和驱动视频分别经由 3D VAE 编码并拼接为单一 token 序列送入 DiT，无需修改网络结构即可在全序列自注意力中直接交换身份与运动信息；其中参考图像以更高分辨率编码并通过 RARC 将其空间 RoPE 坐标缩放回目标网格范围以传递精细细节，而在训练期的高噪声阶段则通过 IBS 对目标 token 到参考 token 的自注意力施加掩码监督，推理阶段完全无需姿态估计器或逐人掩码即可输出多人动画视频。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["公开 3D 动作库<br/>AMASS / Inter-X / GDance 等"] --> B["MotionTwin 跨身份配对数据集构建<br/>动作过滤 + UE5 双外观渲染 + 实例掩码"]
    B -->|驱动视频 / 参考图 / 含噪目标| C["无显式姿态的上下文视频条件化<br/>3D VAE 编码 + 掩码标记 + 序列拼接"]
    C --> D["参考非对称旋转位置编码 (RARC)<br/>高分辨率参考编码 + 分数空间 RoPE 缩放"]
    D --> E["DiT 自注意力去噪<br/>Wan2.1-I2V-14B 仅微调自注意力层"]
    B -->|训练期逐人实例掩码| F["身份绑定监督 (IBS)<br/>高噪声步约束目标到参考的注意力归属"]
    E --> F
    E -->|推理阶段零额外条件| G["输出多人高保真动画视频"]
```

### 关键设计

**1. MotionTwin 跨身份配对数据集构建：解决真实世界无法采集同步跨身份多人视频的训练瓶颈**

直接训练端到端视频到视频的运动迁移模型需要驱动视频与目标视频共享完全一致的动作与相机轨迹，但呈现不同人物身份、服饰、体型和背景，这类数据在真实世界中几乎无法采集。MotionTwin 从 8 个公开 3D 人体动作库（AMASS、Inter-X、DD100、CoMPaS3D、CHI3D、Harmony4D、Hi4D 和 GDance）收集单人与 2–7 人交互动作，统一转换为 30 fps 的 SMPL-X 表示，并设计自动过滤管线剔除低质量片段：删除每自由度平均帧间变化低于 $10^{-3}$ 弧度的静止段、剔除帧间测地角速度超过 $60^\circ$ 的旋转跳变、截取水平根轨迹不超过 8 米的子窗口以适配固定视角相机，且对多人序列利用距离场碰撞检测剔除最大穿透深度超过 4 cm 的严重穿模片段。

过滤后的每段动作在 Unreal Engine 5.3 中基于 BEDLAM / BEDLAM 2.0 资产与 357 张 Poly Haven HDRI 环境渲染出两组独立外观变体，同时对称扰动 SMPL-X 体型系数使配对人物在身高和胖瘦上存在差异，从而提升模型在推理时跨体型迁移的鲁棒性。针对多人场景首帧易发生遮挡的问题，作者按照目标视频首帧中的人物排列顺序单独渲染并排站立的参考图像，并在 Blender 中以相同相机参数栅格化逐人实例掩码。最终数据包含 14,427 个跨身份视频对（28.9K 段 1080p 视频，总计 84.3 小时，其中单人 8,270 对、2–7 人 6,157 对）及 12.3K 张带实例真值的多人参考图。

**2. 无显式姿态的上下文视频条件化：绕开骨骼与网格估计误差的端到端序列拼接**

现有方法依赖外部骨骼或网格提取器，在多人遮挡时会把关键点错配和追踪跳变直接放大为画面伪影。WL2P 沿用 Wan2.1-I2V-14B 原生的图像条件输入流，不增加任何辅助控制分支或新模块：先用冻结的 3D VAE 分别将参考图像、驱动视频和目标视频压缩至潜在空间，再利用 I2V 主干预训练时就见过的二值条件掩码通道区分条件与生成目标——参考图像与驱动视频对应干净潜变量和全 1 掩码，目标视频对应当前时间步加噪后的潜变量、全 0 掩码与零帧潜变量。

三个片段经相同的 PatchEmbed 转为 token 后沿序列维度直接拼接为 $[\mathbf{X}_{\mathrm{ref}}; \mathbf{X}_{\mathrm{tgt}}; \mathbf{X}_{\mathrm{drv}}]$ 送入 DiT。由于全序列自注意力允许每个目标 token 直接关注全部参考 token 和驱动视频 token，模型能够同时利用细粒度外观、肢体接触与遮挡关系，避免显式姿态压缩带来的几何信息损失；同时，复用预训练掩码格式使模型无需改变架构就能快速适应上下文条件化。

**3. 参考非对称旋转位置编码 (RARC)：在不破坏预训练空间分布的前提下保留高频细节**

3D VAE 的 8 倍空间下采样叠加 patch 化（每 token 对应 16 像素）会导致多人画面中每个人物所占 token 极少，参考图的人脸和手指等高频细节严重模糊。一个直观想法是把参考图编码在更高分辨率（短边 720 像素），同时保持驱动与目标视频分辨率不变；但作者发现，若直接给更密的高分辨率参考网格分配原生整数 3D-RoPE 坐标，多出的位置会超出 DiT 预训练见过的空间范围，引发位置外推失效，表现为手指粘连、细节模糊甚至出现重复伪影。

RARC 的做法非常简洁：设目标和驱动视频的空间 token 网格为 $h \times w$，高分辨率参考图的网格为 $h_r \times w_r$，对参考图中位于 $(i, j)$ 的 token，直接将其空间 RoPE 坐标按比例缩放到目标网格的分数坐标范围内：

$$
\tilde{p}^{h}_{i} = i\,\frac{h}{h_{r}}, \qquad \tilde{p}^{w}_{j} = j\,\frac{w}{w_{r}}
$$

随后直接在这些分数坐标上计算预训练的旋转矩阵。这样不同空间密度的片段共享同一 RoPE 坐标系，目标 token 与高密参考 token 之间的相对位移始终落在预训练分布内，自注意力得以精准定位并提取人脸、衣物纹理和分离的手指细节。

**4. 身份绑定监督 (IBS)：训练期利用实例掩码约束跨遮挡的身份-运动对应**

标准流匹配损失只监督整体去噪速度，并未明确指定参考图中的哪个人物应当对应目标视频中的哪一条运动轨迹；当多人在场景中近距离交错或互换位置时，自注意力很容易发生身份混叠或互换。IBS 仅在多人训练样本上启用，利用 MotionTwin 提供的参考图与目标视频逐人实例掩码，将掩码下采样到 token 网格后，若某人物在单个 $16 \times 16$ token 区域内的面积占比不低于阈值 $\gamma = 0.7$，则赋予该 token 对应人物标签，从而自动过滤背景、边界和严重遮挡处的模糊 token，得到带标签的目标查询集合 $\mathcal{Q}$ 与参考键集合 $\mathcal{K}$。

在每个被监督的 Transformer 块 $l$ 和注意力头 $m$ 中，IBS 使用施加 RoPE 后的查询和键，**仅在所有带标签参考 token $\mathcal{K}$ 上**做 softmax 归一化计算目标 token $u$ 指向同身份参考 token 集合 $\mathcal{K}_{\ell(u)}$ 的总注意力概率 $\mu^{l,m}_{u}$，并以面积占比 $c(u)$ 加权最大化其对数似然：

$$
\mathcal{L}_{\mathrm{IBS}} = -\frac{1}{|\mathcal{B}|\,M\,|\mathcal{Q}|}\sum_{l \in \mathcal{B}}\sum_{m=1}^{M}\sum_{u \in \mathcal{Q}} c(u)\,\log \mu^{l,m}_{u}
$$

只在参考 token 内部归一化非常关键：它只调节注意力在不同参考身份之间的分配比例，而不会强迫模型过度依赖参考图或要求像素级空间对齐。此外，由于粗粒度人物布局主要在扩散早期高噪声阶段定型，IBS 仅在流匹配时间步 $\tau \ge 0.6$（最高 40% 噪声区间）生效，且不引入任何额外参数或推理开销。

### 损失函数 / 训练策略
总训练目标将流匹配速度预测损失与身份绑定监督损失线性结合：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{FM}} + \beta\,\mathcal{L}_{\mathrm{IBS}}
$$

其中权重 $\beta = 0.05$，标签覆盖阈值 $\gamma = 0.7$，为控制计算开销每个样本每个人物最多采样 256 个带标签目标 token 作为查询。模型基于 Wan2.1-I2V-14B（共 40 层、16.39B 参数），训练时冻结其余模块，仅更新全部 40 层的自注意力 Q/K/V/O 投影参数（4.20B，占 25.6%）。在 4 张 NVIDIA B200 GPU 上采用 BF16 混合精度与 DeepSpeed ZeRO Stage 2 训练 34K 步，优化器为 AdamW（恒定学习率 $1 \times 10^{-5}$、权重衰减 0.01、无 warmup、梯度裁剪 1.0、有效 batch size 为 4）。训练时驱动与目标视频为 81 帧 $640 \times 352$，参考图短边 720 像素；推理时生成 81 帧 $832 \times 480$ 视频，使用固定文本提示词并对文本条件施加 5.0 的 CFG（参考图和驱动视频条件在条件/无条件分支间共享），单张 B200 GPU 耗时约 6.5 分钟。

## 实验关键数据

### 主实验
作者在自建的 300 对留出跨身份基准 MotionTwin-Bench（含全帧重建、掩码主体重建及基于 27 维颜色特征最优匹配计算的身份分配准确率 $\mathrm{IAA}$ 与遮挡帧 $\mathrm{IAA}_{\mathrm{cross}}$）以及 161 对真实互联网图像-视频对（VBench / VBench++ 与 20 人参与的 MTurk 盲测评分，1–5 分制）上对比了最新开源模型。

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FVD ↓ | mPSNR ↑ | mSSIM ↑ | mLPIPS ↓ | IAA ↑ | $\mathrm{IAA}_{\mathrm{cross}}$ ↑ |
|------|--------|--------|---------|-------|---------|---------|----------|-------|-----------------------------------|
| MultiAnimate | 20.22 | 0.7112 | 0.3283 | 226.61 | 18.41 | 0.7326 | 0.2029 | 0.8360 | 0.8192 |
| Wan-Animate 2 | 17.18 | 0.5957 | 0.4609 | 277.51 | 15.91 | 0.6786 | 0.2969 | 0.6035 | 0.5955 |
| SCAIL | 17.42 | 0.5681 | 0.3856 | 164.33 | 18.11 | 0.7192 | 0.2188 | 0.8514 | 0.8422 |
| SCAIL-2 | 17.68 | 0.5775 | 0.3659 | 120.75 | 17.55 | 0.7097 | 0.2334 | 0.8406 | 0.8335 |
| **WeLike2Party (本文)** | **25.14** | **0.7939** | **0.1123** | **35.51** | **25.38** | **0.8685** | **0.0691** | **0.9569** | **0.9496** |

| 方法 | V-Quality ↑ | F-Quality ↑ | I2V-Quality ↑ | 身份-运动绑定 ↑ | 身份保持 ↑ | 视觉质量 ↑ |
|------|-------------|-------------|---------------|-----------------|------------|------------|
| MultiAnimate | 79.99 | 81.40 | 85.62 | 2.575 ± 1.324 | 2.355 ± 1.435 | 2.480 ± 1.317 |
| Wan-Animate 2 | 81.58 | 83.09 | 87.61 | 2.385 ± 1.188 | 2.558 ± 1.086 | 2.430 ± 1.174 |
| SCAIL | 82.84 | 83.61 | 85.91 | 3.153 ± 1.473 | 3.338 ± 1.408 | 3.205 ± 1.431 |
| SCAIL-2 | 82.70 | 84.13 | 88.41 | 2.845 ± 1.212 | 2.728 ± 1.224 | 2.860 ± 1.253 |
| **WeLike2Party (本文)** | **83.26** | **84.63** | **88.73** | **4.043 ± 1.235** | **4.022 ± 1.206** | **4.025 ± 1.258** |

### 消融实验
在 MotionTwin-Bench 上对 RARC、高分辨率原生 RoPE（Base + HR ref.）与 IBS 进行消融验证：

| 配置 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FVD ↓ | mPSNR ↑ | mSSIM ↑ | mLPIPS ↓ | IAA ↑ | $\mathrm{IAA}_{\mathrm{cross}}$ ↑ | 说明 |
|------|--------|--------|---------|-------|---------|---------|----------|-------|-----------------------------------|------|
| Base | 22.47 | 0.7022 | 0.1542 | 48.81 | 22.92 | 0.8122 | 0.1232 | 0.8982 | 0.8891 | 朴素上下文基线 |
| Base + HR ref. | 22.50 | 0.6655 | 0.1395 | 46.21 | 23.55 | 0.8396 | 0.0947 | 0.8969 | 0.8900 | 高分参考但用原生整数 RoPE，SSIM 下降 |
| Base + RARC | 23.61 | 0.7090 | 0.1264 | 44.07 | 24.21 | 0.8487 | 0.0851 | 0.9241 | 0.9171 | 分数 RoPE 显著提升主体细节与绑定 |
| Base + IBS | 24.49 | 0.7419 | 0.1156 | 36.55 | 24.70 | 0.8581 | 0.0772 | 0.9303 | 0.9210 | 注意力监督大幅改善 FVD 与身份绑定 |
| **Full (本文)** | **25.14** | **0.7939** | **0.1123** | **35.51** | **25.38** | **0.8685** | **0.0691** | **0.9569** | **0.9496** | RARC + IBS 互补，全指标最优 |

### 关键发现
- **配对合成数据本身贡献了极强的基线**：仅靠 MotionTwin 训练的朴素上下文基线（Base）在 FVD (48.81) 和 $\mathrm{IAA}_{\mathrm{cross}}$ (0.8891) 上就已大幅超过所有外部基线，说明精确同步的跨身份视频对是无姿态运动迁移能够涌现主体对应关系的前提。
- **高分辨率参考必须配合 RARC 才有效**：单纯提高参考图分辨率但保留原生整数 RoPE（Base + HR ref.）会使全帧 SSIM 从 0.7022 跌至 0.6655，且定性结果出现手指粘连；改用 RARC 后 mPSNR 提升 1.29 dB、mLPIPS 从 0.1232 降至 0.0851，证实收益来自将高密参考映射到预训练 RoPE 坐标范围内。
- **IBS 与 RARC 形成强互补**：单独加入 IBS 使 FVD 从 48.81 降至 36.55、$\mathrm{IAA}_{\mathrm{cross}}$ 从 0.8891 升至 0.9210；两者叠加后全帧 SSIM 进一步跃升至 0.7939、$\mathrm{IAA}_{\mathrm{cross}}$ 达到 0.9496，说明清晰的局部特征（RARC）与正确的全局归属（IBS）相互促进。
- **单人场景不退化且具竞争力**：在附录单人子集（75 个 MotionTwin-Bench 窗口与 36 段真实视频）上，WL2P 的 FVD (147.70) 和 PSNR (22.328) 同样优于包括单人专用模型 Wan-Animate-14B 与 SteadyDancer 在内的所有对手；在真实单人 I2V-Quality 上（90.15）仅次于 SteadyDancer（94.67），同时在 V-Quality (83.41) 与 F-Quality (85.09) 上居首。

## 亮点与洞察
- **用「分数 RoPE 缩放」零参数解决多分辨率上下文对齐**：RARC 不需要修改网络结构或引入额外跨尺度适配器，仅通过将高分辨率参考图的 RoPE 坐标线性映射进目标网格范围，就能在保留预训练空间先验的同时注入高频人脸和手部细节，这一思路可直接迁移到任意基于 3D-RoPE DiT 的多图/高分参考图条件生成任务。
- **把逐人实例掩码「前移到训练期注意力监督」而非留在推理端**：与 SCAIL-2 或 MultiAnimate 在推理时依赖 SAM3 等外部模型提供逐人掩码不同，IBS 只在训练高噪声阶段监督参考 token 内部的相对注意力分布，既避免了推理时的掩码依赖和误差传播，又实现了零额外参数与零推理开销。
- **从图形学管线直接生成精确同步的跨身份视频对**：过去无姿态动画方法用姿态驱动模型反向合成配对数据，天然受限于旧模型的天花板；MotionTwin 用 UE5 对同一 SMPL-X 动作做双外观、双体型渲染，从源头上保证了动作几何真值与身份解耦，并顺带产出了免费且精确的逐人实例掩码。

## 局限与展望
- **多人在固定分辨率下的人均像素瓶颈**：作者指出，当同一帧中容纳的人物数量增多时，固定 480p 输出分辨率下每个人分配到的像素迅速减少，导致人脸等极细微身份特征仍可能退化；未来可引入人物专属人脸嵌入来增强小尺度动态人脸的一致性。
- **推理速度偏慢，难以满足实时交互**：当前生成 81 帧 480p 视频在单张 B200 GPU 上需要 6.5 分钟，长序列拼接（参考 + 目标 + 驱动）带来的二次方自注意力开销是主要瓶颈，后续需要结合稀疏注意力或步数蒸馏来压缩推理延迟。
- **合成到真实的域差距与指标评估范围限制**：MotionTwin-Bench 的绝大部分量化优势（尤其是像素级 PSNR/SSIM/FVD）是在同源合成渲染分布上测得的，真实世界评估缺少像素级真值且 VBench 分数差距相对温和；此外，IAA 仅用 27 维颜色直方图并在 $P \le 4$ 上穷举匹配，遇到多人衣着颜色相近或人数更多时可能不够鲁棒。
- **相机运动与人体运动尚未解耦**：当前多人数据采用静态相机拍摄，驱动与目标视频共享完全一致的相机轨迹；作者展望未来可在 MotionTwin 中独立控制相机轨迹与人体动作，以支持视角和动作分别可控的多人动画。

## 相关工作与启发
- **vs SCAIL / SCAIL-2**: SCAIL 依赖 3D 一致姿态表示，在多人遮挡时易发生身份互换；SCAIL-2 虽转向端到端上下文条件化，但其训练对由姿态模型合成且推理仍需借助 SAM3 提供逐人掩码。WL2P 改用 UE5 精确同步的跨身份数据，并通过训练期 IBS 彻底去除了推理掩码依赖，在真实用户研究和遮挡绑定指标上均大幅领先。
- **vs Wan-Animate 2**: 同样基于上下文驱动视频条件化，但 Wan-Animate 2 缺乏显式身份绑定机制，在多人交互中容易出现人物融合或丢失（MotionTwin-Bench 上 $\mathrm{IAA}_{\mathrm{cross}}$ 仅 0.5955）。WL2P 在相近的 Wan2.1-I2V-14B 主干上加入 MotionTwin、RARC 与 IBS 后，将遮挡绑定准确率推高至 0.9496。
- **vs MultiAnimate**: MultiAnimate 属于姿态引导的可扩展多人动画方案，推理依赖外部姿态估计与 SAM3 掩码，容易把驱动人物的体型、发型泄漏到目标视频中。WL2P 抛弃显式姿态条件并在训练数据中加入体型扰动，更好地保持了参考人物的真实身材比例与外观细节。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将高分辨率分数 RoPE (RARC)、训练期注意力绑定监督 (IBS) 与大规模 UE5 跨身份配对数据集有机结合，思路干净且切中多人动画的核心痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖合成基准、161 对真实视频、MTurk 盲测、组件消融与单人子集对比，定量与定性证据扎实，唯一小遗憾是真实场景缺乏细粒度遮挡身份指标。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式克制、数据管线与训练超参交代详尽，整体可读性很高。
- 价值: ⭐⭐⭐⭐☆ 提出的无推理掩码多人上下文迁移范式、RARC 技巧以及即将开源的 MotionTwin 数据集对可控视频生成社区具有较强的工程与研究复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Multi-identity Human Image Animation with Structural Video Diffusion](../../ICCV2025/video_generation/multi-identity_human_image_animation_with_structural_video_diffusion.md)
- [\[CVPR 2026\] Let Your Image Move with Your Motion! – Implicit Multi-Object Multi-Motion Transfer](../../CVPR2026/video_generation/let_your_image_move_with_your_motion_--_implicit_multi-object_multi-motion_trans.md)
- [\[CVPR 2026\] One-to-All Animation: Alignment-Free Character Animation and Image Pose Transfer](../../CVPR2026/video_generation/one-to-all_animation_alignment-free_character_animation_and_image_pose_transfer.md)
- [\[ICLR 2026\] MotionWeaver: Holistic 4D-Anchored Framework for Multi-Humanoid Image Animation](../../ICLR2026/video_generation/motionweaver_holistic_4d-anchored_framework_for_multi-humanoid_image_animation.md)
- [\[ECCV 2026\] EMOSH: Expressive Motion and Shape Disentanglement for Human Animation](../../ECCV2026/video_generation/emosh_expressive_motion_and_shape_disentanglement_for_human_animation.md)

</div>

<!-- RELATED:END -->
