---
title: >-
  [论文解读] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory
description: >-
  [ICLR 2027][视频生成][交互式世界模型] 本文提出潜空间 3D 高斯记忆（L3G）与自回归世界生成框架 L3G-World，通过自适应新增与残差精炼让记忆规模仅随场景范围增长，并在每个高斯中直接存储 VAE 潜特征以跳过 RGB 重编码，结合少步蒸馏在单张 H100 上实现了 9.02 FPS 实时、长程空间一致的世界视频生成。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "交互式世界模型"
  - "潜空间 3D 高斯记忆"
  - "自回归视频扩散"
  - "长程空间一致性"
  - "实时生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory

**会议**: ICLR 2027  
**arXiv**: [2610.40614](https://arxiv.org/abs/2610.40614)  
**OpenReview**: [https://openreview.net/forum?id=Rf3L7Jkvg7](https://openreview.net/forum?id=Rf3L7Jkvg7)  
**论文**: [Project Page](https://cvlab-kaist.github.io/L3G-World/)  
**领域**: 视频生成  
**关键词**: 交互式世界模型, 潜空间 3D 高斯记忆, 自回归视频扩散, 长程空间一致性, 实时生成  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/](https://papernotes.org/ICLR2027/video_generation/l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/)  

## 一句话总结
本文提出潜空间 3D 高斯记忆（L3G）与自回归世界生成框架 L3G-World，通过自适应新增与残差精炼让记忆规模仅随场景范围增长，并在每个高斯中直接存储 VAE 潜特征以跳过 RGB 重编码，结合少步蒸馏在单张 H100 上实现了 9.02 FPS 实时、长程空间一致的世界视频生成。

## 研究背景与动机
交互式视频世界模型能够根据用户的相机轨迹或动作指令持续生成可探索的视觉环境，在真实世界仿真、交互式游戏和具身智能中前景广阔。但在长达数百帧的自由探索和回环（loop closure）过程中，如何同时保证长程空间一致性与实时生成速度，仍然是一个棘手问题。现有路线主要分为两类：一类基于时序上下文，通过检索历史帧或缓存扩散模型自注意力的 KV cache（如 WorldKV、Yume 1.5、Matrix-Game 3.0）来维持一致性，但内存占用与注意力计算开销随生成帧数线性膨胀，时间一长就会变慢甚至显存溢出（OOM）；另一类引入显式 3D 场景记忆，将生成的视频帧重建为点云或 3D 高斯（如 GEN3C、Spatia、NeoVerse、ArtiFixer），再渲染到新视角作为条件。

显式 3D 记忆虽然在空间锚定和相机控制上更有优势，却卡在一个难以调和的效率矛盾里。前馈式 3D 记忆方法（如 Spatia、NeoVerse）虽然单次重建快，但会逐像素、逐帧地不断堆叠新的点云或高斯图元；随着镜头在同一区域反复探索，冗余图元越积越多，内存开销仍然按生成流长度 $\mathcal{O}(TR)$ 膨胀，渲染越来越慢，而且早期重建出的几何误差会被永久钉死在记忆中。相反，基于逐场景优化的方法（如 ArtiFixer）可以把记忆规模控制在场景空间范围 $\mathcal{O}(S)$，但迭代优化带来的高延迟彻底断送了实时交互的可能。此外，现有显式 3D 记忆大多只存 RGB 外观，每次给潜空间视频扩散模型提供条件时，都必须先渲染 RGB 图像再用 3D VAE 重新编码，这一来一回成了实时生成的另一大瓶颈。

本文的切入点是把“前馈重建的速度”与“紧凑可修正的场景级表示”结合起来，同时直接打通 3D 记忆与视频扩散模型的潜空间接口。**核心 idea：构建一种可在线自适应新增与残差精炼的潜空间 3D 高斯记忆（L3G），让每个高斯直接携带 VAE 潜特征并免编码渲染为视频 DiT 的条件，再通过记忆更新器 L3G-Mem 与少步蒸馏视频生成器 L3G-Gen 的交替自回归循环实现实时长程世界生成。**

## 方法详解

### 整体框架
L3G-World 从单张初始图像和目标相机轨迹出发，以视频块（chunk）为单位在两个模块之间交替自回归运行：前馈记忆更新器 **L3G-Mem** 负责维护并修正持久化的潜空间 3D 高斯记忆 $\mathcal{M}_k$，视频扩散 Transformer **L3G-Gen** 负责在渲染出的记忆潜特征引导下生成下一个视频块。首帧先由 L3G-Mem 初始化为 $\mathcal{M}_0$；在随后的第 $k$ 步，系统直接将 $\mathcal{M}_{k-1}$ 中存储的 VAE 潜特征和透明度渲染到目标相机视角，与噪声潜变量按通道拼接送入 L3G-Gen 生成新块的 VAE 潜变量；生成的潜变量一方面直接回传给 L3G-Mem 做潜特征提升，另一方面经 VAE 解码得到 RGB 帧用于几何特征提取与更新，从而闭环推进整个无限世界的扩展。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入：初始图像 +<br/>目标相机轨迹"] --> B["持久化潜空间 3D 高斯记忆<br/>M_{k-1} = {G, T}"]
    B --> C["潜空间直接渲染与条件生成<br/>免 VAE 重编码 → L3G-Gen"]
    C --> D["生成第 k 个视频块<br/>VAE 潜变量 + 解码 RGB"]
    subgraph MEM["L3G-Mem 在线记忆更新"]
        direction TB
        E["自适应高斯生成<br/>渲染误差/低透明度掩码 → K-means 聚类"]
        F["可见高斯残差精炼<br/>检索可见记忆 token → 双流联合交互"]
        G["VAE 潜特征提升<br/>同空间索引跨注意力对齐并拼接"]
    end
    D --> E
    D --> F
    D --> G
    B -.->|渲染当前视角| E
    B -.->|深度与透明度筛选| F
    E --> H["更新后记忆 M_k<br/>追加新图元 + 原地残差修正"]
    F --> H
    G --> H
    H -->|自回归闭环| B
    D --> I["输出：实时长程一致世界视频"]
```

### 关键设计

**1. 自适应高斯生成：只在未覆盖或高误差区域补充新图元**

传统前馈 3D 记忆每来一帧就为全部像素预测新图元，导致已探索区域反复堆叠冗余高斯。L3G-Mem 在收到当前窗口的图像和相机参数后，先将上一时刻的记忆 $\mathcal{M}_{k-1}$ 渲染到当前视角，得到预测的 RGB 图像与累积透明度图。凡是透明度低于阈值 $\tau_\alpha$（说明尚未被记忆覆盖）或与当前观测 RGB 的均方误差高于阈值 $\tau_E$（说明已有记忆重建失真）的 $14 \times 14$ 特征块，都会被标记进生成掩码 $\mathbf{S}_k$：

$$\mathbf{S}_k(p) = \mathbb{1}\!\left(E_k(p) > \tau_E \;\lor\; A_k(p) < \tau_\alpha\right)$$

接着，系统用几何基础模型 Depth Anything 3（DA3）提取多尺度几何特征，仅保留落在掩码 $\mathbf{S}_k$ 内的特征作为候选，并沿用 ZipSplat 的思路做 K-means 聚类，得到紧凑的生成查询 token $\mathbf{Q}_k$。聚类数量 $N_q$ 按掩码占比在 $[N_{\min}, N_{\max}]$（默认 $1024$ 到 $10240$）之间线性缩放，每个查询最终解码出 32 个高斯。这样，新增预算几乎全部花在真正新出现或有缺陷的区域，使记忆规模随场景空间范围 $\mathcal{O}(S)$ 而非视频帧数 $\mathcal{O}(TR)$ 增长。

**2. 可见高斯残差精炼：原地修正历史记忆的几何与外观漂移**

即便只在缺口处补新图元，早期自回归阶段难免会重建出不准确的几何；如果不修正它们，旧误差会持续污染后续渲染条件。因此，L3G-Mem 在渲染 $\mathcal{M}_{k-1}$ 到当前相机视角时，会顺带探测每个高斯投影椭圆的中心及主轴像素：只要其投影深度不落后于当前渲染表面深度超过 $\tau_d = 0.05$，且局部不透明度贡献不低于 $1/255$，就将其对应的记忆 token 检索出来作为精炼 token $\mathbf{T}_k^{\mathrm{rf}}$。

随后，生成查询 $\mathbf{Q}_k$ 与精炼 token $\mathbf{T}_k^{\mathrm{rf}}$ 被拼接后送入同一个包含 3 个 block 的 Transformer 联合处理：每一层先各自对 DA3 几何特征做交叉注意力、流内自注意力，再对拼接后的全部 token 做一次全局自注意力，让新观测与历史记忆充分交换信息。精炼头的输出并不是推倒重来，而是为检索到的高斯预测中心、尺度、旋转四元数、透明度、颜色及 VAE 潜特征的残差，并配以两个独立门控（分别控制几何外观与 VAE 特征）做原地更新；未被检索到的历史图元则保持不变。

**3. VAE 潜特征提升：将扩散模型潜空间直接嵌入 3D 高斯**

为了让显式 3D 记忆摆脱“先渲染 RGB、再用 3D VAE 重编码”的沉重开销，L3G-Mem 额外设计了一条潜特征提升分支。具体而言，当前窗口的 16 通道 VAE 潜变量先经轻量卷积网络映射到 128 维，并与几何特征在空间网格上对齐；随后，直接复用自适应生成阶段 K-means 选出的空间索引来初始化潜特征查询 $\mathbf{Q}_k^{\mathbf{z}}$，并让它们对当前窗口的全部 VAE token 做一次交叉注意力。

处理后的潜特征 token 与几何生成 token 按通道拼接，共同送入解码头，一次性为每个高斯输出常规几何外观参数以及一个 16 维 VAE 潜特征。渲染时，VAE 潜特征复用与 RGB 完全相同的深度排序 alpha 合成管线；但在训练的潜特征光栅化阶段，作者对高斯几何参数执行了梯度截断（detach），确保 VAE 监督只优化潜特征与共享表征，不会把几何中心拉偏。

**4. 潜空间直接渲染与条件生成：面向实时交互的 L3G-Gen 与少步蒸馏**

视频生成器 L3G-Gen 基于 Cosmos-Predict2.5-2B 构建。在第 $k$ 步，它将 $\mathcal{M}_{k-1}$ 存储的 VAE 潜特征和透明度图直接渲染到目标相机视角，按通道拼接到带噪目标视频潜变量上，而不增加额外的序列 token 长度；同时，根据相机位姿邻近度从历史中检索最多 3 帧干净的参考潜变量拼接到序列前端，并用偏移时间位置编码（参考帧为 $[-L_{\mathrm{ref}}, -1]$，目标帧为 $[0, L-1]$）以及残差相机射线位置编码（RayRoPE / UCPE）注入精确的时空与相机约束。

为了达到实时交互速度，作者在基于 Rectified Flow 训练的双向教师模型（35 步采样 + CFG）基础上，采用 AnyFlow 将其蒸馏为块因果（chunk-causal）的少步自回归学生模型 **L3G-World Fast**。学生模型不仅通过流图（flow-map）蒸馏学习任意噪声时刻间的跳跃映射，还进一步使用自身自回归 rollout 产生的样本做 on-policy 分布匹配蒸馏（DMD 风格），有效缓解了长程自回归中的训练-推理分布偏差。推理时，学生模型去掉 CFG，仅需 4 步去噪即可每次生成 3 个潜帧，配合旧历史空间压缩与 KV cache，将整套系统的端到端生成速度推至 9.02 FPS。

### 损失函数 / 训练策略
L3G-Mem 从 ZipSplat 权重初始化（精炼流、全局自注意力与 VAE 卷积分支从头训练，解码头新增的 VAE 列零初始化），在 DL3DV 上以 $K=5$ 个无重叠连续视频块（每块 1–9 帧）进行在线自回归训练。为保证因果性，每步对上一时刻记忆 $\mathcal{M}_{k-1}$ 执行 stop-gradient，并用当前 $\mathcal{M}_k$ 渲染前 $1 \dots k$ 个窗口的所有目标视角，联合优化五项损失：

$$\mathcal{L} = \frac{1}{K}\sum_{k=1}^{K}\left(\mathcal{L}_{\mathrm{rgb}}^{k} + \lambda_{\mathrm{lpips}}\mathcal{L}_{\mathrm{lpips}}^{k} + \lambda_{\mathrm{depth}}\mathcal{L}_{\mathrm{depth}}^{k} + \lambda_{\mathrm{vae}}\mathcal{L}_{\mathrm{vae}}^{k} + \lambda_{\mathrm{vis}}\mathcal{L}_{\mathrm{vis}}^{k}\right)$$

其中包含 RGB $\ell_1$、LPIPS、DA3 深度 $\ell_1$、VAE 潜特征 MSE 以及鼓励高斯落在输入视锥内的可见性损失。L3G-Gen 教师模型在 DL3DV 与 RealEstate10K 上冻结 DiT 主干，用 rank-16 LoRA 联合训练 UCPE 与扩展输入投影（3.3K 步）；蒸馏学生模型将 LoRA rank 提升至 128，先做 1.0K 步流图蒸馏，再做 4.6K 步 on-policy 蒸馏。所有模型均在 4 张 NVIDIA A100 上用 AdamW 训练。

## 实验关键数据

### 主实验
在 DL3DV 和 RealEstate10K 测试集上构建 481 帧长程回环（去程探索 + 原路返回）轨迹，在单张 A100 上评测 3D 记忆效率、回环自一致性（往返同位姿帧对比）、生成质量与相机控制误差（下表摘录主要对比基线；表 1 在单张 H100 上测得 400 帧端到端速度，L3G-World Fast 达 9.02 FPS、峰值显存仅 7.4 GiB）：

| 数据集 | 方法 | 图元数 (K) ↓ | 记忆显存 (MiB) ↓ | 重建 FPS ↑ | VAE 渲染 FPS ↑ | 回环 PSNR ↑ | 回环 LPIPS ↓ | 生成 FID ↓ | TransErr ↓ |
|--------|------|-------------|------------------|-----------|----------------|------------|-------------|-----------|-----------|
| DL3DV | Yume 1.5 (时序上下文) | – | – | – | – | 13.71 | 0.655 | 50.88 | 0.904 |
| DL3DV | GEN3C (点云记忆) | 1,802 | 47.27 | 0.117 | 0.40 | 13.54 | 0.474 | 48.65 | 0.210 |
| DL3DV | Lyra 2.0 (点云记忆) | 1,273 | 92.27 | 4.231 | 1.69 | 13.60 | 0.493 | 52.26 | 0.348 |
| DL3DV | NeoVerse (3DGS 记忆) | 8,766 | 501.57 | 12.519 | 3.11 | 13.53 | 0.652 | 152.25 | 0.508 |
| DL3DV | **L3G-World (本文)** | **33** | **11.88** | **40.088** | **1,086.58** | **16.00** | **0.366** | **40.57** | **0.142** |
| DL3DV | **L3G-World Fast (本文)** | 70 | 25.55 | 37.814 | 823.71 | 14.59 | 0.430 | 43.05 | 0.200 |
| RE10K | GEN3C (点云记忆) | 1,802 | 42.27 | 0.101 | 0.44 | 16.62 | 0.358 | 43.76 | 0.112 |
| RE10K | Lyra 2.0 (点云记忆) | 1,273 | 92.27 | 4.350 | 1.70 | 17.30 | 0.313 | 37.36 | **0.091** |
| RE10K | NeoVerse (3DGS 记忆) | 10,437 | 597.21 | 12.968 | 3.07 | 12.87 | 0.638 | 142.75 | 0.759 |
| RE10K | **L3G-World (本文)** | **25** | **8.91** | 38.881 | 1,101.94 | **18.36** | **0.269** | **36.09** | 0.216 |
| RE10K | **L3G-World Fast (本文)** | 42 | 15.15 | **42.823** | **1,209.89** | 16.19 | 0.442 | 49.94 | 0.474 |

### 消融实验
在 DL3DV 上对记忆更新器 L3G-Mem（表 3，新视角合成）与完整系统 L3G-World（表 4，端到端世界生成）分别进行消融：

| 模块 / 配置 | VAE MSE ↓ | VAE 余弦 ↑ | 高斯数 (K) ↓ | VAE 渲染 FPS ↑ | RGB PSNR ↑ | 端到端回环 LPIPS ↓ | 端到端 FID ↓ | 端到端 TransErr ↓ |
|------------|----------|-----------|-------------|----------------|-----------|-------------------|-------------|------------------|
| L3G-Mem 完整模型 | **0.177** | **0.782** | **41** | 943.6 | **16.52** | – | – | – |
| w/o 自适应生成 (全特征聚类) | 0.182 | 0.776 | 75 | 742.4 | 16.26 | – | – | – |
| w/o 残差精炼流 | 0.213 | 0.743 | 45 | 937.5 | 15.52 | – | – | – |
| w/o 全局自注意力 | 0.184 | 0.775 | 41 | 938.5 | 16.36 | – | – | – |
| w/o RGB 损失监督 | 0.251 | 0.696 | 74 | 1,199.0 | 10.26 | – | – | – |
| w/o VAE 潜特征提升 (改用重编码) | 0.570 | 0.467 | – | 2.97 | – | – | – | – |
| L3G-World 完整模型 | – | – | – | – | – | **0.435** | **48.09** | **0.278** |
| L3G-World w/o 记忆精炼 | – | – | – | – | – | 0.464 | 50.63 | 0.314 |
| L3G-World w/o VAE 提升 | – | – | – | – | – | 0.461 | 51.84 | 0.407 |

### 关键发现
- **效率实现数量级跃升**：相比各项指标中最快的已有显式 3D 记忆基线，L3G-World 图元数量减少 26.7–38.9 倍（对比同为 3DGS 的 NeoVerse 更是减少 266–417 倍）、记忆重建快 3.0–3.2 倍、VAE 空间渲染吞吐高出 349–359 倍；单张 H100 上端到端生成速度达 9.02 FPS（峰值显存 7.4 GiB），而 WorldKV 在 400 帧时直接 OOM，ArtiFixer 仅有 0.10 FPS。
- **残差精炼与 RGB 监督缺一不可**：去掉残差精炼流后，L3G-Mem 的 PSNR 掉 1.0 dB，端到端回环自一致性、生成质量（FID 48.09 → 50.63）与旋转误差（5.22° → 7.85°）全面恶化，证明“可修正”比“只追加”对抑制自回归误差累积至关重要；即使下游只喂 VAE 特征，去掉 RGB 监督也会让 VAE MSE 从 0.177 恶化至 0.251、高斯数膨胀至 74K，说明 RGB 渲染监督对学好底层 3D 几何非常关键。
- **直接提升 VAE 潜特征不仅提速，还提升潜空间质量**：取消 VAE 潜特征提升、改用“渲染 RGB 再进 VAE 编码”后，VAE 渲染速度从 943.6 FPS 暴跌至 2.97 FPS，且 VAE MSE 飙升到 0.570（端到端 FID 从 48.09 升至 51.84），因为 RGB 渲染伪影经过 VAE 二次压缩会进一步放大失真。
- **与专用在线 3DGS 重建的定位差异**：附录 D 与 ReCoSplat、OF3GS 的对比显示，L3G-Mem 在 $480 \times 832$ 目标分辨率下以 49–53 倍更少的图元和 245–430 倍更高的 VAE 渲染吞吐，兼顾了足够精确的空间条件引导；而在 RealEstate10K 上，L3G-World 的位姿误差（TransErr 0.216）略高于 Lyra 2.0（0.091）和 GEN3C（0.112），但换来了明显更优的长程回环 PSNR（18.36）与 FID（36.09）。

## 亮点与洞察
- **把 3D 记忆从“只写缓冲”改造成“可原地修正的数据库”**：通过低透明度/高误差掩码按需生成 + 可见图元残差精炼，打破了“前馈重建必冗余、紧凑记忆必慢优化”的固有两难，让前馈框架也达到了 $\mathcal{O}(S)$ 的空间复杂度。
- **潜空间原生 3D 高斯接口（Latent 3DGS）**：在每个高斯上直接绑定 16 维 VAE 潜特征并用 detach 隔离几何梯度，一次性消除了 RGB 渲染与 3D VAE 重编码的双重延迟和二次失真，这是将显式 3D 记忆带入实时视频扩散的关键“啊哈”时刻。
- **可迁移的设计范式**：这种“可见性检索 + 门控残差更新 + 原生潜特征光栅化”的思路不仅适用于世界模型，也可直接迁移到长视频编辑、具身导航的在线语义/特征地图构建，以及任何需要把 3D 几何先验高频喂给潜空间扩散模型的多视角生成任务。

## 局限与展望
- **静态场景假设**：当前潜空间 3D 高斯记忆主要面向静态环境，没有显式解耦动态移动物体，难以直接处理包含大量行人、车辆或物理交互物体的复杂动态世界。
- **超大尺度探索的扩展上限**：尽管记忆规模随场景空间范围 $\mathcal{O}(S)$ 而非帧数增长，在极大规模持续探索下高斯总数仍会累积，未来需要引入自适应剪枝或分层（hierarchical / LoD）记忆管理机制。
- **长程误差回流与蒸馏质量折中**：在极长程自回归生成中，生成器产生的幻觉仍可能通过记忆更新反过来污染 3D 记忆；同时，4 步蒸馏版 L3G-World Fast 虽然实现了 9.02 FPS，但在 RealEstate10K 上的 FID（36.09 → 49.94）和回环 LPIPS（0.269 → 0.442）相较完整教师模型仍有一定差距，蒸馏保真度还有提升空间。

## 相关工作与启发
- **vs NeoVerse / Spatia / Lyra 2.0（前馈显式 3D 记忆）**：这些方法每帧前馈重建稠密点云或 3D 高斯并持续累加，导致内存随帧数 $\mathcal{O}(TR)$ 膨胀、缺乏在线纠错，且需要渲染 RGB 后重编码；本文通过自适应生成、残差精炼与 VAE 潜特征直接渲染，在记忆体积、重建速度和条件吞吐上均拉开一到两个数量级差距。
- **vs ArtiFixer（优化式 3DGS 记忆）**：ArtiFixer 通过逐场景迭代优化也能保持 $\mathcal{O}(S)$ 紧凑记忆并修正几何，但端到端速度仅 0.10 FPS；本文用纯前馈的 L3G-Mem 复刻了场景级紧凑与在线精炼能力，速度提升约 90 倍。
- **vs Yume 1.5 / Matrix-Game 3.0 / WorldKV（时序上下文记忆）**：这类方法依靠历史帧压缩或 KV cache 维护一致性，显存与注意力随长度增长且在长程回环时容易出现布局或视角漂移；本文用显式 3D 高斯提供强空间锚定，在长程回环自一致性上优势明显，但在处理纯动态事件时的灵活性不如隐式时序记忆。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将前馈式按需生成/残差精炼与潜空间原生 3DGS 渲染结合，精准击中实时交互世界模型的核心瓶颈。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 8 个强基线、两套长程 481 帧回环基准、系统级速度显存评测以及模块级/端到端双层消融，数据扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题抽象清晰，方法推导与工程细节（包括附录实现与局限讨论）完整自洽。
- 价值: ⭐⭐⭐⭐⭐ 为“显式 3D 记忆 + 实时潜空间视频扩散”提供了极具复用价值的高效接口范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Endless World: Real-Time 3D-Aware Long Video Generation](../../CVPR2026/video_generation/endless_world_real-time_3d-aware_long_video_generation.md)
- [\[ICLR 2027\] Orbia: Do Generated Videos Form a Consistent 3D World?](orbia_do_generated_videos_form_a_consistent_3d_world.md)
- [\[ICLR 2027\] WBench: A Comprehensive Multi-turn Benchmark for Interactive World Model Evaluation](wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati.md)
- [\[ICLR 2027\] Can Video World Models Track Unobserved World States?](can_video_world_models_track_unobserved_world_states.md)
- [\[CVPR 2026\] Captain Safari: A World Engine with Pose-Aligned 3D Memory](../../CVPR2026/video_generation/captain_safari_a_world_engine_with_pose-aligned_3d_memory.md)

</div>

<!-- RELATED:END -->
