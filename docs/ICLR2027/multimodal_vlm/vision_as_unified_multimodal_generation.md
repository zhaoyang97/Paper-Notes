---
title: >-
  [论文解读] Vision as Unified Multimodal Generation
description: >-
  [ICLR 2027][多模态VLM][统一多模态生成] 本文将检测、OCR、分割、深度/法线估计以及多视角 3D 重建与相机位姿估计等异构视觉任务统一映射到统一多模态模型（UMM）原生的文本与图像生成空间中，借助构建的 SN-VC 语料（含 5000 万开源子集 SN-VC-50M）微调 Bagel-7B-MoT 得到单一无专用解码头的 SenseNova-Vision 模型，在四大视觉任务族上全面逼近或超越各领域专用模型，并涌现出跨任务组合的零样本语言定义视觉能力。
tags:
  - "ICLR 2027"
  - "多模态VLM"
  - "统一多模态生成"
  - "通用视觉模型"
  - "视觉指令数据协议"
  - "密集几何预测"
  - "多视角几何"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/multimodal_vlm/vision_as_unified_multimodal_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/multimodal_vlm/vision_as_unified_multimodal_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Vision as Unified Multimodal Generation

**会议**: ICLR 2027  
**arXiv**: [2607.06560](https://arxiv.org/abs/2607.06560)  
**OpenReview**: [https://openreview.net/forum?id=4lMpdQ0xnO](https://openreview.net/forum?id=4lMpdQ0xnO)  
**代码**: [https://github.com/OpenSenseNova/SenseNova-Vision](https://github.com/OpenSenseNova/SenseNova-Vision)  
**领域**: 多模态VLM  
**关键词**: 统一多模态生成, 通用视觉模型, 视觉指令数据协议, 密集几何预测, 多视角几何  
**网页版**: [https://papernotes.org/ICLR2027/multimodal_vlm/vision_as_unified_multimodal_generation/](https://papernotes.org/ICLR2027/multimodal_vlm/vision_as_unified_multimodal_generation/)  

## 一句话总结
本文将检测、OCR、分割、深度/法线估计以及多视角 3D 重建与相机位姿估计等异构视觉任务统一映射到统一多模态模型（UMM）原生的文本与图像生成空间中，借助构建的 SN-VC 语料（含 5000 万开源子集 SN-VC-50M）微调 Bagel-7B-MoT 得到单一无专用解码头的 SenseNova-Vision 模型，在四大视觉任务族上全面逼近或超越各领域专用模型，并涌现出跨任务组合的零样本语言定义视觉能力。

## 研究背景与动机
经典计算机视觉长期依赖针对单一任务族定制的专用系统（如检测器的边框回归头、SAM/Mask2Former 的掩码解码器、Depth Anything 的深度头、VGGT 的多视角几何头）。这类专用架构虽然在各自基准上表现出色，但输出空间（边框、掩码、密集图、3D 点图、相机参数）、损失函数和解码规则高度碎片化，导致视觉监督难以跨任务共享、复用和组合。早期统一接口（如 Pix2Seq、Unified-IO 2、Florence-2）尝试把视觉输出序列化为统一 token，但对像素级密集图和复杂结构输出并不自然；而以 DINOv2、SAM、VGGT 为代表的表示中心基础模型只能在视觉形态相近的任务族内泛化，缺乏统一输出空间与细粒度语言控制能力。

近期生成式基础模型提供了两条互补但各自残缺的路线：基于扩散/图像生成模型的方法（如 Marigold、Lotus-2、DICEPTION、Vision Banana）擅长在原生 RGB 图像空间输出与输入空间对齐的深度、法线或掩码，却难以自然表达类别、OCR 文本、坐标和相机参数等离散符号记录；相反，基于 MLLM 的感知系统（如 LISA、X-SAM、G2VLM、VisionLLM v2）引入了语言指令与推理能力，但在输出密集掩码或几何量时仍不得不外挂任务专用解码头，输出空间依然割裂。核心矛盾在于：视觉任务天然横跨「稀疏符号记录」「像素级密集空间图」和「图文混合输出」三种形态，现有范式要么强行塞进单一模态，要么依赖外挂解码器，始终未在单一原生多模态生成框架下实现统一。

随着原生同时支持文本生成与图像生成的统一多模态模型（UMM，如 Bagel、Chameleon）走向成熟，本文试图将 GPT 在 NLP 中以生成统一任务的范式迁移到整个计算机视觉谱系。**核心 idea：不增加任何任务专用预测头或修改模型结构，而是制定一套可无损解码的视觉数据协议，把四大类异构视觉标注统一转化为 UMM 原生的文本、图像与图文混合指令-响应对，通过混合任务联合微调让单个 UMM 同时掌握经典感知、3D 几何与开放语言组合任务。**

## 方法详解

### 整体框架
SenseNova-Vision 以现成的预训练统一多模态模型 `Bagel-7B-MoT` 为底座，输入是一张或多张图像（支持可选的视觉提示如点、框、涂鸦或掩码）以及一段明确指定任务目标、输出格式与解码约定的自然语言指令；模型不挂载任何任务专用头，直接根据指令在其原生的文本自回归解码器或图像流匹配解码器中生成可解析的文本、标准编码的图像，或先文后图的混合输出，最后通过确定性规则还原为标准评测格式的框、掩码、深度图、法线图、3D 点图或相机外参。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["单图 / 视觉提示 / 多视角图序列<br/>+ 自然语言任务指令"] --> B["四类任务原生多模态编码协议<br/>SN-VC 语料与 SN-VC-50M 伪标签补全"]
    B --> C["高分辨率与多视角适配<br/>SigLIP2 980px + 2009 专用位姿 token"]
    C --> D["混合任务联合微调<br/>原生文本 CE + 图像 Rectified Flow"]
    D -->|结构化理解 / 位姿| E["文本输出与确定性解析<br/>框 / 点 / OCR / 关键点 / 相机外参"]
    D -->|密集几何 / 单目标分割| F["图像输出与确定性解码<br/>深度 / 法线 / 二值掩码 / 3D 点图"]
    D -->|多区域与 GCG 分割| G["图文混合输出<br/>先文本图例后彩色掩码解码"]
```

### 关键设计

**1. 四类任务原生多模态编码协议：让异构视觉标注在文本与图像空间无损往返**

不同视觉任务的输出结构差异极大，强行用单一模态表达会导致严重的信息损失或解码困难。本文设计了一套覆盖四大任务族的统一指令-响应协议（并据此构建了 SenseNova-Vision Corpus，简称 SN-VC），核心原则是「按输出形态对号入座，确保双向可确定性解码」：

- **结构化视觉理解（纯文本输出）**：覆盖目标检测、指代检测、点定位、关键点、OCR、文档版面分析与 GUI 定位。所有空间坐标按图像宽高归一化到 $[0.000, 0.999]$ 并保留三位小数，语义标签与坐标使用轻量级文本标记（如 `<p>`、`<bbox>`、`<point>`、`<kpt>`、`<polygon>`）分隔，直接走原生文本生成空间。
- **密集几何预测（纯图像输出）**：单目深度与表面法线与输入图像严格像素对齐。深度值截取有效范围 $[0.1\text{m}, 80\text{m}]$ 后取逆深度并映射为 0-255 灰度图（以三通道 RGB 形式监督），近亮远暗；法线将有效 $X, Y, Z$ 分量直接映射到 RGB 三通道，生成图像可确定性逆解回度量兼容的几何图。
- **分割（单目标图像 / 多区域图文混合）**：沿用 X-SAM 的任务划分。单目标任务（指代、推理、交互式分割）由文本或视觉提示（点/框/涂鸦/掩码图像）指定目标，直接生成固定前景/背景色的二值掩码图；多区域任务（全景/语义分割与 GCG 接地对话分割）采用「先文后图」的混合输出——文本部分先用 `<color>(R,G,B)</color>` 列出每个类别或实例的颜色图例（GCG 还需先生成区域描述并分配颜色），随后图像通道严格按该图例渲染彩色掩码，兼顾语言推理与像素精度。
- **多视角视觉几何（点图图像 + 位姿序列混合）**：输入有序多视角图像序列，指令指定视角顺序与参考系（默认第一帧）。密集 3D 场景几何表示为对齐到第一视角并中心归一化的每视角稠密 XYZ 点图，坐标直接编码在 RGB 三通道中（无效像素映射到远处天空盒）；相对相机外参则序列化为离散结构文本，实现空间稠密重建与离散几何元数据的自然解耦。

为解决公开数据集标注稀疏、缺失或覆盖面不足的问题，团队构建了 5000 万规模的开源子集 `SN-VC-50M`（结构化理解 18.9M、密集几何 17.3M、多视角几何 12.5M、分割 1.3M 帧）：在结构化理解上借鉴 Rex-Omni 数据引擎补全检测与 OCR；在密集几何上利用 `MoGe-2` 对稀疏 LiDAR 数据（Taskonomy、ScanNet++）及无深度自然图（SA-1B、Objects365、COCO）生成稠密伪标签，并按无效像素比例（伪标签 ≤10%，真实标注 ≤1%）与天空占比（法线 ≤10%）过滤；在多视角几何上利用 `LingBot-Depth` 补全稀疏深度并过滤无效像素超过三分之二的视角。

**2. 高分辨率与多视角适配：保留细粒度语义条件并稳定量化相机位姿**

原版 Bagel 在图像生成分支对 SigLIP2 条件输入的分辨率限制较低，这在需要精细区域定位的分割与密集感知中会造成明显细节损失。本文发现相比 VAE 通路，SigLIP2 能为输入图像提供更强的语义条件约束，因此在理解与图像条件生成两端统一将 SigLIP2 输入分辨率提升至最高 980 像素，显著改善语言引导和区域级像素生成精度。

在多视角几何方面，受限于显存，训练时每个场景随机采样最多 10 个视角。针对相机位姿估计中纯文本小数容易格式漂移、精度不足的问题，本文没有改动词表大小，而是直接复用底座模型词表末尾的 2,009 个预留条目作为位姿专用 token：其中 2,001 个数值 token（`<-1000>` 到 `<1000>`）用于编码量化后的位姿参数，其余 8 个（`<frame>`、`</frame>`、`<quat>`、`</quat>`、`<offset>`、`</offset>`、`<scale>`、`</scale>`）作为结构边界标记。具体地，外参旋转以四元数表示、平移拆解为单位方向向量与标量尺度，四元数与单位方向分量均乘以 1000 映射到整数 token，尺度物理范围限定在 $[0.01\text{m}, 10\text{m}]$ 并规定 `<1>` 对应 1 cm。其余结构化任务仍使用普通文本 token，避免破坏底座语言能力。

**3. 混合任务联合微调：双解码目标交错优化与通用能力保持**

直接在大规模视觉标注上微调 UMM 容易引发通用多模态理解与生图能力的灾难性遗忘。本文从 `Bagel-7B-MoT` 检查点出发，将 SN-VC 视觉任务样本与通用 VQA、文生图（T2I）和图生图（I2I）辅助数据按加权比例混合采样，使每个 mini-batch 内同时包含跨任务类别与跨输出模态的监督信号。

在优化时，文本目标（检测框、OCR、关键点、位姿 token 等）与图像目标（掩码、深度、法线、3D 点图）在同一次反向传播中交错联合更新：文本分支使用标准的自回归下一词预测交叉熵损失（CE），图像分支经 VAE 编码后沿用 Bagel 原生的流匹配（Rectified Flow）目标。参数在跨模态与跨任务间完全共享，不仅省去了所有任务专用头，还促使模型内部对齐文本坐标、视觉提示与像素空间，为推理期涌现「文本坐标引导分割」「自由语言配色掩码」「文字级分割」等未在训练协议中显式出现的组合任务奠定了基础。

### 损失函数 / 训练策略
- **初始化与可训练范围**：从 `Bagel-7B-MoT` 预训练权重出发，冻结 VAE 视觉编码器，微调其余全部主干模块与连接器。
- **损失函数**：文本响应采用标准交叉熵损失（CE）；图像响应在 VAE 潜空间采用 Rectified Flow 损失。
- **优化与超参数**：使用 AdamW 优化器，学习率 $2.5 \times 10^{-5}$，无权重衰减（weight decay = 0）；沿用 Bagel 的序列打包方式，每 rank 打包 32K–36K tokens，单样本最大上下文窗口 32K；文本、ViT、VAE 输入 token 的 dropout 分别设为 0.05、0.1、0.1；总训练 50K 步（含 500 步 warmup），评测采用衰减率 0.995 的 EMA 检查点。

## 实验关键数据

### 主实验
下表汇总了 SenseNova-Vision 在四大核心任务族代表性基准上与各领域领先专用模型及通用基线的对比结果（均取自原文表 1–4）：

| 任务族 | 基准与指标 | SenseNova-Vision (本文) | 领域代表性专用/强基线 | 对比结果 |
|---|---|---|---|---|
| 结构化理解 | COCO-Common (F1@mIoU ↑) | **56.6** | Grounding DINO-Swin-T: 56.6 / Rex-Omni: 52.9 | 持平专用 / +3.7 |
| 结构化理解 | LVIS / Dense200 (F1@mIoU ↑) | **54.8 / 66.8** | LocateAnything: 50.7 / 58.7 | +4.1 / +8.1 |
| 结构化理解 | ICDAR15 OCR (F1@mIoU ↑) | **49.5** | Rex-Omni: 28.1 / LocateAnything: 26.4 | +21.4 |
| 结构化理解 | COCO-Kpt. (F1@mOKS ↑) | **34.6** | Rex-Omni: 32.6 | +2.0 |
| 密集几何 | NYUv2 Depth (abs rel ↓ / $\delta_1$ ↑) | **4.0 / 98.1** | Lotus-2: 4.1 / 97.6 / MoGe-2: 3.5 / 98.0 | 超越生成基线，逼近专用 |
| 密集几何 | DIODE Depth (abs rel ↓ / $\delta_1$ ↑) | **20.6 / 76.4** | Lotus-2: 22.1 / 75.2 / MoGe-2: 23.0 / 82.3 | abs rel 最优 |
| 密集几何 | ScanNet / NYUv2 Normal (mean err ↓) | **12.8 / 14.4** | MoGe-2: 12.8 / 14.7 / Lotus-2: 14.2 / 16.9 | 持平或超越专用 SOTA |
| 分割 | ReasonSeg Val / Test (gIoU ↑) | **63.2 / 60.7** | LENS: 62.1 / 57.2 / X-SAM: 56.6 / 57.8 | +1.1 / +3.5 |
| 分割 | RefCOCO / + / g (cIoU ↑) | 81.3 / 76.0 / 80.3 | X-SAM: 85.1 / 78.0 / 83.8 | 略低于外挂掩码头的 X-SAM |
| 分割 | Interactive Seg Point / Box (mIoU ↑) | 60.9 / **73.9** | X-SAM: 65.4 / 70.0 | Box 提示 +3.9 |
| 多视角几何 | 7Scenes / ETH3D Recon (F1 ↑) | **87.9 / 72.2** | MapAnything: 87.8 / 67.0 / VGGT: 88.4 / 80.9 | 领先通用几何，逼近 VGGT |
| 多视角几何 | Re10K / CO3Dv2 Pose (AUC@30 ↑) | 77.3 / 80.1 | G2VLM: 51.8 / 55.2 / VGGT: 79.3 / 89.2 | 大幅领先 G2VLM，逼近 VGGT |

### 消融实验
原文未提供模块级组件消融表，而是通过与同期两类代表性通用视觉模型（语言理解路线 Youtu-VL 与图像生成路线 Vision Banana）的横向对比，以及与底座模型 Bagel 的通用多模态能力回归评测来验证统一架构的有效性（数据取自原文表 5 与第 5.5 节）：

| 配置 / 对比维度 | 关键指标（SenseNova-Vision vs 对比模型） | 说明 |
|---|---|---|
| vs Youtu-VL（理解路线通用模型） | COCO mAP: **53.7** vs 47.1；Cityscapes mIoU: **71.2** vs 70.4；RefCOCOg cIoU: **80.3** vs 76.5；NYUv2 $\delta_1$: **98.1** vs 90.4 | 在检测、分割与深度四项全面领先，且原生支持多视角几何 |
| vs Vision Banana（生图路线通用模型） | Cityscapes mIoU: **71.2** vs 69.9；RefCOCOg cIoU: **80.3** vs 73.8；NYUv2 Normal err ↓: **14.4** vs 17.8；ScanNet Normal err ↓: **12.8** vs 15.1 | 图像空间分割与法线显著领先（注：Vision Banana 的深度采用绝对深度协议、ReasonSeg 借助了 Gemini，不可直接等价比较） |
| vs Bagel 底座（通用能力保持） | MMVP 多模态理解: 79.0 vs 83.3（-4.3）；GenEval 文生图: **0.85** vs 0.82（+0.03） | 注入大规模视觉感知监督后，文生图不降反升，通用理解仅有轻度回落 |
| vs Bagel 底座（结构化理解提升） | COCO-Com.: **56.6** vs 50.2；Dense200: **66.8** vs 42.4；ICDAR15: **49.5** vs 15.8 | 统一协议微调使底座的密集检测与 OCR 定位能力大幅跃升 |

### 关键发现
- **任务收敛呈明显阶梯规律**：归一化训练曲线（原文图 6）显示，与原图空间严格对齐的深度和法线收敛最快（贴近预训练的图生图先验）；多视角重建次之；相机位姿因涉及跨视角对齐与新引入的 2,009 个专用 token 收敛较慢；普通检测与通用分割居中；指代分割更慢；密集小目标检测（Dense200）最慢，说明需要长序列细粒度视觉-语言对齐的任务是主要优化瓶颈。
- **跨任务监督重组催生零样本能力**：尽管训练集中没有「文本坐标点引导二值掩码」这一任务，但用 `<p><point>[0.xxx, 0.xxx]</point></p>` 替代指代短语后，模型能够准确把检测学到的归一化坐标映射到像素空间并输出对应目标的掩码；同理，组合 OCR 定位与掩码生成可实现未训练过的单词级/字母级场景文本分割，组合检测指令与彩色图例可在 Dense200/VisDrone 上输出近百个密集小目标的实例掩码。
- **密集掩码与 3D 专用先验仍有差距**：在全景分割（PQ 48.8 vs X-SAM 54.7）、常规指代分割以及 ETH3D 多视角重建（F1 72.2 vs VGGT 80.9）上，无专用头的纯生成方案仍落后于带有 SAM/Mask2Former 掩码先验或专用前馈几何架构的模型。

## 亮点与洞察
- **「先文后图」的图文混合生成协议**：多区域与 GCG 分割要求模型先在文本侧生成实例描述与 RGB 调色板图例，再在图像侧按图例渲染彩色掩码。这种设计把「开放语义推理/实例枚举」交给自回归文本，把「精确像素边界」交给流匹配图像生成，避免了纯文本离散化掩码丢细节或纯图像输出无法携带语义标签的死结，可直接迁移到任意「语义规划 + 空间渲染」的多模态任务（如可控布局编辑、图表重绘）。
- **零词表扩容的相机位姿量化复用**：直接征用预训练 UMM 词表末尾的 2,009 个预留 token 来表示 `[-1000, 1000]` 量化数值及 `<frame>/<quat>/<offset>/<scale>` 结构标签，既避免了普通数字分词碎片化导致的数值漂移，又无需改动 embedding 矩阵结构。这一思路适合把任意连续物理量（如机器人末端位姿、6DoF 物体姿态）无缝接入现有 UMM。
- **跨模态表征对齐的涌现证据**：论文最有启发性的观察是「自由语言配色掩码」与「文本坐标引导分割」等探索性测试——联合训练让坐标、颜色、文字和像素掩码在共享参数空间里打通了对应关系，证明 UMM 不只是多个单任务模型的拼接，而是具备组合泛化潜力的视觉基础底座。

## 局限与展望
- **缺少系统性的设计消融实验**：论文虽然给出了详尽的跨基准主结果与横向对比，但未对关键工程选择（如 SigLIP2 980px 分辨率、辅助通用数据配比、2,009 位姿专用 token vs 普通文本数字、MoGe-2/LingBot-Depth 伪标签比例）提供受控消融，难以量化各项设计的独立增益。
- **图文协同一致性仍存脆弱点**：附录探索性实验（图 19–21）坦承，在自由十六进制色值分割、密集实例分割和细粒度 VGD 分割中，生成的掩码颜色常与指令 RGB 存在偏差，或因文本侧漏列/多列实例条目导致掩码漏检或合并（人工修正文本条目后掩码质量显著改善），且对透明/反光表面及视错觉图案的几何预测仍易受外观线索误导。
- **模态与视角规模受限**：目前仅覆盖静态图像与最多 10 视角的多视角场景，尚未扩展到时序视频理解/生成与 4D 动态几何；通用多模态理解（MMVP 从 83.3 降至 79.0）也存在一定权衡。作者提出未来可结合更强的上下文学习（ICL）以示例定义新任务，并将统一多模态生成扩展至视频与物理世界模型。

## 相关工作与启发
- **vs Unified-IO 2 / Florence-2**：它们尝试用统一的离散 token 序列接口整合多视觉任务，但面对像素级密集几何图与精细掩码时序列化规则复杂且易损细节；SenseNova-Vision 改为利用 UMM 原生的双模态生成空间（文本管符号、图像管像素），自然兼容密集预测与多视角点图。
- **vs Vision Banana / DICEPTION / Lotus-2**：这些工作同样借助图像生成模型做密集视觉感知，但统一停留在图像侧，无法原生输出检测框列表、OCR 文本、关键点或相机外参；SenseNova-Vision 补齐了文本与图文混合输出路径，覆盖范围从纯图像密集预测扩展到结构化理解与 3D 位姿。
- **vs X-SAM / LISA / G2VLM**：它们在 MLLM 外挂 SAM 掩码解码器或几何头以保留专用归纳偏置，因此在常规分割或特定几何基准上仍有局部优势，但输出空间割裂、难以跨任务自由组合；SenseNova-Vision 证明去掉所有专用头也能在大多数基准上逼近甚至反超（如 ReasonSeg、Box 交互分割、多视角重建对比 G2VLM），且具备更强的语言定义任务泛化能力。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将结构化理解、密集几何、分割与多视角 3D 几何完整纳入单一无专用头 UMM 的原生文本/图像/混合生成框架，并展示出令人印象深刻的跨任务涌现组合能力。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖四大任务族数十个主流基准并与专用/通用模型全面对比，但缺乏针对分辨率、位姿 token 化及数据配比的受控消融实验。
- 写作质量: ⭐⭐⭐⭐☆ 动机清晰、数据协议与附录细节极其翔实（含全部数据源、模板与失败案例），便于复现。
- 价值: ⭐⭐⭐⭐⭐ 开源了模型与 5000 万规模的 SN-VC-50M 语料，为「以统一多模态生成取代碎片化视觉专用头」提供了扎实可复用的工程与数据基座。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] VisCodex: Unified Multimodal Code Generation via Merging Vision and Coding Models](../../ICLR2026/multimodal_vlm/viscodex_unified_multimodal_code_generation_via_merging_vision_and_coding_models.md)
- [\[ICLR 2027\] Self-correction Optimization for Interleaved Multimodal Generation](self-correction_optimization_for_interleaved_multimodal_generation.md)
- [\[ICCV 2025\] Harmonizing Visual Representations for Unified Multimodal Understanding and Generation](../../ICCV2025/multimodal_vlm/harmonizing_visual_representations_for_unified_multimodal_un.md)
- [\[NeurIPS 2026\] Steering Visual Generation in Unified Multimodal Models with Understanding Supervision](../../NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super.md)
- [\[CVPR 2026\] DuetSVG: Unified Multimodal SVG Generation with Internal Visual Guidance](../../CVPR2026/multimodal_vlm/duetsvg_unified_multimodal_svg_generation_with_internal_visual_guidance.md)

</div>

<!-- RELATED:END -->
