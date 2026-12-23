---
title: >-
  [论文解读] UniBioTransfer: A Unified Framework for Multiple Biometrics Transfer
description: >-
  [ICLR 2027][图像生成][深度人脸生成] 本文提出首个同时覆盖换脸、动作驱动、换发与换头等多层级生物特征迁移的统一扩散框架 UniBioTransfer，通过基于替换的动态属性破坏数据构造、结构感知专家混合模块 BioMoE 与两阶段自适应秩训练，在单一模型内超越现有统一与单任务 SOTA，并能以不足 20% 数据和 10% 训练代价快速适配眼、鼻、唇及组合属性迁移。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "深度人脸生成"
  - "生物特征迁移"
  - "混合专家模型"
  - "扩散模型"
  - "多任务统一生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# UniBioTransfer: A Unified Framework for Multiple Biometrics Transfer

**会议**: ICLR 2027  
**arXiv**: [2603.19637](https://arxiv.org/abs/2603.19637)  
**OpenReview**: [https://openreview.net/forum?id=CSvwscsOjR](https://openreview.net/forum?id=CSvwscsOjR)  
**论文**: [Project Page](https://scy639.github.io/UniBioTransfer.github.io/)  
**领域**: 图像生成  
**关键词**: 深度人脸生成, 生物特征迁移, 混合专家模型, 扩散模型, 多任务统一生成  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer/](https://papernotes.org/ICLR2027/image_generation/unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer/)  

## 一句话总结
本文提出首个同时覆盖换脸、动作驱动、换发与换头等多层级生物特征迁移的统一扩散框架 UniBioTransfer，通过基于替换的动态属性破坏数据构造、结构感知专家混合模块 BioMoE 与两阶段自适应秩训练，在单一模型内超越现有统一与单任务 SOTA，并能以不足 20% 数据和 10% 训练代价快速适配眼、鼻、唇及组合属性迁移。

## 研究背景与动机
深度人脸生成（DeepFace generation）旨在将参考图像头部区域的生物特征迁移到目标图像，涵盖高层的整头替换、中层的换脸/动作驱动（face reenactment）/换发，以及低层的五官与配饰替换。当前研究几乎清一色采用单任务专用模型（如 CanonSwap 做换脸、StableHair/HairFusion 做换发、HunyuanPortrait 做动作驱动、GHOST2.0 做换头），而少数多任务框架如 REFace 仍需按任务重新训练。即便 Face-Adapter 和 RigFace 尝试统一换脸与动作驱动，也因重度依赖 3DMM 先验而无法处理发型、整头等超越脸部边界的大幅几何形变。

真正把这些异构任务装进同一个模型，面临数据与优化两个层面的根本矛盾。在数据层面，深度人脸迁移缺乏跨身份成对真值，只能依靠同身份自重建训练；对脸部身份等位置相对固定的属性，遮罩目标区域即可迫使模型从参考图提取信息，但对发型、整头等空间动态属性，遮罩轮廓本身就会泄露真值形状，导致模型偷懒退化为框内补全（inpainting）而非真正的几何迁移。在模型层面，不同任务的优化目标与关注区域截然相反——换脸强调面部中心的身份一致性，动作驱动聚焦姿态与表情，换发与换头则要求边界处的大尺度结构重组——直接共享全部参数会引发严重的梯度冲突，顾此失彼。

作者注意到，这些任务虽然关注点不同，底层都共享“从参考图提取头部属性并与目标图融合”的范式，且通用图像编辑模型（如 Qwen-Image-Edit）虽做不好多图参考迁移，却足以在单图编辑模式下制造多样化的几何扰动。**核心 idea：用“基于替换的动态属性破坏”彻底抹去目标图中的真值轮廓以构造无泄露的统一训练对，再在预训练扩散模型的 FFN 中引入带人脸关键点结构感知路由的三专家 BioMoE，并通过“任务隔离预训练 + 基于残差 SVD 能量分配 LoRA 秩的联合微调”在单一模型内化解多任务冲突。**

## 方法详解

### 整体框架
UniBioTransfer 将所有生物特征迁移任务统一表述为：从参考图 $I_{\text{ref}}$ 提取属性集合 $X$，与目标图 $I_{\text{tgt}}$ 中保留的属性集合 $Y$ 融合，生成 $I_{\text{out}} = X_{\text{ref}} \cup Y_{\text{tgt}}$。骨干网络基于 Stable Diffusion v1.5，输入端先用语义分割掩码过滤两图中的无关区域，再分别用 CLIP 与 ArcFace 提取参考图语义和身份特征，通过任务专属 MLP 投影为交叉注意力条件；同时将目标与参考的 MediaPipe 3D 关键点按规则混合后投影为 2D 关键点以引导运动（动作驱动取参考图姿态表情，其余任务取目标图）。掩码后的目标图经 VAE 编码后与噪声拼接送入主 UNet，掩码后的参考图仅经过前半段 Reference-UNet（refNet）以节省开销，其 token 通过交叉注意力注入主 UNet，最终经迭代去噪与 VAE 解码输出 512×512 结果。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["真值图像与双图输入<br/>目标图 + 参考图"] --> B["统一属性破坏与筛选<br/>静态遮罩/增强 + 动态替换破坏"]
    B --> C["多路特征提取与条件构建<br/>CLIP/ArcFace + 混合关键点 + 半程 refNet"]
    C --> D["结构感知 BioMoE 主 UNet<br/>全局 FFN + 路由轻量专家 + 任务 LoRA 专家"]
    D --> E["两阶段自适应秩训练<br/>任务隔离预训练 → SVD 残差定秩联合微调"]
    E --> F["VAE 解码输出 512×512<br/>支持低层与组合任务快速适配"]
```

### 关键设计

**1. 统一属性破坏与筛选：用替换式破坏杜绝动态属性的形状泄露**

传统自重建范式在换发、换头等任务上失效，根源在于遮罩边界直接暴露了真值发型的轮廓。作者将全部生物特征划分为两类，并分别施加对应破坏以从单张真值图 $I_{\text{gt}}$ 构造训练对 $(I'_{\text{tgt}}, I'_{\text{ref}})$：对空间位置和形状基本不变的相对静态属性，结构化部分（脸、眼、唇、鼻）采用常规遮罩去除纹理颜色，非结构化部分（肤色）则通过光照等数据增强引入变化；而对形状本身就是迁移核心的空间动态属性（发型、眼镜、帽子、整头），则提出基于替换的破坏策略（Swapping-Based Corruption）。

具体来说，对动态属性不再简单涂黑，而是调用现成生成模型（通用单图指令编辑模型 Qwen-Image-Edit，或在换发/换头上为效率采用 StableHair）把真值图中的对应区域替换成任意新形状和颜色，从而彻底消除目标图中的原轮廓线索，迫使网络必须从参考图中学习真正的几何迁移。由于破坏阶段只需要“造出多样化的新形状”，无需精确参考迁移，作者再通过背景 SSIM、人脸 ID 相似度、姿态与表情 L2 距离的百分位阈值过滤掉非目标区受损的样本（例如换发保留各指标前 80% 与背景 SSIM 前 50% 的交集）。这一机制甚至具备“自进化”能力：用弱模型生成的数据训出更强的初版模型后，再用初版模型重新构造更干净的训练对，能进一步拉高背景保真度。

**2. 结构感知 BioMoE：兼容稠密扩散骨干的三专家混合与空间路由**

在稠密预训练扩散模型上直接全参数共享会导致换脸与动作驱动等任务互相拉扯，而套用全路由 MoE 或为每个任务复制完整 FFN 又会带来不可接受的显存和重训代价。BioMoE 在主 UNet 的每个 FFN 层保留原有预训练 FFN 作为全局共享专家 $f_{\mathrm{gl}}$，负责承载所有任务共通的“提取-融合”基础能力；同时并行挂载两类轻量模块——一组跨任务共享的 $E=8$ 个窄通道路由专家 $f_{\mathrm{rt}}^{(i)}$（隐藏层宽度缩减为原 FFN 的 $1/16$），以及每个任务专属的低秩适配（LoRA）专家 $f_{\mathrm{sp}}^{(j)}$。此外，作者还将自注意力的 Q/K/V/O 投影设为任务专属，在进入 BioMoE 前预先区分特征空间。单个 token 特征 $x$ 在任务 $j$ 下的前向计算为：

$$f(x) = f_{\mathrm{gl}}(x) + \sum_{i=1}^{E} \mathcal{G}^{(j)}_{i}(x) \cdot f_{\mathrm{rt}}^{(i)}(x) + f_{\mathrm{sp}}^{(j)}(x)$$

与仅依赖 token 内容特征的常规黑盒路由器不同，作者设计了结构感知路由（Structure-Aware Routing）。路由器 $R^{(j)}$ 是一个单层 MLP，其输入同时拼接当前 token 特征 $x$、全局池化特征 $\operatorname{pool}(X)$ 以及该 token 相对 $M$ 个面部关键点的二维偏移向量 $\mathcal{S}(x) = \operatorname{concat}(u_1 - u_x, v_1 - v_x, \dots, u_M - u_x, v_M - v_x)$，训练时叠加高斯噪声 $\epsilon$ 鼓励探索并取 $\operatorname{top}_K$ 权重激活路由专家。显式注入空间几何坐标后，不同路由专家能自然分化出解剖学分工（例如特定层专家专门负责额头或颈部过渡融合），让身份密集的面部中心与几何多变的边缘区域各得其所。

**3. 两阶段自适应秩训练：隔离预训练与基于残差 SVD 能量的容量分配**

如果从零开始联合训练整个 BioMoE，占据绝大多数参数的全局专家会立刻陷入剧烈的梯度冲突，且不同任务、不同网络层对任务专属 LoRA 专家的容量需求差异很大。为此，作者设计了两阶段训练策略。第一阶段（Task-Specific Pre-training）关闭路由专家，对 $N=4$ 个主任务隔离梯度分别训练各自的标准 FFN（100K 步），既让每个任务快速到达高质量解，又沉淀出反映长期任务需求的权重分布 $\{W_j\}_{j=1}^N$。

进入第二阶段（Task-Unified Fine-tuning）前，全局专家由各任务第一阶段 FFN 权重求平均初始化 $W_{\mathrm{gl}} = \frac{1}{N}\sum_{j=1}^N W_j$，而每个任务的专属专家则通过拟合残差矩阵 $(W_j - W_{\mathrm{gl}})$ 来初始化。与依赖短期噪声梯度的贪心自适应秩方法不同，作者提出基于结果的自适应 LoRA 秩分配（Result-Based Adaptive LoRA Rank Allocation）：对每个残差矩阵做奇异值分解，按统一能量阈值 $\tau=0.2$ 选取最小的秩 $r_j$ 使得前 $r_j$ 个奇异值的平方和占总能量达到 20%，并用该秩近似初始化 LoRA 权重。这样能自动把高容量分配给与其他任务分歧最大的模块（例如主 UNet 中间块首层中，动作驱动分得秩 112，而换脸/换发/换头均低于 50）。随后引入随机初始化的路由专家与路由器，四任务同步联合微调 120K 步。适配新低层任务时直接拷贝父任务的专属参数微调即可，组合任务则继承两个父任务专家并新增一个路由器动态权衡。

### 损失函数 / 训练策略
训练目标由潜在空间标准 DDPM 噪声预测损失与图像空间增强损失组成：

$$\mathcal{L} = \mathcal{L}_{\text{diff}} + \lambda_{\text{perceptual}}\mathcal{L}_{\text{perceptual}}(I_{\text{gt}}, \hat{I}) + \lambda_{\text{id}}\mathcal{L}_{\text{id}}(I_{\text{gt}}, \hat{I})$$

其中重建图像 $\hat{I}$ 通过 4 步 DDIM 采样反传得到。由于 4 步 DDIM 显存与计算开销显著更高，训练分为两个子阶段：绝大部分步数仅开启 $\mathcal{L}_{\text{diff}}$（$\lambda_{\text{perceptual}}=\lambda_{\text{id}}=0$）以快速收敛结构与基础迁移，最后几个 epoch 再打开感知与身份损失精修纹理与 ID 保真度。全模型在 4 张 NVIDIA A40 上训练约 8.5 天（每卡负责 1 个任务，batch size=1）。

## 实验关键数据
评测在遵循 REFace 协议的 987 对 FFHQ 图像上进行（剔除预处理检测器完全失效的 13 对），同时在 AffectNet（夸张表情）、EFHQ（极端姿态）和 ROF（遮挡）各 333 对样本上测试复杂场景鲁棒性。

### 主实验
下表汇总中高层四大核心任务上与统一模型、多任务模型及各领域单任务 SOTA 的对比（表中 UniBioTransfer 为单次训练得到的同一模型）：

| 方法 | 类别 | 换脸 ID sim ↑ | 换脸 pose ↓ | 换发 CLIP ↓ | 换发 non-hair SSIM ↑ | 动作驱动 ID sim ↑ | 动作驱动 pose ↓ | 换头 CLIP ↓ | 换头 ID sim ↑ | 换头 pose ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| REFace (WACV 25) | 多任务(需重训) | 0.631 | 3.75 | - | - | - | - | 0.639 | 0.540 | 5.43 |
| Face-Adapter (ECCV 24) | 统一模型 | 0.519 | 4.91 | - | - | 0.503 | **6.89** | - | - | - |
| RigFace (arXiv 25) | 统一模型 | 0.357 | 5.46 | - | - | 0.413 | 9.33 | - | - | - |
| CanonSwap (ICCV 25) | 单任务(换脸) | 0.551 | **2.92** | - | - | - | - | - | - | - |
| Stable-Hair (AAAI 25) | 单任务(换发) | - | - | 0.468 | 0.87 | - | - | - | - | - |
| HairFusion (AAAI 25) | 单任务(换发) | - | - | 0.478 | 0.80 | - | - | - | - | - |
| HunyuanPortrait (CVPR 25) | 单任务(动作) | - | - | - | - | 0.580 | 9.22 | - | - | - |
| GHOST2.0 (arXiv 25) | 单任务(换头) | - | - | - | - | - | - | 0.618 | 0.461 | 5.78 |
| **UniBioTransfer (本文)** | **统一模型** | **0.637** | 3.63 | **0.421** | **0.91** | **0.602** | 7.09 | **0.460** | **0.545** | **5.28** |

在低层局部五官迁移（以不足 20% 数据、10% 训练开销从统一模型微调）上，本文同样全面超越专用方法 FuseAnyPart 以及从基座单独训练 2 倍步数的变体：

| 方法 | 眼部 CLIP L2 ↓ | 眼部 expr L2 ↓ | 眼部 SSIM ↑ | 鼻部 CLIP L2 ↓ | 鼻部 expr L2 ↓ | 鼻部 SSIM ↑ | 唇部 CLIP L2 ↓ | 唇部 expr L2 ↓ | 唇部 SSIM ↑ |
|---|---|---|---|---|---|---|---|---|---|
| FuseAnyPart (NeurIPS 24) | 0.449 | 0.798 | 0.898 | 0.332 | 0.802 | 0.898 | **0.372** | 0.794 | 0.902 |
| Ours (w/o Uni., 2×训练成本) | 0.471 | 0.697 | 0.889 | 0.337 | 0.672 | 0.859 | 0.384 | 1.009 | 0.867 |
| **Ours (统一预训练微调)** | **0.427** | **0.599** | **0.927** | **0.327** | **0.532** | **0.937** | 0.378 | **0.579** | **0.937** |

### 消融实验
下表汇总模型结构、训练策略与数据破坏机制的关键消融结果（四任务分别报告最具代表性的指标：换脸 ID sim ↑、换发 CLIP dist ↓、动作驱动 pose dist ↓、换头 CLIP dist ↓）：

| 配置 | 换脸 ID sim ↑ | 换发 CLIP ↓ | 动作驱动 pose ↓ | 换头 CLIP ↓ | 说明 |
|---|---|---|---|---|---|
| **完整模型 (Ours)** | **0.637** | **0.421** | **7.09** | **0.460** | 完整 BioMoE + 两阶段训练 + 替换破坏 |
| w/o BioMoE (朴素参数共享) | 0.478 | 0.474 | 9.74 | 0.574 | 跨任务梯度冲突严重，四任务全面大幅崩塌 |
| w/o BioMoE (四单任务独立模型) | 0.622 | 0.428 | 7.14 | 0.465 | 完整统一模型反而小幅反超各自独立模型 |
| w/o Structure-Aware Routing | 0.634 | 0.423 | 7.13 | 0.469 | 仅用 token 特征路由，换头与动作均有退化 |
| w/o Two-Stage Training | 0.507 | 0.443 | 8.33 | 0.491 | 单阶段联合训练导致换脸 ID 暴跌 0.130 |
| w/o Result-based Rank (梯度定秩) | 0.634 | 0.433 | 7.35 | 0.464 | 动作驱动与换发退化明显 |
| Uniform Rank (均匀分配秩) | 0.636 | 0.419 | 10.13 | 0.460 | 动作驱动 pose dist 从 7.09 恶化至 10.13 |
| w/o Swapping-Based Corruption | - | 0.492 | - | 0.555 | 退回简单遮罩后，换发/换头 CLIP 距离显著恶化 |

### 关键发现
- **BioMoE 与两阶段训练缺一不可**：去掉 BioMoE 改为朴素参数共享，换脸 ID sim 从 0.637 骤降至 0.478、动作驱动 pose dist 从 7.09 恶化到 9.74；而即便保留 BioMoE 但改为单阶段从头联合训练，换脸 ID sim 仍跌至 0.507，说明第一阶段隔离预训练得到的共识初始化对稳定全局专家至关重要。
- **自适应秩分配精准保护“异类”任务**：均匀分配 LoRA 秩时，换脸、换发、换头几乎不受影响，但动作驱动的 pose dist 飙升至 10.13。原因是前三者本质都是迁移参考图外观，而动作驱动是迁移运动、保留目标外观，其权重与全局均值偏离最大；SVD 能量定秩自动为其分配更高秩（如中间块首层 112 vs 其余任务 <50），从根源上解决了容量不足。
- **数据构造的自进化效应**：仅用 StableHair 合成并过滤的数据，本文初版模型在换发上就把 non-hair SSIM 从 StableHair 的 0.87 提升到 0.91；再用初版模型重新合成数据训练进化版，non-hair SSIM 进一步升至 0.94（CLIP dist 降至 0.419），验证了“弱生成器 + 严格过滤 → 强模型”的正反馈闭环。
- **复杂场景与效率表现**：在极端姿态（EFHQ）、夸张表情（AffectNet）和遮挡（ROF）下，UniBioTransfer 总体仍优于 REFace、CanonSwap、HunyuanPortrait 和 GHOST2.0；推理峰值显存 14.5 GB、单图耗时 15 秒，处于同类统一模型（Face-Adapter 6.8 GB / 3s，RigFace 21.9 GB / 18s）的合理区间，远快于 HunyuanPortrait（103s）和需测试时优化的 StyleGAN 方案 Barbershop（≥4 分钟）。

## 亮点与洞察
- **“降格使用”弱生成模型实现数据自举**：通用编辑模型 Qwen-Image-Edit 做不好多图参考迁移（换脸 ID 仅 0.442、动作 pose dist 高达 17.13），但作者反其道而行之，只用它擅长的单图指令编辑来做目标图动态属性破坏，再用可计算的保真度指标过滤噪声。这种“把多图精控难题拆成单图多样性扰动 + 自动筛选”的思路，极易迁移到虚拟试衣、物体替换等同样缺乏成对真值的图像编辑任务。
- **面向稠密预训练扩散模型的轻量 MoE 改造**：与从零训练稀疏 MoE 或全量复制 FFN 不同，BioMoE 用“1 个共享全量 FFN + 8 个 1/16 宽度路由专家 + 任务级残差 LoRA”兼顾了预训练知识复用、显存可控与任务解耦；路由器拼接关键点相对坐标的设计也很巧妙，把人脸先验以极低成本编码进专家路由，其他具有清晰空间结构先验的生成任务（如人体姿态驱动、手部生成）可直接复用。
- **SVD 残差能量定秩的直觉与实用性**：相比训练过程中追逐噪声梯度的动态剪枝，先隔离训出各任务权重再对残差 $(W_j - W_{\mathrm{gl}})$ 做 SVD 能量截断，既一次性决定了每个任务在每一层的真实偏离程度，又顺带提供了高质量的 LoRA 初始化，在多任务 LoRA 合并与持续学习中很有参考价值。

## 局限与展望
- **骨干模型与人种泛化局限（作者承认）**：受限于算力，本文仅在较早的 Stable Diffusion v1.5 上验证，尚未迁移至 FLUX 等新一代 DiT 扩散架构；此外受训练数据分布影响，模型在亚洲人脸等特定族群上的生成质量有时不够理想。
- **两阶段训练成本与推理开销**：虽然统一了四项任务，但第一阶段仍需为每个主任务分别训练 100K 步隔离 FFN，加上第二阶段 120K 步，总训练耗时达 4×A40 约 8.5 天；推理时单图仍需 15 秒，相比 CanonSwap/GHOST2.0（<1 秒）距离实时交互仍有差距，后续可结合一致性蒸馏或少步采样加速。
- **外部依赖与视频时序一致性**：前处理仍依赖 SegNeXt-FaceParser 和 MediaPipe 关键点，在严重遮挡或非真实风格图像下存在上游失效风险；同时当前框架面向单帧静态图像，扩展到长视频身份与发型时序一致迁移仍是待探索方向。

## 相关工作与启发
- **vs REFace (WACV 25)**：两者都基于 SD v1.5 并采用自重建范式，但 REFace 靠遮罩洗牌且不同任务需要重新训练，无法处理发型等大幅形状变化；本文通过替换式破坏和 BioMoE 在单次训练内同时覆盖四大任务，换头 CLIP dist 从 0.639 大幅降至 0.460。
- **vs Face-Adapter (ECCV 24) / RigFace (arXiv 25)**：这两类统一方法只覆盖换脸与动作驱动，且因依赖 3DMM 先验难以突破脸部轮廓做换发或整头迁移；本文用混合关键点与动态属性破坏摆脱了 3DMM 几何束缚，在换脸 ID sim（0.637 vs 0.519/0.357）与动作驱动 ID sim（0.602 vs 0.503/0.413）上也明显领先，仅动作驱动 pose dist 略逊于 Face-Adapter（7.09 vs 6.89）。
- **vs StableHair / HairFusion (AAAI 25)**：这类专用换发模型依赖易出错的光头转换器或激进遮罩，容易引起背景畸变；本文甚至把 StableHair 当作数据破坏工具，配合过滤机制在单模型内把换发 CLIP dist 压低到 0.421、non-hair SSIM 提升到 0.91（自进化后 0.94）。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将单图编辑模型降格用作动态属性破坏器，以及结合关键点空间路由与残差 SVD 定秩的 BioMoE 设计都很切中要害。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖高/中/低层及组合任务、三类复杂场景鲁棒性、效率对比、自进化验证与详尽消融，论证扎实。
- 写作质量: ⭐⭐⭐⭐☆ 问题拆解清晰、数据与方法两条主线呼应紧密，附录对算法与过滤阈值交代透明（仅正文中部分表格引用编号偶有笔误）。
- 价值: ⭐⭐⭐⭐☆ 首次打通含大幅形变的多层级人脸生物特征统一生成，其数据自举与轻量 MoE 改造思路对通用多任务扩散编辑具备很强借鉴意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] A Unified Reasoning Framework for World Knowledge-Aligned Image Generation and Editing](a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e.md)
- [\[ICML 2026\] A Unified Framework for Diffusion Model Unlearning with f-Divergence](../../ICML2026/image_generation/a_unified_framework_for_diffusion_model_unlearning_with_f-divergence.md)
- [\[CVPR 2025\] SVFR: A Unified Framework for Generalized Video Face Restoration](../../CVPR2025/image_generation/svfr_a_unified_framework_for_generalized_video_face_restoration.md)
- [\[ACL 2025\] A Unified Agentic Framework for Evaluating Conditional Image Generation](../../ACL2025/image_generation/a_unified_agentic_framework_for_evaluating_conditional_image_generation.md)
- [\[ICCV 2025\] A Unified Framework for Motion Reasoning and Generation in Human Interaction](../../ICCV2025/image_generation/a_unified_framework_for_motion_reasoning_and_generation_in_human_interaction.md)

</div>

<!-- RELATED:END -->
