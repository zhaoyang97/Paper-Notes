---
title: >-
  [论文解读] Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection
description: >-
  [ICLR 2027][3D表示与场景理解][场景变化检测] 本文提出 Argos，通过冻结几何基础模型 VGGT-$\Omega$ 并接入共视感知时空比较器，仅从两次无位姿 RGB 图像序列即可前馈联合预测变化掩码与三维场景几何，进一步集成出实时在线 4D 建图系统 Argos-SLAM，在多基准上实现最高 42.01% 的变化 IoU 提升与 27.91% 的 F1 提升。
tags:
  - "ICLR 2027"
  - "3D表示与场景理解"
  - "场景变化检测"
  - "几何基础模型"
  - "4D建图"
  - "共视感知"
  - "在线SLAM"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_understanding/argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_understanding/argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection

**会议**: ICLR 2027  
**arXiv**: [2610.10181](https://arxiv.org/abs/2610.10181)  
**OpenReview**: [https://openreview.net/forum?id=TOJUj2GbtX](https://openreview.net/forum?id=TOJUj2GbtX)  
**领域**: 3D表示与场景理解  
**关键词**: 场景变化检测, 几何基础模型, 4D建图, 共视感知, 在线SLAM  
**网页版**: [https://papernotes.org/ICLR2027/3d_understanding/argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/](https://papernotes.org/ICLR2027/3d_understanding/argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/)  

## 一句话总结
本文提出 Argos，通过冻结几何基础模型 VGGT-$\Omega$ 并接入共视感知时空比较器，仅从两次无位姿 RGB 图像序列即可前馈联合预测变化掩码与三维场景几何，进一步集成出实时在线 4D 建图系统 Argos-SLAM，在多基准上实现最高 42.01% 的变化 IoU 提升与 27.91% 的 F1 提升。

## 研究背景与动机
长期自主运行的机器人必须持续感知并更新环境记忆：一个被移走的工具会让抓取计划失效，新搬来的家具也可能阻断既有路径。然而，场景变化检测（Scene Change Detection, SCD）从静态成对图像走向真实机器人的多视角长视频观测后，依然面临严重的几何歧义与跨域泛化瓶颈。现有学习型方法（如 C-3PO、RobustSCD、TERDNet、VSCDNet）大多在 2D 图像特征空间直接做跨帧对比，一旦遇到大视角偏移、视差变化或严重遮挡，就很容易把视角差异误判为场景变化；而基于显式 3D 重建的零样本管线（如 SceneDiff、O-SCD）虽然具备空间上下文，却依赖耗时的离线 3D 高斯泼溅或 SfM 优化与手工规则，不仅速度慢，在视角稀疏或大幅变动时还频繁配准失败。

这一困境的核心矛盾在于：判断某个区域是否真正发生变化，本质上是一个需要三维共视推理的问题——只有当两次访问确实看到了同一块三维空间、且该处内容不一致时，才能断定物体被移除或新增，而单纯因为遮挡或视野偏移没看到并不能算作变化。与此同时，现有的长轨迹多视角变化检测标注数据极为稀缺，导致按单一基准训练的模型难以迁移到新场景与真实世界。

作者敏锐地发现，以 VGGT-$\Omega$ 为代表的几何基础模型（Geometric Foundation Models, GFMs）在预训练时通过跨视角匹配损失已经内化了极强的隐式三维对应关系：作者对 VGGT-$\Omega$ 中间层注意力的探针分析表明，新增物体在同一次访问的不同视角间会产生清晰尖锐的注意力响应，而在物体缺席的另一次访问中注意力几乎为零，显著优于 DINOv2 和 SAM 等 2D 主干。**核心 idea：冻结预训练几何基础模型 VGGT-$\Omega$，通过注入相机位姿特征与跨访问双向交叉注意力构建共视感知时空比较器，在保留原三维重建能力的同时前馈输出逐帧变化掩码，并结合大规模合成/真实基准 Argos-CD 与 VGGT-SLAM 2.0 实现亚秒级在线变化感知 4D 建图。**

## 方法详解

### 整体框架
Argos 接收两次访问收集的无位姿 RGB 图像集合（长度、轨迹和视角均可任意不同），通过冻结的 VGGT-$\Omega$ 主干联合编码全部图像，并输出每帧的深度图、相机内外参与二值变化掩码。与单向标注不同，Argos 将变化像素标在物体实际出现的那次访问中：新增物体标在第二次访问的对应帧，被移除物体标在第一次访问的对应帧；将预测深度反投影并按变化掩码剔除另一访问的过时几何，即可解耦出任意时刻状态对应的变化感知点云地图 $\mathbb{P}(v)$。在系统层面，Argos-SLAM 将该网络同时复用为子图重建主干与后台变化检测器，实现实时在线 4D 建图。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["两次无位姿 RGB 图像序列<br/>访问 v0 与访问 v1"] --> B["冻结 VGGT-Ω 主干<br/>提取多层图像块特征与相机/深度输出"]
    subgraph C["共视感知时空比较器"]
        direction TB
        C1["相机读取器<br/>注入相机特征赋予共视感知"] --> C2["跨访问交叉注意力<br/>双向比对两次访问特征差异"]
        C2 --> C3["DPT 融合头<br/>多尺度解码二值变化掩码"]
    end
    B --> C1
    C3 --> D["变化感知点云解耦<br/>剔除另一访问过时几何"]
    D --> E["Argos-SLAM 在线建图<br/>检索级联 + 异步更新 4D 地图"]
```

### 关键设计

**1. 相机读取器：为中间层视觉特征注入共视几何线索**

仅靠 VGGT-$\Omega$ 中间层的图像块特征不足以直接区分「物体真被移走」还是「当前相机根本没拍到那里」，因为网络需要显式知道每帧相机的相对观测几何。为此，相机读取器借鉴 DPT 的 readout 思路，从 VGGT-$\Omega$ 第 4、11、17、23 四个中间层抽取特征后，将相机头解码前的归一化相机特征向量广播并按通道拼接到该帧每一个图像块特征上，再通过每层独立的两层 GELU MLP（维度 $4096 \to 1024 \to 2048$）做残差注入：

$$\tilde{x}_{r,q}^{\ell} = x_{r,q}^{\ell} + \mathrm{MLP}_{\ell}\big([c_{r}\,;\,x_{r,q}^{\ell}]\big)$$

其中 $x_{r,q}^{\ell}$ 是第 $r$ 帧在第 $\ell$ 层的第 $q$ 个图像块特征，$c_r$ 是该帧的归一化相机 token。相机与寄存器 token 保持原样直通，只更新图像块特征。这样每个视觉 token 都携带了明确的视角与共视上下文，为后续跨访问比对提供几何锚点；消融实验也证实，单独使用相机读取器会掉点，但与跨访问交叉注意力配合时能带来显著增益。

**2. 跨访问交叉注意力：显式区分会话归属并对称比对内容差异**

VGGT-$\Omega$ 原始主干把两次访问的所有帧混在一起做全局注意力，虽然能建立跨视角几何对应，却没有显式区分哪些帧属于旧访问 $v_0$、哪些属于新访问 $v_1$。Argos 在上述四个特征层上分别引入双向跨访问交叉注意力：将同一访问内所有帧的相机、寄存器和相机增强图像块 token 展平为一条序列，让 $v_0$ 作为查询去检索 $v_1$ 的键值，同时对称地让 $v_1$ 作为查询去检索 $v_0$ 的键值，随后各接一个带前置层归一化的前馈网络。

$$\bar{Z}_{v_{0}}^{\ell} = Z_{v_{0}}^{\ell} + \mathrm{CrossAttn}_{\ell}\big(Z_{v_{0}}^{\ell}, Z_{v_{1}}^{\ell}\big), \qquad \bar{Z}_{v_{1}}^{\ell} = Z_{v_{1}}^{\ell} + \mathrm{CrossAttn}_{\ell}\big(Z_{v_{1}}^{\ell}, Z_{v_{0}}^{\ell}\big)$$

由于场景变化信号在两次访问间本质对称，两个方向共享同一套 16 头注意力与前馈网络权重，且每个特征层独立维护自己的比较块。这种设计迫使每个 token 在相机几何的引导下跨访问寻找对应表面，把「共视区域内的外观/几何缺失」精准转化为可解码的变化信号。

**3. DPT 融合头与变化感知点云解耦：多尺度解码掩码并净化三维地图**

拿到四个层级更新后的图像块特征后，Argos 接入一个结构与 VGGT-$\Omega$ 深度解码器一致的轻量 DPT 融合头（直接用预训练深度头权重热启动，仅重新初始化最终输出层），将多层特征重塑、对齐并融合为逐像素变化概率图，以 0.5 为阈值得到每帧的二值变化掩码。当需要查询某一访问 $v$ 的场景状态时，系统并非粗暴合并两次访问的重建点云，而是把另一访问 $v'$ 中变化概率超过阈值的点集 $\mathbb{P}_{\Delta}^{v'}$ 从联合重建中剔除，从而保留共享静态背景与目标访问的专属几何，消除杯子换碗这类场景下的重影点云。

**4. Argos-CD 大规模基准与 Argos-SLAM 在线建图：打通跨域泛化与机器人实时部署**

针对长轨迹多视角变化数据稀缺的问题，作者构建了包含两条合成数据集（Argos-CD-HSSD 与 Argos-CD-SceneSmith，共 1,113 对序列、782K 标注帧）与真实评测集 Argos-CD-real（19 个复杂室内场景、12,367 帧，含杂乱车间和反向轨迹）的 Argos-CD 基准。合成管线自动完成物理合理的支撑图状态采样、基于覆盖率的视点规划与开路 TSP 独立轨迹生成、以及按物体 ID 直接渲染精确变化掩码，覆盖地点数平均达到 VSCD 和 SceneDiff 的 4 倍、最长视频时长达 2 倍。

面向真实机器人部署，Argos-SLAM 在 VGGT-SLAM 2.0 基础上复用同一个 Argos 网络同时承担子图重建和变化检测：第二次访问按子图增量建图并通过 SALAD 闭环与旧地图对齐；每个新子图触发后台异步变化检测任务，通过「缓存 SALAD 描述子粗匹配 → 8×8 步长网格几何重投影过滤（重叠率 ≥0.5、深度容差 15%）→ 场景质心最近 10 邻域覆盖搜索 → 5 帧时序回退」的四级检索级联筛选最相关历史关键帧，并将单次输入上限控制在 64 帧以内以保证 0.59 秒的亚秒级前向推理；推理得到的逐像素概率按匹配置信度反投影至体素做加权融合，实现无阻塞的在线 4D 地图更新。

### 损失函数 / 训练策略
为缓解变化像素稀疏与静态背景占主导的严重类别不平衡，模型在所有带标注的有效像素上采用正类权重 $w^+=5$ 的加权二元交叉熵损失，未标注帧（如仅单侧标注的 SCD 图像对）直接跳过不参与反传：

$$\mathcal{L} = \frac{1}{\sum_{r}|\Omega_{r}|}\sum_{r}\sum_{u\in\Omega_{r}}\mathrm{BCE}_{w^{+}}\!\big(z_{r}(u),\,M_{r}(u)\big)$$

训练时冻结整个 VGGT-$\Omega$ 主干及相机、深度头，仅训练共视感知时空比较器的三个模块。作者将 3 个成对图像 SCD 数据集（VL-CMU-CD、PSCD、ChangeSim）与 4 个视频 VSCD 数据集（VSCD、SceneDiff、Argos-CD-HSSD、Argos-CD-SceneSmith）通过赤字调度（deficit scheduling）交替喂入，每批次动态采样 2 至 64 帧与 $[0.5, 2.0]$ 长宽比，并配合颜色抖动、全局同步水平翻转以及 0.5 概率的访问顺序随机交换，使共享权重的双向交叉注意力充分均衡学习。全流程使用 AdamW（权重衰减 0.05、峰值学习率 $10^{-5}$、5% 线性预热+余弦退火、bfloat16），在两张 RTX 4090 上训练 50 epoch 耗时约 3 天。

## 实验关键数据

### 主实验
下表汇总了 Argos 在视频变化检测（VSCD）与真实世界泛化基准上的核心对比结果（指标为变化 IoU / F1，单位 %；`†` 表示零样本方法）：

| 数据集 | 评估类型 | 指标 (Change IoU / F1) | 本文 (Ours) | 本文基础版 (Ours-foundation) | 之前 SOTA | 提升 (Ours vs. SOTA) |
|--------|----------|------------------------|-------------|------------------------------|-----------|----------------------|
| Argos-CD-HSSD | 视频 VSCD | IoU / F1 | **78.64 / 62.16** | 75.51 / 60.69 | 42.71 / 41.77 (VSCDNet) | +35.93 / +20.39 |
| Argos-CD-SceneSmith | 视频 VSCD | IoU / F1 | **82.43 / 69.08** | 80.41 / 68.93 | 40.42 / 41.17 (SceneDiff† / VSCDNet) | **+42.01 / +27.91** |
| VSCD (双向标注) | 视频 VSCD | IoU / F1 | **68.69 / 53.14** | 68.52 / **53.33** | 48.21 / 38.70 (SceneDiff†) | +20.48 / +14.63 |
| SceneDiff Dataset | 真实世界泛化 | IoU / F1 | 59.91 / 44.73 (finetune) | **62.54 / 45.98** | 30.31 / 37.58 (SceneDiff†) | +32.23 / +8.40 |
| Argos-CD-real | 真实世界 OOD | IoU / F1 | **50.92 / 41.51** (finetune) | 47.74 / 41.24 | 32.92 / 35.52 (SceneDiff†) | +18.00 / +5.99 |
| PSCD | 成对图像 SCD | IoU / F1 | **62.83 / 69.65** | 58.90 / 66.92 | 55.30 / 65.81 (TERDNet) | +7.53 / +3.84 |
| ChangeSim | 成对图像 SCD | IoU / F1 | **50.03 / 61.73** | 46.33 / 54.97 | 35.07 / 46.24 (TERDNet) | +14.96 / +15.49 |
| VL-CMU-CD | 成对图像 SCD | IoU / F1 | **77.80 / 86.30** | 73.33 / 81.61 | 73.80 / 83.43 (TERDNet) | +4.00 / +2.87 |

在纯合成数据训练的 sim-to-real 评测中，`Ours-synthetic-only` 在 SceneDiff 数据集上达到 39.84% Change IoU，不仅远超在真实数据上微调过的最强学习基线 VSCDNet-finetune（20.70%），也超过了零样本 3D 基线 SceneDiff（30.31%）；在 Argos-CD-real 上同样达到 31.18% Change IoU，远超 RobustSCD-finetune（13.50%）。在在线系统评测（Argos-CD-SceneSmith 90 个状态对）上，Argos-SLAM 取得 68.86% Change IoU 和 83.51% mIoU，相比直接融合两次访问减少 38.2% 的重影点云（房间级场景达 41.9%）。推理速度方面，在单张 RTX 5090 上处理 64 帧仅需 0.59 秒，而 SceneDiff 需 485 秒、O-SCD 需 194 秒。

### 消融实验
下表展示了主干网络与核心组件在视频基准 VSCD（大视角变化）与成对图像基准 PSCD（小视角变化）上的消融结果（所有主干均冻结）：

| 配置（主干 / 交叉注意力 / 相机读取器） | VSCD Change IoU / F1 | PSCD Change IoU / F1 | 说明 |
|----------------------------------------|----------------------|----------------------|------|
| SAM + Full Comparator | 27.89 / 30.64 | 46.08 / 58.59 | 2D 分割主干缺乏跨视角几何对应 |
| DINOv2 + Full Comparator | 50.07 / 41.32 | 55.29 / 65.37 | 2D 自监督主干在小视角 PSCD 尚可，大视角明显落后 |
| $\pi^3$ + Full Comparator | 64.39 / 50.83 | 55.11 / 64.44 | 另一几何基础模型，大视角大幅优于 2D 主干 |
| VGGT-$\Omega$ + DPTHead (w/o CrossAttn & CamReader) | 47.97 / 42.52 | 63.88 / 69.26 | 仅靠预训练几何特征已显著超过 2D 主干 |
| VGGT-$\Omega$ + CrossAttn (w/o CamReader) | 63.51 / 50.01 | 62.11 / 69.08 | 显式跨访问比对带来 +7.49% F1 的最大单项跃升 |
| VGGT-$\Omega$ + CamReader (w/o CrossAttn) | 25.96 / 29.37 | 63.53 / 69.16 | 缺少跨访问交互时，单独注入相机特征反而破坏表征 |
| **VGGT-$\Omega$ + Full Comparator (完整模型)** | **68.69 / 53.14** | **64.56 / 69.89** | 相机特征引导跨访问比对，再增 +3.13% F1 达最优 |

### 关键发现
- **几何先验是跨域与大视角泛化的核心驱动力**：在视角差异巨大的 VSCD 上，两个几何基础模型（$\pi^3$ 与 VGGT-$\Omega$）均大幅领先 SAM 和 DINOv2，说明几何预训练提供的隐式 3D 对应具有普适性，不局限于某一个特定模型；且 VGGT-$\Omega$ 的匹配损失使其跨访问注意力在物体缺席时更干净，因而优于 $\pi^3$。
- **相机读取器与跨访问交叉注意力存在强协同效应**：单独加入相机读取器会让 VSCD 的 F1 从 42.52% 暴跌至 29.37%，但一旦与跨访问交叉注意力组合，又能把 F1 从 50.01% 进一步推高至 53.14%。这验证了作者的核心判断：相机位姿本身不是变化信号，它必须在跨访问比对中充当共视条件才能发挥威力。
- **架构决定上限而非单纯堆数据**：用完全相同的多数据集联合训练策略去训练最接近的基线 VSCDNet（即 `VSCDNet-foundation`），其在 SceneDiff 真实集上的 Change IoU 仅 19.27%，而 `Ours-foundation` 达到 62.54%，证明了 GFM 适配架构的决定性作用。
- **真实部署鲁棒性与光照边界**：在真实机器人和手持设备上，Argos-SLAM 在 5 个场景中有 4 个的关键帧跳过率低于 2%（全楼层实时环路也仅 6.2%），每个子图平均 8.2 秒生成而异步变化检测仅需 6.9 秒，能稳定跟上建图节奏；但在极端过曝（如中午与夜晚对比导致 VGGT-$\Omega$ 配准失败）以及杂乱场景中的微小远处物体上性能会显著退化。

## 亮点与洞察
- **把三维重建主干直接转化为变化检测器**：作者没有把 VGGT-$\Omega$ 当成黑盒先重建点云再做几何差分，而是直接探针并复用其中间层隐式三维特征，在冻结主干的前提下以极少新增参数同时保住了高质量几何重建与亚秒级变化感知，避免了传统 3D 管线慢、脆的通病。
- **将「未观测」与「已移除」解耦的共视比较范式**：通过相机 token 注入与对称跨访问交叉注意力，把共视推理内化到特征比对中，且把变化标注对称地落在物体物理存在的那一侧访问，彻底规避了遮挡与视差引发的大量误报。
- **单网络双角色的在线 4D SLAM 架构**：Argos-SLAM 让同一个前馈模型既做子图几何重建又做跨访问变化检测，辅以四级轻量化检索级联与异步后台线程，把原本需要数百秒离线优化的 3D 变化检测压进了真实机器人的实时闭环。
- **可迁移的设计思路**：这种「冻结几何基础模型 + 相机条件注入 + 跨会话对称交叉注意力」的轻量适配范式，可直接迁移至跨时段三维目标重定位、动态场景编辑检测、长期视觉定位中的瞬态物体剔除等需要跨时空共视比对的任务。

## 局限与展望
- **仅覆盖准静态几何变化，缺乏实例与语义级理解**：论文坦承当前只处理两次访问之间的准静态物体增删，未覆盖单次访问内的实时动态物体；输出仅为二值掩码而非实例级关联，因此无法区分「物体被搬走」与「同一物体被移动到新位置」，也难以直接构建紧凑的动态场景图。
- **训练数据偏向室内刚体物体，对语义与结构变化泛化有限**：由于现有与新建数据集主要包含室内物体的几何增删，模型对开关灯、笔记本亮屏、墙面粉刷等纯外观/语义变化或户外大幅结构变化表现不稳定，且在杂乱环境中难以察觉远处小物体。
- **系统层仍受限于前端 SLAM 漂移与极端光照配准**：在无闭环的长距离开放轨迹（如 Argos-CD-SceneSmith 的 House 场景）或大面积家具重排、昼夜极端光照切换下，VGGT-$\Omega$ 与 VGGT-SLAM 的配准漂移会导致大量关键帧跳过（超过 20% 跳过时 mIoU 从 91.91% 跌至 68.11%），直接拖累变化检测召回率。
- **改进方向**：未来可结合实例分割头与跨访问物体重识别实现移动物体追踪与 4D 场景图更新；在数据层面引入光照变换、语义状态变化与户外场景；在系统层面探索弱依赖全局位姿的无地图局部变化聚合机制。

## 相关工作与启发
- **vs SceneDiff / O-SCD（零样本显式 3D 变化检测）**：它们先用 $\pi^3$ 或 COLMAP + 3DGS 做显式三维重建，再靠手工重投影或新视角渲染比对找变化，虽然零样本能力不错，但 64 帧推理耗时高达 194–485 秒且在稀疏视角或大幅改动下极易配准失败；Argos 直接在冻结 GFM 隐空间前馈比对，不仅速度快近千倍（0.59 秒），在真实基准上 Change IoU 还高出 18%–32%。
- **vs VSCDNet / TERDNet / RobustSCD（学习型 2D/视频变化检测）**：它们依赖 2D 视觉主干（如 DINOv2、SAM 或卷积/Transformer 编码器）做跨帧特征差分，在大视角偏移和遮挡下极易混淆视差与真实变化，且跨域迁移能力弱；Argos 借助 GFM 的隐式三维对应先验，即便只用合成数据训练也能在真实世界大幅超越这些在真实数据上微调过的基线。
- **vs Khronos / SuperMap（传统动态 4D SLAM）**：这类系统主要依靠显式 TSDF 体素几何差分或 3D 物体关联来发现准静态变化，容易受深度噪声和配准误差干扰；Argos-SLAM 将学习型 RGB 变化检测与前馈几何 SLAM 融合，在几何之外引入外观与语义线索，显著提升了变化检测精度与点云净化效果。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将几何基础模型的隐式 3D 对应先验通过共视感知时空比较器转化为前馈变化检测，并与在线 4D SLAM 无缝打通，视角犀利且自然。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 8 个合成/真实、成对/视频基准，包含 sim-to-real、多主干消融、O-SCD 专题对比、光照鲁棒性、鬼影点云量化及真实机器人在线部署验证。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、结构紧凑，从注意力探针直觉到模型设计、数据集构建与系统落地环环相扣，局限性分析诚实深入。
- 价值: ⭐⭐⭐⭐⭐ 提供了面向机器人长期自主运行的亚秒级 4D 变化感知范式与大规模 Argos-CD 基准，对具身智能与空间理解社区具有很高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2027\] CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation](../../AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote.md)
- [\[AAAI 2027\] ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction](../../AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction.md)
- [\[AAAI 2027\] In4Graph: Incremental Global-Temporal 4D Scene Graph Generation for Dynamic Human Environments](../../AAAI2027/3d_understanding/in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human.md)
- [\[ICLR 2027\] S4VY: Segment Anything in Feed-Forward 4D Visual Geometry](s4vy_segment_anything_in_feed-forward_4d_visual_geometry.md)
- [\[ICLR 2027\] Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting](sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting.md)

</div>

<!-- RELATED:END -->
