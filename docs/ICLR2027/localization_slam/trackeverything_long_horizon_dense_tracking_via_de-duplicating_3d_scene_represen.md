---
title: >-
  [论文解读] TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations
description: >-
  [ICLR 2027][几何匹配与定位][3D 点追踪] TrackEverything 将视频表示为世界坐标系下持续演化的去重 3D 场景轨迹，通过滑窗边界体素去重、端点优先于轨迹的动静解耦以及 3D WAFT 特征采样，首次在单卡 40 GB 显存内实现了 1000+ 帧长视频的全帧全点 3D 稠密追踪，在 TAPVid-3D 短片段上领先所有开源全帧稠密方法超 20% APD-P，并在长视频上与稀疏 SOTA 持平。
tags:
  - "ICLR 2027"
  - "几何匹配与定位"
  - "3D 点追踪"
  - "稠密长程追踪"
  - "体素去重"
  - "3D WAFT"
  - "动态场景表示"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/localization_slam/trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/localization_slam/trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations

**会议**: ICLR 2027  
**arXiv**: [2609.30222](https://arxiv.org/abs/2609.30222)  
**OpenReview**: [https://openreview.net/forum?id=DmqCKGPSvS](https://openreview.net/forum?id=DmqCKGPSvS)  
**论文**: [Project Page](https://trackeverything.github.io/)  
**领域**: 几何匹配与定位  
**关键词**: 3D 点追踪, 稠密长程追踪, 体素去重, 3D WAFT, 动态场景表示  
**网页版**: [https://papernotes.org/ICLR2027/localization_slam/trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/](https://papernotes.org/ICLR2027/localization_slam/trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/)  

## 一句话总结
TrackEverything 将视频表示为世界坐标系下持续演化的去重 3D 场景轨迹，通过滑窗边界体素去重、端点优先于轨迹的动静解耦以及 3D WAFT 特征采样，首次在单卡 40 GB 显存内实现了 1000+ 帧长视频的全帧全点 3D 稠密追踪，在 TAPVid-3D 短片段上领先所有开源全帧稠密方法超 20% APD-P，并在长视频上与稀疏 SOTA 持平。

## 研究背景与动机
现有视频点追踪模型长期受困于“时长”与“密度”之间的二元权衡。稀疏点追踪方法（如 CoTracker3、TAPIP-3D、SpatialTracker-v2）借助滑窗与循环细化能够处理较长视频，但只能追踪少量用户指定的查询点，场景中的其余表面完全未被建模；而稠密追踪方法在像素空间逐帧编码，每来一帧就重复引入整张网格的视觉 token，导致计算与显存随视频帧数线性甚至超线性膨胀。受限于此，现有稠密方法被迫做出两类妥协：要么像 AllTracker、DeltaV2、Any4D 那样只追踪首帧可见的点，对后续新露出或解除遮挡的物体视而不见；要么像 VDPM、TraceAnything、D4RT 那样虽能全帧稠密追踪，却被锁死在 48–64 帧的短片段内，超过百帧即显存溢出。

这种僵局背后的根本矛盾在于，逐帧 2D 表示忽略了视频本质上是同一底层 3D 物理世界在不同时刻的相机投影流。无论相机在房间里停留多少帧，重复观测到的桌面、墙面仍是同一个物理表面；若按像素逐帧存储（例如 $512 \times 512$ 分辨率、200 帧视频约对应 $10^{10}$ 量级的预测），绝大多数算力都在重复追踪已经见过的静态几何。理想的全帧稠密追踪系统，其表示规模应当随场景中**新出现的独特物理几何**增长，而不是随视频帧数无休止膨胀。

本文从“场景中心而非帧中心”的视角切入，将追踪状态直接维护在世界坐标系下的持久化 3D 点云轨迹中。**核心 idea：在滑动窗口内先通过 3D WAFT 迭代预测所有点的窗尾端点并区分动静，仅对动态点解码窗内稠密轨迹，再在窗口边界按预测的 3D 位置做跨帧体素化去重合并重合表面，使稠密追踪的显存与计算复杂度与视频时长解耦。**

## 方法详解

### 整体框架
TrackEverything 接收一段 RGB 视频以及世界坐标系下的逐帧 3D 点图（来自深度传感器或 VGGT-$\Omega$、Pi3 等前馈几何估计模型），按长度 $L=16$ 帧的非重叠滑动窗口顺序处理，输出场景中所有独特表面点的 3D 轨迹、可见性以及动静标签（同时也兼容用户指定的亚像素稀疏查询点）。在每个窗口内，先用冻结的 DINOv3-small 骨干加可训练的 ViT Adapter 提取 2D 特征并反投影到首帧相机 `cam0` 锚定的归一化世界坐标系中，经逐帧体素化构建时空特征云；随后通过循环迭代的端点细化器与轨迹细化器完成窗内追踪，并在窗口边界执行跨帧体素去重，将压缩后的持久 3D 轨迹作为记忆传入下一窗口。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["RGB 视频 + 世界坐标点图<br/>(传感器或 VGGT-Ω)"] --> B["窗内 3D 特征编码<br/>DINOv3-small + ViT Adapter + 逐帧体素化"]
    B --> C["3D WAFT 特征采样<br/>投影采样源/目标 2D 特征"]
    C --> D["端点细化器<br/>迭代预测窗尾 3D 位移 + 可见性 + 动静分类"]
    D -->|动态点| E["轨迹细化器<br/>匀速插值 + 轨内时序自注意力 + 场景交叉注意力"]
    D -->|静态点保持静止| F["跨窗体素去重<br/>按窗尾 3D 坐标均值池化合并重合轨迹"]
    E --> F
    F -->|作为持久 3D 记忆传入下一窗口| C
    F --> G["全长稠密 3D 轨迹<br/>逆体素化还原每像素轨迹"]
```

### 关键设计

**1. 3D WAFT 特征采样：用投影双线性采样替代高显存 4D 相关体**

传统追踪器（如 RAFT、CoTracker、SpatialTracker）依赖在查询点与稠密特征图之间构建 4D 相关体来寻找对应关系，当查询点扩展到全帧稠密点云时，相关体的显存与计算开销瞬间失控。TrackEverything 将 2D 光流中的 Warp-Aligned Feature Transform（WAFT）推广至 3D 点云：在每次迭代开始前，把每个 3D 点当前的估计目标坐标通过相机内外参投影回目标帧的 2D 特征图，双线性采样得到目标特征，再将其与该点在出生帧采样保存的源特征、以及点自身的隐状态特征直接拼接后送入自注意力层。

源特征与目标特征的拼接天然构成隐式模板匹配信号：静态点在零速度初始化下经相机投影就能落到真实位置附近，源与目标特征高度一致，模型无需大幅修正；动态点或误差较大的点在初始投影后会落到背景或邻近区域，引发明显的特征失配，从而驱动 Transformer 逐步将 3D 位置拉向真实表面。当点因剧烈视角运动投影到画面外时，坐标会被截断在 $[-2W, 2W] \times [-2H, 2H]$ 扩展画布并采用边界复制填充采样，由此产生的特征失配也能直接辅助可见性头判断遮挡或出画。

**2. 端点细化器与动静解耦的轨迹细化器：把稠密时序解码集中在运动表面**

真实世界视频中绝大部分 3D 表面在世界坐标系下是静止的；同时，滑窗向前推进时并不需要所有点的逐帧轨迹，只需要知道每个点在窗口最后一帧的落点以便跨窗交接。基于这一观察，TrackEverything 将窗内追踪拆为前后两级循环模块（共迭代 $K$ 次）：第一级的端点细化器面向全部活跃点，将出生位置、当前估计目标位置、出生帧号与目标帧号的四路正弦位置编码加到点特征上，经全局多头自注意力与 MLP 解码出目标时刻的 3D 坐标残差、可见性以及二值动静分类。训练时中间窗口目标帧固定为窗尾 $L-1$，末尾窗口则随机采样目标帧以学习任意时刻的位移预测。

第二级的轨迹细化器仅对被判为动态的点运行，静态点直接保持世界坐标不变，从而避免对海量静态背景做无效的 $L$ 帧解码。每个动态点先按起点与预测终点做匀速线性插值初始化整段窗内轨迹，再在每个时间步拼接点隐状态、源特征与对应投影位置的 2D 采样特征，并附加一个 `[cls]` 摘要 token。解码器交替执行“单条轨迹内的时间自注意力”和“`[cls]` token 对全场景特征云的交叉注意力”，轨迹之间互不交互，因此训练时只需随机抽样部分动态轨迹解码，推理时可无分布偏移地解码全部动态轨迹。此外，附录中验证了容错特性：静态点误判为动态只会多耗少量算力并输出零位移；动态点偶发漏判也会在下一窗口被重新评估。

**3. 跨窗体素去重与历史轨迹还原：让表示复杂度只随场景几何增长**

即使采用滑窗推理，如果把前序窗口的所有点原封不动地传入下一窗口，点云规模仍会随帧数线性增长。编码阶段只能在单帧内做体素化（避免不同时刻经过同一空间位置的不同物体被误合并）；而在窗口结束时，所有活跃点都已被追踪对齐到同一个目标时刻 $t_{\mathrm{tgt}} = L-1$，遵循“两个物理实体不能在同一时刻占据同一 3D 位置”的物理约束，模型使用稀疏哈希对预测坐标按体素边长 $v$（默认 $0.02$）量化为整数格点 $\mathbf{k} = \lfloor \mathbf{x}/v \rfloor$，将落入同一体素的跨帧重复观测通过均值池化合并为单一规范轨迹，再与下一窗口新观测到的点云拼接。

为了在不损失原始像素级精度的前提下释放旧窗口的 2D 特征图，流式推理期间每次体素化都会记录点到体素的映射索引 $\mathbf{p}$ 以及每个点相对体素中心的空间残差 $\mathbf{r}_i = \mathbf{x}_i - \mathbf{x}_{\lfloor \mathbf{x}_i/v \rfloor}$，同时对合并簇保留最早的出生帧号与初始坐标。导出任意原始像素的全长历史轨迹时，只需逆序回溯链式映射表并加回空间残差：

$$\mathbf{X}_{\mathrm{orig}}(t) = \mathbf{X}_{\mathrm{vox}}[\mathbf{p}](t) + \mathbf{r}$$

此外，模型还支持两项实用机制：一是在可选的稀疏查询模式下，将用户指定的 $(t, x, y)$ 查询点双线性采样并拼接到特征云中，但将其排除在体素合并之外以保证亚像素精度与防坍塌；二是在推理加速时启用“首轮端点早合并”（`voxelize_on_endpoints`），在端点细化器第 0 轮迭代动静分类收敛后立即对静态点做体素去重，在不损精度的情况下将追踪器吞吐提升近一倍。

### 损失函数 / 训练策略
模型总计 61M 参数，其中 DINOv3-small 视觉骨干（20M）完全冻结，其余 41M 可训练参数从头训练（Transformer 注意力层使用 DINOv2-small 末尾层权重初始化）。动静二值真值标签根据归一化世界坐标下轨迹在窗口内的轴对齐包围盒对角线长度 $\Delta_{\mathrm{motion}} = \|\max_{t}\mathbf{x}(t) - \min_{t}\mathbf{x}(t)\|_2$ 是否超过阈值 $\tau_{\mathrm{dyn}} = 0.05$（未归一化合成片段为 $0.10$）来界定。

训练总损失由坐标 L2 损失与可见性、动静分类及置信度的交叉熵损失组成：

$$\mathcal{L} = \mathcal{L}_{\mathrm{coord}} + \lambda_{\mathrm{vis}}\mathcal{L}_{\mathrm{vis}} + \lambda_{\mathrm{dyn}}\mathcal{L}_{\mathrm{dyn}} + \lambda_{\mathrm{conf}}\mathcal{L}_{\mathrm{conf}}$$

为避免长序列反向传播爆显存，训练时在窗口边界截断循环状态的梯度（不做跨窗 BPTT），但仍保留对 2D ViT Adapter 的端到端监督：先将整段视频特征封装为带梯度的叶子张量 $\mathbf{F}_{\mathrm{param}}$，逐窗前向并立即反向累积梯度至 $\mathbf{F}_{\mathrm{param}}.\mathrm{grad}$ 并释放中间激活，全部窗口结束后再以标量内积 $\langle \mathbf{F}_{\mathrm{param}}.\mathrm{grad}, \mathbf{F} \rangle$ 做一次反向传播更新 2D 适配器。训练在 8 张 L40S-46GB GPU 上以单卡 batch size 1、学习率 $1\times 10^{-4}$ 分两阶段进行：先在 32 帧视频上训练 100k 步，再在 32 帧与 64 帧混合视频上训练 300k 步，训练数据为 Kubric、PointOdyssey（作者额外修复了其中 16 个序列的相机外参错位 1 帧和可见性标注错误）与 Dynamic Replica。

## 实验关键数据

### 主实验
在 TAPVid-3D 官方 minival（ADT、DriveTrack、PStudio 各 50 段视频）上的 48 帧短片段与全长视频对比结果如下（均以 VGGT-$\Omega$ 作为统一外部几何，除非注明 `–` 为自带几何；指标 APD-P 为深度相对像素阈值，比固定米制阈值 APD-M 更严格；D4RT 为闭源 1B+ 参数模型且仅跑 48 帧，不参与开源排名）：

| 范式 | 方法 | 几何 | 48 帧 Avg APD-P | 48 帧 Avg APD-M | 全长 ADT APD-P | 全长 DriveTrack APD-P | 全长 PStudio APD-P | 全长 Avg APD-P | 全长 Avg APD-M |
|------|------|------|----------------|----------------|---------------|---------------------|-------------------|---------------|---------------|
| 稀疏追踪 | CoTracker3 | $\Omega$ | 34.1 | 72.8 | 34.5 | 27.4 | 27.1 | 29.7 | 72.1 |
| 稀疏追踪 | SpatialTracker-v2 | $\Omega$ | 32.7 | 71.3 | 36.6 | 28.1 | 23.7 | 29.5 | 71.4 |
| 稀疏追踪 | TAPIP-3D | $\Omega$ | 34.1 | 72.2 | 37.2 | 24.5 | 27.6 | 29.8 | 71.2 |
| 首帧稠密 | Any4D | $\Omega$ | 6.3 | 46.6 | N/A | N/A | N/A | N/A | N/A |
| 首帧稠密 | DeltaV2 | $\Omega$ | 34.4 | 73.0 | 34.7 | 27.3 | 27.7 | 29.9 | 70.7 |
| 全帧稠密 | D4RT (闭源 1B+) | – | 43.8 | – | N/A | N/A | N/A | N/A | N/A |
| 全帧稠密 | VDPM | – | 10.9 | 56.8 | N/A | N/A | N/A | N/A | N/A |
| 全帧稠密 | **TrackEverything (Ours)** | $\Omega$ | **34.7** | 72.6 | **40.0** | 26.5 | 27.2 | **31.2** | 72.0 |

在拥有稠密真值的合成数据集上（PointOdyssey 1000+ 帧全长序列、10k+ 标注点），TrackEverything 是唯一能跑通的方法，取得 31.8 APD-P、74.5 APD-M 以及 91.2% 动静分类准确率（动态 F1 78.5%、静态 F1 92.5%）。在 48 帧真值几何（GT）设置下，TrackEverything 在 Dynamic Replica 和 PointOdyssey 上分别达到 85.2 和 73.2 APD-P，大幅领先 DeltaV2（67.3 与 33.2）。

### 消融实验
以下汇总核心模块、动静解耦、体素大小（PointOdyssey）与输入几何源（TAPVid-3D 48 帧）的消融结果：

| 消融维度 | 配置 | APD-P | 延迟 (s/frame) ↓ | 峰值显存 ↓ | 说明 |
|----------|------|-------|------------------|-----------|------|
| 核心模块 | Full model | 31.2 | 0.05 | 9.1 GB | 完整模型（$L=16, v=0.02$） |
| 核心模块 | w/o 3D WAFT | 29.3 | – | – | 去掉投影特征采样，掉点 1.9 |
| 核心模块 | w/o iterative refinement | 26.4 | – | – | 去掉多轮迭代细化，掉点 4.8 |
| 动静解耦 | w/o static/dynamic cls | 31.2 | 0.24 | 22.4 GB | 精度不变，延迟增至 4.8×，显存增至 2.5× |
| 体素大小 | no voxelization | – | – | OOM | 不去重直接爆显存 |
| 体素大小 | $v=0.005$ | 31.4 | 0.23 | 24.0 GB | 最细体素，耗时与显存最高 |
| 体素大小 | $v=0.02$ (默认) | 30.9 | 0.11 | 15.0 GB | 兼顾精度与速度/显存减半 |
| 体素大小 | $v=0.10$ | 25.8 | 0.04 | 10.8 GB | 过度粗化导致表面混叠掉点 |
| 外部几何 | TE + Pi3 / VGGT-$\Omega$ / Sensor | PStudio: 23.5 / 30.1 / 71.7 | – | – | 无需重训即随几何质量跃升，传感器几何大幅超越 D4RT (49.6) |
| 推理加速 | w/ early merge (TAPVid-3D 全长) | 31.3 | 23.1 FPS (纯追踪) | – | 精度微升 0.1，纯追踪速度从 12.6 FPS 提升至 23.1 FPS |

### 关键发现
- **显存与时长的扩展性优势决定性**：在单张 L40S-46GB 上固定 384 查询点递增帧数时，Any4D 在 96 帧 OOM，SpatialTracker-v2 与 DeltaV2-dense 约在 200 帧 OOM，DeltaV2-sparse 与 CoTracker3 分别在约 500 帧和 600 帧 OOM；唯有 TrackEverything 在追踪全帧全点的同时于 900–1000+ 帧仍保持在 30 GB 以下显存。当固定 120 帧递增查询点数时，TrackEverything 延迟几乎恒定，超过约 750 点后快于 DeltaV2-sparse，超过 2000 点后快于 CoTracker3。
- **动静解耦是“零精度损失”的纯效率红利**：分类器在 Dynamic Replica 与 PointOdyssey 上分别取得 93.1 和 92.5 F1；若去掉该分支让全部点走轨迹细化器，APD-P 完全不变（31.2），但延迟暴涨 4.8 倍、显存暴涨 2.5 倍。
- **模块化的几何接口带来即插即用的精度上限**：无需重新训练，将输入几何从 Pi3 换为 VGGT-$\Omega$ 即可在 PStudio/ADT 上提升 +6.6/+6.4 APD-P；接入真实传感器深度后在 PStudio 上飙升至 71.7 APD-P，以约 $1/20$ 参数量反超闭源 D4RT（49.6）。
- **窗口长度的训练-推理权衡**：$L=8$ 与 $L=16$ 在 TAPVid-3D 上精度几乎一致（31.3 vs. 31.2 APD-P），$L=24$ 则降至 29.8；但 $L=16$ 的每步训练速度快 26%，因此被选为默认窗口大小。

## 亮点与洞察
- **以物理唯一性驱动内存压缩**：利用“同一时刻两个物理表面不能占据同一 3D 体素”的先验，在窗口边界对齐时刻后执行稀疏哈希体素去重，从根源上将长视频追踪的复杂度从 $O(T)$ 转为 $O(\text{Scene Geometry})$，同时靠逆映射加空间残差保留原始像素级轨迹精度。
- **端点优先的两级分解高度契合真实世界稀疏动态分布**：先在全体点上只预测窗尾落点与动静标签，既满足滑窗跨界交接与去重所需的全部信息，又将昂贵的时序解码精确聚焦到少数运动物体上，实测实现 4.8× 提速与 2.5× 省显存。
- **低显存跨窗训练梯度流技巧**：通过将全视频 2D 特征包装为 detached 叶子张量，逐窗回传梯度后用单次内积反传回 ViT Adapter，既规避了长视频跨窗 BPTT 的显存爆炸，又让前端视觉编码器获得了长程追踪监督，这一工程范式可直接迁移到流式 4D 重建或长视频空间记忆模型。
- **对 PointOdyssey 基准的系统性纠错**：作者从训练 loss 尖峰反向定位出 PointOdyssey 中 16 个序列（约 25k 帧）存在相机外参错位 1 帧及伴随的可见性标注错误，并承诺开源修复管线，对整个长程点追踪社区具有长期公共价值。

## 局限与展望
- **开放世界持续探索下的显存增长**：体素去重能消除对同一区域的重复观测，但在长达数小时的持续开放世界探索中，不断出现的新几何仍会令活跃点云持续扩张；未来需要引入基于视锥或时间衰减的空间缓存淘汰（spatial cache eviction）机制。
- **对外部 3D 几何估计质量的耦合**：虽然模块化接口能无缝受益于传感器和更强的前馈几何模型，但在纯单目无传感器场景下，追踪精度仍受制于 VGGT-$\Omega$ 或 Pi3 等上游点图的漂移与尺度误差。
- **跨窗均值池化合并的不可逆性**：窗口边界的去重仅依据预测 3D 坐标的邻近性做均值池化；一旦某个窗口的追踪误差使两个不同物理表面落入同一体素，它们就会永久坍缩为一条轨迹并在后续帧中无法拆分。未来可探索引入外观特征相似度门控或可逆的软关联/分裂机制来缓解误合并。
- **模型容量与预训练规模仍较克制**：当前模型仅 61M 参数且仅在 3 个合成数据集上训练，在复杂真实世界快速非刚体形变（如 DriveTrack 高速动态场景）上的表现仍有通过扩充真实世界伪标签数据与放大容量进一步提升的空间。

## 相关工作与启发
- **vs SpatialTracker-v2 / TAPIP-3D（稀疏 3D 追踪）**: 二者虽引入 3D 表示，但内部特征云仍为每帧保留完整像素网格且依赖高开销相关性计算，只能追踪少量查询点并在数百帧后 OOM；TrackEverything 依靠跨窗体素去重与 3D WAFT 实现全帧全点追踪且支持 1000+ 帧，在全长 TAPVid-3D 平均 APD-P 上反而以 31.2 小幅领先二者（29.5 / 29.8）。
- **vs DeltaV2 / Any4D（首帧稠密追踪）**: 二者受限于首帧像素网格范式，无法追踪视频中途新出现的物体（如后续入画的行人或动物），且 Any4D 在 96 帧即显存溢出；TrackEverything 对所有时刻新露出的表面一视同仁地纳入世界坐标点云持续追踪，且全长精度更优。
- **vs VDPM / D4RT（全帧稠密 3D 追踪）**: VDPM 与 D4RT 停留在像素空间建模，仅能处理 48–64 帧短片段；TrackEverything 在 48 帧上以超 20% APD-P 碾压开源 VDPM，虽在无传感器 48 帧上落后于 1B+ 参数闭源且私有数据训练的 D4RT，但参数量仅为其约 $1/20$、可无缝接入传感器几何并在接入后反超，且是唯一能扩展到 1000+ 帧长视频的全帧稠密追踪器。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 3D 物理唯一性转化为跨窗体素去重，结合端点优先动静解耦与 3D WAFT，干净地打破了点追踪中“长程”与“全帧稠密”的长期对立。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 TAPVid-3D 短/长序列、PointOdyssey 1000+ 帧扩展性、查询点数扩展曲线、详尽消融以及跨几何源与吞吐评测，且统一重跑了所有基线协议。
- 写作质量: ⭐⭐⭐⭐⭐ 问题切入敏锐，架构与符号定义清晰，附录补齐了逆体素化、梯度流与数据集纠错细节，可读性极高。
- 价值: ⭐⭐⭐⭐⭐ 首次使单卡 1000+ 帧全场景稠密 3D 追踪成为现实，为动态 3D 世界模型、具身操作与 3D VLM 提供了极具潜力的底层动态表征。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2027\] RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations](../../AAAI2027/localization_slam/rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations.md)
- [\[AAAI 2027\] PRISM: Prompt-Queried Rotation-Equivariant Representations for Outdoor Point Cloud Registration under Large Rotations](../../AAAI2027/localization_slam/prism_prompt-queried_rotation-equivariant_representations_for_outdoor_point_clou.md)
- [\[ICLR 2027\] UniPose9D: Universal Category-Agnostic Object Pose Estimation](unipose9d_universal_category-agnostic_object_pose_estimation.md)
- [\[ICLR 2027\] UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching](ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc.md)
- [\[ICLR 2027\] Hierarchy-GBP: Accelerating Factor Graph Inference via Abstraction and Recovery](hierarchy-gbp_accelerating_factor_graph_inference_via_abstraction_and_recovery.md)

</div>

<!-- RELATED:END -->
