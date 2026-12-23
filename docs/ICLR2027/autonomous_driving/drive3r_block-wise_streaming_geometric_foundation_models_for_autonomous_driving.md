---
title: >-
  [论文解读] Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving
description: >-
  [ICLR 2027][自动驾驶][视觉几何基础模型] Drive3R 提出一种面向长时程自动驾驶视频流的块级流式几何基础模型，通过块内双向、块间 KV 缓存因果注意力与置信度感知的动态 $\mathrm{SE}(3)$ 重锚定机制，在保持在线流式可扩展性的同时显著抑制尺度漂移与轨迹断裂，在 nuScenes、Waymo 与 KITTI 上全面超越离线、逐帧流式与分块对齐基线。
tags:
  - "ICLR 2027"
  - "自动驾驶"
  - "视觉几何基础模型"
  - "块级流式推理"
  - "稠密 3D 重建"
  - "置信度重锚定"
  - "自动驾驶仿真"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/autonomous_driving/drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/autonomous_driving/drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving

**会议**: ICLR 2027  
**arXiv**: [2610.15112](https://arxiv.org/abs/2610.15112)  
**OpenReview**: [https://openreview.net/forum?id=4hJ82iauw9](https://openreview.net/forum?id=4hJ82iauw9)  
**论文**: [Project Page](https://silence-ai423.github.io/Drive3R/)  
**领域**: 自动驾驶  
**关键词**: 视觉几何基础模型, 块级流式推理, 稠密 3D 重建, 置信度重锚定, 自动驾驶仿真  
**网页版**: [https://papernotes.org/ICLR2027/autonomous_driving/drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/](https://papernotes.org/ICLR2027/autonomous_driving/drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/)  

## 一句话总结
Drive3R 提出一种面向长时程自动驾驶视频流的块级流式几何基础模型，通过块内双向、块间 KV 缓存因果注意力与置信度感知的动态 $\mathrm{SE}(3)$ 重锚定机制，在保持在线流式可扩展性的同时显著抑制尺度漂移与轨迹断裂，在 nuScenes、Waymo 与 KITTI 上全面超越离线、逐帧流式与分块对齐基线。

## 研究背景与动机
端到端自动驾驶的规模化训练与闭环评测越来越依赖高保真神经仿真，而以 3D Gaussian Splatting 为代表的现代场景重建管线迫切需要从多视角环视图像中直接恢复稠密、度量尺度的 3D 几何与自车轨迹。传统基于 SfM 或逐场景迭代优化的方法计算开销高昂，难以扩展到海量驾驶日志；近年来以 DUSt3R、VGGT、$\pi^3$ 和 DVGT 为代表的前馈式几何基础模型将重建压缩为单次前向推理，大幅提升了效率。然而，真实自动驾驶日志往往绵延数千帧，这类依赖全局双向注意力的离线模型在面对长序列时受限于显存容量与 $\mathcal{O}(N^2)$ 的注意力复杂度，根本无法在单次前向中完成整段推理。

为了将前馈几何模型扩展到长时程驾驶视频流，现有工作分化为两条路线，但在动态复杂的驾驶场景中均存在根本缺陷。第一条路线采用严格的逐帧因果流式结构（如 CUT3R、StreamVGGT、DVGT-2），通过隐状态或 KV 缓存增量推理，但完全舍弃了局部双向未来上下文，微小误差沿时间轴单调放大，迅速引发严重的尺度漂移与轨迹偏移，且无界增长的缓存还会在超长序列上触发显存溢出。第二条路线采用「先分块再对齐（chunk-then-align）」的启发式策略（如 VGGT-Long、DA3-Streaming），在孤立的固定长度块内保留双向注意力，再靠重叠帧做刚体 $\mathrm{Sim}(3)$ 后处理拼接；但固定切块会粗暴切断连续动态运动，且块间缺乏连贯的几何特征传递，导致切块边界频繁出现生硬的轨迹跳变。

Drive3R 的切入点在于把「局部双向精度」「跨块流式吞吐」与「在线漂移检测重置」统一进同一套前馈架构中，同时显式利用自动驾驶平台天然具备的标定内外参先验。**核心 idea：将长时程环视图像流划分为包含多帧全视角的时间块，在块内执行双向时空注意力、在块间通过 KV 缓存维持因果特征传递，并增设块级置信度分支实时监测流式状态漂移，一旦置信度低于阈值便主动清空陈旧缓存、回退重叠帧重新初始化，再经 $\mathrm{SE}(3)$ 刚体对齐无缝拼接回全局轨迹。**

## 方法详解

### 整体框架
Drive3R 接收长度为 $T$、包含 $V$ 个环视相机的连续多视角图像流，以及平台标定的相机内参 $K_{t,v}$ 与相机到自车外参 $T^{\mathrm{ego}}_{t,v}$，在线输出度量尺度的自车位姿轨迹 $\{E_t\}_{t=1}^T$ 与逐视角稠密 3D 点云 $\{P_{t,v}\}$。整体流程按包含 $K$ 帧全视角的时间块推进：每个图像块先经内参感知图像编码器提取融合射线先验的视觉 token，再送入交替执行视角内空间注意力与块级因果时空注意力的解码器，并在跨块维度复用 KV 缓存持续传递历史几何状态；解码器输出的共享时空表征随后分发给稠密点云、度量尺度、辅助相机位姿、外参引导自车位姿以及块级置信度五个轻量分支。推理时，若块级置信度高于阈值则继续沿用当前缓存，否则触发置信度感知重锚定，丢弃陈旧缓存、在重叠帧处重启新局部段并通过 $\mathrm{SE}(3)$ 变换将其对齐至全局坐标系。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["环视图像流块 B_b<br/>+ 标定内参 K 与外参 T_ego"] --> B["内参感知编码<br/>ViT 特征 + 归一化相机射线嵌入"]
    B --> C["块级因果时空解码器<br/>视角内空间注意力 ↔ 块内双向/块间因果 KV 缓存"]
    C --> D["多任务几何预测分支<br/>稠密点云 + 度量尺度 + 外参融合自车位姿"]
    C --> E["块级置信度分支<br/>预测当前流式状态可靠性 c_b"]
    E -->|c_b >= tau: 保留并追加 KV 缓存| F["输出全局度量点云与自车轨迹"]
    E -->|c_b < tau: 置信度感知重锚定| G["清空陈旧缓存 → 重叠帧重启新段<br/>→ SE(3) 刚体对齐回全局坐标系"]
    G --> F
```

### 关键设计

**1. 内参感知编码与外参引导的多任务几何预测：把自动驾驶相机标定先验显式注入前馈重建**

通用多视角重建模型通常假设相机参数未知，必须从纯外观中隐式猜测焦距与多相机相对布局，但在自动驾驶场景下这既浪费表征容量，又容易在无纹理道路或剧烈转弯时丢失度量尺度与跨视角一致性。Drive3R 在编码阶段利用视觉 Transformer 提取图像块级 token 后，将标定内参 $K_{t,v}$ 转换为归一化相机射线嵌入并直接加到视觉 token 上，为后续稠密 3D 预测提供显式的投影几何先验。

在解码器输出的共享时空特征之上，模型挂载了分工明确的轻量预测头：稠密点云分支回归逐视角 3D 点图，度量尺度分支预测全局尺度因子将归一化几何映射到真实物理度量空间，辅助相机位姿分支在训练期提供额外几何一致性监督。针对自车轨迹估计，模型专门设计了自车中心位姿分支，在跨相机特征聚合时显式引入相机到自车外参 $T^{\mathrm{ego}}_{t,v}$ 作为传感器刚体几何先验，将不同视角观测统一融合为车辆级运动表征，避免了对各相机单独估计位姿再拼接带来的误差。

**2. 块级流式 Transformer 与块级因果注意力：在局部双向精度与长序列线性可扩展性之间建立统一范式**

纯离线全局双向注意力因 $\mathcal{O}(N^2)$ 复杂度无法处理长日志，而逐帧因果流式（如 StreamVGGT、DVGT-2）完全切断未来帧信息，导致单帧估计误差在时间轴上不断累积放大。Drive3R 将输入流按时间切分为连续块，每块包含 $K$ 个连续时间戳的全部 $V$ 个环视视角（实验选定 $K=3$）。解码器交替堆叠视角内空间注意力与跨块时空注意力：训练时整段多块序列单次前向输入，在跨块时空注意力层施加块级因果掩码，使同块内的所有时空与多视角 token 彼此双向可见，而未来块的 token 全部屏蔽：

$$M(q,k)=\begin{cases}0, & \text{if } b(k)\leq b(q),\\ -\infty, & \text{if } b(k)>b(q).\end{cases}$$

这种掩码让离线训练与在线推理具有完全一致的信息访问模式。推理阶段，模型逐块处理新到来的多视角帧，在跨块注意力层维护历史键值对缓存，当前块的查询同时关注块内双向键值对与历史缓存中的键值对，计算完毕后再将当前块键值对拼接进缓存。由此，块内多帧全视角双向交互有效压制了局部几何噪声与瞬时尺度波动，而跨块 KV 缓存复用既避免了固定分块法「各块孤立重建」造成的特征割裂，又免去了每来新块就重算全部历史的开销。

**3. 置信度感知动态重锚定：在线检测缓存漂移并以 $\mathrm{SE}(3)$ 刚体对齐无缝重启**

即便具备块内双向上下文，当车辆持续行驶、场景外观发生彻底更替时，KV 缓存中累积的历史隐式几何状态仍会逐渐与当前观测脱节，不仅诱发轨迹与点云漂移，还会使缓存无限膨胀导致超长序列显存溢出。Drive3R 没有采用固定长度强制切块，而是在共享时空特征上增加了一个轻量的块级置信度分支：它通过浅层解码器提取当前块的几何状态特征，在空间与相机维度聚合后输出单一标量分数 $c_b$。与逐像素深度不确定性不同，$c_b$ 专门刻画「当前块与已有流式缓存状态是否仍然一致」，充当控制缓存生命周期的在线触发信号。

推理过程中，每处理完一个时间块便读取 $c_b$：当 $c_b \ge \tau$ 时沿用并扩展当前 KV 缓存；一旦 $c_b < \tau$，系统判定流式状态已出现漂移风险，主动丢弃陈旧缓存，回退至当前块附近的若干重叠帧重新初始化一个新的局部段。随后，利用重叠帧集合 $\Omega_b$ 上旧轨迹位姿 $(R_i^{\mathrm{old}}, t_i^{\mathrm{old}})$ 与新段位姿 $(R_i^{\mathrm{new}}, t_i^{\mathrm{new}})$ 的对应关系，闭式求解刚体变换 $T_b^\star = (R_b^\star, t_b^\star) \in \mathrm{SE}(3)$：

$$R_b^\star = \Pi_{\mathrm{SO}(3)}\!\left(\frac{1}{|\Omega_b|}\sum_{i\in\Omega_b} R_i^{\mathrm{old}}(R_i^{\mathrm{new}})^\top\right), \quad t_b^\star = \frac{1}{|\Omega_b|}\sum_{i\in\Omega_b}\left(t_i^{\mathrm{old}} - R_b^\star t_i^{\mathrm{new}}\right)$$

将该变换作用于新段的位姿与稠密点云，即可将其无断裂地重新锚定到全局坐标系中。相比固定分块对齐，这种按场景难度与漂移风险自适应触发的重锚定既避开了高动态时刻的生硬切分，又顺带限制了 KV 缓存的最大驻留长度。

### 损失函数 / 训练策略
模型沿用 $\pi^3\mathrm{x}$ 的多任务几何监督框架，联合优化有效像素上的稠密点图与深度损失 $\mathcal{L}_{\mathrm{geo}}$、恢复真实物理尺度的度量尺度损失 $\mathcal{L}_{\mathrm{scale}}$、辅助相机位姿损失 $\mathcal{L}_{\mathrm{cam}}$，以及融合平移误差与测地旋转误差的自车位姿损失 $\mathcal{L}_{\mathrm{ego}}$。

块级置信度分支的监督标签直接由训练序列上的相对轨迹漂移构造：以序列段第一帧为参考坐标系，计算预测自车位姿与真值位姿相对该参考帧的平移与旋转加权误差，并在第 $b$ 个时间块内取均值得到块级漂移误差 $e_b$，进而映射为软置信度目标 $y_b = \exp(-\alpha_{\mathrm{conf}} e_b)$（实验中固定温度系数 $\alpha_{\mathrm{conf}} = 25$），使低漂移块的目标趋近于 $1$、高漂移块趋近于 $0$，最终以二元交叉熵 $\mathcal{L}_{\mathrm{conf}} = \mathrm{BCEWithLogits}(s_b, y_b)$ 端到端监督预测 logit $s_b$。

## 实验关键数据

### 主实验

**表 1：nuScenes 与 Waymo 15 帧全视角稠密几何与自车运动评测**（`*` 表示预测相对尺度并经对齐恢复度量尺度的模型）

| 数据集 | 模型 | 范式 | AbsRel ↓ | $\delta<1.25$ ↑ | Acc. ↓ | Comp. ↓ | AUC@30 ↑ | ATE ↓ |
|--------|------|------|----------|-----------------|--------|---------|----------|-------|
| nuScenes | VGGT* | 离线 | 0.1967 | 0.6835 | 0.8315 | 1.5516 | 85.47 | 0.9151 |
| nuScenes | DA3-Nested | 离线 | 0.2261 | 0.6778 | 0.8521 | 0.9007 | 86.86 | 1.1709 |
| nuScenes | DVGT | 离线 | 0.1397 | 0.8211 | 0.6158 | 0.6013 | **88.64** | 1.1012 |
| nuScenes | StreamVGGT* | 逐帧流式 | 0.2623 | 0.4928 | 1.1090 | 2.4368 | 80.98 | 1.5748 |
| nuScenes | DVGT-2 | 逐帧流式 | 0.1806 | 0.7285 | 0.6750 | 0.6230 | 85.08 | 1.5812 |
| nuScenes | **Drive3R (本文)** | **块级流式** | **0.1081** | **0.9077** | **0.5344** | **0.5374** | 86.92 | **0.9092** |
| Waymo | VGGT* | 离线 | 0.2386 | 0.7657 | 0.9033 | 1.4851 | 86.78 | **3.2108** |
| Waymo | DVGT | 离线 | 0.4698 | 0.4183 | 0.9653 | 1.6218 | 85.58 | 3.6566 |
| Waymo | LongStream | 逐帧流式 | 0.2065 | 0.7849 | 0.9836 | 4.7566 | 40.88 | 9.7395 |
| Waymo | DVGT-2 | 逐帧流式 | 0.4356 | 0.4774 | 1.4894 | 0.9539 | 84.73 | 3.8579 |
| Waymo | **Drive3R (本文)** | **块级流式** | **0.1947** | **0.8429** | **0.5941** | **0.5894** | **86.84** | 3.9387 |

**表 2：KITTI Stereo 2Hz 完整长序列（11 条序列，最长 5.1 km / 933 帧）自车运动评测（Sim(3) 对齐后 ATE ↓）**

| 模型 | 范式 | Seq 00 (3.7km) | Seq 02 (5.1km) | Seq 08 (3.2km) | Seq 09 (1.7km) | Seq 10 (0.9km) | 11 序列平均 ATE ↓ |
|------|------|----------------|----------------|----------------|----------------|----------------|-------------------|
| CUT3R | 逐帧流式 | 181.0 | 271.6 | 256.1 | 155.6 | 63.0 | 186.6 |
| TTT3R | 逐帧流式 | 181.1 | 243.2 | 126.3 | 110.4 | 43.3 | 102.4 |
| StreamVGGT | 逐帧流式 | OOM | OOM | OOM | 208.0 | 157.2 | 211.8† |
| DVGT-2 | 逐帧流式 | 148.4 | 252.9 | 181.2 | 105.5 | 18.2 | 75.5 |
| DA3-Streaming | 分块对齐 | 125.2 | 215.8 | 100.2 | 127.1 | 46.1 | 85.9 |
| VGGT-Long | 分块对齐 | 181.6 | 189.9 | 96.8 | 120.9 | 21.0 | 69.6 |
| $\pi$-Long | 分块对齐 | **71.7** | **129.2** | **61.4** | 27.7 | 15.0 | 49.3 |
| **Drive3R (本文)** | **块级流式** | 89.8 | 135.8 | 65.6 | **17.5** | **12.7** | **41.7** |

注：`†` 表示 StreamVGGT 在 00、02、05、08 四条长序列上 OOM，均值仅统计其跑完的 7 条序列。

### 消融实验

**表 3：nuScenes 36 帧 6 视角序列上的置信度感知重锚定消融**

| 配置 | AbsRel ↓ | $\delta<1.25$ ↑ | Acc. ↓ | Comp. ↓ | AUC@30 ↑ | ATE ↓ | 说明 |
|------|----------|-----------------|--------|---------|----------|-------|------|
| w/o Conf. | 0.1730 | 0.8274 | 0.8320 | 0.7918 | 70.66 | 18.1769 | 去掉重锚定，长期漂移急剧恶化 |
| **w/ Conf. (完整模型)** | **0.1063** | **0.9039** | **0.7129** | **0.6137** | **88.16** | **4.1422** | ATE 降低 77.2%，AbsRel 降低 38.6% |

### 关键发现
- **置信度重锚定对长序列稳定性贡献决定性**：在 36 帧 6 视角 nuScenes 长序列上，移除置信度重锚定后 ATE 从 4.1422 飙升至 18.1769（暴涨超 4 倍），AUC@30 下跌 17.5 个点，深度 AbsRel 从 0.1063 退化至 0.1730。这证明仅靠 KV 缓存传播无法根除长程漂移，主动清空陈旧历史并做 $\mathrm{SE}(3)$ 重锚定是长时程流式推理的关键。
- **块长 $K$ 存在精度与完整度的权衡**：在 nuScenes 块长分析中，将块长从 $K=1$（退化为逐帧流式）增至 $K=3$，点云 Accuracy、Completeness 及其和（CD）均单调改善，验证了适度局部双向多帧上下文的收益；但继续增大块长虽能微幅提升 Accuracy，却会损害 Completeness，且离线全局模式直接 OOM，因此 $K=3$ 是综合最优解。
- **跨里程碑级长序列与多数据集泛化优异**：在 nuScenes 15 帧设定下，Drive3R 不仅全面击败逐帧流式基线 DVGT-2（AbsRel 0.1806 → 0.1081，Acc. 0.6750 → 0.5344，ATE 1.5812 → 0.9092），甚至反超离线全局基线 DVGT；在 KITTI 公里级完整序列上平均 ATE 降至 41.7，较 DVGT-2 降低 44.8%，并彻底规避了 StreamVGGT 的 OOM 问题。唯一短板出现在 Waymo 15 帧 ATE（3.9387 略高于离线 VGGT* 的 3.2108 与 DVGT 的 3.6566），尽管其深度与点云重建指标均大幅领先。

## 亮点与洞察
- **块级因果掩码把「离线训练」与「KV 缓存流式推理」无缝对齐**：过去长序列几何模型要么离线全局训练、推理硬切块（存在 train-test mismatch），要么逐帧因果牺牲局部双向视角。将块级因果注意力引入 3D 几何基础模型，用极简掩码就同时换取了块内多视角三角测量精度与块间流式吞吐，这一思路可直接迁移到在线 4D 高斯泼溅和具身导航的实时场景建图。
- **把置信度从「像素几何质量」重定义为「KV 缓存健康度控制信号」**：传统几何模型的置信度头只用来滤除噪点，Drive3R 则以「相对首帧轨迹漂移误差的指数衰减」作为块级软标签，让网络学会自我诊断历史缓存是否已经发散。这种「可学习的自检 + 重置 + 刚体拼接」机制非常巧妙，完全可复用到其他基于 KV 缓存的长视频世界模型与流式 VLA 模型中以防止状态退化。
- **充分利用自动驾驶刚体传感器先验**：不同于通用重建模型从零猜相机参数，Drive3R 在输入端注入内参射线嵌入、在自车位姿头显式融入相机到自车外参，直接输出物理度量尺度的车辆轨迹，为下游闭环仿真省去了额外的尺度校准步骤。

## 局限与展望
- **缺少显式回环检测与全局位姿图优化**：从 KITTI 评测可见，在 00、02、08 等包含长距离回环的公里级序列上，Drive3R 的 ATE（89.8 / 135.8 / 65.6）仍略逊于 $\pi$-Long（71.7 / 129.2 / 61.4），且论文在 KITTI 评测中关闭了单目回环模块；目前重锚定仅做相邻段的局部 $\mathrm{SE}(3)$ 拼接，无法消除跨公里级别的闭环累积误差。
- **重锚定超参敏感性与推理延迟未充分披露**：论文给出了置信度温度 $\alpha_{\mathrm{conf}}=25$ 和块长 $K=3$，但未系统消融触发阈值 $\tau$、回退重叠帧数 $|\Omega_b|$ 的敏感性，也缺少与 DVGT-2、StreamVGGT 的端到端 FPS 与峰值显存实测对比表，难以直接评估车载实时部署开销。
- **动态前景物体的时序一致性与下游 3DGS 闭环尚未验证**：尽管定性结果展示了更锐利的车辆轮廓，但模型仍以静态刚体 $\mathrm{SE}(3)$ 拼接局部段，在高密度动态车流中重叠帧的动态物体可能干扰位姿或点云融合；未来结合动态掩码、显式轻量回环以及直接驱动在线 4D Gaussian Splatting 闭环仿真将是重要演进方向。

## 相关工作与启发
- **vs DVGT / VGGT（离线全局双向基础模型）**：它们在短片段上依靠全局双向注意力取得高精度，但 $\mathcal{O}(N^2)$ 复杂度使其在长驾驶日志上直接 OOM；Drive3R 用块级因果注意力把计算界定在局部块与可重置 KV 缓存内，在保持可扩展流式推理的同时，在 nuScenes 与 Waymo 的稠密重建指标上反而超越了离线基线。
- **vs DVGT-2 / StreamVGGT（逐帧因果流式模型）**：它们通过单帧增量推理或无界 KV 缓存处理长序列，但丢失了局部未来上下文，容易产生单调放大的尺度漂移（如 StreamVGGT 在 KITTI 长序列 OOM，DVGT-2 在 KITTI 平均 ATE 高达 75.5）；Drive3R 借助块内多帧双向交互与置信度触发的缓存重置，将 KITTI 平均 ATE 压低至 41.7。
- **vs VGGT-Long / $\pi$-Long / DA3-Streaming（固定分块对齐管线）**：它们把长视频机械切成固定重叠块分别离线重建再做 $\mathrm{Sim}(3)$ 拼接，块间缺乏特征传播且易在动态场景切断连续运动；Drive3R 在正常时段通过 KV 缓存保持跨块特征连续性，仅在置信度预警时才自适应重启并用 $\mathrm{SE}(3)$（依赖自身度量尺度输出）无缝拼接。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将块级因果流式注意力与基于轨迹漂移监督的自适应缓存重锚定相结合，直击长时程驾驶几何重建的核心矛盾，设计简洁优雅。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 nuScenes、Waymo 与 KITTI 三大主流驾驶基准并包含关键重锚定消融与块长分析，但缺少 FPS/显存实测及阈值 $\tau$ 敏感性实验。
- 写作质量: ⭐⭐⭐⭐ 动机清晰、范式对比直观、公式与架构交代清楚，仅个别细节（如具体网络规模、训练数据配比与耗时统计）略显简略。
- 价值: ⭐⭐⭐⭐⭐ 为长时程纯视觉自动驾驶神经仿真与在线 3D/4D 场景重建提供了极具实用价值的前馈几何底座。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] GeoWAM: Visual Geometry World Action Models for Autonomous Driving](geowam_visual_geometry_world_action_models_for_autonomous_driving.md)
- [\[CVPR 2026\] VGGDrive: Empowering Vision-Language Models with Cross-View Geometric Grounding for Autonomous Driving](../../CVPR2026/autonomous_driving/vggdrive_empowering_vision-language_models_with_cross-view_geometric_grounding_f.md)
- [\[ICLR 2027\] Grounding What Shapes the Plan: Rethinking Groundedness for Physical Intelligence in Autonomous Driving](grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence.md)
- [\[ECCV 2024\] Neural Volumetric World Models for Autonomous Driving](../../ECCV2024/autonomous_driving/neural_volumetric_world_models_for_autonomous_driving.md)
- [\[ICLR 2026\] Map as a Prompt: Learning Multi-Modal Spatial-Signal Foundation Models for Cross-scenario Wireless Localization](../../ICLR2026/autonomous_driving/map_as_a_prompt_learning_multi-modal_spatial-signal_foundation_models_for_cross-.md)

</div>

<!-- RELATED:END -->
