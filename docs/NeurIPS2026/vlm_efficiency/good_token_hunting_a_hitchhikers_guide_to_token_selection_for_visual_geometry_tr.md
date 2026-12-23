---
title: >-
  [论文解读] Good Token Hunting: A Hitchhiker's Guide to Token Selection for Visual Geometry Transformers
description: >-
  [NeurIPS 2026][VLM Efficiency][Transformer] 针对多视角视觉几何 Transformer（VGGT、$\pi^3$ 等）跨帧全局注意力计算带来的二次方计算瓶颈，提出免训练的分层 Token 选择框架 GoToHunt，通过帧间多样性最远点采样与基于注意力熵的层自适应帧内稀疏化，在 500 帧场景下实现超过 85% 的推理加速且性能超越原始基线。
tags:
  - "NeurIPS 2026"
  - "VLM Efficiency"
  - "Transformer"
  - "Token 选择"
  - "全局注意力稀疏化"
  - "免训练加速"
  - "多视角 3D 重建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_efficiency/good_token_hunting_a_hitchhikers_guide_to_token_selection_for_visual_geometry_tr/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_efficiency/good_token_hunting_a_hitchhikers_guide_to_token_selection_for_visual_geometry_tr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Good Token Hunting: A Hitchhiker's Guide to Token Selection for Visual Geometry Transformers

**会议**: NeurIPS 2026  
**arXiv**: [2605.23892](https://arxiv.org/abs/2605.23892)  
**OpenReview**: [https://openreview.net/forum?id=qCNsCfsxKh](https://openreview.net/forum?id=qCNsCfsxKh)  
**代码**: [https://github.com/zsh2000/good-token-hunting](https://zsh2000/good-token-hunting)  
**领域**: VLM Efficiency  
**关键词**: 视觉几何 Transformer、Token 选择、全局注意力稀疏化、免训练加速、多视角 3D 重建  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_efficiency/good_token_hunting_a_hitchhikers_guide_to_token_selection_for_visual_geometry_tr/](https://papernotes.org/NeurIPS2026/vlm_efficiency/good_token_hunting_a_hitchhikers_guide_to_token_selection_for_visual_geometry_tr/)  

## 一句话总结
针对多视角视觉几何 Transformer（VGGT、$\pi^3$ 等）跨帧全局注意力计算带来的二次方计算瓶颈，提出免训练的分层 Token 选择框架 GoToHunt，通过帧间多样性最远点采样与基于注意力熵的层自适应帧内稀疏化，在 500 帧场景下实现超过 85% 的推理加速且性能超越原始基线。

## 研究背景与动机
以 VGGT、$\pi^3$、MapAnything 为代表的视觉几何 Transformer（Visual Geometry Transformers）彻底改变了传统基于非线性束调整（Bundle Adjustment）的多视角 3D 重建范式，能够以前馈单次前向传播直接预测相机的外参位姿、逐像素深度图与稠密 3D 点云。这类模型的核心架构交替堆叠帧内局部注意力与跨视角全局注意力层；然而，正是这些能够聚合全局几何线索的全局注意力层，导致计算复杂度随输入图像数 $N$ 与单帧 Token 数 $L$ 呈现 $\mathcal{O}(N^2 L^2)$ 的二次方爆炸增长。当处理真实连续场景中数百至上千张图像序列时，推理延迟急剧攀升且极易耗尽显存，严重制约了模型在连续 SLAM、长视频深度估计及大尺度三维场景建模中的落地应用。

现有加速手段存在明显的权衡缺陷：一类方法尝试通过昂贵的全模型重新训练（如 LiteVGGT、Speed3R）引入稀疏先验或紧凑描述子，虽然能压低 Token 数，但需要多卡多天的高昂训练开销且无法平替现有不同变体的基座架构；另一类免训练方法（如 FastVGGT、SparseVGGT）则试图在全部 $N \times L$ 的扁平 Token 空间内直接执行动态打分或合并，这不仅需要提前计算全量 Token 的特征或注意力权重从而引入额外沉重开销，而且容易因局部特征相似性或高激活启发式规则漏掉视点空间的关键几何支撑，造成显著的位姿漂移与几何畸变。直观的基线策略（例如按时序临近抽帧、基于共视重叠度选择最相似帧、或者按注意力打分进行 top-$k$ 截断）在预算受限时均会引发严重的几何断裂。

面对这一矛盾，本文抛弃在扁平 Token 集合上全局打分的复杂模式，转向从 SLAM 关键帧启发而来的视点覆盖思想，将加速问题形式化为：在有限的 Key/Value 交互预算下，如何为每个 Query 选取最具全局几何支撑性的 Token 集合。**核心 idea：提出分层免训练选择框架 GoToHunt，先通过场景级特征空间的最远点采样选出最大化视角覆盖的多样性锚点帧，再根据各层全局注意力分布的熵特性实施层自适应稀疏（早期层稀释时替换为局部注意力或下采样，中后期尖锐峰值层保守保留），在保持常数级 KV 预算的同时实现近似线性的推理伸缩与无损几何重建。**

## 方法详解

### 整体框架
GoToHunt 将视觉几何 Transformer 全局注意力加速表述为一个带有常数 KV 预算的 Token 筛选优化问题。为避免直接在全量 Token 上进行高开销全局扫描，算法设计了自顶向下的两阶段分层筛选机制：第一阶段是**帧间多样性选择**，在图像级特征空间中挑选能够提供广度视角覆盖的“几何锚点帧”；第二阶段是**层自适应帧内稀疏**，基于 Transformer 纵向深度中注意力熵的变化规律，自适应地在不同层对所选帧实施局部注意力退化、空间下采样或完整保留。处理后的 Key/Value 序列供所有 Query 进行跨视角信息交互，随后送入原本的局部前馈层与下游任务头。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入多视角序列<br/>N 帧图像与初始 Patch Tokens"] --> B["帧间多样性选择<br/>特征余弦距离 + FPS 贪心 K-Center"]
    B --> C["锚点帧集合 S*<br/>常数预算 |S*| = K 帧"]
    C --> D["层自适应帧内稀疏<br/>按注意力熵分层截断"]
    D --> E["稀疏 Key/Value 集合<br/>Query 与受限 KV 计算全局注意力"]
    E --> F["几何属性解码输出<br/>相机位姿 / 点云 / 深度图"]
```

### 关键设计

**1. 帧间多样性选择：基于最远点采样的视点空间广度覆盖**

针对传统时序临近抽帧易陷入局部死循环、共视相似度抽帧会导致视角冗余堆叠且丢失远端基线支撑的问题，本文将帧级筛选建模为度量空间内的 $K$-Center 覆盖问题。首先利用轻量级地点识别模型（如 MegaLoc）提取每帧的全局图像特征 $f_i \in \mathbb{R}^d$，并通过 $\mathcal{L}_2$ 归一化特征计算帧间余弦距离：
$$d(i, j) = 1 - \frac{\langle f_i, f_j \rangle}{\|f_i\|_2 \|f_j\|_2}$$
在每 Query 仅允许与 $K$ 个关键帧的 KV Token 进行全局交互的硬性预算约束下，目标集合 $S^\star \subseteq \{1, \dots, N\}$ 旨在最小化全场景中任意图像到其最近已选帧的最大距离：
$$S^\star = \arg\min_{S \subseteq \{1, \dots, N\}, |S|=K} \max_{i \in \{1, \dots, N\}} \min_{j \in S} d(i, j)$$
鉴于 $K$-Center 问题属于 NP-Hard，算法采用最远点采样（Farthest Point Sampling, FPS）的贪心启发式逼近：从随机选取的起始帧出发，维护未选帧到已选集合的最小距离向量，每轮迭代选取距离最大的样本加入 $S^\star$ 并更新距离向量。该过程仅需一次 $N \times N$ 的特征内积与 $K$ 次向量更新，毫秒级即可完成。所选出的多样化锚点帧在所有 Query 之间完全共享，为整个场景提供全局一致且基线充分的几何参考坐标。

**2. 注意力模式分析驱动的层自适应帧内稀疏策略**

在确定 $K$ 个锚点帧后，若在全模型所有全局注意力层上均匀进行空间下采样，模型几何精度仍会发生不可忽略的退化（例如 $\sigma=2$ 时在 7-Scenes 上位姿误差显著上升）。作者深入探究了全局注意力的层级行为，利用归一化注意力熵 $\mathcal{H}_{\rm norm}$ 与 Top-1 Token 激活权重评估注意力的聚焦程度：
$$\mathcal{H}_{\rm norm} = \frac{\sum_{0 \leqslant h < H, 0 \leqslant q < Q} \mathcal{H}(h, q)}{H \cdot Q \cdot \mathcal{H}_{\max}}$$
其中 $\mathcal{H}_{\max} = \log(NL)$ 为理论最大熵。实验发现：在网络前几层（如 0 到 1 层），注意力模式呈现极度稀释（Diluted）、接近均匀分布的状态，归一化熵逼近 1.0，说明早期跨视角全局交互并未形成特异性匹配；而在中间层与深层，注意力呈现尖锐的峰值脉冲（Spiking），少数几何关键 Token 承载了绝大部分信息传递。

基于这一发现，本文提出了基于双阈值 $(l_{\rm local}, l_{\rm sample})$ 的分层处理规则，将全局注意力层划分为三个动态区间：
- **极浅层（$l < l_{\rm local}$）**：归一化熵接近 1，跨帧全局注意力形同虚设。直接将全局注意力退化为单帧内的局部注意力（Local Attention），跳过跨帧 KV 交互，最大限度节省计算量；
- **过渡浅层（$l_{\rm local} \leqslant l < l_{\rm sample}$）**：注意力依然分散且缺乏孤立高激活点。对已选锚点帧在二维空间上按步长 $\sigma$ 进行规则下采样（将 $h \times w$ 的特征图降至 $\lfloor \frac{h}{\sigma} \times \frac{w}{\sigma} \rfloor$），在无损关键几何信息的前提下将单帧 Token 数量削减至 $1/\sigma^2$；
- **中深层（$l \geqslant l_{\rm sample}$）**：注意力出现尖锐峰值。停止下采样，完整保留锚点帧内的所有 $L$ 个 Token，防止在计算注意力矩阵之前意外丢弃包含显著几何几何对应的高激活 Token。

默认配置设定 $l_{\rm local}=2$ 与 $l_{\rm sample}=9$，在保留核心视差与匹配能力的同时，将绝大部分沉重的前半程全局注意力运算彻底精简。

### 损失函数 / 训练策略
GoToHunt 为**完全免训练（Training-Free）**算法，不需要任何下游几何微调、额外蒸馏损失或权重调整。在测试部署时，算法直接作为即插即用（Plug-and-Play）模块挂载至预训练好的 VGGT 或 $\pi^3$ 的全局注意力入口处。所有超参数（$K=25, \sigma \in \{2, 3\}, l_{\rm local}=2, l_{\rm sample}=9$）在跨数据集与跨任务迁移时保持固定，无需针对特定测试场景单独调优。

## 实验关键数据

### 主实验
在 7-Scenes、Neural RGB-D 与 TUM-Dynamics 上的相机位姿估计、3D 点云重建，以及在长序列 Bonn 数据集上的视频深度估计中，GoToHunt 与现存 SOTA 方法进行了系统对比。

**表 1：相机位姿估计对比（7-Scenes、Neural RGB-D 与 TUM-Dynamics）**

| 数据集 | 模型 / 方法 | 训练需求 | ATE (m) $\downarrow$ | RPE-rot ($^\circ$) $\downarrow$ | RPE-trans (m) $\downarrow$ |
|---|---|---|---|---|---|
| **7-Scenes** (500 frames) | VGGT (Base Model) | 基准 | 0.0698 | 0.4953 | 0.0178 |
| | FastVGGT (Token Merging) | 免训练 | 0.0727 | 0.4254 | 0.0159 |
| | SparseVGGT (SR: 75%) | 免训练 | 0.0735 | 0.4583 | 0.0169 |
| | LiteVGGT | 重训练 | 0.0798 | 0.6888 | 0.0238 |
| | **GoToHunt (Ours, $\sigma=2$)** | **免训练** | **0.0673** | 0.4471 | **0.0165** |
| | **GoToHunt (Ours, $\sigma=3$)** | **免训练** | 0.0677 | 0.4495 | 0.0166 |
| **Neural RGB-D** | VGGT (Base Model) | 基准 | 0.0374 | 0.2934 | 0.0186 |
| | FastVGGT | 免训练 | 0.0377 | 0.1985 | 0.0168 |
| | SparseVGGT (SR: 75%) | 免训练 | 0.0462 | 0.2717 | 0.0192 |
| | LiteVGGT | 重训练 | 0.0531 | 0.3311 | 0.0247 |
| | **GoToHunt (Ours, $\sigma=2$)** | **免训练** | **0.0267** | **0.1794** | **0.0162** |
| | **GoToHunt (Ours, $\sigma=3$)** | **免训练** | 0.0270 | 0.2409 | 0.0176 |
| **TUM-Dynamics** | VGGT (Base Model) | 基准 | 0.0118 | 0.3083 | 0.0098 |
| | LiteVGGT | 重训练 | 0.0145 | 0.3250 | 0.0119 |
| | **GoToHunt (Ours, $\sigma=2$)** | **免训练** | **0.0115** | 0.3087 | 0.0101 |
| | **GoToHunt (Ours, $\sigma=3$)** | **免训练** | 0.0119 | **0.3075** | 0.0102 |

**表 2：不同输入序列长度下的推理时延对比（NVIDIA L40S GPU，单卡 48GB）**

| 方法 / 序列帧数 | 100 帧 | 200 帧 | 300 帧 | 400 帧 | 500 帧 | 500 帧加速比 |
|---|---|---|---|---|---|---|
| VGGT (Base Model) | 13.6s | 47.4s | 101.3s | 179.8s | 288.0s | 基准 (1.0×) |
| FastVGGT | 9.4s | 23.1s | 40.0s | 59.5s | 84.6s | 3.4× |
| Sparse-$\pi^3$ (SR: 75%) | 5.7s | 14.0s | 25.6s | 39.5s | 55.4s | 5.2× |
| Co-Me | 5.5s | 16.4s | 32.2s | 53.3s | 84.2s | 3.4× |
| LiteVGGT (需多卡重训) | **4.5s** | **10.1s** | **17.8s** | **26.0s** | **36.5s** | **7.9×** |
| **GoToHunt (Ours, 免训练)** | 7.8s | 15.9s | 23.8s | 31.7s | 41.2s | **7.0× (加速 85.7%)** |

### 消融实验

**表 3：7-Scenes 数据集上帧间选择策略对比（固定每 Query 帧预算 $K=25$）**

| 帧间选择策略 | 细分机制 | ATE (m) $\downarrow$ | RPE-rot ($^\circ$) $\downarrow$ | RPE-trans (m) $\downarrow$ |
|---|---|---|---|---|
| (1) 时序临近 (Temporal Proximity) | 临近帧选择 | 0.7588 | 1.8485 | 0.0563 |
| (2) 共视程度 (Co-visibility) | (2a) 高共视帧 (最相似) | 0.3813 | 2.9934 | 0.1197 |
| | (2b) 低共视帧 (最不相似) | 0.1840 | 2.4761 | 0.1038 |
| (3) 注意力激活 (Attention Score) | (3a) Max Pooling 最大值 | 0.3879 | 7.2494 | 0.1257 |
| | (3b) Mean Pooling 均值 | 0.3627 | 7.2988 | 0.0988 |
| **多样性选择 (Diversity-based, Ours)** | **余弦空间 FPS 采样** | **0.0676** | **0.4421** | **0.0167** |
| 原始基线 (VGGT Base, 全量 500 帧) | 全帧全量交互 | 0.0698 | 0.4953 | 0.0178 |

**表 4：帧间预算 $K$ 与层阈值敏感度分析（7-Scenes 位姿估计，$\sigma=3$）**

| 参数配置 | ATE (m) $\downarrow$ | RPE-rot ($^\circ$) $\downarrow$ | RPE-trans (m) $\downarrow$ | 推理时延 (500 帧) | 说明 |
|---|---|---|---|---|---|
| VGGT Base (全量) | 0.0698 | 0.4953 | 0.0178 | 288.0s | 全量 $N=500$ 帧参与注意力 |
| $K=10$ (极紧凑预算) | 0.0722 | 0.7614 | 0.0198 | 32.3s | 覆盖率略受限，时延最低 |
| **$K=25$ (默认平衡点)** | **0.0677** | **0.4495** | **0.0166** | **41.2s** | **超越 Base 模型精度，加速 85.7%** |
| $K=40$ (充足预算) | 0.0674 | 0.4204 | 0.0155 | 51.9s | 精度进一步微调提升 |
| $K=60$ (约 10% 帧数) | 0.0677 | 0.4203 | 0.0153 | 63.7s | 达到精度平台期 |
| $K=100$ | 0.0685 | 0.4229 | 0.0153 | 89.3s | 性能逐渐向基线平滑收敛 |

### 关键发现
1. **反直觉的“少即是多”现象**：当将注意力交互帧数从 500 帧缩减到多样性采样的 25-60 帧时，VGGT 与 $\pi^3$ 的位姿与点云精度不仅没有下降，反而全面超越了全量注意力的原模型（例如 7-Scenes 上 ATE 从 0.0698 降至 0.0673，Neural RGB-D 上 ATE 从 0.0374 骤降至 0.0267）。这证明现有几何 Transformer 存在注意力过度分散和冗余视点带来的“注意力污染”问题，精选多样性支撑帧能够有效过滤无关噪声。
2. **时序与共视启发式在稀疏预算下彻底失效**：只保留相邻帧会导致严重的累积漂移（ATE 暴涨至 0.7588）；单纯保留高共视帧由于基线过短无法三角化重建深度，而低共视帧缺少重叠特征，均造成误差数倍剧增。唯有全局 FPS 多样性采样能稳定构建长短基线兼备的鲁棒几何骨架。
3. **层自适应切分具备极高鲁棒性**：在 $l_{\rm local} \in [1, 3]$ 及 $l_{\rm sample} \in [8, 10]$ 宽幅参数空间内，模型精度几乎维持水平线波动（ATE 波动小于 0.001），说明网络纵向注意力熵从弥散到收敛的临界过渡区域非常稳定。
4. **长视频内存防 OOM**：在 Bonn 超过 800 帧的极限场景中，基于动态阈值的 Sparse-$\pi^3$ 在 48GB 显存下直接崩溃（OOM），而 GoToHunt 依靠常数 KV 预算机制稳定运行，在保持线性内存消耗的同时将 Abs Rel 误差由 0.0333 改善至 0.0288。

## 亮点与洞察
- **视点级与 Token 级分层解耦**：将复杂的 $\mathcal{O}(N^2 L^2)$ 二维压缩分解为 $N$ 维的 FPS 几何抽帧与 $L$ 维的空间下采样，巧妙规避了在所有 Token 上直接计算相关性的大矩阵开销。
- **注意力熵物理意义的精准映射**：首次深入量化了 3D 几何 Transformer 各层注意力熵的变化轨迹，用“浅层稀释退化为局部注意力、深层尖锐严禁有损下采样”的设计准则，为后续架构设计提供了坚实的实证物理指导。
- **免训练与即插即用泛化力**：在无需耗费昂贵 GPU 重新训练的前提下，速度上逼近了重训练方案 LiteVGGT（41.2s vs 36.5s），而精度与抗漂移能力大幅胜出，极易直接推广至 4D 动态重建与具身导航系统。

## 局限与展望
- **依赖地点识别特征的几何假设**：帧间 FPS 采样依赖 MegaLoc 等全局图像检索特征提取器，在高度对称、纹理极其匮乏或无死角纯物体旋转场景中，余弦相似度与物理共视重叠度的对齐可能产生偏差。
- **未打破分块处理的绝对上限**：虽然在 500-1000 帧范围内实现了近似线性扩展，但若面对数万帧的超长公里级视频序列，全局特征计算矩阵与前向单次载入依然需要配合滑动窗口或外置分块策略使用。
- **未来架构演进启示**：实验揭示出的“浅层全局注意力冗余且造成噪声干扰”现象，表明当前 VGGT 的均匀交替架构并非最优解，未来在模型预训练阶段即可引入动态路由或非对称注意力机制。

## 相关工作与启发
- **vs LiteVGGT / Speed3R**: 后者通过引入几何先验或架构剪枝重新训练全模型，耗费数天的高性能算力集群且通用性受限；GoToHunt 保持模型原始权重完全冻结，即插即用且重建精度更高。
- **vs FastVGGT / SparseVGGT**: 后者采用扁平 Token 聚类或基于注意力打分的阈值剪枝，在浅层仍须扫描全量 Token，不仅产生不菲的判别计算开销，而且在超长视频下存在显存爆仓风险；GoToHunt 以常数帧预算锁死前向 KV 上限，长序列扩展性与内存确定性更为优异。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将 SLAM 关键帧视角多样性与注意力熵分析有机融合为层次化免训练 Token 剪枝框架。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖位姿估计、稠密点云重建与长视频深度三大核心任务，基准数据集丰富，消融与敏感性分析极为详尽。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑线索极为顺畅，从直觉策略失效的动机驱动，到熵分析指导的分层架构，行文严密且自洽。
- 价值: ⭐⭐⭐⭐⭐ 为解决视觉几何大模型跨入大规模现实场景的核心算力瓶颈提供了高可用、开箱即用的工业级利器。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Saliency-Driven Token Merging for Vision Transformers](../../CVPR2026/vlm_efficiency/saliency-driven_token_merging_for_vision_transformers.md)
- [\[CVPR 2026\] Co-Me: Confidence Guided Token Merging for Visual Geometric Transformers](../../CVPR2026/vlm_efficiency/co-me_confidence_guided_token_merging_for_visual_geometric_transformers.md)
- [\[ECCV 2026\] GTR: Guide-Then-Refine Token Compression for Training-Free Acceleration of Video-LLMs](https://papernotes.org/ECCV2026/vlm_efficiency/gtr_guide-then-refine_token_compression_for_training-free_acceleration_of_video-/)
- [\[ECCV 2026\] FlashVLM: Text-Guided Visual Token Selection for Large Multimodal Models](https://papernotes.org/ECCV2026/vlm_efficiency/flashvlm_text-guided_visual_token_selection_for_large_multimodal_models/)

</div>

<!-- RELATED:END -->
