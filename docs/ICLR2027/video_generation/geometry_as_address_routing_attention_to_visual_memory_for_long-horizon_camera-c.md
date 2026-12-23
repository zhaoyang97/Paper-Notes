---
title: >-
  [论文解读] Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation
description: >-
  [ICLR 2027][视频生成][长程视频生成] 本文提出 GEAR 框架，将逐帧 3D 几何仅作为历史视觉潜变量的 token 级「寻址工具」而非持久化场景记忆，结合隐形八叉树可见性过滤与稀疏几何对应注意力（GCA），在冻结的 Wan2.1-14B 主干上以仅 1.9% 的额外参数实现了长达分钟级、相机轨迹误差（ATE）较最强基线降低 80.3% 且重访高度一致的视频生成。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "长程视频生成"
  - "相机可控生成"
  - "视觉记忆寻址"
  - "几何对应注意力"
  - "隐形八叉树"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation

**会议**: ICLR 2027  
**arXiv**: [2609.34722](https://arxiv.org/abs/2609.34722)  
**论文**: [Project Page](https://zju3dv.github.io/geometry-as-address/) / [OpenReview](https://openreview.net/forum?id=P2pKT1E7k5)  
**领域**: 视频生成  
**关键词**: 长程视频生成, 相机可控生成, 视觉记忆寻址, 几何对应注意力, 隐形八叉树  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/](https://papernotes.org/ICLR2027/video_generation/geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/)  

## 一句话总结
本文提出 GEAR 框架，将逐帧 3D 几何仅作为历史视觉潜变量的 token 级「寻址工具」而非持久化场景记忆，结合隐形八叉树可见性过滤与稀疏几何对应注意力（GCA），在冻结的 Wan2.1-14B 主干上以仅 1.9% 的额外参数实现了长达分钟级、相机轨迹误差（ATE）较最强基线降低 80.3% 且重访高度一致的视频生成。

## 研究背景与动机
交互式世界模型与长程相机可控视频生成不仅要求单段画面逼真、严格跟随用户给定的相机轨迹，更要求在镜头离开又重返已探索区域时，能准确恢复此前见过的场景内容。一旦探索跨越模型有限的时序上下文窗口，长程视频生成本质上就转化为一个「视觉记忆访问」问题：对目标视角的每一个局部区域，模型必须从不断增长的历史观测中定位并召回真正相关的视觉证据。

现有方法在这一问题上形成了两种各存硬伤的范式。基于历史上下文的隐式记忆方法（如 WorldMem、HY-WorldPlay、Infinite-World）将过往帧潜变量直接拼接或压缩进注意力上下文，虽然保留了丰富的视觉细节，但随着历史不断拉长，模型不得不在海量无关 token 中做稠密搜索，不仅计算代价高昂，还容易受无关上下文干扰而导致重访漂移；而基于显式 3D 重建的方法（如 GEN3C、Spatia、WorldStereo）将历史观测融合成全局点云或网格再重投影到目标视角，虽天然具备空间定位能力，但单帧深度或位姿估计的局部误差会在全局融合中被永久固化，并在后续自回归重投影中滚雪球式放大，最终导致画面畸变与崩溃。即便是近期折中方案（如 AnchorWeave、UCM、Lyra 2.0）试图避免单一全局 3D 融合，它们也只是用几何去选取锚点视频、扭曲位置编码或注入坐标嵌入，对底层历史视觉特征的访问依然是间接的。

面对「隐式搜索太盲目、显式融合会积错」的核心矛盾，本文提出了一种彻底的职责解耦：几何不需要负责解释和重建整个世界，而只需回答「去哪里读记忆」，真正决定「要恢复什么画面内容」的任务交给视觉注意力完成。**核心 idea：提出 GEAR（Geometry-Enabled Attention Routing）框架，将历史观测保留为逐帧潜变量记忆库，仅利用各帧独立的局部几何在潜空间建立 token 级跨视角地址，经由隐形八叉树剔除遮挡误匹配后，通过稀疏的几何对应注意力（GCA）将匹配的历史视觉特征以残差方式直接注入目标去噪 token。**

## 方法详解

### 整体框架
GEAR 以预训练视频扩散模型 Wan2.1-I2V-14B 为冻结主干，采用按块（chunk）推进的自回归流式生成框架。给定初始帧、文本提示与长程相机轨迹，系统维护一个不断增长的流式历史记忆库（存储每帧图像、帧对齐 VAE 潜变量、相机参数与深度图）以及一棵全局隐形八叉树。在生成下一个目标相机块时，系统先按几何覆盖度从历史库中贪心检索紧凑的关键帧集合；随后为每个检索帧独立构建局部三角网格并做双视角光栅化，生成潜空间分辨率的跨视角 patch 对应缓存；接着将隐形八叉树投影至目标视角，过滤掉几何可投影但实际被遮挡的伪对应；最后在去噪过程中，每隔一层 DiT 块通过几何对应注意力（GCA）让每个目标 noisy token 只关注其有效匹配的历史 token，并将聚合特征以残差注入主干；块生成完毕后，用位姿条件化的 Depth Anything 3 估计新帧深度，追加进历史库并增量更新隐形八叉树，进入下一轮滚动生成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：流式历史记忆库 + 目标相机块 + 文本提示"] --> B["覆盖率引导关键帧检索<br/>保留首尾帧 + 贪心最大化目标视角新覆盖"]
    B --> C["几何寻址的 Patch 记忆<br/>逐帧独立网格构建 + 双视角潜空间面片ID光栅化"]
    C --> D["隐形八叉树可见性过滤<br/>投影全局可见性代理，剔除遮挡伪对应"]
    D --> E["几何对应注意力 (GCA)<br/>仅对匹配历史 token 做稀疏交叉注意力 + 零初始化残差注入"]
    E --> F["输出：生成视频块 + DA3 深度更新<br/>写回历史库并增量更新隐形八叉树"]
    F -->|自回归滚动至下一相机块| B
```

### 关键设计

**1. 覆盖率引导关键帧检索：在有限上下文预算内最大化目标视角的历史几何覆盖**

随着探索轨迹延伸至数百甚至上千帧，把全部历史帧送入生成器既不现实又充满视角冗余。为了用固定且紧凑的条件帧预算（训练与推理中取 9 帧）覆盖即将生成的目标块，GEAR 首先强制保留全局第 1 帧（锚定场景身份）与最近一帧（保证块间连续性），再对剩余历史帧按目标视角覆盖增益做贪心选择。

具体来说，系统将每帧的局部几何投影到目标块所有视角的空间位置集合，并用隐形八叉树剔除遮挡投影后得到该帧的可见覆盖集 $\mathcal{V}_s$。为避免在密集观测区域重复选帧，系统记录每个目标位置已被已选集合覆盖的次数 $n_q(\mathcal{S})$，并规定单个位置一旦被覆盖达到上限 $N_{\mathrm{covered}}=3$ 次就不再贡献边际增益：

$$\Delta(s \mid \mathcal{S}) = \sum_{q \in \mathcal{V}_s} \mathbb{1}\!\left[n_q(\mathcal{S}) < N_{\mathrm{covered}}\right]$$

每轮挑出边际增益最大的历史帧直至填满预算。这种策略既保证了即将生成的目标视野尽可能被历史覆盖，又在重访区域保留了 2-3 个多视角互补观测，供后续注意力择优融合。

**2. 几何寻址的 Patch 记忆：用逐帧独立局部网格建立潜空间 token 级地址，杜绝全局 3D 融合积错**

要让几何直接索引视频扩散模型的潜变量 token，首先需要解决原版 Wan VAE 时序 4 倍压缩导致的位姿错位——压缩后的单个潜帧混合了多帧画面，大视角运动下无法绑定单一相机位姿。GEAR 沿用逐帧单图编码路径，让每个潜帧与单张图像、深度图和相机位姿严格一一对应。

在建立对应关系时，GEAR 不把多帧点云融合成全局 3D 场景，而是为每个检索到的历史帧独立将全分辨率深度图反投影为局部三角网格，并按相对深度跳变阈值过滤掉跨越前景-背景边缘的虚假拉伸三角面片，以保留在潜空间下采样时容易模糊的几何边界。随后使用 nvdiffrast 将同一局部网格分别在源相机与目标相机下光栅化至潜空间分辨率 $H_\ell \times W_\ell$，得到两张离散面片 ID 图 $F_s$ 与 $F_{s\to t}$。由于两者共享同一网格拓扑，凡是共享有效面片 ID 的像素位置即直接构成源-目标 token 级对应：

$$\mathcal{C}_{s\rightarrow t}=\bigl\{(i,j)\ \big|\ F_{s\rightarrow t}(i)=F_{s}(j)>0\bigr\}$$

对全部历史-目标帧对重复这一过程，即可得到多源 patch 对应缓存 $\mathcal{C} \in \mathbb{Z}^{N_t \times N_c \times H_\ell \times W_\ell \times 2}$，记录每个目标 patch 在各历史帧中匹配的源坐标。因为每条地址都独立源于各自的历史帧，单帧深度估计误差只局限在该帧单次访问中，绝不会通过全局融合污染整个场景记忆。

**3. 隐形八叉树可见性过滤：用无外观的稀疏可见性代理剔除「可投影但被遮挡」的伪对应**

仅靠单帧网格重投影存在天然盲区：某个在历史帧 $s$ 中可见的表面，在目标帧 $t$ 中可能被另一处（历史帧 $s$ 未曾看到的）前景物体挡住，但单帧光栅化仍会把它投影到目标画面上，把错误的背景特征塞进前景区域。

为解决这一问题，GEAR 维护一棵稀疏的全局「隐形八叉树」（Invisible Octree）$\mathcal{O}$ 与辅助全局可见网格 $\mathcal{G}^{\mathrm{vis}}$ 作为纯可见性代理。八叉树节点只有三种状态：完全位于观测自由空间内的 `free`、完全位于已观测深度表面之后的 `invisible`、以及跨越边界的 `partially visible`（递归细分直至分类明确或达到 $2^{10}$ 最大分辨率）。初始化于首帧后，每生成一个新块，系统对新视角同时做八叉树 BVH 光线投射和可见网格光栅化，仅在「此前未观测的隐形空间出现在已有可见表面前方」的区域（即 $d_t^{\mathrm{inv}}(p)+\epsilon < d_t^{\mathrm{vis}}(p)$）用新帧深度保守地细化八叉树并增补可见表面，避免后续噪声深度反复覆写已经确认的可见性证据。在检索目标块前，系统将隐形八叉树投影到目标视角生成遮挡掩码，直接从对应缓存中剔除落入遮挡区的候选匹配。整个八叉树完全不存储任何颜色或外观特征，也不充当渲染条件，从而以极低开销（GPU Warp 并行更新仅 3.4 秒/23 帧）实现了鲁棒的遮挡过滤。

**4. 几何对应注意力（GCA）：让每个目标 token 仅在稀疏匹配集合上做视觉注意力检索与残差注入**

拿到过滤后的对应缓存后，GEAR 将检索到的历史潜变量与目标噪声潜变量沿时间维拼接送入冻结的 DiT 主干，并在每个偶数索引的 DiT 块自注意力之后插入轻量级的 GCA 模块（隐藏维 640，总参数 262M，仅占 14B 主干的 1.9%）。对每个目标 token $i$，GCA 仅收集其在缓存中通过可见性过滤的稀疏历史匹配集合 $\mathcal{N}(i)$ 作为键和值，计算受限的交叉注意力：

$$\alpha_{ij} = \frac{\exp\!\left(q_{i}^{\top}k_{j}/\sqrt{d}\right)}{\sum_{m\in\mathcal{N}(i)}\exp\!\left(q_{i}^{\top}k_{m}/\sqrt{d}\right)}, \qquad o_{i}^{\mathrm{GCA}} = \sum_{j\in\mathcal{N}(i)}\alpha_{ij}v_{j}$$

若目标区域属于从未探索过的新视野（$\mathcal{N}(i)$ 为空），则直接令 $o_i^{\mathrm{GCA}}=0$，交由预训练视频模型的生成先验自由补全；若存在多个历史视角命中同一区域，注意力权重会自动抑制深度不准带来的离群噪声、聚合互补的高质量外观细节。最终输出经零初始化的投影矩阵 $W_O$ 以残差形式加回主干特征 $\widetilde{h}_i^T = h_i^T + W_O o_i^{\mathrm{GCA}}$，既在训练初期完全不破坏原主干的时空生成能力，又将单步去噪耗时开销控制在 2.1% 以内。

### 一个完整示例
以流式生成一个 23 帧目标块（对应训练/推理中的 H2V 模式）为例：假设历史记忆库已累积 32 帧，系统先锁定第 1 帧和第 32 帧，再贪心挑出 7 帧覆盖增益最高的历史帧组成 9 帧条件上下文。对这 9 帧分别构建局部三角网格，在潜空间光栅化后，每个目标 patch 最多获得 9 个历史坐标候选；经隐形八叉树投影掩码过滤后，被前景遮挡的伪候选被置为无效，只留下 2-3 个真正可见的历史 token 地址（新探索区域则留空）。在 25 步流匹配去噪的每一步中，偶数层 DiT 块的 GCA 仅对这 2-3 个地址对应的历史特征做稀疏交叉注意力并残差注入。生成完 23 帧并逐帧解码后，系统从历史库中按间隔均匀抽样锚点帧，与新生成的 23 帧一起送入位姿条件化的 Depth Anything 3 估计尺度一致的新深度（历史库旧深度保持不变），随后用新深度在 3.4 秒内增量更新隐形八叉树并写入历史库，继续推进下一段轨迹。

### 损失函数 / 训练策略
GEAR 在冻结的 Wan2.1-I2V-14B 上联合优化 rank-32 的 LoRA 适配器（用于适配帧对齐 VAE 潜变量）与 GCA 模块，采用标准条件流匹配（Flow Matching）损失函数，在 DL3DV-10K 过滤得到的约 30K 条 55 帧（$480\times 832$）视频片段上训练 10K 步（32 GPU，全局 batch size 32，AdamW，学习率 $1\times 10^{-4}$ 含 1K 步线性预热，BF16 混合精度）。训练样本按 30% I2V（首帧预测前 32 帧）和 70% H2V（前 32 帧作历史库检索 9 帧预测后 23 帧）混合采样。

为弥合「训练用真值历史、推理用自回归生成历史」导致的分布偏移与误差累积，作者从第 8K 步起对 H2V 样本以 $p_{\mathrm{deg}}=40\%$ 概率施加**退化历史增强（Degraded-History Augmentation）**：对历史潜变量加入低噪声水平 $\tau_h \sim \mathcal{U}(0, 0.3)$ 的前向加噪，再用当前模型执行一步停止梯度的反向流更新得到带有轻度自回归畸变的退化历史 $\hat{\mathbf{z}}_{\mathcal{H}} = \mathrm{sg}[\mathbf{z}_{\mathcal{H}}^{\tau_h} - \tau_h v_\theta(\mathbf{z}_{\mathcal{H}}^{\tau_h}, \tau_h)]$，将其替换干净历史作为条件输入。该策略显著抑制了长程滚动中出现的水滴状漂浮伪影（droplet-like floaters）与画面退化。

## 实验关键数据

### 主实验
在 DL3DV-Evaluation（按真值相机轨迹自回归生成，用 ViPE + Umeyama 恢复轨迹评估误差）以及 WorldScore-Static（50 个随机场景的闭环重访轨迹）上，GEAR 全面超越显式 3D 记忆基线（Lyra2、Spatia、WorldStereo、UCM）与隐式记忆基线（HY-WorldPlay、Lingbot-World、Infinite-World）。

| 方法 | 记忆范式 | DL3DV SSIM ↑ | DL3DV LPIPS ↓ | DL3DV FVD ↓ | DL3DV TransErr ↓ | DL3DV RotErr ↓ | DL3DV ATE ↓ | WorldScore Content Align. ↑ | WorldScore Photo. Cons. ↑ | WorldScore Revisit SSIM ↑ | WorldScore Revisit LPIPS ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Lyra2 | 显式对应嵌入 | 0.3359 | 0.5097 | 975.89 | 0.0157 | 0.1721 | 0.2514 | 0.6319 | 0.9357 | 0.3941 | 0.3218 |
| Spatia | 全局 3D 融合 | 0.3081 | 0.5422 | 1074.13 | 0.0617 | 0.6973 | 1.1204 | 0.6331 | 0.8588 | 0.4407 | 0.3541 |
| WorldStereo | 全局 3D 融合 | 0.3061 | 0.5502 | 846.46 | 0.0239 | 0.1717 | 0.2212 | 0.7003 | 0.0837 | 0.6253 | 0.2193 |
| UCM | 几何位置编码 | 0.3412 | 0.6007 | 1431.67 | 0.0377 | 0.5184 | 0.6410 | 0.6773 | 0.9692 | 0.3412 | 0.4890 |
| HY-WorldPlay | 隐式上下文 | 0.2452 | 0.6213 | 1385.23 | 0.0508 | 0.6854 | 0.9634 | 0.5104 | 0.7939 | 0.2433 | 0.7288 |
| Lingbot-World | 隐式上下文 | 0.2608 | 0.6168 | 1309.27 | 0.0417 | 0.5988 | 0.7449 | 0.5564 | 0.0889 | 0.2495 | 0.7677 |
| Infinite-World | 隐式分层压缩 | 0.2532 | 0.6399 | 1582.43 | 0.1072 | 0.8473 | 2.3744 | 0.6302 | 0.9728 | 0.2536 | 0.7098 |
| **GEAR (Ours)** | **几何寻址路由** | **0.3645** | **0.4459** | **837.59** | **0.0116** | **0.1228** | **0.0436** | **0.7423** | **0.9732** | **0.6489** | **0.2019** |

（注：WorldScore-Static 上 GEAR 的 Style Cons. 为 0.8700、Subjective Quality 为 0.5018，同样为全部方法最高或并列最高。）

### 消融实验
在 DL3DV-Evaluation 上对各核心组件与对应扰动鲁棒性进行消融：

| 配置 | SSIM ↑ | LPIPS ↓ | FVD ↓ | TransErr ↓ | RotErr ↓ | ATE ↓ | 说明 |
|---|---|---|---|---|---|---|---|
| w/o GCA | 0.1324 | 0.6549 | 1201.32 | 0.0406 | 0.4732 | 0.3471 | 去掉 GCA 仅靠主干稠密注意力，视觉质量与轨迹精度崩塌 |
| w/ Dense Attention | 0.2749 | 0.5995 | 913.64 | 0.0351 | 0.4347 | 0.2924 | 保留同参数量 GCA 但改为全历史稠密注意力，ATE 恶化 6.7 倍 |
| w/o Invisible Octree | 0.3350 | 0.4869 | 878.28 | 0.0153 | 0.1551 | 0.0729 | 去掉可见性过滤，遮挡伪对应导致外观污染与轨迹偏移 |
| w/o Degraded History | 0.3459 | 0.4763 | 1165.99 | 0.0127 | 0.1492 | 0.0664 | 仅用真值历史训练，FVD 飙升 +328.4，长程出现漂浮伪影 |
| w/ Corres. Disturbance | 0.3597 | 0.4513 | 842.15 | 0.0121 | 0.1273 | 0.0464 | 9 帧中仅留 2-3 帧正确、其余扰动 64-128 像素，性能几乎无损 |
| **GEAR (Full)** | **0.3645** | **0.4459** | **837.59** | **0.0116** | **0.1228** | **0.0436** | 完整模型，各项指标最优 |

### 关键发现
- **稀疏几何寻址才是真正起效的关键，而非增加参数量**：把 GCA 替换成同参数量的全历史稠密交叉注意力（`w/ Dense Attention`）后，SSIM 从 0.3645 骤降至 0.2749，ATE 从 0.0436 暴涨至 0.2924；完全去掉 GCA 则 SSIM 跌至 0.1324。这直接证明性能增益来自「几何约束注意力搜索空间」，而不是额外的网络容量。
- **退化历史增强对时序视觉质量（FVD）贡献巨大**：去掉退化历史增强后，单帧 SSIM 仅降 0.0186，但 FVD 却从 837.59 飙升至 1165.99，直观体现出 train-inference exposure bias 在自回归长程滚动中的破坏力。
- **对深度估计误差具有极强的抗干扰能力**：在强对应扰动测试中，作者故意把多视角区域 9 个候选中 6-7 个错误偏移 64-128 像素、只保留 2-3 个正确匹配，结果 SSIM 仅微降 0.0048、ATE 仅从 0.0436 变为 0.0464。这验证了「几何管寻址、注意力管甄别」分工的鲁棒性：GCA 学到的视觉相似度会自动压低离群噪声候选项的权重。
- **极低的推理额外开销**：单卡测得 Wan2.1-14B 原生单步去噪耗时 33.8s / 39.9GB，加入 GCA 后仅增至 34.5s (+2.1%) / 40.9GB；每块 23 帧的隐形八叉树更新仅需 3.4s，主要额外开销集中在外部 Depth Anything 3 的深度估计（48 帧调用 14s）。

## 亮点与洞察
- **「几何作地址、注意力定内容」的记忆解耦哲学**：传统 3D 记忆把几何当成内容容器，一旦重建有误便无法挽回；GEAR 把几何降格为无状态的一次性指针，让历史信息始终以高保真潜变量形态存在，从机制上切断了全局 3D 融合误差累积的链条。
- **全分辨率构建局部网格 + 潜空间光栅化面片 ID**：直接下采样深度图到潜空间会抹平前景背景跳变，而 GEAR 先在原图分辨率过滤深度不连续边缘并建网，再通过双视角共享面片 ID 在潜空间建立精确 token 映射，兼顾了几何锐度与潜空间计算效率。
- **无外观的隐形八叉树与保守增量更新**：不存储任何 RGB/特征、只用三态体素（free / invisible / partially visible）记录可见性边界，且仅在未探索区域出现在已知表面之前时触发更新，这种轻量级几何数据结构非常容易迁移到任意需要跨视角遮挡判定的多视图生成或具身导航任务中。
- **用单步反向流构造退化历史**：无需额外训练噪声预测器或昂贵的完整多步 rollout，只需用当前模型对加噪历史走一步 `stop-grad` 反向流就能模拟自回归漂移分布，这一思路可直接迁移至其他基于 Flow Matching 的长程自回归视频/世界模型训练。

## 局限与展望
- **依赖外部 3D 深度模型带来推理延迟与误差源**：作者在结论中明确指出，当前每生成一块都需调用冻结的外部 Depth Anything 3 估计深度（48 帧约 14s），不仅增加了流式推理延迟，而且虽然 GCA 对局部深度误差鲁棒，但在极端纹理缺失或动态物体场景下外部深度仍可能失效。
- **面向静态场景假设，缺乏显式动态物体建模**：主实验基准（DL3DV、WorldScore-Static）与局部网格刚性投影均假设场景以静态为主；当场景中存在大幅运动的非刚体目标（行人、车辆）时，基于静态 3D 投影建立的历史地址会与真实运动后的目标位置错位。
- **逐帧 VAE 编码削弱了时序压缩效率**：为实现潜帧与相机位姿 1:1 对齐，GEAR 绕过了 Wan VAE 原有的 4× 时序压缩，这在相同显存预算下缩短了单次前向可处理的物理时长，且需要额外 LoRA 微调来让冻结主干适应帧对齐潜空间。
- **改进方向**：一是将几何/深度预测或隐式寻址能力内化进视频生成主干实现联合端到端学习，摆脱外部 3D 模型依赖；二是引入动态区域掩码或光流感知的寻址放宽机制，将 GEAR 推广至包含复杂动态主体的交互式世界模拟。

## 相关工作与启发
- **vs Spatia / WorldStereo / GEN3C（全局显式 3D 融合）**：它们将历史观测持续融合进全局点云/3D 表示并重新渲染成像素级条件图像，单步重建瑕疵会永久污染记忆并在长程中导致画面坍塌；GEAR 保留原始帧潜变量、仅用逐帧独立几何做寻址，彻底规避了全局融合积错，DL3DV ATE 较 WorldStereo 降低 80.3%。
- **vs Lyra 2.0 / UCM（无融合几何对应方法）**：三者均避免全局 3D 融合，但 UCM 通过扭曲位置编码间接对齐、每历史帧仅绑定单一目标视角，Lyra 2.0 通过前向映射坐标和深度嵌入加到 DiT token 上；GEAR 则直接用对应缓存收集历史视觉特征作为稀疏交叉注意力的 K/V，并配以隐形八叉树剔除遮挡，实现了对历史视觉内容的直接、干净访问。
- **vs WorldMem / HY-WorldPlay / Infinite-World（隐式上下文记忆）**：隐式方法将检索或压缩后的历史帧交给全局稠密注意力去自行寻找关联，在长程大视角变化下既吃算力又极易丢失精确相机控制（ATE 高达 0.74–2.37）；GEAR 用几何先验直接把搜索空间剪枝到每 token 寥寥数个候选，在几乎不增加推理成本的前提下大幅提升轨迹精度与重访一致性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 「几何作地址、注意力定内容」的记忆解耦范式极具洞察力，辅以面片 ID 潜空间寻址与无外观隐形八叉树，设计高度自洽。
- 实验充分度: ⭐⭐⭐⭐☆ 在 DL3DV-Eval 与 WorldScore-Static 上与 7 个最新强基线全面对比，消融实验（含同参数量稠密注意力与强扰动测试）极有说服力，唯缺动态场景与真实运行帧率的系统评测。
- 写作质量: ⭐⭐⭐⭐⭐ 问题抽象清晰、动机层层递进，正文与附录算法/公式/推理开销表详尽严谨，复现细节透明。
- 价值: ⭐⭐⭐⭐⭐ 仅 1.9% 额外参数即可赋予预训练视频大模型分钟级一致记忆与精准相机控制，对交互式世界模型与长程视频生成具有极高工程与研究参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation](merope_metric_rotary_position_embedding_for_camera-controlled_video_generation.md)
- [\[ICML 2026\] MotiMotion: Motion-Controlled Video Generation with Visual Reasoning](../../ICML2026/video_generation/motimotion_motion-controlled_video_generation_with_visual_reasoning.md)
- [\[ICLR 2027\] The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation](the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video.md)
- [\[NeurIPS 2025\] VORTA: Efficient Video Diffusion via Routing Sparse Attention](../../NeurIPS2025/video_generation/vorta_efficient_video_diffusion_via_routing_sparse_attention.md)
- [\[CVPR 2026\] Unified Camera Positional Encoding for Controlled Video Generation](../../CVPR2026/video_generation/unified_camera_positional_encoding_for_controlled_video_generation.md)

</div>

<!-- RELATED:END -->
