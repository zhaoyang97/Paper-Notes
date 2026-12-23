---
title: >-
  [论文解读] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting
description: >-
  [ICLR 2027][重建与渲染][前馈 3D 高斯泼溅] RLSplat 将预算可控的前馈 3D 高斯泼溅（FF3DGS）从「先密集预测再剪枝」重构为「按预算直接分配并局部精炼」，在全预算区间超越现有方法，并在低预算下实现最高 4.1 倍推理加速与 9.6 倍峰值显存下降。 前馈 3D 高斯泼溅（FF3DGS）只需一次前…
tags:
  - "ICLR 2027"
  - "重建与渲染"
  - "前馈 3D 高斯泼溅"
  - "预算可控重建"
  - "策略优化"
  - "层级近邻注意力"
  - "资源线性解码"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_reconstruction/rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_reconstruction/rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting

**会议**: ICLR 2027  
**arXiv**: [2610.27712](https://arxiv.org/abs/2610.27712)  
**OpenReview**: [https://openreview.net/forum?id=rXxxRU7bET](https://openreview.net/forum?id=rXxxRU7bET)  
**代码**: [https://github.com/mlvlab/RLSplat](https://github.com/mlvlab/RLSplat)  
**领域**: 重建与渲染  
**关键词**: 前馈 3D 高斯泼溅, 预算可控重建, 策略优化, 层级近邻注意力, 资源线性解码  
**网页版**: [https://papernotes.org/ICLR2027/3d_reconstruction/rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/](https://papernotes.org/ICLR2027/3d_reconstruction/rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/)  

## 一句话总结
RLSplat 将预算可控的前馈 3D 高斯泼溅（FF3DGS）从「先密集预测再剪枝」重构为「按预算直接分配并局部精炼」，在全预算区间超越现有方法，并在低预算下实现最高 4.1 倍推理加速与 9.6 倍峰值显存下降。

## 研究背景与动机
前馈 3D 高斯泼溅（FF3DGS）只需一次前向传播即可从未标定多视角图像中重建 3D 场景，省去了传统 3DGS 动辄数分钟至数小时的逐场景优化，非常适合 AR/VR、机器人和 3D 视觉语言模型等需要即时构建场景表示的应用。然而，早期方法（如 pixelSplat、MVSplat、NoPoSplat）通常按每像素或每体素分配固定数量的高斯原语，视角重叠和无纹理区域会产生大量冗余，且输出规模完全由输入分辨率和视角数锁死。后续基于可学习查询 token 的紧凑方法（如 C3G、GlobalSplat）虽然压缩了高斯数量，但无法在推理期按需调节预算。

为了适应多样化的部署约束，近期出现了预算可控的 FF3DGS 方法：EcoSplat 先为每个像素预测高斯再按预算条件下的不透明度保留前 $B$ 个，F4Splat 先在多尺度上预测候选高斯再按区域挑选。但这些方法只控制了「输出表示的大小」，却忽略了「生成这个表示本身的推理开销」——无论用户要求的预算 $B$ 有多小，它们都必须先跑完密集候选高斯的预测流程，导致推理延迟和峰值显存几乎不随预算下降而减少。

本文的核心矛盾在于：要在推理端同时实现表示规模与计算开销随预算 $B$ 线性下降，就不能先生成密集候选集再裁剪，而必须在解码前就决定每个局部区域该分到多少个高斯，并且让后续精炼的复杂度仅与 $B$ 成线性关系。**核心 idea：将前馈 3DGS 建模为「先分配、再解码」——用基于 GSPO 的高斯分配策略将预算 $B$ 精确分配到各个局部 3D 锚点，再通过基于层级近邻搜索的局部交叉注意力解码器以 $\mathcal{O}(B K_{\mathrm{gs}})$ 复杂度直接生成并精炼恰好 $B$ 个高斯。**

## 方法详解

### 整体框架
给定 $V$ 张未标定上下文图像和目标高斯预算 $B$，RLSplat 在单次前向中同时输出上下文相机参数与恰好 $B$ 个 3D 高斯。首先由几何骨干网络（DVLT）预测相机位姿并将图像编码为 $N$ 个代表局部 3D 区域的锚点 token；接着高斯分配策略依据预算与锚点特征预测每个锚点应获得的高斯数量 $k_n$（满足 $\sum k_n = B$）；随后资源线性解码器在每个锚点按需实例化对应数量的高斯 token，先预测初始高斯，再利用层级近邻搜索构建局部邻域、经局部交叉注意力完成残差精炼；训练期辅以局部性正则与投影锚定约束，确保每个锚点的高斯留在对应场景区域与局部邻域内。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：V 张未标定图像 + 预算 B"] --> B["几何骨干网络 (DVLT)<br/>预测相机位姿并提取 N 个局部锚点"]
    B --> C["高斯分配策略与 GSPO 优化<br/>预测各锚点分配数 k_n（总和严格为 B）"]
    C --> D["资源线性解码与层级近邻精炼<br/>生成 B 个 token，O(B·K_gs) 局部交叉注意力"]
    E["局部性正则与投影锚定<br/>Voronoi / 偏移 / 重投影约束"] -.->|训练期空间约束| D
    D --> F["输出：恰好 B 个 3D 高斯 + 相机参数"]
```

### 关键设计

**1. 高斯分配策略与 GSPO 优化：把离散预算分配变成端到端可学的策略**

传统预算可控方法绕开离散决策的做法是先密集生成再按分数筛选，但这样无法省去前置计算。RLSplat 直接为每个锚点预测分配比例 $p_n$（经 softmax 归一化），并通过 FiLM 调制注入预算条件——条件标量取预算与锚点数的对数比 $u = \log_2(B/N)$，使同一模型能在极低预算和高预算下动态调整分配策略。离散分配被建模为从多项分布 $\mathbf{k} \sim \operatorname{Mult}(B, \mathbf{p})$ 中采样 $B$ 次试验。

由于离散整数分配不可微，且优劣只能通过渲染生成的高斯来评估，作者采用组序列策略优化（GSPO）训练分配策略。每步从当前策略（截断梯度）采样 $C=5$ 组候选分配，利用 3DGS 高速光栅化渲染新视角图像，以负重建损失 $R_c = -\mathcal{L}_{\mathrm{recon}}^{(c)}$ 作为奖励并在组内标准化得到优势 $\hat{A}_c$。将一次分配视作长度为 $B$ 的序列，定义长度归一化重要性比率并最大化裁剪目标：

$$s_c = \left(\frac{\pi_\psi(\mathbf{k}^{(c)})}{\pi_{\mathrm{old}}(\mathbf{k}^{(c)})}\right)^{\frac{1}{B}} = \exp\left(\frac{1}{B}\sum_{n=1}^{N} k_n^{(c)} \log \frac{p_n}{\operatorname{sg}(p_n)}\right)$$

推理时（以及策略训练中的重建损失前向）跳过随机采样，而是将期望数量 $B\mathbf{p}$ 用固定相位 $\varphi = \tfrac{1}{2}$ 的系统舍入（systematic rounding）确定性地转为整数：沿固定锚点顺序计算累积概率 $P_n$，令 $k_n^\star = \lceil B P_n - \varphi \rceil - \lceil B P_{n-1} - \varphi \rceil$。这一规则仅需一次 $\mathcal{O}(N)$ 前缀和、无需排序，既保证总数严格等于 $B$，又保证每个锚点只取 $\lfloor B p_n \rfloor$ 或 $\lceil B p_n \rceil$ 且 $p_n=0$ 时必得 0 个高斯。

**2. 资源线性解码与层级近邻精炼：让计算量和显存随预算 $B$ 线性缩放**

得到分配 $\mathbf{k}$ 后，解码器只实例化恰好 $B$ 个高斯 token，并将 batch 内所有 token 紧凑拼接为单一序列，不浪费任何 padding 计算。为了让同一锚点生成的 $k_n$ 个 token 彼此区分且在不同 $k_n$ 间平滑泛化，第 $r$ 个槽位被赋予单位区间上的相对位置 $\rho_{n,r} = (r + \tfrac{1}{2})/k_n$，采用类似 mip-NeRF 的积分位置编码对宽度 $1/k_n$ 的区间做傅里叶特征平均（抑制相邻 $k_n$ 间的高频混叠），再经零初始化的 FiLM 调制融合到锚点特征中，并由初始预测头输出初始高斯 $\mathbf{g}_b^0$ 及其中心 $\bm{\mu}_b^0$。

仅有单 token 预测缺少跨区域空间一致性，但对 $B$ 个高斯做全局自注意力需要 $\mathcal{O}(B^2)$ 复杂度。为此，作者先过滤掉 $k_n=0$ 的空锚点，计算每个活跃锚点初始高斯中心的质心 $\bar{\bm{\mu}}_n$，执行两级层级近邻搜索：先在锚点质心间找最近的 $K_{\mathrm{anc}}=16$ 个邻近锚点，再仅在这些锚点所辖的高斯中找最近的 $K_{\mathrm{gs}}=16$ 个高斯作为局部邻域 $\mathcal{N}^{\mathrm{gs}}(b)$。近邻索引基于截断梯度的初始位置一次性算完并在全部 $L=2$ 层解码器间共享，每层仅对 $K_{\mathrm{gs}}$ 个邻居做局部交叉注意力加 FFN，最后由零初始化残差头输出修正量 $\Delta \mathbf{g}_b$。由此解码复杂度降为 $\mathcal{O}(B K_{\mathrm{gs}})$，且推理期可免重训自由调节 $K_{\mathrm{gs}}$ 来权衡显存与画质。

**3. 局部性正则与投影锚定：保障层级近邻搜索有效且分配语义对齐**

层级近邻搜索成立的前提是每个高斯的真实空间近邻确实落在其父锚点的邻近锚点集合内；同时，如果锚点生成的高斯在空间中随意漂移，分配策略就失去了「把预算投向特定场景区域」的物理意义。

为此，模型引入三项空间约束。第一是 Voronoi 损失 $\mathcal{L}_{\mathrm{vor}}$，要求每个初始高斯中心 $\bm{\mu}_b^0$ 到自身父锚点质心的距离不大于到任何邻近锚点质心的距离：

$$\mathcal{L}_{\mathrm{vor}} = \frac{1}{B}\sum_{b=1}^{B}\sum_{m \in \mathcal{N}^{\mathrm{anc}}(n_b)} \max\left(0,\ \|\bm{\mu}_b^0 - \bar{\bm{\mu}}_{n_b}\| - \|\bm{\mu}_b^0 - \bar{\bm{\mu}}_m\|\right)$$

第二是偏移损失 $\mathcal{L}_{\mathrm{offset}}$，以局部锚点间距 $d_{n_b}$（父锚点到其 $K_{\mathrm{anc}}$ 近邻的中位距离）为尺度，惩罚超过阈值 $\delta=0.5$ 的残差位移 $\|\Delta \bm{\mu}_b\|$，防止精炼阶段把高斯推离原邻域。第三是投影损失 $\mathcal{L}_{\mathrm{proj}}$，将各锚点的高斯重投影回源图像块并附带手性（cheirality）惩罚阻止高斯落到相机背后，把每个锚点牢牢锚定在它所编码的局部视野上。

### 损失函数 / 训练策略
训练分为两个阶段，均在 RealEstate10K 上使用 $V \in \{2,3,4,6,8,12,24\}$ 张未标定视角，上下文图像送入 DVLT（12 步推理）前双线性上采样至 $504\times 504$，目标视角与监督维持 $256\times 256$，预算采样区间为 $[2048, 16384V]$。

- **基础训练（40,000 步）**：不引入策略头，用均匀随机分配训练骨干与解码器，使解码器在策略出现前就适应极度多样的每锚点计数。学习率 $10^{-4}$（骨干 $0.1\times$），总损失组合了重建损失（MSE 权重 1.0 + VGG-LPIPS 权重 0.05）、相机位姿损失 $\mathcal{L}_{\mathrm{cam}}$、投影损失（重投影 0.1 + 手性 0.05）、Voronoi 损失（1.0）与偏移损失（0.01）。
- **策略训练（5,000 步）**：挂载零初始化的策略头（初始输出严格均匀，与基础训练分布无缝衔接），全参数微调并开启 GSPO 策略损失（权重 1.0，无 KL 或熵正则，关闭 $\mathcal{L}_{\mathrm{offset}}$）。学习率降至 $10^{-5}$（策略头 $30\times$），预算改按 $\mathrm{Beta}(1, 4)$ 采样以偏向分配最关键的低预算区间。

## 实验关键数据

### 主实验
所有主实验均在 RealEstate10K 训练后零样本评测于 ACID（249 个自然与海岸航拍场景，$256\times 256$），推理耗时与峰值显存在单张 RTX A6000（batch size = 1）上测得。

| 视角数 | 每视角预算（总 #GS） | 方法 | LPIPS ↓ | SSIM ↑ | PSNR ↑ |
|--------|----------------------|------|---------|--------|--------|
| 8 views | 4K（32K） | EcoSplat | 0.300 | 0.669 | 23.29 |
| 8 views | 4K（32K） | F4Splat | 0.240 | 0.718 | 24.50 |
| 8 views | 4K（32K） | **RLSplat（本文）** | **0.211** | **0.756** | **25.24** |
| 8 views | 2K（16K） | EcoSplat | 0.357 | 0.621 | 21.63 |
| 8 views | 2K（16K） | F4Splat | 0.269 | 0.694 | 24.12 |
| 8 views | 2K（16K） | **RLSplat（本文）** | **0.224** | **0.749** | **25.11** |
| 8 views | 1K（8K） | EcoSplat | 0.456 | 0.533 | 18.99 |
| 8 views | 1K（8K） | F4Splat | 0.307 | 0.664 | 23.61 |
| 8 views | 1K（8K） | **RLSplat（本文）** | **0.254** | **0.734** | **24.82** |
| 16 views | 1K（16K） | F4Splat / **RLSplat** | 0.276 / **0.226** | 0.690 / **0.760** | 24.21 / **25.38** |
| 24 views | 1K（24K） | F4Splat / **RLSplat** | 0.263 / **0.215** | 0.702 / **0.771** | 24.45 / **25.58** |

与固定密集输出的 FF3DGS 相比（ACID 24 views）：NoPoSplat（1536K GS）为 21.78 dB，AnySplat（1259K GS）为 24.04 dB，SPFSplat（1536K GS）为 25.00 dB，而 RLSplat 仅用 24K 高斯即达到 **25.58 dB**（高斯数减少 64 倍）。在总预算 2K 高斯下，RLSplat 比 F4Splat 高 0.9 dB PSNR，同时峰值显存低 **9.6 倍**、推理速度快 **4.1 倍**。

### 消融实验
以下消融在 ACID（8 views，总预算 $B=8{,}192$）上进行。表 A（结构与损失）使用缩短的 5K 步从头预训练；表 B（分配策略）从同一基础模型微调 1K 步。

| 实验组 | 配置 | LPIPS ↓ | SSIM ↑ | PSNR ↑ | 说明 |
|--------|------|---------|--------|--------|------|
| 结构与损失 | Full model | **0.353** | **0.643** | **22.84** | 完整基础模型（5K 步） |
| 结构与损失 | w/o $\mathcal{L}_{\mathrm{offset}}$ | 0.394 | 0.630 | 22.31 | 掉 0.53 dB，精炼位移破坏邻域 |
| 结构与损失 | w/o $\mathcal{L}_{\mathrm{offset}}, \mathcal{L}_{\mathrm{vor}}$ | 0.479 | 0.547 | 20.33 | 掉 2.51 dB，高斯跨出锚点单元 |
| 结构与损失 | w/o $\mathcal{L}_{\mathrm{proj}}$ | 0.731 | 0.007 | 5.80 | 重建完全崩溃 |
| 结构与损失 | w/o local refinement | 0.425 | 0.607 | 21.88 | 掉 0.96 dB，缺少邻域一致性 |
| 分配策略 | Base（随机分配） | 0.277 | 0.708 | 24.18 | 微调前基础模型 |
| 分配策略 | Uniform | 0.271 | 0.720 | 24.53 | 均匀分配 |
| 分配策略 | Edge-based（Sobel） | 0.268 | 0.727 | 24.76 | 按梯度幅值启发式分配 |
| 分配策略 | **Policy（GSPO）** | **0.253** | **0.734** | **24.83** | 端到端学习策略全面最优 |

### 关键发现
- **低预算优势持续放大**：8 视角下，RLSplat 相对 F4Splat 的 PSNR 优势从 4K/view 的 +0.74 dB 扩大到 2K/view 的 +0.99 dB 和 1K/view 的 +1.21 dB；甚至仅用 1K/view（少 4 倍高斯）就超过了 F4Splat 在 4K/view 的指标。
- **空间约束与层级搜索高度耦合**：在 65,536 个高斯规模下，层级近邻搜索比精确全量搜索快 **27 倍**（8.1 ms vs. 220.8 ms），端到端生成延迟从 539.2 ms 降至 328.3 ms；加上 Voronoi 损失后，层级搜索与精确搜索的近邻完全一致率高达 **99.0%**，去掉该损失则暴跌至 **60.2%**。
- **策略学会了跨视角与视角内的内容感知分配**：可视化表明，GSPO 策略不仅在单视图内把预算从纯色墙面、水面、天空转移到楼梯栏杆、棋盘格地板和建筑立面等高频细节，还会在多视角间把预算从信息量低的视图挪向结构丰富的视图。
- **GSPO 超参鲁棒且解码近邻数可免重训调节**：组大小 $C \in \{3,5,7\}$ 与温度 $\tau \in \{0.8, 1.0, 1.2\}$ 间 PSNR 差异不超过 0.11 dB（$C=5, \tau=1.0$ 最优）；推理时调节 $K_{\mathrm{gs}}$ 可以在高预算下用更小邻域省显存、低预算下用更大邻域保画质。

## 亮点与洞察
- **直击「伪可控」盲区**：点破现有预算可控 FF3DGS 只压缩输出不压缩推理开销的局限，用「先分配、再按量生成」的范式把计算和显存开销真正拉回与预算 $B$ 线性相关。
- **用 LLM 时代的 GSPO 解决 3D 离散预算分配**：把 $B$ 个高斯的分配视作长度 $B$ 的序列，借助 3DGS 极速光栅化以极低代价跑通组内多 rollout 强化学习，再用 $\mathcal{O}(N)$ 系统舍入实现推理期确定性精确求和，设计非常干净。
- **积分位置编码 + 层级近邻 + Voronoi 约束的协同闭环**：不仅提出了高效的层级搜索，还用 Voronoi 与偏移损失从数学上保证近似搜索 99.0% 等价于精确搜索，这种「结构近似配几何正则」的思路可直接迁移到大规模点云或动态 3DGS 编解码器中。

## 局限与展望
- **图像编码骨干仍是固定开销**：正如作者在附录 A 所指出的，DVLT 几何骨干的推理成本与预算 $B$ 无关，在极低预算下会成为加速上限的瓶颈；未来可探索预算感知的自适应图像编码或稀疏特征提取。
- **分辨率与评测范围较窄**：当前实验仅在 $256\times 256$ 分辨率、RE10K→ACID 单一跨数据集迁移下验证，尚未检验高分辨率（如 512/1080p）、复杂室内大场景或物体级数据的泛化表现。
- **下游任务验证待补全**：论文提到紧凑且低推理成本的 3DGS 表示适合 3D VLM 和机器人学习，但尚未在这些下游任务中给出端到端收益评测。

## 相关工作与启发
- **vs EcoSplat / F4Splat**：二者均先生成密集（每像素或多尺度）候选高斯再剪枝/筛选，推理显存与耗时对预算 $B$ 几乎不敏感；RLSplat 直接按策略分配并只解码 $B$ 个高斯，在画质和推理效率上同时占优。
- **vs ZipSplat（同期工作）**：ZipSplat 在推理期通过聚类视觉 token 来控制高斯数量；RLSplat 则通过强化学习端到端优化面向渲染质量的分配策略，并用局部交叉注意力精炼生成的高斯。
- **vs NoPoSplat / SPFSplat / AnySplat**：这类固定预算方法按像素或体素密集输出数十万至上百万高斯，无法按资源约束调节；RLSplat 以 1/64 的高斯数量在零样本评测中反超它们。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将预算可控 FF3DGS 重新定义为 RL 分配 + 资源线性局部解码，切入点精准且模块配合严密。
- 实验充分度: ⭐⭐⭐⭐☆ 主对比、消融、耗时显存曲线和分配可视化都扎实，唯独分辨率单一且缺少更多跨数据集和下游任务评测。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式与附录实现细节（系统舍入、IPE、消融协议）完整透明。
- 价值: ⭐⭐⭐⭐⭐ 对边缘设备、实时 3D 重建和 3D VLM/具身智能的在线场景表示具有直接工程价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)
- [\[ICLR 2027\] VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering](vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)
- [\[AAAI 2027\] GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting](../../AAAI2027/3d_reconstruction/gaussflaw_fine-grained_perceptual_diagnosis_for_3d_gaussian_splatting.md)

</div>

<!-- RELATED:END -->
