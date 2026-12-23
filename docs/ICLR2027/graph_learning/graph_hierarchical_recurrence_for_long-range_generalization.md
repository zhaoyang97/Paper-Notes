---
title: >-
  [论文解读] Graph Hierarchical Recurrence for Long-Range Generalization
description: >-
  [ICLR 2027][图学习][图层次循环] 本文提出图层次循环框架 GHR，通过在原始细图与静态商图粗化抽象之间进行嵌套权重共享循环消息传递，以线性复杂度显著缓解长程信息衰减，在 ECHO、LRIM 等长程图基准与超出训练交互距离的泛化测试中全面提升各类消息传递骨干网络的表现。 图神经网络（GNN）与图 Transfor…
tags:
  - "ICLR 2027"
  - "图学习"
  - "图层次循环"
  - "长程依赖"
  - "超出范围泛化"
  - "图神经网络"
  - "图池化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/graph_learning/graph_hierarchical_recurrence_for_long-range_generalization/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/graph_learning/graph_hierarchical_recurrence_for_long-range_generalization/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Graph Hierarchical Recurrence for Long-Range Generalization

**会议**: ICLR 2027  
**arXiv**: [2605.18387](https://arxiv.org/abs/2605.18387)  
**OpenReview**: [https://openreview.net/forum?id=JZVaMaxglU](https://openreview.net/forum?id=JZVaMaxglU)  
**领域**: 图学习  
**关键词**: 图层次循环, 长程依赖, 超出范围泛化, 图神经网络, 图池化  
**网页版**: [https://papernotes.org/ICLR2027/graph_learning/graph_hierarchical_recurrence_for_long-range_generalization/](https://papernotes.org/ICLR2027/graph_learning/graph_hierarchical_recurrence_for_long-range_generalization/)  

## 一句话总结
本文提出图层次循环框架 GHR，通过在原始细图与静态商图粗化抽象之间进行嵌套权重共享循环消息传递，以线性复杂度显著缓解长程信息衰减，在 ECHO、LRIM 等长程图基准与超出训练交互距离的泛化测试中全面提升各类消息传递骨干网络的表现。

## 研究背景与动机
图神经网络（GNN）与图 Transformer 已成为图表示学习的核心范式，但当预测依赖图上相距甚远的区域时，现有架构依然面临根本瓶颈。传统消息传递网络（MPNN）每层仅将感受野扩大一跳，层数小于图直径便会出现欠覆盖（under-reaching），而单纯堆叠深度又会加剧过挤压（over-squashing）、过平滑（over-smoothing）与梯度消失。图 Transformer（如 GPS、GRIT）虽通过全局注意力打通远距离交互，但二次复杂度使其在大图上难以扩展。图重连（如 DRew）和虚拟节点虽然缩短了通信路径，却会改变原始图拓扑；层次池化方法通过聚类粗化扩大感受野，但在反池化重建时往往损毁节点级细粒度信息，且固定深度架构仍无法突破预设传播步数。

现有关于图外推的研究大多聚焦于推广到更大尺寸的图，却忽略了交互距离本身带来的泛化鸿沟。本文将长程泛化形式化区分为**范围内泛化（in-range, IR）**与**超出范围泛化（out-of-range, OOR）**：前者测试样本所需的交互距离在训练集中出现过，后者则要求模型在测试时跨过训练中从未见过的更长路径（即便测试图与训练图同分布采样，有限样本下也会出现更长路径）。受控实验揭示，即便固定深度的 MPNN 或具备全局注意力的 GPS 在物理感受野上足以覆盖测试距离，一旦目标距离超出训练范围，其误差仍近似线性崩塌；而传统权重共享循环网络虽能提供步长不变的更新，却在跨越巨大图直径时仍需正比于直径的步数，并同样受困于长程衰减。

为了在不破坏原始拓扑、不牺牲节点级细节、且不依赖特定算法对齐的前提下同时解决长程通信与 OOR 外推难题，本文借鉴 Hierarchical Reasoning Model 的多时间尺度思想，将「细粒度局部循环」与「粗粒度高速通道」解耦并行。**核心 idea：构建原图与商图粗化抽象之间的双层嵌套权重共享循环（Graph Hierarchical Recurrence, GHR），以非破坏性的残差加法将粗图状态注入细图更新，在保持线性复杂度的同时缩短有效传播直径，并支持推理时继续展开以实现超出训练距离的稳健泛化。**

## 方法详解

### 整体框架
GHR 的目标是在线性复杂度内为任意标准 MPNN 骨干赋能长程交互与 OOR 外推能力。整个流程分为两阶段：首先在预处理阶段通过非参数图商映射一次性构建粗化图，并将细图节点与双层边特征线性投影到统一隐空间；随后反复执行 $R$ 次全局循环步，每步内部以嵌套频率交替推进粗图消息传递与细图消息传递，通过池化与反池化双向交换多尺度信息，并在每一步全局循环后从细图状态读出预测。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入图 G_L<br/>节点特征与边特征"] --> B["图商映射粗化与距离收缩<br/>预计算粗图 G_H 与线性编码"]
    B --> C
    subgraph C["双层嵌套循环更新与无损残差耦合"]
        direction TB
        C1["粗图更新 R_H（T_H 次）<br/>Pool 细图状态 + 粗图 MP"] --> C2["细图更新 R_L（每次内跑 T_L 步）<br/>残差注入 f_L 与 Unpool 粗图状态"]
        C2 -->|下一粗图步| C1
    end
    C --> D["全局多步深度监督与推理时展开<br/>重复 R 步，每步读出累加损失"]
    D -->|继续全局步 r < R| C
    D -->|推理取末步预测| E["最终预测 y^(R)"]
```

### 关键设计

**1. 图商映射粗化与距离收缩：在不破坏原图拓扑的前提下压缩传播直径**

传统图重连会篡改输入拓扑，而传统层次池化会在下采样过程中丢弃原始细图结构。GHR 在前向计算前仅执行一次非参数聚类，将输入细图 $G_L$ 映射为粗图 $G_H = \mathrm{Pool}(G_L)$，同时全程保留 $G_L$ 的完整拓扑。该映射被约束为图商映射（graph quotient map）：粗图节点集是细图节点集的一个划分，只要两个簇内存在任意相连的细图边，对应超节点之间就建立粗边（簇内边缩为自环并移除）。对于一般图结构，GHR 采用贪心边匹配算法 Graclus 迭代 $k$ 次（每次约将节点数减半）；对于周期性规则网格（如 LRIM 晶格），则直接采用确定性的 $2\times 2$ 几何分块划分，仅利用拓扑划分而不向节点注入任何位置编码。

由于原图上的任意路径在商映射下都投影为粗图上长度不超过原长的路径，粗化映射关于最短路距离满足 1-Lipschitz 收缩性：

$$d_H(\mathrm{Pool}(u), \mathrm{Pool}(v)) \le d_L(u, v), \quad \forall u, v \in V_L$$

这一性质从几何上保证了粗图直径严格不大于原图（如图 3 所示，在 ECHO 与 RGG 上直径大幅收缩）。信息经由细图池化到粗图、在粗图上以更少步数跨越瓶颈、再反池化广播回细图，从而有效缓解随最短路距离指数恶化的拓扑过挤压，且整个预处理非参数、不增加每步前向的可学习开销。

**2. 双层嵌套循环更新与无损残差耦合：多时间尺度通信并防止细粒度表征退化**

单纯的平铺循环 MPNN 要跨越长直径仍需大量步数，而常见 U-Net 式池化/反池化架构会将细图状态覆写或直接拼接低分辨率特征，导致节点级精确信息流失。GHR 在每个全局循环步 $\mathcal{R}_W$ 中设计了两层权重共享的嵌套循环：外层在粗图上运行 $T_H$ 次高阶更新 $\mathcal{R}_{H,W_H}$，每次高阶更新之后，内层在细图上连续运行 $T_L$ 次低阶更新 $\mathcal{R}_{L,W_L}$。两个更新共享各自的单一消息传递层参数，并在聚合前用 RMSNorm 稳定长程迭代中的特征幅值：

$$\mathcal{R}_{H,W_H}(g_H, g_L) := g_H + \mathrm{MP}_{W_H}\!\left(\hat{g}_H + \mathrm{Pool}(\hat{g}_L),\, \mathbf{e}_H\right)$$

$$\mathcal{R}_{L,W_L}(g_H, g_L) := g_L + \mathrm{MP}_{W'_L}\!\left(f_L + \hat{g}_L + W''_L\,\mathrm{Unpool}(g_H),\, \mathbf{e}_L\right)$$

这里的两个细节至关重要：其一，编码后的原始节点特征 $f_L$ 在每一次细图更新中都原样残差注入，避免深层循环遗忘输入信息；其二，粗图状态仅通过可学习线性投影 $W''_L$ 以加法形式进入细图更新，绝不替换或覆盖细图隐状态。当 $W''_L = 0$ 时，GHR 严格退化为同等低阶步数的平铺循环 MPNN——这意味着层次结构在函数表达能力上是平铺循环模型的超集，即使粗化方案对某任务并无帮助，模型也能学会忽略粗图分支而非受其拖累。此外，框架对底层消息传递算子 $\mathrm{MP}_W$ 完全 agnostic，可直接插入 GCN、GIN、GINE 或 GatedGCN；针对需要感知迭代步数的任务（如 LRIM），还可选地在细图输入中加入步长索引 $(t_H, t_L)$ 的线性嵌入。

**3. 全局多步深度监督与推理时展开：稳定长程反向传播并突破训练感受野**

当模型需要模拟数十步的长程传播时，仅在最后一步施加监督极易遭遇梯度消失，同时单纯靠单层循环在测试时延长迭代步数（unrolling）常会导致范围内精度漂移。GHR 将完整的嵌套循环封装为全局步 $\mathcal{R}_W$ 并串行执行 $R$ 次，每次迭代都从当前细图状态 $h_L^{(r)}$ 通过共享任务读出层生成预测 $\hat{y}^{(r)}$，从而在时间维度上对隐状态施加锚定约束。

这种全局循环与嵌套层次的协同在测试时展现出独特优势：由于权重共享迫使模型学习步长不变的状态转移算子，推理时可直接增加内层步数 $T_L$（无需重新训练）来继续展开计算。消融实验证明，缺少全局循环锚定的普通循环 GIN 在推理展开时会牺牲范围内精度，而缺少粗图通道的全局循环模型在超出训练距离后收益有限；只有二者结合的 GHR 既能保持范围内高精度，又能把超出范围的误差压到最低。

### 一个完整示例
以 300–350 节点的随机几何图（RGG）单源最短路（SSSP）任务为例：训练时目标距离被截断在 21 跳以内，测试时则包含高达 40 跳的目标节点。预处理阶段先对输入图运行 2 轮 Graclus 池化，将粗图节点数压缩至约 $1/4$（簇内特征取 max 聚合），初始隐状态由两个可学习向量分别广播到细图与粗图所有节点。前向计算配置为 $R=2, T_H=3, T_L=5$：每个全局步先执行 1 次粗图更新，紧接着在细图上迭代 5 次，如此循环 3 轮，两个全局步累计完成 30 次细图更新与 6 次粗图更新，并在 $r=1, 2$ 处各输出一次节点距离预测参与训练损失。推理阶段，若测试路径超过 30 跳（超出平铺 30 层网络的物理感受野），只需将 $T_L$ 从 5 直接调大至 7（共 42 次细图步），即可在保持 0–21 跳范围内近零误差的同时，将 30–40 跳的 OOR 预测误差大幅压低。

### 损失函数 / 训练策略
训练采用覆盖全部 $R \times T_H \times T_L$ 展开步数的完整随时间反向传播（BPTT），并对每一步全局循环的输出计算中间监督损失（支持时间折扣因子 $\gamma \in (0,1]$，实际所有报告配置经超参搜索均采用等权 $\gamma=1$）：

$$\mathcal{L}_{\mathrm{total}} = \sum_{r=1}^{R} \gamma^{R-r}\,\mathcal{L}(\hat{y}^{(r)}, y)$$

推理时仅保留最后一步输出 $\hat{y}^{(R)}$。由于每步仅涉及细图与更小粗图上的单层消息传递，整体前向复杂度为 $O\!\left(R\cdot T_H\cdot T_L(|V_L|+|E_L|)\right)$，关于图规模严格线性。实验中使用较小隐维度（ECHO 上 $d=32$，LRIM 上 $d=256/300$，LRGB 按 500k 参数预算调节），除 LRGB 外普遍无需 dropout 或 weight decay 即可稳定收敛；同深度（30 步，$d=32$）单图推理耗时仅 0.168 ms，相对平铺 GIN（0.110 ms）开销极低，较 GPS（1.610 ms）快约 10 倍。

## 实验关键数据

### 主实验
论文在 ECHO（合成算法 + 分子化学）、ECHO-Synth 超出范围（OOR）划分、LRIM-hard（二维长程 Ising 晶格及 OOD 尺寸迁移）与 LRGB（PascalVOC-SP、Peptides-struct）上进行了系统评测（均报告 3 个随机种子的均值与标准差）。下表汇总 ECHO 标准评测、ECHO-Synth OOR 评测与 LRIM-hard 主结果：

| 数据集 / 任务 | 指标 | 本文最佳（GHR） | 对应平铺骨干 | 之前 SOTA | 相对之前 SOTA 提升 |
|---|---|---|---|---|---|
| ECHO-Synth SSSP | MAE ↓ | **0.035 ± 0.004** (GHR-GINE) | 2.234 ± 0.271 (GINE) | 0.121 ± 0.013 (GRIT) | 误差降低 71.1% |
| ECHO-Synth Ecc | MAE ↓ | **3.456 ± 0.041** (GHR-GINE) | 4.869 ± 0.092 (GINE) | 4.651 ± 0.020 (DRew) | 误差降低 25.7% |
| ECHO-Synth Diam | MAE ↓ | **0.749 ± 0.023** (GHR-GINE) | 1.630 ± 0.161 (GINE) | 1.014 ± 0.046 (GRIT) | 误差降低 26.1% |
| ECHO-Chem Charge ($10^{-3}$) | MAE ↓ | **5.400 ± 0.035** (GHR-GINE) | 7.176 ± 0.371 (GINE) | 6.109 ± 0.103 (SWAN) | 误差降低 11.6% |
| ECHO-Chem Energy | MAE ↓ | 7.152 ± 0.263 (GHR-GINE) | 23.558 ± 7.568 (GINE) | **5.257 ± 0.842** (GPS) | 第 2 名（线性复杂度最佳） |
| ECHO-SSSP OOR (22–40 跳) | MAE ↓ | **0.226 ± 0.051** (GHR-GINE) | — | 5.182 ± 0.058 (A-DGN) | 误差降低 95.6% |
| ECHO-Ecc OOR (31–40 跳) | MAE ↓ | **7.403 ± 0.214** (GHR-GINE) | — | 10.111 ± 0.092 (GRIT) | 误差降低 26.8% |
| ECHO-Diam OOR (31–40 跳) | MAE ↓ | **1.751 ± 0.100** (GHR-GINE) | — | 2.015 ± 0.048 (A-DGN) | 误差降低 13.1% |
| LRIM-16-hard | LogMSE ↓ | **-4.701 ± 0.031** (GHR-GatedGCN) | -3.844 ± 0.055 (GatedGCN) | -4.334 ± 0.065 (GPS-LapPE) | 提升 0.367 |
| LRIM-32-hard | LogMSE ↓ | **-4.852 ± 0.013** (GHR-GatedGCN) | -4.087 ± 0.238 (GatedGCN) | -4.134 ± 0.075 (GPS-RWSE) | 提升 0.718 |

此外，在 LRIM-16-hard 向更大晶格（32/64/128/256-hard）的零样本尺寸迁移中，GHR-GatedGCN（`-1.086 / -0.825 / -0.771 / -1.073`）与 GHR-GIN（`-1.085 / -0.843 / -0.770 / -1.066`）在全部尺寸上均优于所有基线，而各类 GPS 变体在 256-hard 上均直接 OOM；在 LRGB 的 PascalVOC-SP 上，GHR 使 GCN、GINE、GatedGCN 的测试 F1 分别从 `0.2078 / 0.2718 / 0.3880` 提升至 `0.2198 / 0.3001 / 0.4017`，在 Peptides-struct 上亦稳定优于或持平对应平铺骨干。

### 消融实验
论文从「循环与层次组件拆解」（RGG-SSSP，图 5）和「粗化算子与压缩比选择」（LRIM-16-hard 表 13、ECHO-SSSP 表 14）两个维度做了详尽消融。下表汇总粗化策略消融结果（ECHO-SSSP 使用 $R=2, T_H=3, T_L=3$ 共 18 步细图更新，刻意限制细图感受野以隔离粗图贡献；LRIM-16-hard 使用 GHR-GatedGCN，$R=1, T_H=3, T_L=3$）：

| 配置（粗化策略） | LRIM-16-hard LogMSE ↓ | ECHO-SSSP 0–18 跳 MAE ↓ | ECHO-SSSP 19–40 跳 MAE ↓ | 说明 |
|---|---|---|---|---|
| 完整模型（几何 2×2 分块 / Graclus $k=2$） | **-4.701 ± 0.031** | **0.218 ± 0.036** | **1.113 ± 0.106** | 适度压缩（约 1/4 节点）效果最优 |
| 较轻压缩（Graclus $k=1$） | — | 0.348 ± 0.023 | 1.130 ± 0.060 | 距离收缩略弱，近程略差于 $k=2$ |
| 较重压缩（几何 4×4 分块 / Graclus $k=5$） | -4.098 ± 0.012 | 0.455 ± 0.082 | 1.479 ± 0.115 | 过度压缩导致空间分辨率下降 |
| 极端压缩（Graclus $k=10$，坍缩为单节点） | — | 0.305 ± 0.010 | 3.060 ± 0.246 | 退化至与无粗图流相当（19–40 跳差约 2.75 倍） |
| 随机划分（1/4 节点数） | -3.669 ± 0.009 | 0.364 ± 0.008 | 2.490 ± 0.139 | LRIM 上因高粗图度（14.2）仍有效，但破坏距离任务 |
| 无粗图流（平铺循环基线） | -2.294 ± 0.020 | 0.305 ± 0.022 | 3.040 ± 0.006 | 超出细图感受野后性能急剧崩塌 |

### 关键发现
- **粗图流是突破感受野的核心杠杆，循环结构则是 OOR 外推的前提**：在 RGG-SSSP 受控消融（训练 ≤21 跳、测试至 40 跳、预算 30 步）中，去除权重共享的 DeepGHR 与深层 GIN 在超过 21 跳后立即失效（尽管拥有 30 跳物理感受野）；而加入权重共享循环后模型开始具备跨出 21 跳的能力，叠加粗图流与全局循环后，GHR 在 30 跳处 MAE 仍低于 1.0，且在推理展开至 42 步时成为唯一同时维持 IR 精度与最低 OOR 误差的变体。
- **粗化方案需匹配任务几何结构，但最坏情况安全退化**：在依赖全局自旋求和的 LRIM 上，即便是随机划分也能借更稠密的粗图（平均度 14.2）大幅优于平铺基线，而贴合晶格对称性的 $2\times 2$ 分块进一步把 LogMSE 从 -3.630 推至 -4.701；但在依赖精确最短路的 ECHO-SSSP 上，随机划分会制造伪捷径，远不如保留拓扑邻近性的 Graclus（$k=2$）。当粗化过度（$k=10$ 坍缩为单点）时，误差回到与无粗图流一致，验证了 $W''_L=0$ 可安全退化为平铺循环模型的理论性质。
- **无需位置编码即超越带 PE 的图 Transformer**：在 LRIM-16-hard（仅 9 步细图更新，小于晶格直径 16）和 LRIM-32-hard（18 步）上，不输入任何位置编码的 GHR-GatedGCN 依然显著超越带 LapPE/RWSE 的 GPS，甚至优于受限于局部邻域的理论 oracle，证明粗图流实质性拓展了有效感受野。

## 亮点与洞察
- **形式化区分「范围内」与「超出范围」长程泛化**：作者通过固定图尺寸分布、仅截断目标距离的受控实验，干净地把「模型深度不够导致的欠覆盖」与「训练未见过更长交互距离导致的 OOR 退化」剥离开来，揭示了 GPS 等全局注意力模型在 OOR 下的隐蔽脆弱性。
- **非破坏性加法残差耦合保证表达力单调不降**：粗图状态只通过可学习矩阵 $W''_L$ 累加进细图更新而非覆盖细图隐状态，既避免了传统池化/反池化的信息瓶颈，又以极简代数结构保证 GHR 严格包含平铺循环 MPNN，从设计上消除了「选错粗化反而变差」的风险。
- **多时间尺度嵌套循环与通用骨干即插即用**：将粗图慢变通道与细图快变通道解耦，并保持对底层 $\mathrm{MP}_W$ 的完全兼容，使这一思想可直接迁移至分子动力学模拟、PDE 网格求解器、大规模芯片布线或城市交通网络等兼具局部精细结构与长程耦合的图学习任务中。

## 局限与展望
- **缺乏大规模真实 OOR 基准**：正如作者在附录 E 中承认的，当前能够在控制其他分布因素的前提下系统调节交互距离的大规模真实图数据集依然稀缺，OOR 验证主要依托 RGG 与 ECHO-Synth 的目标掩码划分。
- **仅限于两层静态层次与手动选择压缩比**：当前 GHR 只有细图与粗图两级，且 Graclus 迭代次数 $k$ 或分块大小 $b$ 需按任务手动调参；当图直径极大（如数百跳）时，两级粗化仍需较多循环步数，未来自然可以扩展为多级金字塔循环或自适应确定粗化层级。
- **缺乏关于表达力与有效感受野的严格理论刻画**：权重共享限制了每步只能应用相同的转移算子，而粗图流放大了单步覆盖距离；二者的组合究竟对应怎样的可表达函数类、在何种图拓扑下能保证 OOR 零误差外推，仍有待进一步理论分析。
- **步长条件化与化学能量任务上的权衡**：步长嵌入 $W_L^{\mathrm{time}}(t_H, t_L)$ 仅在 LRIM 上被超参搜索选中，但引入显式步索引可能与推理时任意展开（unrolling）存在张力；此外在 ECHO-Chem Energy 等强全局连续交互任务上，GHR-GINE（7.152）仍略逊于二次复杂度的 GPS（5.257），结合轻量全局汇总或自适应池化权重值得探索。

## 相关工作与启发
- **vs 图 Transformer（GPS / GRIT）**：GPS 与 GRIT 通过全连接自注意力实现一步全局通信，在 ECHO-Chem Energy 等小图全局回归任务上表现强劲，但 $O(|V|^2)$ 复杂度使其在大图（如 LRIM-256-hard）上直接 OOM，且固定深度导致其在 ECHO-Synth OOR 评测中大幅崩塌；GHR 保持线性复杂度，推理快约 10 倍且 OOR 误差大幅领先。
- **vs 图重连与虚拟节点（DRew / GatedGCN-VNG）**：DRew 通过动态延迟重连缩短路径，虚拟节点通过全局中继汇集信息，但都会改动原始图拓扑或在单一全局节点处形成瓶颈；GHR 原封不动保留细图拓扑，通过结构化商图提供多节点并行的高速通道。
- **vs 平铺循环与动力学 GNN（A-DGN / GraphCON / SWAN）**：A-DGN 等受动力系统启发的循环 GNN 通过保能/非耗散更新缓解过挤压与梯度消失，但在跨越大直径图时每步仍只推进 1 跳，因而受限于细图传播步数；GHR 在权重共享循环之外引入粗图距离收缩，在 ECHO-SSSP OOR 上将 MAE 从 A-DGN 的 5.182 压低至 0.226。
- **vs 传统层次图池化（DiffPool 等）**：经典层次池化通常为图级分类设计，在粗化-反池化过程中容易损失节点级定位精度且多为固定深度；GHR 采用无损残差注入把粗图状态仅作为细图更新的辅助输入，同时借助嵌套循环持续双向交互，兼顾了节点级与图级长程任务。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 巧妙提出「超出范围泛化（OOR）」评测视角，并将多时间尺度嵌套循环与无损商图粗化简洁结合。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖受控 OOR 分析、ECHO、LRIM 及 OOD 迁移、LRGB、粗化消融与效率实测，逻辑闭环扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、公式克制准确、实验拆解层层递进，对失败边界与退化条件的讨论坦诚透彻。
- 价值: ⭐⭐⭐⭐⭐ 框架极简、线性复杂度且即插即用，能稳定增强各类主流 MPNN 骨干，对长程图建模具有很高实用与启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Towards Quantifying Long-Range Interactions in Graph Machine Learning: A Large Graph Dataset and a Measurement](../../ICLR2026/graph_learning/towards_quantifying_long-range_interactions_in_graph_machine_learning_a_large_gr.md)
- [\[ICML 2025\] On Measuring Long-Range Interactions in Graph Neural Networks](../../ICML2025/graph_learning/on_measuring_long-range_interactions_in_graph_neural_networks.md)
- [\[ICLR 2026\] LRIM: a Physics-Based Benchmark for Provably Evaluating Long-Range Capabilities in Graph Learning](../../ICLR2026/graph_learning/lrim_a_physics-based_benchmark_for_provably_evaluating_long-range_capabilities_i.md)
- [\[NeurIPS 2025\] Sketch-Augmented Features Improve Learning Long-Range Dependencies in Graph Neural Networks](../../NeurIPS2025/graph_learning/sketch-augmented_features_improve_learning_long-range_dependencies_in_graph_neur.md)
- [\[ICLR 2026\] Improving Long-Range Interactions in Graph Neural Simulators via Hamiltonian Dynamics](../../ICLR2026/graph_learning/improving_long-range_interactions_in_graph_neural_simulators_via_hamiltonian_dyn.md)

</div>

<!-- RELATED:END -->
