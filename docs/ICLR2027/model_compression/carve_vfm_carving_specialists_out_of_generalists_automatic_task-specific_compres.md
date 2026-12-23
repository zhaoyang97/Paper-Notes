---
title: >-
  [论文解读] Carve VFM: Carving Specialists out of Generalists, Automatic Task-Specific Compression of Vision Foundation Models
description: >-
  [ICLR 2027][模型压缩][结构化剪枝] 本文提出 Carve VFM，在给定参数预算与少量校准样本下，通过联合搜索层间容量分配与注意力剪枝算子，并结合可恢复损伤评估与可合并的闭式低秩修复，无需重新训练骨干即可从预训练视觉基础模型中雕琢出紧凑稠密的任务专用编码器，在 7/8 组结构化剪枝设定中取得最高平均精度并带来 1.3–2.0 倍 GPU 吞吐提升。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "结构化剪枝"
  - "视觉基础模型"
  - "低秩修复"
  - "任务特化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Carve VFM: Carving Specialists out of Generalists, Automatic Task-Specific Compression of Vision Foundation Models

**会议**: ICLR 2027  
**arXiv**: [2610.16813](https://arxiv.org/abs/2610.16813)  
**OpenReview**: [https://openreview.net/forum?id=mztlVxoA85](https://openreview.net/forum?id=mztlVxoA85)  
**领域**: 模型压缩  
**关键词**: 结构化剪枝, 视觉基础模型, 模型压缩, 低秩修复, 任务特化  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/](https://papernotes.org/ICLR2027/model_compression/carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/)  

## 一句话总结
本文提出 Carve VFM，在给定参数预算与少量校准样本下，通过联合搜索层间容量分配与注意力剪枝算子，并结合可恢复损伤评估与可合并的闭式低秩修复，无需重新训练骨干即可从预训练视觉基础模型中雕琢出紧凑稠密的任务专用编码器，在 7/8 组结构化剪枝设定中取得最高平均精度并带来 1.3–2.0 倍 GPU 吞吐提升。

## 研究背景与动机
视觉基础模型（Vision Foundation Models, VFMs）如 DINOv3 和 MetaCLIP-2 凭借极强的跨任务通用表征能力成为视觉下游任务的默认起点，但在实际部署时，这种“通用性”反而变成沉重的推理负担——一个涵盖广泛视觉世界的庞大编码器最终往往只服务于识别汽车型号或病理组织这类窄域任务。全量微调或 LoRA 等参数高效微调虽然能让模型适配目标任务，却丝毫不减少推理时的计算与显存开销；知识蒸馏固然能产出轻量学生模型，但需要昂贵的教师引导训练流程。相比之下，结构化剪枝直接裁掉完整的 MLP 通道或注意力头，天然输出更小的稠密模型，是实现 VFM 任务特化更直接的路径。

然而，当压缩比例拉高到激进区间时，现有的结构化剪枝方法（如 FLAP、SnapViT、CORP 或依赖单层重要性排序的准则）普遍出现严重掉点，根源在于它们把“子网选择”和“损失修复”拆成了互不沟通的两个阶段。一方面，局部重要性指标只能排出一层内谁相对不重要，却无法指导不同层之间应该如何按任务敏感度分配预算，也无法判断某一层该剪掉整个注意力头还是在各头内部均匀缩窄；另一方面，紧预算下难免删掉真正有用的结构，此时删掉某组通道的代价不仅取决于它原本有多重要，更取决于它丢失的贡献能否从保留下来的结构中重构出来。更棘手的是，若在搜索过程中对成千上万个候选子网逐一实际裁剪、修复并评估下游精度，计算开销根本无法承受，而廉价的局部代理分数又容易忽略跨层耦合与任务判别边界的保持。

作者由此切入，把 VFM 任务特化重新建模为“分配—算子—可恢复性”三者耦合的约束搜索问题，让搜索阶段直接感知结构被裁后的可修复程度，并用小规模留出审计在局部代理失灵时及时接管。**核心 idea：在显式参数预算下，用进化搜索联合优化逐层 MLP/注意力保留比例与注意力裁剪算子，以缓存的条件可恢复损伤和自适应留出任务审计共同指导选型，再通过迭代闭式低秩修正将丢失行为无损合并回保留权重，单卡数分钟内产出无额外分支的稠密专用模型。**

## 方法详解

### 整体框架
Carve VFM 接收一个冻结的预训练 VFM、少量目标任务校准集 $\mathcal{C}$（每任务仅 512 张类别均衡样本）和目标参数预算 $B$，经过三个串联阶段输出一个满足参数约束的稠密任务专用编码器。第一阶段仅对冻结模型跑一次前向与反向传播，缓存二阶输入统计量、任务梯度重要性与参考激活；第二阶段在逐层容量分配和注意力裁剪算子的混合搜索空间中执行进化搜索，由可恢复损伤局部评分与自适应全局留出审计共同驱动；第三阶段按最优配置物理裁剪张量维度，并用闭式低秩修正修复丢失的输出贡献，直接合并进保留权重中（可选再接端到端微调）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：冻结 VFM + 512 校准样本 + 参数预算 B"] --> B["一次性统计缓存<br/>二阶 Gram 矩阵 / 梯度 / 参考激活"]
    B --> C["任务感知联合搜索空间<br/>逐层 MLP 与注意力保留率 + H/C 算子"]
    C --> D["可恢复损伤局部评分<br/>查表累计条件重构误差"]
    D -->|排名一致则继续局部进化| C
    D -->|相关性低或遗憾高触发切换| E["自适应全局审计<br/>留出线性探针精度引导与重排"]
    E --> F["可合并闭式低秩修复<br/>物理裁剪 + SVD 岭回归修正合并"]
    F --> G["输出：参数量 ≤ B 的标准稠密专用模型"]
```

### 关键设计

**1. 任务感知联合搜索空间：打破均匀分配并区分两种注意力裁剪算子**

不同视觉任务对网络深度的依赖模式截然不同——例如纹理与细粒度识别高度依赖浅层细节，而通用语义更偏重高层抽象——因此按固定比例在各层均匀剪枝往往次优。Carve VFM 为每个 Transformer 层独立分配 MLP 保留率、注意力保留率以及一个离散的注意力裁剪算子 $o_l \in \{\mathrm{H}, \mathrm{C}\}$。所有候选架构在评估前都会通过统一平移与二分法严格投影到目标参数预算 $B$ 内，并把连续保留率截断在 $[0.05, 1]$，杜绝搜索靠“悄悄多留参数”作弊。

在注意力层的处理上，作者设计了两种互补算子。算子 $\mathrm{H}$（整头裁剪）直接移除完整的注意力头，将压缩量集中在少数冗余头上；算子 $\mathrm{C}$（成对列裁剪）则保留全部注意力头，分别在 $Q/K$（成对保持旋转位置编码维度）和 $V/O$（成对匹配值与输出坐标）内部缩窄每个头的维度。当浅层几乎没有整头冗余时，算子 $\mathrm{C}$ 允许把参数削减平摊到所有头中，避免“一刀切掉关键头”引发的表征崩溃。

**2. 可恢复损伤与自适应全局审计：兼顾搜索速度与跨层判别力**

传统幅值或梯度剪枝忽略了“保留权重可以代偿被删通道”这一事实。借鉴 Optimal Brain Compression（OBC）的思路，Carve VFM 在第一阶段缓存投影输入的正则化 Gram 矩阵 $G = Z^\top Z / n + \lambda I$，衡量删掉某组结构 $\mathcal{I}$（MLP 通道、注意力头或 $V/O$ 坐标）后、在最优重拟合保留权重前提下仍无法挽回的局部损伤：

$$
d(\mathcal{I}) = \operatorname{tr}\!\left(W_{:\mathcal{I}}\left[G_{\mathcal{I}\mathcal{I}}^{-1}\right]^{-1}W_{:\mathcal{I}}^\top\right)
$$

通过贪心迭代移除并用 Schur 补在线更新 $G^{-1}$，系统在搜索前就为每层每种算子缓存好嵌套移除顺序与累计损伤曲线 $E_l^{o}(k)$（$Q/K$ 旋转对因双线性作用单独按对注意力 logits 的扰动排序）。于是进化搜索评估候选架构 $\mathbf{a}$ 时，只需做一次零前向开销的查表求和 $\mathcal{Q}_{\mathrm{local}}(\mathbf{a}) = -\sum_l E_l^{o_l}(k_l)$。

由于逐层求和的局部代理无法刻画跨层耦合和下游分类边界的变化，作者加入了自适应全局审计机制。系统按局部排名分层抽样 12 个候选，实际执行裁剪修复并在校准集的多次分层划分上训练正则化线性探针计算留出精度。一旦局部排名与留出精度的 Spearman 相关系数低于 0.35，或局部最优候选的归一化留出遗憾超过 0.03，算法就判定局部代理失真，自动切换为由留出精度直接引导后续有上限的进化搜索；无论是否切换，最终的 20 个入围架构都会由五次重复划分的全局留出精度做终审重排。

**3. 可合并闭式低秩修复：将丢失输出折叠回稠密权重且零额外推理分支**

确定最优子网后，第三阶段先沿“生产者—消费者”成对索引物理切片缩小各线性层矩阵（MLP 的上/下投影、注意力的 $Q/K/V/O$ 投影及对应偏置），再针对被删结构 $\mathcal{I}$ 造成的输出缺失 $Y_{\mathcal{I}} = Z_{\mathcal{I}} W_{\mathcal{I}}^\top$，直接利用保留激活 $Z_{\mathcal{S}}$ 在降维后的空间里求解岭回归闭式解，并做截断奇异值分解（秩 $r$）以抑制过拟合：

$$
\Delta W^\star = Y_{\mathcal{I}}^\top Z_{\mathcal{S}}\left(Z_{\mathcal{S}}^\top Z_{\mathcal{S}} + \lambda I\right)^{-1}, \qquad W_{\mathrm{merged}} = W_{\mathcal{S}} + \operatorname{SVD}_r(\Delta W^\star)
$$

不同于 EoRA 等后处理补偿方法挂接额外的低秩旁路，这里的低秩因子只在求解和截断时临时存在，随后直接加回缩小后的稠密矩阵 $W_{\mathcal{S}}$，残差均值则折入现有偏置。对于算子 $\mathrm{C}$ 下呈双线性影响的 $Q/K$ 投影，作者额外采用面向原始 pre-softmax logits 的交替岭回归更新，并仅在降低端到端校准特征误差时才保留该更新。最终产物不含任何掩码、旁路或稀疏算子，可直接以标准稠密 Transformer 形态高速推理。

### 损失函数 / 训练策略
Carve VFM 的核心压缩流程完全免骨干反向传播训练。进化搜索设置种群大小 20（保留 8 个精英）、最多 12 代（连续 4 代无提升早停）、候选评估上限 120–200；连续保留率变异标准差 $\sigma = 0.08$，注意力算子翻转概率 0.18，交叉以整层决策为单位交换。闭式修复的岭回归正则系数 $\lambda = 10^{-4}$，DINOv3 ViT-S/B 的截断秩 $r=128$，MetaCLIP-2 ViT-B 与 DINOv3 ViT-L 取 $r=256$。

主评估协议在完成裁剪修复后冻结骨干，在目标任务全量训练集上用 AdamW（批大小 32，学习率 $10^{-3}$，权重衰减 $10^{-4}$）训练全新线性分类头 10 个 epoch，在 3 个随机种子（17、42、91）上报告平均精度。可选的全量微调协议不再重跑搜索，直接以骨干学习率 $10^{-5}$（权重衰减 $10^{-2}$）与分类头学习率 $10^{-3}$ 端到端微调 10 个 epoch。在单张 RTX PRO 6000 Blackwell GPU 上，涵盖加载、搜索、修复与线性探针的端到端耗时平均仅需 5.3 分钟（ViT-S/B）、7.6 分钟（MetaCLIP-2 ViT-B）和 16.4 分钟（ViT-L）。

## 实验关键数据

### 主实验
实验覆盖 4 个源模型（DINOv3 ViT-S/B/L 与 MetaCLIP-2 ViT-B）和 12 个视觉分类基准（通用、细粒度、纹理/场景、医学四大类）。下表汇总表 1 中温和与激进两种参数预算下的 12 任务冻结骨干线性探针平均精度（%）：

| 源模型（原始规模 / 全量精度） | 预算 | BlockDrop | FLAP | CORP | SliceGPT | OSSCAR | SVD-LLM | Carve VFM |
|---|---|---|---|---|---|---|---|---|
| DINOv3 ViT-S/16（21.6M / 87.2） | 14M | 46.2 | 59.1 | 83.1 | 53.6 | 77.6 | 76.3 | **85.8** |
| DINOv3 ViT-S/16（21.6M / 87.2） | 6M | 33.8 | 32.7 | 34.2 | 40.5 | 40.7 | 39.7 | **49.5** |
| DINOv3 ViT-B/16（85.7M / 90.6） | 60M | 52.9 | 77.0 | 87.3 | 88.1 | 88.6 | 89.7 | **90.8** |
| DINOv3 ViT-B/16（85.7M / 90.6） | 20M | 26.7 | 34.3 | 34.1 | 42.8 | 45.5 | 51.0 | **54.3** |
| MetaCLIP-2 ViT-B/16（85.8M / 87.9） | 60M | 46.0 | 58.6 | 83.6 | 84.6 | 84.8 | 80.6 | **86.6** |
| MetaCLIP-2 ViT-B/16（85.8M / 87.9） | 20M | 32.3 | 39.6 | 37.8 | **53.4** | 41.3 | 43.5 | 48.6 |
| DINOv3 ViT-L/16（303.1M / 91.7） | 200M | 69.3 | 86.6 | 88.8 | 90.2 | 86.2 | **91.7** | **91.7** |
| DINOv3 ViT-L/16（303.1M / 91.7） | 100M | 37.5 | 51.6 | 59.9 | 77.7 | 66.4 | **84.9** | 83.7 |

在全量微调对比中（10 epoch 协议），从 DINOv3 ViT-S 雕琢出的 14M 专用模型取得 12 任务宏平均 **88.1%**，领先最强原生紧凑架构 ConvNeXt-Pico（8.5M，85.8%）达 **2.3 个百分点**，也明显高于 PoolFormer-S12（11.4M，83.7%）与 ResNet-50（23.5M，82.0%）。

### 消融实验
为解耦“搜索”与“修复”的各自贡献，作者在 DINOv3 ViT-S 的 CIFAR-100、CUB-200 与 BloodMNIST 上对比了均匀分配和 FLAP 子网在有无闭式修复时的三任务平均精度（%）：

| 配置 | 14M 预算均值 | 6M 预算均值 | 说明 |
|---|---|---|---|
| Uniform（无修复） | 31.7 | 31.5 | 均匀剪枝且不做权重重构 |
| FLAP（无修复） | 28.2 | 26.6 | FLAP 子网且不做权重重构 |
| FLAP + 闭式修复 | 63.5 | 36.7 | 加入同款修复后大幅回血 |
| Uniform + 闭式修复 | 78.2 | 47.7 | 修复贡献了最主要的基础增益 |
| Carve VFM（完整模型） | **85.4** | **54.3** | 联合搜索再额外提升 +7.2 / +6.6 个百分点 |

部署效率方面，表 11 在 ViT-L/16（224×224 输入）上对比了 CPU（AMD EPYC 9754，FP32，batch 16）与 GPU（RTX PRO 6000 Blackwell，BF16，batch 64）的实际推理表现：

| 模型与预算 | GFLOPs | CPU 吞吐（img/s） | GPU 吞吐（img/s） | GPU batch-1 延迟（ms） | GPU 峰值显存（MiB） |
|---|---|---|---|---|---|
| ViT-L/16（303.1M 全量） | 125.68 | 7.4 | 1371 | **10.06** | 934 |
| SVD-LLM（200M） | 84.17 | 9.3 | 1026 | 13.24 | 738 |
| Carve VFM（200M） | 83.49 | 14.2 | 1722 | 10.82 | 689 |
| SVD-LLM（100M） | 43.96 | 10.4 | 1533 | 13.43 | 546 |
| Carve VFM（100M） | **42.87** | **23.4** | **2708** | 10.85 | **454** |

### 关键发现
- **修复打底、搜索拉高上限**：消融清楚表明，闭式低秩修复能把 14M 均匀剪枝的精度从 31.7% 拉到 78.2%，在此基础上引入任务感知容量与算子搜索又进一步抬升 7.2 个百分点至 85.4%，说明“选一个更好修的子网”比盲目套后处理更有效。
- **压缩越狠、模型越大，越依赖全局审计**：自适应审计在 DINOv3 ViT-S/B 温和预算下仅有 26% 的运行触发向全局留出精度的切换，但到紧预算升至 51%，在 MetaCLIP-2 上达 79%，在 ViT-L 上更是达到 89%，证明局部可加代理在强压缩、跨模态预训练表征或深层大模型中更容易失真。
- **自动发现的跨任务架构规律**：纹理/场景和细粒度任务倾向保留更多浅层 MLP 容量以维系低级细节，而医学任务更接近各层均匀分配；此外，绝大多数参数削减来自 MLP，浅层几乎不剪整个注意力头，而是偏好用 $\mathrm{C}$ 算子在所有头内分摊削减。
- **稠密窄化显著优于串行低秩分解**：即便在 ViT-L 100M 上 SVD-LLM 精度略高 1.2 个百分点（84.9% vs 83.7%），但 SVD-LLM 把每层拆成两步串行矩阵乘，导致相同参数预算下 Carve VFM 的 CPU 吞吐高出 1.5–2.3 倍、GPU 吞吐高出 1.4–1.8 倍且显存再降 7–17%。

## 亮点与洞察
- **把“可恢复性”前置进架构搜索**：以往方法先按局部重要性剪完再事后打补丁，本文直接把 OBC 条件重拟合损伤做成零前向成本的查找表来驱动进化搜索，使搜索自然偏向“失去后容易被剩余通道重建”的结构。
- **自适应“局部查表 + 全局审计”两级评价体系**：只用 12 个分层抽样候选的 Spearman 相关系数与留出遗憾就能低成本探测局部代理是否失效，既保住了分钟级搜索速度，又避免了激进压缩下代理失灵翻车，这套门控审计思路很容易迁移到 LLM 剪枝或混合精度量化搜索中。
- **无额外推理分支的可合并低秩修复**：直接在裁剪后的降维坐标空间求解低秩岭回归修正并合并回原权重矩阵，既享有 SVD 截断带来的正则化防过拟合收益，又彻底规避了低秩分解或旁路适配器带来的额外算子启动开销。

## 局限与展望
- **任务形态与校准数据依赖**：目前所有验证都集中在 224×224 图像分类任务，且依赖每任务 512 张带标签校准样本；如何推广到检测/分割等密集预测、多模态 VLM 以及无标签自监督校准仍是待解问题。
- **极端压缩与单图延迟短板**：在极端预算（如 ViT-S 6M）下，冻结骨干在细粒度任务上精度仍显著退化（CUB 18.5%、Cars 10.2%），且紧预算跨种子方差偏大；此外，GPU 上批处理吞吐虽提升 1.3–2.0 倍，但 batch-1 单图延迟反而比未压缩 ViT-L 高出 6.5%–7.9%（10.71–10.85 ms vs 10.06 ms），说明非均匀窄化宽度在单图小核调度下存在延迟开销。
- **相对紧凑模型与一次剪枝的权衡**：全量微调优势与预算强相关，10M 雕琢模型（82.9%）已低于更小的原生 ConvNeXt-Pico（8.5M，85.8%）；同时每任务 5–16 分钟的搜索开销高于单次启发式剪枝，需结合目标部署的推理总量评估回本周期。

## 相关工作与启发
- **vs CORP / FLAP / OSSCAR**：这些方法都属于免重训或一次性结构化剪枝，但大多将结构选择与权重补偿解耦，且缺乏按任务自动分配逐层容量与区分整头/列内注意力裁剪的联合搜索；Carve VFM 将三者耦合，在 7/8 组设定中超越全部稠密结构化剪枝基线。
- **vs SVD-LLM / SliceGPT**：SVD-LLM 通过奇异值分解把线性层拆成两段串行低秩因子，在超大模型极端压缩（如 ViT-L 100M）下精度很有竞争力，但会引入额外层与访存开销、吞吐明显落后；SliceGPT 通过正交变换裁剪残差流维度，在 MetaCLIP-2 20M 上反超 Carve VFM（53.4% vs 48.6%），但在 DINOv3 细粒度任务上掉点剧烈。
- **vs EoRA**：EoRA 同样用校准集上的低秩修正弥补剪枝误差，但它是纯事后补偿且保留额外低秩分支；Carve VFM 将可恢复性融入搜索前端，并将低秩修正直接合并进缩小后的稠密矩阵，推理零额外结构开销。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将逐层容量分配、双注意力裁剪算子、可恢复损伤查表与自适应全局审计有机耦合，且低秩修复可完全合并回稠密权重，系统设计非常扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 个主流 VFM 骨干、12 个跨领域基准、3 种预算、全量微调对比以及真实的 CPU/GPU 吞吐、显存和单图延迟评测，并诚实披露了反例与短板。
- 写作质量: ⭐⭐⭐⭐☆ 问题拆解清晰（分配、可恢复性、评估三大缺口层层递进），公式与工程细节交代明确，附录完整规范。
- 价值: ⭐⭐⭐⭐☆ 无需重训骨干即可在单卡数分钟内从通用 VFM 雕出高速部署的稠密专用模型，对边缘视觉部署与任务特化具有很强的实用参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] PRISM: Synergizing Vision Foundation Models via Self-Organized Expert Specialization](../../ICML2026/model_compression/prism_synergizing_vision_foundation_models_via_self-organized_expert_specializat.md)
- [\[ICLR 2026\] Adaptive Nonlinear Compression for Large Foundation Models](../../ICLR2026/model_compression/adaptive_nonlinear_compression_for_large_foundation_models.md)
- [\[ICML 2026\] End-to-End Compression for Tabular Foundation Models](../../ICML2026/model_compression/end-to-end_compression_for_tabular_foundation_models.md)
- [\[ICLR 2026\] UNITE: Universal Knowledge Integration from Task-Specific Experts](../../ICLR2026/model_compression/unite_universal_knowledge_integration_from_task-specific_experts.md)
- [\[CVPR 2026\] SigLino: Efficient Multi-Teacher Distillation for Agglomerative Vision Foundation Models](../../CVPR2026/model_compression/siglino_efficient_multi-teacher_distillation_for_agglomerative_vision_foundation.md)

</div>

<!-- RELATED:END -->
