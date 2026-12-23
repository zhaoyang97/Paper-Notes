---
title: >-
  [论文解读] Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs
description: >-
  [ICLR 2027][VLM Efficiency][视觉 token 剪枝] 针对现有训练无关视觉 token 剪枝在通用 VQA 上看似无损、但在 OCR 与视觉定位等细粒度任务上严重崩塌的问题，本文提出训练无关的两阶段混合粒度剪枝方法 Bifocal：在进入 LLM 前分别分配预算保留查询聚焦证据、图像固有证据与残差池化粗粒度上下文，在 LLM 内部再结合局部密度加权注意力进一步剪枝，在仅保留约 1/4 视觉 token 时于三个主流 MLLM 家族的五大能力组全部维持 90% 以上性能。
tags:
  - "ICLR 2027"
  - "VLM Efficiency"
  - "视觉 token 剪枝"
  - "多模态大语言模型"
  - "混合粒度"
  - "训练无关"
  - "视觉定位"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_efficiency/bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_efficiency/bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs

**会议**: ICLR 2027  
**arXiv**: [2610.18399](https://arxiv.org/abs/2610.18399)  
**OpenReview**: [https://openreview.net/forum?id=NNNxGpgVJ3](https://openreview.net/forum?id=NNNxGpgVJ3)  
**代码**: [https://github.com/EIT-NLP/Bifocal](https://github.com/EIT-NLP/Bifocal)  
**领域**: VLM Efficiency  
**关键词**: 视觉 token 剪枝, 多模态大语言模型, 混合粒度, 训练无关, 视觉定位  
**网页版**: [https://papernotes.org/ICLR2027/vlm_efficiency/bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/](https://papernotes.org/ICLR2027/vlm_efficiency/bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/)  

## 一句话总结
针对现有训练无关视觉 token 剪枝在通用 VQA 上看似无损、但在 OCR 与视觉定位等细粒度任务上严重崩塌的问题，本文提出训练无关的两阶段混合粒度剪枝方法 Bifocal：在进入 LLM 前分别分配预算保留查询聚焦证据、图像固有证据与残差池化粗粒度上下文，在 LLM 内部再结合局部密度加权注意力进一步剪枝，在仅保留约 1/4 视觉 token 时于三个主流 MLLM 家族的五大能力组全部维持 90% 以上性能。

## 研究背景与动机
视觉 token 剪枝已成为加速多模态大语言模型（MLLM）推理的主流手段，不少近期方法在常见通用 VQA 基准上用不到四分之一的视觉 token 即可保留 95% 以上的原始精度，让人误以为视觉冗余已经基本解决。然而本文在 LLaVA-1.5-7B、Qwen2.5-VL-7B 与 LLaVA-NeXT-7B 三个模型家族上，系统评测了 10 种代表性方法（包括 FastV、PDrop、VisionZip、DART、Nüwa、HiPrune、EADP、SID、VLM-Pruner 等）覆盖通用 VQA、推理、OCR/文档理解、目标幻觉与视觉定位五大能力组的 14 个基准（共 20 项评测），却揭示出严峻的失衡：通用 VQA 非常宽松，随机保留或简单池化就能保住大半分数，但一到细粒度任务，众多强基线便断崖式下跌。例如在 LLaVA-1.5-7B 上保留三分之一 token 时，HiPrune、EADP 和 SID 的通用平均保持在 93.9%–98.1%，定位精度却只剩 9.5%–14.0%；Nüwa 在 11% token 预算下 OCRBench 也从 314 跌至 152。

作者把这种跨任务崩塌追溯到现有训练无关范式的两个结构性缺陷：几乎所有方法都试图构造一个统一的重要性打分，再按单一排序保留 top-K 个原始 patch。首先，单一排序天然导致保留证据同质化——即便分数融合了图像和文本线索，所有 token 仍在同一榜单竞争，预算总会流向排序偏好的那一类区域；但实证分析表明，图像驱动（CLS 注意力）与问题驱动（词相似度）选出的区域高度互补，OCR 依赖前者而视觉定位依赖后者，简单把预算对半分就能在全部任务上贴近两者的上包络线。其次，子集式剪枝破坏了视觉序列的「双重完整性」：稀疏且不规则的残留 patch 既打碎了全局空间位置结构（位置完整性），又丢弃了其余区域的视觉信息（内容完整性）。令人意外的是，即使在 RefCOCO testA 上精准保留真实目标框内的全部 144 个 patch，Acc@0.5 也只有 39.1%，而把其中 64 个名额换成覆盖全图的区域平均池化 token 后，精度直接跃升至 63.0%，逼近未剪枝的 64.5%。

既然瓶颈在于「保留集合由什么构成」而非仅仅「打分够不够准」，单纯改良单一打分函数无法根治问题。**核心 idea：打破单一排序的原生 patch 子集范式，用训练无关的混合粒度框架显式分配预算给三类互补表征——查询聚焦细粒度证据、图像固有细粒度证据与覆盖全图的残差池化粗粒度上下文——并配合 LLM 内部的局部密度加权注意力进行两阶段剪枝。**

## 方法详解

### 整体框架
Bifocal 采用训练无关的两阶段流程，在进入 LLM 前（Stage 1）把完整的视觉 patch 序列重构成「细粒度原生 patch + 粗粒度池化 token」的混合粒度序列，再在 LLM 中间层（Stage 2）根据融合问题语义后的跨模态注意力做二次压缩。Stage 1 将预算显式划分为三份：首先通过去范数偏置的图像显著性与词显著性软合取选出查询聚焦证据，随后在已保留集合基础上用注意力加权表示覆盖贪心选出图像固有证据，最后把各空间块内未被选中的残差 patch 做注意力加权平均池化并放回注意力质心位置，形成粗粒度上下文；进入 LLM 后，Stage 2 在第 $L$ 层结合最后一个文本 token 的注意力与 Stage 1 后的局部邻域存活密度，剔除残余冗余 token。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：ViT patch 特征<br/>与问题词嵌入"] --> B["查询聚焦证据选择<br/>去范数偏置 CLS 与词图软合取"]
    B --> C["图像固有证据选择<br/>注意力加权表示覆盖贪心扩展"]
    C --> D["粗粒度上下文构建<br/>残差 patch 块池化与质心定位"]
    D --> E["局部密度加权 LLM 内剪枝<br/>Stage 2 文本-图像注意力筛选"]
    E --> F["输出：精简视觉序列<br/>继续后续 LLM 层推理"]
```

### 关键设计

**1. 查询聚焦证据选择：用去范数偏置图像显著性引导词图加权与软合取**

在进入 LLM 之前，模型尚未对问题做句子级语义理解，现有方法通常把问题压成一个平均或最大向量再算余弦相似度，这种类似逻辑「或」的规则会让「红色消防栓」凭借单个词的高分压过真正的「红衬衫」，且逐 patch 的余弦相似度存在严重的单格估计噪声。Bifocal 先为每个问题词计算与投影后 patch 的余弦相似度图，再用 $3\times 3$ 均值滤波做空间平滑以滤除逐格高频抖动（作者在频谱和自相关分析中证实目标内容集中在低频，平滑几乎不损有效信号），并做 min-max 归一化以对齐实词与虚词的尺度。

为了给不同问题词赋权，Bifocal 引入图像自身的 ViT CLS 注意力作为裁判，但指出原始 CLS 注意力存在严重的范数偏置：高范数 patch（包含注意力汇聚点 attention sink，多位于低信息背景）在 LayerNorm 后仍沿着跨图像共享的高范数方向留下对齐分量，使 CLS 注意力可精确分解为范数增益与内容得分的乘积。作者对平滑后的 CLS 注意力关于平滑 patch 范数做最小二乘线性回归，减去拟合的范数趋势得到去偏置图像显著性图：

$$S_j = \tilde{a}_j - (\hat{\beta}\nu_j + \hat{b})$$

随后用每个归一化词图与 $S$ 的皮尔逊相关系数经 ReLU 归一化得到词权重 $\alpha_w$，再通过加权几何平均实现「软合取（soft AND）」，只有同时被多个与图像内容一致的关键词共同指向的 patch 才能拿到高分。最后将词合取得分 $R_j$、去偏置图像显著性 $S_j$ 以及背景惩罚 $B_j = -\nu_j$ 三者归一化后再取几何平均作为查询聚焦得分 $I_j$，选出 top-$K$ 个原生 patch。

**2. 图像固有证据选择：以注意力加权表示覆盖贪心补全场景其余区域**

仅靠词级匹配存在两类天然盲区：问题询问的物体并不在图中（易诱发目标幻觉），或者答案位于问题未直接点名的区域（如文档 OCR 与场景全局线索）。因此在查询聚焦证据之外，Bifocal 分配独立预算选择图像固有证据，目标不是重复挑选高分热点，而是用有限的 $N_i$ 个 patch 最大化整幅图像的语义覆盖度。

具体而言，给定当前已保留的 token 集合 $\mathcal{A}$（初始化为已选好的查询聚焦证据），每个 patch $j$ 的当前覆盖度定义为它与 $\mathcal{A}$ 中最相似 token 的非负余弦相似度，整图的表示覆盖度则以 CLS 注意力 $a_j$ 加权求和：

$$F(\mathcal{A}) = \sum_j a_j \cdot \max\left(0, \max_{i \in \mathcal{A}} \cos(x_j, x_i)\right)$$

由于 $\max$ 算子使得重复复制已有特征不会带来新增收益，$F(\mathcal{A})$ 具有单调次模性。Bifocal 据此采用贪心算法，每步挑选边际覆盖增益 $\Delta(t) = \sum_j a_j\,\mathrm{relu}(\cos(x_t, x_j) - \mathrm{cov}_j)$ 最大的 patch 加入集合并更新各 patch 的覆盖度，从而在避开已覆盖目标的同时，把剩余预算高效铺向图像中语义最丰富、最未被代表的区域。

**3. 粗粒度上下文构建：对空间块内残差 patch 做注意力加权池化并保留质心位置**

即便两类细粒度证据覆盖了关键区域，纯粹保留原生 patch 子集仍会让二维网格出现大片空洞，破坏位置完整性与内容完整性，这正是视觉定位精度崩塌的主因。为此 Bifocal 将原图划分为规则的空间块，在每个块 $\mathcal{B}_b$ 内只对未被选为细粒度证据的残差集合 $\mathcal{R}_b = \mathcal{B}_b \setminus \mathcal{Q}$ 做 CLS 注意力加权平均，生成一枚粗粒度上下文 token；这样原图的每一个 patch 要么以原生细粒度保留，要么恰好贡献给一枚粗粒度 token，避免同一特征在两套粒度间重复占用预算。

在序列位置安排上，粗粒度 token 不使用固定的块中心，而是取整块内所有 patch 坐标的 CLS 注意力加权质心并四舍五入到最近的原生网格位置，再按空间顺序与细粒度 token 一起排入视觉序列。这一设计同时用极低预算摘要了被剪掉的背景与邻域信息，又恢复了覆盖全图的均匀空间骨架，为定位与 OCR 提供完整的全局坐标参照。

**4. 局部密度加权 LLM 内剪枝：以邻域存活率校正稀疏网格上的注意力尖峰**

Stage 1 决定了哪些多粒度视觉证据进入 LLM，但经过浅层因果自注意力后，视觉 token 已与完整问题充分交互，序列内部仍存在明显冗余。仿照 FastV，Bifocal 在 LLM 第 $L$ 层统计最后一个文本 token 对各视觉 token 的注意力 $t_j$ 以执行二次剪枝。

与直接在稠密网格上做 FastV 不同，经历 Stage 1 后空间网格已经变得稀疏，作者发现文本到图像的注意力常常异常集中到周围邻居已被删空的孤立残留 token 上，盲目按原始注意力剪枝会进一步撕裂局部连续性。因此 Stage 2 引入局部密度先验，将注意力分数乘以该 token 邻域在 Stage 1 后的存活比例 $d_j$（即 $\tilde{t}_j = t_j \cdot d_j$），再保留 top-$K$，既去除冗余又兼顾保留集合的空间连贯性。

### 一个完整示例
以 LLaVA-1.5-7B 处理一张含多个甜甜圈的定位图像为例，原始 ViT 输出 $24\times 24 = 576$ 个视觉 patch，目标是把 LLM 各层平均视觉 token 预算压到 128（约 22.2%）。在 Stage 1，Bifocal 共输出 224 个混合粒度 token：首先对问题词图做 $3\times 3$ 平滑并用去范数偏置的 CLS 显著性加权做软合取，选出 80 个紧贴目标甜甜圈的查询聚焦原生 patch；接着以这 80 个 patch 为初始集合，用注意力加权表示覆盖贪心选出 80 个分散在其余甜甜圈与桌面场景的图像固有原生 patch；最后在全图划分为 64 个空间块后，对每块内未被选中的残差 patch 做注意力加权平均，得到 64 个放回注意力质心位置的粗粒度 token。这 224 个 token 进入 LLM 浅层与问题交互后，Stage 2 在第 $L$ 层利用局部密度加权的文本-图像注意力进一步裁剪，使整网层均预算落在 128 个 token，在 RefCOCO 系列定位上仍达到未剪枝模型的 101.8% 精度。

## 实验关键数据

### 主实验
作者在 LLaVA-1.5-7B、Qwen2.5-VL-7B 与 LLaVA-NeXT-7B（anyres 高分辨率动态切片）三个架构、共 9 组模型-预算配置下评测了 14 个基准（通用 VQA、推理、OCR/文档、目标幻觉 POPE、以及 RefCOCO/+/g 视觉定位）。下表汇总 LLaVA-1.5-7B 与 Qwen2.5-VL-7B 的代表性主结果（百分比为相对未剪枝基线的平均保持率）：

| 模型与预算 | 方法 | VQAv2 / GQA | TextVQA | OCRBench | DocVQA | POPE | 通用平均 (Gen.) | 定位平均 (REC) |
|---|---|---|---|---|---|---|---|---|
| **LLaVA-1.5-7B** (未剪枝 576) | Baseline | 78.5 / 61.9 | 46.0 | 314 | 21.5 | 85.9 | 100.0% | 100.0% |
| LLaVA-1.5-7B (层均 128) | VisionZip | 75.6 / 57.7 | 43.8 | 298 | 18.8 | 82.9 | 95.2% | — |
| LLaVA-1.5-7B (层均 128) | HiPrune | 74.9 / 57.3 | 43.6 | 296 | 19.3 | 82.8 | 95.0% | 5.8% |
| LLaVA-1.5-7B (层均 128) | VLM-Pruner | 77.1 / 60.3 | 42.6 | 294 | 17.8 | 84.4 | 94.8% | 50.8% |
| LLaVA-1.5-7B (层均 128) | EADP | 76.5 / 59.6 | 41.4 | 290 | 17.2 | 87.2 | 94.5% | 8.3% |
| LLaVA-1.5-7B (层均 128) | Nüwa | 77.1 / 60.3 | 43.5 | 202 | 19.0 | 83.6 | 93.6% | 91.1% |
| LLaVA-1.5-7B (层均 128) | **Bifocal (本文)** | **77.6 / 60.5** | **45.6** | 262 | **20.4** | 84.7 | **96.3%** | **101.8%** |
| **Qwen2.5-VL-7B** (未剪枝 100%) | Baseline | — / 60.9 | 82.8 | 842 | 94.7 | 86.4 | 100.0% | 100.0% |
| Qwen2.5-VL-7B (保留 25%) | Nüwa | — / 58.5 | 77.9 | 680 | 87.8 | 85.7 | 93.4% | 85.4% |
| Qwen2.5-VL-7B (保留 25%) | VLM-Pruner | — / 58.9 | 76.3 | 678 | 76.8 | 84.9 | 90.3% | 49.1% |
| Qwen2.5-VL-7B (保留 25%) | EADP | — / 58.6 | 70.8 | 641 | 66.7 | 83.3 | 86.8% | 67.9% |
| Qwen2.5-VL-7B (保留 25%) | **Bifocal (本文)** | — / **59.5** | **80.3** | **711** | **90.3** | **86.2** | **94.9%** | **90.2%** |
| Qwen2.5-VL-7B (保留 15%) | Nüwa | — / 56.2 | 72.2 | 540 | 75.5 | 84.0 | 86.7% | 58.0% |
| Qwen2.5-VL-7B (保留 15%) | **Bifocal (本文)** | — / **57.7** | **76.3** | **578** | **81.1** | **85.3** | **89.0%** | **67.9%** |

在更难的动态高分辨率模型 **LLaVA-NeXT-7B** 上，差距进一步拉大：层均约 640 token 时，所有基线的定位保持率均不超过 72.8%（Nüwa），VisionZip 更是跌至 10.1%，而 Bifocal 通用平均达 **99.1%**、定位保持 **90.7%**；压缩到 160 token 时，Bifocal 定位仍保持 **52.1%**，领先最强基线 Nüwa（19.0%）33.1 个百分点。在推理效率方面（LLaVA-1.5-7B，TextVQA，128 token），Bifocal 将 FLOPs 从 8.450T 降至 2.458T，TTFT 从 89.32 ms 降至 70.61 ms（**1.27× 加速**），峰值显存保持 13.4 GiB 无额外开销。

### 消融实验
在 LLaVA-1.5-7B（层均 128 token，Stage 1 预算 224 token）上对三类证据分配（粗粒度 $C$、图像固有 $I$、查询聚焦 $Q$）的消融结果如下（所有行均使用相同 Stage 2 剪枝）：

| 配置 ($C$ / $I$ / $Q$) | GQA | OCRBench | DocVQA | POPE | RefCOCO+ testA / testB | 通用平均 (Gen.) | 定位平均 (REC) | 说明 |
|---|---|---|---|---|---|---|---|---|
| Baseline (576) | 61.9 | 314 | 21.5 | 85.9 | 59.4 / 38.9 | 100.0% | 100.0% | 未剪枝基线 |
| – / 224 / – | 60.6 | 200 | 20.9 | 84.3 | 49.7 / 32.5 | 93.6% | 83.6% | 仅图像固有，定位最弱 |
| – / 112 / 112 | 59.8 | 213 | 21.2 | 84.2 | 55.0 / 38.3 | 93.9% | 95.5% | 双细粒度互补，定位显著回升 |
| – / – / 224 | 59.6 | 242 | 20.8 | 83.7 | 56.5 / 38.5 | 93.9% | 97.0% | 仅查询聚焦，幻觉指标偏低 |
| 64 / 160 / – | 60.3 | 209 | 19.4 | 83.7 | 53.1 / 34.4 | 92.9% | 89.0% | 加入 $C$ 后定位较纯 $I$ 提升 5.4% |
| 64 / – / 160 | 60.0 | 226 | 19.3 | 83.2 | 58.6 / 40.8 | 92.2% | 101.8% | 去掉 $I$ 后 POPE 降至 83.2 |
| **64 / 80 / 80 (Full)** | **60.5** | **262** | **20.4** | **84.7** | **60.3 / 40.4** | **95.4%** | **102.7%** | 唯一在通用与定位双指标均居首 |

此外，作者在附录 B 验证了混合粒度框架本身的通用性：在相同总预算下，把 HiPrune、VisionZip（替换图像固有分支，LLaVA-1.5-7B）和 EADP（替换查询聚焦分支，Qwen2.5-VL-7B）直接接入本框架，三者的定位 Acc@0.5 在各数据集上分别暴涨 **+13.4~20.6**、**+9.7~15.1** 和 **+10.9~12.4** 个百分点，整体平均分也提升 6.8–9.7 个百分点。

### 关键发现
- **三个证据分支各司其职，缺一不可**：粗粒度上下文 $C$ 对视觉定位增益最大（单独叠加到 $I$ 上将 REC 从 83.6% 提到 89.0%，叠加到 $Q$ 上从 97.0% 提到 101.8%）；图像固有证据 $I$ 负责提供全局宽视野以抑制幻觉（去掉 $I$ 会使 POPE 从 84.7 降至 83.2，通用平均从 95.4% 降至 92.2%）；查询聚焦证据 $Q$ 则是精准定位的必要条件（去掉 $Q$ 使 REC 从 102.7% 跌至 89.0%）。
- **保留约 1/4 token 时，Bifocal 是唯一全能力组 ≥90% 的方法**：在三个模型上保留约 25% token 时，所有对比基线都至少在一个能力组（通常是定位或 OCR）跌破 90%，而 Bifocal 在全部五大能力组均稳定高于 90%，且在全部 9 组模型-预算配置中通用与定位平均分均排名第一。
- **LLaVA-1.5 上剪枝后定位反而超过未剪枝基线**：在 192 和 128 token 预算下，Bifocal 在 LLaVA-1.5-7B 上的定位平均分别达到 111.0% 和 101.8%，说明去除高范数背景干扰并突出查询相关前景后，模型反而更容易锁定目标边界框。
- **极限压缩下优势进一步放大**：在 Qwen2.5-VL-7B 仅留 15% token 时，去重类方法 DART 和 VLM-Pruner 的定位精度分别暴跌至 6.9% 和 9.5%，而 Bifocal 仍保住 67.9%（领先第二名 Nüwa 近 10 个百分点）。

## 亮点与洞察
- **用控制变量实验把「剪枝掉点」拆解到结构根因**：最具启发性的「啊哈」时刻在于 Figure 3 的诊断——即使把真实目标框内的全部 patch 完美保留，RefCOCO testA 也只有 39.1%，而匀出一部分名额给低分辨率全图池化 token 就直接跳到 63.0%。这说明细粒度任务失败往往不是「没选对目标」，而是「破坏了空间坐标系与上下文完整性」。
- **对 ViT CLS 注意力范数偏置的解析推导与一阶去偏**：作者在附录 D 证明 LayerNorm 虽然消除了向量长度，但由少数超大激活通道构成的跨图像共享高范数方向（$\gamma=0.96$）会以对齐度形式保留下来并在 softmax 中变成乘性增益，进而用二阶泰勒展开导出简单的逐图线性回归残差即可去偏。这个轻量 trick 可直接迁移到任何依赖 ViT CLS 注意力的分割、检索与剪枝方法中。
- **频域视角验证 $3\times 3$ 平滑过滤余弦噪声的安全性**：通过空间自相关和二维径向功率谱，证明原始词-patch 余弦图在高频段存在白噪声平台，而目标信号集中在低频段，因此极低成本的 $3\times 3$ 均值滤波即可显著稳定 top-K 排序且几乎不伤语义。
- **架构无关的插件化价值**：混合粒度框架本身不绑定 Bifocal 的特定打分规则，直接套在 VisionZip、HiPrune、EADP 上就能带来 10–20 点的定位跃升，对既有 VLM 加速管线具有很强的复用价值。

## 局限与展望
- **三类证据的预算比例仍为固定手工分配**：当前 Stage 1 中 $C$、$I$、$Q$ 的名额比例（如 64 / 80 / 80）是按经验固定的，未根据输入图像密度或问题类型动态调整；在极度依赖密集文字的 OCRBench（LLaVA-1.5 128 token 下 262 vs VisionZip 298）上，固定匀出预算给查询聚焦与粗粒度 token 仍会略微挤占细粒度文字 patch。
- **缺乏多图与长视频场景的系统评测**：论文评测覆盖了静态单图与动态高分辨率切片（LLaVA-NeXT），但尚未验证在长视频帧序列或多图对比推理中，粗粒度质心池化与贪心表示覆盖的时空扩展性及延迟开销。
- **实际推理加速略慢于最简单的纯前置剪枝方法**：由于 Stage 1 包含逐词平滑、线性回归与贪心覆盖迭代，在 128 token 下 Bifocal 的 TTFT 为 70.61 ms（1.27×），略慢于 VisionZip（65.42 ms，1.37×）和 HiPrune（64.75 ms，1.38×）。后续可结合输入复杂度自适应分配 $(C, I, Q)$ 预算，并探索并行化或近似次模选择以进一步压低 Stage 1 预处理延迟。

## 相关工作与启发
- **vs Nüwa（ICLR 2026）**：Nüwa 同样关注剪枝破坏空间完整性的问题，在视觉定位上表现远超其他基线；但它在 OCR 任务上退化严重（LLaVA-1.5 128 token 下 OCRBench 跌至 202，64 token 跌至 152），而 Bifocal 通过双路细粒度预算隔离（查询聚焦 + 图像固有）兼顾了定位与 OCR，在两个维度上全面领先。
- **vs VisionZip / HiPrune / DART（图像驱动与去重类剪枝）**：这类方法在进入 LLM 前仅依据视觉注意力或特征去重保留原生 patch，通用 VQA 上接近无损且延迟极低，但在定位任务上由于既缺乏问题引导又破坏空间完整性而近乎崩塌（LLaVA-1.5 上仅 5%–10%）。Bifocal 证明把它们嵌入混合粒度框架即可挽回 10–20 个百分点的定位性能。
- **vs FastV / PDrop / EADP（文本引导与 LLM 内剪枝）**：纯文本引导或仅依赖 LLM 内部注意力容易陷入词级误匹配与幻觉，且在稀疏网格上容易把注意力集中到孤立残余点。Bifocal 结合了前置混合粒度重构与 LLM 内局部密度校正，在保持 1.27× 真实加速的同时显著提升了跨任务鲁棒性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 跳出「单排序挑原生 patch」的固有范式，提出双源细粒度 + 残差粗粒度的混合粒度框架，并给出 CLS 范数偏置的解析去偏方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 3 大 MLLM 家族、14 个基准（20 项评测）、10 个代表基线及真实 TTFT/显存评测，控制变量诊断极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 从现象诊断、机制推导到方法设计与消融层层递进，附录对频谱噪声与范数偏置的数学和实证分析尤为清晰。
- 价值: ⭐⭐⭐⭐⭐ 训练无关、即插即用且开源，不仅本身在全部 9 组配置中综合第一，其框架还可直接赋能既有剪枝方法。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] ZOO-Prune: Training-Free Token Pruning via Zeroth-Order Gradient Estimation in Vision-Language Models](../../CVPR2026/vlm_efficiency/zoo-prune_training-free_token_pruning_via_zeroth-order_gradient_estimation_in_vi.md)
- [\[AAAI 2027\] PLD-Prune: Training-Free Visual Token Reduction via Pseudo-Label-Guided Logit Decomposition](../../AAAI2027/vlm_efficiency/pld-prune_training-free_visual_token_reduction_via_pseudo-label-guided_logit_dec.md)
- [\[AAAI 2027\] Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs](../../AAAI2027/vlm_efficiency/register_tokens_as_content-independent_references_for_visual_token_compression_i.md)
- [\[NeurIPS 2025\] SCOPE: Saliency-Coverage Oriented Token Pruning for Efficient Multimodal LLMs](../../NeurIPS2025/vlm_efficiency/scope_saliency-coverage_oriented_token_pruning_for_efficient_multimodel_llms.md)
- [\[ICLR 2027\] Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models](just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models.md)

</div>

<!-- RELATED:END -->
