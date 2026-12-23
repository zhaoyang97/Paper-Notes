---
title: >-
  [论文解读] MACRO: Advancing Multi-Reference Image Generation with Structured Long-Context Data
description: >-
  [ICLR 2027][图像生成][多参考图像生成] 针对开源多参考图像生成模型在参考图超过 3-5 张后性能急剧退化的数据瓶颈，本文构建了覆盖 Customization、Illustration、Spatial、Temporal 四维度的 400K 长上下文数据集 MacroData（单样本最多 10 张参考图）及 4,000 样本基准 MacroBench，微调开源模型 Bagel 后在 MacroBench 上均分从 3.03 跃升至 5.71，显著缩小了与闭源模型的差距。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "多参考图像生成"
  - "上下文生成"
  - "长上下文数据"
  - "基准评测"
  - "词元选择"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/macro_advancing_multi-reference_image_generation_with_structured_long-context_da/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/macro_advancing_multi-reference_image_generation_with_structured_long-context_da/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MACRO: Advancing Multi-Reference Image Generation with Structured Long-Context Data

**会议**: ICLR 2027  
**arXiv**: [2603.25319](https://arxiv.org/abs/2603.25319)  
**OpenReview**: [https://openreview.net/forum?id=7YfXUOMINd](https://openreview.net/forum?id=7YfXUOMINd)  
**领域**: 图像生成  
**关键词**: 多参考图像生成, 上下文生成, 长上下文数据, 基准评测, 词元选择  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/macro_advancing_multi-reference_image_generation_with_structured_long-context_da/](https://papernotes.org/ICLR2027/image_generation/macro_advancing_multi-reference_image_generation_with_structured_long-context_da/)  

## 一句话总结
针对开源多参考图像生成模型在参考图超过 3-5 张后性能急剧退化的数据瓶颈，本文构建了覆盖 Customization、Illustration、Spatial、Temporal 四维度的 400K 长上下文数据集 MacroData（单样本最多 10 张参考图）及 4,000 样本基准 MacroBench，微调开源模型 Bagel 后在 MacroBench 上均分从 3.03 跃升至 5.71，显著缩小了与闭源模型的差距。

## 研究背景与动机
上下文图像生成（in-context generation）已成为图像合成的重要范式，允许模型以图文交错的视觉参考为条件直接生成目标图像。尽管近期开源模型如 Bagel、OmniGen2 和 Qwen-Image-Edit-2511 在单参考或少参考任务（如身份保持、风格迁移）上取得了可观进展，但真实世界的多主体组合、叙事插画、新视角合成和时序预测往往需要同时推理多达近十张参考图。在这种长上下文多参考设定下，现有开源模型普遍遭遇严重瓶颈：OmniGen2 受固定图像嵌入限制最多仅支持 5 张输入图，Bagel 虽理论上可接受无限输入，但一旦超过 3 张参考图性能便断崖式下跌。

这一缺陷的根源在于训练数据与评测协议的双重空白。与单参考生成主要提取并复现单一来源特征不同，多参考生成要求模型理解参考图之间密集的跨图依赖——包括跨输入的身份保持、叙事连贯性、3D 空间几何一致性与时序动态演化。然而现有数据集（如 Echo4o、MICo、OpenSubject）大多局限于主体定制或编辑任务，且单样本很少超过 3-5 张参考图，无法提供长上下文依赖的学习信号；同时现有基准（如 OmniContext）也仅评测最多 3 张参考图的定制场景，导致空间推理、时序连贯性与输入规模扩展性长期缺乏标准化度量。

本文从数据中心视角切入，既然现有统一多模态架构本身具备长序列建模潜力，补齐结构化的长上下文监督与评测就能直接释放其多参考推理能力。**核心 idea：围绕定制、插画、空间、时序四个互补维度构建最多 10 张参考图的 400K 规模结构化数据集 MacroData，配套分级评测基准 MacroBench，并通过多任务协同微调与长上下文词元选择策略全面提升开源模型的多参考图像生成能力。**

## 方法详解

### 整体框架
MACRO 并非提出全新的生成网络结构，而是围绕「结构化长上下文数据构建 → 标准化多维评测 → 长上下文微调与推理优化」构建完整的数据与方法体系。首先，MacroData 按四个互补任务各构建 100K 样本（共 400K，平均 5.44 张参考图、最多 10 张），分别通过多源元数据蒸馏筛选与真实多模态语料重组保证逻辑一致性与视觉保真度；随后，MacroBench 严格独立采样 4,000 个评测对，沿任务维度与输入图数（1-3、4-5、6-7、8-10）二维分层，并采用经人工一致性验证的 Gemini-3-Flash 作为裁判模型；最后，在 Bagel、OmniGen2、Qwen-Image-Edit-2511 上结合动态分辨率与 10% 文生图数据混训，并系统探索面向长上下文的词元选择策略。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多源图像/图文/3D/视频语料"] --> B["四维结构化数据管线<br/>Customization / Illustration<br/>Spatial / Temporal 各 100K"]
    B --> C["输入规模与任务配比策略<br/>渐进任务 2:2:3:3 · 10% T2I 混训"]
    C --> D["开源生成模型动态分辨率微调<br/>Bagel / OmniGen2 / Qwen"]
    D --> E["长上下文词元选择探索<br/>Block-wise / Text-aligned"]
    E --> F["MacroBench 分级评测<br/>4,000 样本 · Gemini-3-Flash 裁判"]
```

### 关键设计

**1. 四维结构化数据管线：针对不同跨图依赖定制高保真筛选与重组流程**

单一任务的数据无法教会模型通用的跨参考推理，因此 MacroData 将多参考生成空间拆解为四个互补维度，每类 100K 样本并各自设计去噪与一致性保障管线。在 **Customization**（定制）子集中，作者汇总了 OpenSubject（人物）、MVImgNet（物体）、DL3DV（场景）、Vibrant Clothes Rental（服饰）和 WikiArt（风格）并用 Echo4o 扩充，预处理阶段用 Qwen-3VL-8B 过滤含人脸的服饰图以防身份泄漏、按「艺术家-流派-风格」标签限制每类风格最多 3 张，再按 8:6:3:2:1 比例采样组合，先由 Gemini-3-Flash 筛除空间或逻辑不合理的搭配，再由 Nano Banana Pro 生成目标图，最后由 Gemini-3-Flash 执行双向一致性评估，淘汰参考图未忠实呈现或图文语义不符的样本。

其余三个子集则从真实世界多模态语料中精细重构。**Illustration**（插画）从 OmniCorpus-CC-210M 网页图文交错序列出发，用 Qwen-3VL-8B 定位与前后图文高度语义相关的「锚点图」作为生成目标，再由 Gemini-3-Pro 剔除叙事无关图、重写精炼上文并打分过滤。**Spatial**（空间）涵盖由外向内（outside-in）物体与由内向外（inside-out）全景两类 3D 一致性任务：前者取自 G-buffer Objaverse，在 HSV 空间按饱和度与亮度滤除透明或纯白低质物体，从顺时针 10 个规范视角采样并严格约束输入与目标存在视觉重叠；后者取自 DIT360、Pano360 与 Polyhaven 全景图，滤除鱼眼等非标准格式并用 Qwen-3VL-8B 区分室内外，在逆时针 10 个规范视角与 $[-10^\circ, 10^\circ]$ 俯仰角内采样重叠视角。**Temporal**（时序）从 OmniCorpus-YT 抽取 100 万视频，用 TransNetv2 切分镜头并取中心帧作关键帧，利用 DINOv2 特征相似度聚类为平滑连贯序列，最后由 Gemini-3-Flash 生成描述摘要并质检，以序列末帧为预测目标。

**2. 输入规模与任务配比策略：区分渐进式与非渐进式任务优化长上下文分配**

不同任务对参考图数量的敏感度截然不同：在 Customization 等「渐进式任务」中，参考主体越多，保持所有身份与属性不遗漏的难度越高；而在 Temporal、Spatial、Illustration 等「非渐进式任务」中，更多输入往往提供更充分的上下文线索而非单纯增加难度。作者通过对比四组输入张数采样比例（1:1:1:1、2:2:3:3、1:2:3:4、1:3:7:9，对应 1-3、4-5、6-7、8-10 张）发现，在渐进式任务上提高多图样本权重能显著提升 6-10 张参考图的性能且不损伤少图表现，而非渐进式任务对此不敏感。因此 MacroData 对 Customization 采用 2:2:3:3（即 20K/20K/30K/30K）分配，对其余三类任务采用 1:1:1:1 均匀分配，使整体平均参考图数达 5.44 张（Customization 达 5.84 张），并在 6 张处形成约 59K 样本的峰值。同时为防止微调破坏通用文生图能力，训练时混入 10% 文生图（T2I）数据，在 GenEval 保持与训练效率间取得最优平衡。

**3. 开源生成模型动态分辨率微调：在有限序列预算下扩展多图输入上限**

随着参考图数量增至 10 张，视觉词元长度线性膨胀极易触发显存与上下文长度瓶颈。本文在微调 Bagel、OmniGen2 和 Qwen-Image-Edit-2511 时统一采用随输入图数自适应的动态分辨率策略：1-2 张图用 $1024\times1024$，3-5 张图用 $768\times768$，6-10 张图用 $512\times512$，生成目标图上限设为 $768\times768$；对于 Bagel 额外将 ViT 输入词元上限设为 $336\times336$。针对原生仅支持最多 5 张图的 OmniGen2，作者将其固定图像嵌入表从 5 扩展到 10 并用正态分布随机初始化新增嵌入，使不同架构都能原生接入 10 张参考图。

**4. 长上下文词元选择探索：推理期筛选关键视觉词元以提效并减噪**

即使微调后模型具备 10 图处理能力，全量视觉词元参与注意力计算仍会引入冗余干扰与计算开销。本文在推理阶段系统对比了三种免训练词元选择策略：**Block-wise** 按块间平均 query-key 注意力分数保留 top-$K$ 词元块；**Image-wise** 在扩散过程中按输出 query 与各图 key 均值的注意力分数为每个词元筛选 top-$K$ 张参考图；**Text-aligned** 在 prefill 阶段依据图文与图间注意力分数为每张参考图保留 top-$K$ 关键词元并裁剪其余部分。实验表明，Image-wise 因粗暴丢弃整张参考图破坏跨图融合而明显掉点，而 Block-wise 与 Text-aligned 不仅降低计算量，还通过抑制无关背景干扰反超全量基线；其中 Text-aligned 即使仅保留 30% 词元仍优于基线，且在少图时保留 VAE 词元更关键、多图时保留 ViT 词元收益更大。

**5. MacroBench 分级评测：二维分层设计与几何/调和均值严惩单维失效**

现有基准无法定位模型在不同任务与不同输入规模下的退化拐点，且作者发现常用裁判 GPT-4.1 在多图尤其是 3D 空间推理上评测质量严重下滑。MacroBench 严格独立于训练集构建 4,000 个评测样本（4 任务 $\times$ 4 输入档位 $\times$ 250 样本），经 280 样本人工一致性实验验证后选用 Gemini-3-Flash 作为裁判（Overall Pearson 相关系数达 0.821，远高于 GPT-4.1 的 0.555）。每类任务设计一对 1-10 分指标：Customization 为图像一致性（ICS）与提示遵循（PFS），Illustration 为文本一致性（TCS）与 ICS，Spatial 为视角变换（VTS）与内容一致性（CCS），Temporal 为 CCS 与序列一致性（ISCS），其中 Spatial 与 Temporal 额外向裁判提供真值目标图辅助细粒度比对。单样本得分取双指标几何均值以严惩任一维度崩溃，Customization 的 ICS 则对每张输入图单独打分后取调和均值以防止模型遗漏任一主体：

$$
S = \sqrt{M_1 \times M_2}, \qquad \mathrm{ICS} = \frac{n}{\sum_{i=1}^{n}\frac{1}{\mathrm{ICS}_i}}
$$

### 损失函数 / 训练策略
三个开源基座均沿用各自原有生成训练目标，在 MacroData 与 10% T2I 数据混合语料上微调，核心训练超参如下：
- **Bagel**：4 节点 32 张 NVIDIA H800 上使用 FSDP 训练，冻结 ViT 编码器，采用基于词元的动态 batching（最大 32,768 tokens），学习率 $2\times 10^{-5}$。
- **OmniGen2**：4 节点 32 张 NVIDIA H800 上使用 DeepSpeed 训练，全局 batch size 为 64，学习率 $8\times 10^{-7}$，并将图像嵌入槽位由 5 扩充至 10。
- **Qwen-Image-Edit-2511**：16 节点 128 张 NVIDIA H800 上使用 DeepSpeed 微调 DiT 组件，学习率 $1\times 10^{-5}$。

## 实验关键数据

### 主实验
在 MacroBench 上，将 1-3 与 4-5 档位合并为 1-5、6-7 与 8-10 档位合并为 6-10，微调 MacroData 后三个开源基座在全部任务与输入规模上均取得大幅提升，并全面领先于在 Echo4o、MICo、OpenSubject 上微调的同架构模型：

| 模型 | Customization (1-5 / 6-10) | Illustration (1-5 / 6-10) | Spatial (1-5 / 6-10) | Temporal (1-5 / 6-10) | MacroBench 均分 $\uparrow$ |
|------|------|------|------|------|------|
| Nano Banana Pro (闭源) | 9.41 / 7.60 | 9.12 / 8.88 | 3.28 / 3.20 | 8.21 / 7.25 | 7.12 |
| GPT-Image-1.5 (闭源) | 9.62 / 8.76 | 8.90 / 8.84 | 3.32 / 4.24 | 8.48 / 7.84 | 7.50 |
| BAGEL | 5.37 / 2.53 | 4.51 / 4.34 | 0.67 / 0.53 | 3.36 / 2.93 | 3.03 |
| BAGEL + Echo4o | 6.95 / 3.98 | 4.52 / 4.14 | 0.76 / 0.80 | 3.19 / 2.41 | 3.34 |
| BAGEL + MICo | 6.32 / 2.84 | 4.79 / 4.62 | 0.81 / 0.80 | 3.85 / 3.53 | 3.44 |
| **Bagel + Ours** | **8.92 / 7.12** | **5.69 / 5.56** | **3.32 / 3.48** | **6.23 / 5.40** | **5.71** |
| OmniGen2 | 5.21 / 2.27 | 4.72 / 3.80 | 0.67 / 1.01 | 3.00 / 2.41 | 2.89 |
| OmniGen2 + OpenSubject | 5.09 / 2.34 | 4.48 / 3.64 | 1.06 / 1.51 | 3.21 / 2.62 | 2.99 |
| **OmniGen2 + Ours** | **7.30 / 4.45** | **4.68 / 4.25** | **1.82 / 1.40** | **4.97 / 4.07** | **4.11** |
| Qwen-Image-Edit-2511 | 6.41 / 0.92 | 4.69 / 2.17 | 1.57 / 0.63 | 4.02 / 1.14 | 2.69 |
| **Qwen + Ours** | **8.31 / 4.69** | **5.04 / 3.49** | **2.76 / 2.60** | **5.03 / 2.98** | **4.36** |

在外部少图定制基准 OmniContext（1-3 图）上，仅用 MacroData 的 Customization 子集微调 Bagel 均分达 **8.26**，超越专为 OmniContext 蒸馏构建的 Echo4o（8.09）与 MICo（7.42）；全量微调 Qwen + Ours All 更达到 **8.45**，创开源模型新高（闭源 Nano Banana Pro 为 8.96，GPT-Image-1.5 为 9.25）。

### 消融实验
在 Bagel 上对比单子集（各 100K、1/4 迭代步数）与全量四任务联合微调的跨任务泛化效果：

| 配置 | Customization (1-5 / 6-10) | Illustration (1-5 / 6-10) | Spatial (1-5 / 6-10) | Temporal (1-5 / 6-10) | MacroBench 均分 $\uparrow$ |
|------|------|------|------|------|------|
| Bagel (基线) | 5.37 / 2.53 | 4.51 / 4.34 | 0.67 / 0.53 | 3.36 / 2.93 | 3.03 |
| Bagel + Customization | 8.61 / 6.43 | 5.19 / 4.92 | 0.81 / 0.64 | 4.43 / 3.17 | 4.27 |
| Bagel + Illustration | 5.46 / 2.16 | **5.93 / 5.70** | 1.21 / 1.22 | 5.14 / 4.59 | 3.92 |
| Bagel + Spatial | 5.08 / 2.24 | 4.89 / 4.78 | 2.72 / 2.98 | 4.99 / 4.13 | 3.97 |
| Bagel + Temporal | 5.25 / 1.87 | 4.96 / 4.84 | 1.05 / 1.07 | 6.17 / 5.19 | 3.80 |
| **Bagel + All (全量)** | **8.92 / 7.12** | 5.69 / 5.56 | **3.32 / 3.48** | **6.23 / 5.40** | **5.71** |

在 MacroBench Customization 子集上进一步对比推理期长上下文策略（词元选择、先思考再生成 Think、拼图代理 Collage）：

| 策略与配置 | 1-3 | 4-5 | 6-7 | 8-10 | 均分 $\uparrow$ | 说明 |
|------|------|------|------|------|------|------|
| Bagel + Ours (全量基线) | 9.00 | 8.84 | 8.01 | 6.23 | 8.02 | 未做词元裁剪 |
| Block-wise (90%) | 9.04 | 9.06 | 8.19 | 6.54 | **8.21** | 块稀疏注意力反超基线 |
| Image-wise (50% Image) | 8.32 | 7.95 | 7.40 | 5.99 | 7.42 | 丢失跨图融合，明显掉点 |
| Text-aligned (30%) | 9.03 | 9.02 | 7.90 | 6.48 | 8.11 | 仅留 30% 词元仍优于基线 |
| Text-aligned (w/ only VAE) | 9.04 | 8.84 | 8.01 | **6.82** | 8.18 | 8-10 图高输入增益显著 |
| Bagel + Ours w/ Think | 6.04 | 4.50 | 3.10 | 2.40 | 4.01 | 无多图推理训练时严重退化 |
| Bagel + Ours w/ Collage | 7.73 | 6.11 | 4.96 | 3.59 | 5.60 | 拼图压缩分辨率导致细节损失 |

### 关键发现
- **跨任务协同增益显著**：全量四任务联合训练（5.71）在 Customization、Spatial、Temporal 上甚至全面超越了各自单任务精调模型（4.27 / 3.97 / 3.80），且每个单子集微调后在非目标任务上也普遍优于原始 Bagel（3.03），说明学习多图跨引用依赖具有很强的通用迁移性；其中 Spatial 任务受益最大，Bagel + Ours（3.40）甚至超过了闭源 Nano Banana Pro（3.24）。
- **数据规模与 T2I 混训规律**：数据量从 1K 增至 10K 时 Customization 性能提升最陡峭，10K 到 20K 边际收益开始递减但更大规模（100K）能稳定收敛；T2I 混训比例达到 10% 后 GenEval 收益趋于饱和，超过 10% 几乎无边际增益。
- **常见的多图捷径均失效**：未经专门训练的「先思考再生成（Think）」使 Bagel + Ours 在 Customization 上从 8.02 暴跌至 4.01；将多张参考图拼成单张网格的「Collage 代理」也会因单图分辨率被压缩而跌至 5.60，验证了原生多参考长上下文训练不可替代。
- **词元选择可降本增效**：Text-aligned 在仅保留 30% 词元甚至额外 10% 剪枝时仍优于全量基线（8.11 / 8.16 vs. 8.02），说明长上下文多参考输入存在大量背景冗余；此外少图时保留 VAE 词元更关键，而多图时保留 ViT 语义词元的重要性上升。

## 亮点与洞察
- **四维正交任务体系打破「定制单科」局限**：将多参考生成拆解为 Customization、Illustration、Spatial、Temporal 四个互补维度，并实证证明四者联合训练能互相增益，为通用上下文生成的数据配方提供了清晰蓝图。
- **渐进式 vs. 非渐进式任务的配比洞察**：敏锐区分了「参考图越多越难」的渐进式任务与「参考图越多线索越足」的非渐进式任务，针对性设计 2:2:3:3 与 1:1:1:1 采样比例，这一思路可直接迁移到多文档 RAG、长视频问答等所有变长上下文数据集构建中。
- **严格的裁判校准与防短板聚合指标**：没有盲从 GPT-4.1，而是通过 280 样本人工标注暴露其在多图 3D 空间评测中的失真并改用 Gemini-3-Flash，同时用调和均值（Customization ICS）与几何均值防止模型靠忽略部分参考图「刷高分」。
- **对推理期策略的诚实负结果验证**：系统对比并证伪了 Collage 拼图代理与零样本 Think-before-generation 在多参考场景下的有效性，同时给出 Text-aligned 词元选择这一即插即用的提效方向。

## 局限与展望
- **高输入图数下的衰减与遗忘仍未根治**：即使在 MacroData 上微调后，模型在 6-10 张参考图时仍会出现「遗忘部分主体」或属性混叠（如四个人物只生成三人、发饰串位），且与 GPT-Image-1.5（7.50）和 Nano Banana Pro（7.12）仍存在明显差距（Bagel + Ours 为 5.71）。
- **细节感知与文字渲染短板**：附录失败案例显示，模型在 Illustration 中难以准确渲染文本或召回早期参考图中的小配件，在 Temporal 中容易丢失记分牌或衣物颜色等细粒度细节，在 Spatial 中偶发左右视角方向误判。
- **定制子集依赖闭源模型蒸馏**：Customization 子集由 Nano Banana Pro 合成目标图、Gemini 系列过滤，虽然显著提升了开源模型上限，但一定程度上受限于闭源教师模型的能力边界与视觉偏好，且 MacroBench 仍聚焦四个预定义任务，尚未覆盖更开放的野外多图编辑与推理场景。
- **未来改进方向**：结合本文词元选择发现，在训练阶段原生引入稀疏注意力与多图位置/槽位表征，并引入细粒度 checklist 式评测与面向多图推理的显式思维链训练，有望进一步突破 10+ 参考图瓶颈。

## 相关工作与启发
- **vs Echo4o / MICo / OpenSubject**：这些数据集同样通过闭源蒸馏或真实语料检索构建上下文生成数据，但主要聚焦单任务（主体定制/编辑）且单样本多为 1-5 张参考图；MacroData 将参考上限扩展到 10 张并拓展至插画、空间、时序四维，在同架构下无论在 MacroBench 还是 OmniContext 上均全面领先。
- **vs OmniContext**：OmniContext 是当前常用的多参考评测基准，但仅覆盖最多 3 张参考图的定制任务；MacroBench 扩展到 1-10 张参考图与四类任务，并通过人工一致性实验证明了多图场景下更换更强视觉裁判（Gemini-3-Flash）的必要性。
- **vs Bagel / OmniGen2 / Qwen-Image-Edit-2511**：这些代表性开源统一模型在架构上已具备多模态输入能力，但受限于预训练/微调数据缺乏长上下文多图监督；本文表明无需改动核心生成架构，仅靠高质量结构化数据与动态分辨率微调即可大幅释放其潜能。

## 评分
- 新颖性: ⭐⭐⭐⭐ 精准定位多参考生成的数据与评测瓶颈，四维数据配方及渐进/非渐进配比洞察扎实，架构层面以微调和推理探索为主。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三大开源基座、两大闭源强模型、多个对比数据集，跨任务消融、数据缩放、裁判人工相关性、词元选择及失败案例分析非常完整。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰紧凑，数据构建管线、评测公式、训练细节与局限性交代透明，图表直观。
- 价值: ⭐⭐⭐⭐⭐ 400K 多参考长上下文数据集 MacroData 与 4,000 样本基准 MacroBench 填补了社区关键空白，对开源多模态生成模型具有极高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] MultiBanana: A Challenging Benchmark for Multi-Reference Text-to-Image Generation](../../CVPR2026/image_generation/multibanana_a_challenging_benchmark_for_multi_reference_text_to_image_generation.md)
- [\[AAAI 2026\] LongT2IBench: A Benchmark for Evaluating Long Text-to-Image Generation with Graph-structured Annotations](../../AAAI2026/image_generation/longt2ibench_a_benchmark_for_evaluating_long_text-to-image_generation_with_graph.md)
- [\[CVPR 2026\] Re-Align: Structured Reasoning-guided Alignment for In-Context Image Generation and Editing](../../CVPR2026/image_generation/re-align_structured_reasoning-guided_alignment_for_in-context_image_generation_a.md)
- [\[AAAI 2026\] LongLLaDA: Unlocking Long Context Capabilities in Diffusion LLMs](../../AAAI2026/image_generation/longllada_unlocking_long_context_capabilities_in_diffusion_llms.md)
- [\[ACL 2026\] Multimodal Large Language Models for Multi-Subject In-Context Image Generation](../../ACL2026/image_generation/multimodal_large_language_models_for_multi-subject_in-context_image_generation.md)

</div>

<!-- RELATED:END -->
