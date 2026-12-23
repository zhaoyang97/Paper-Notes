---
title: >-
  [论文解读] MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing
description: >-
  [ICLR 2027][图像生成][多轮图像编辑] 本文提出基于打包轨迹画布（Packed Trajectory Canvas, PTC）一次性联合生成多轮编辑状态的数据构建管线，构建了覆盖 500K 条轨迹、最长 8 轮的 MTEdit 数据集与 MTEdit-Bench 评测基准，微调得到的 Qwen-Image-MTEdit 在开源多轮图像编辑模型中全面领先。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "多轮图像编辑"
  - "打包轨迹画布"
  - "视觉质量漂移"
  - "上下文感知编辑"
  - "多轮基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing

**会议**: ICLR 2027  
**arXiv**: [2610.23751](https://arxiv.org/abs/2610.23751)  
**OpenReview**: [https://openreview.net/forum?id=qd37WgGvOq](https://openreview.net/forum?id=qd37WgGvOq)  
**领域**: 图像生成  
**关键词**: 多轮图像编辑, 打包轨迹画布, 视觉质量漂移, 上下文感知编辑, 多轮基准  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/](https://papernotes.org/ICLR2027/image_generation/mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/)  

## 一句话总结
本文提出基于打包轨迹画布（Packed Trajectory Canvas, PTC）一次性联合生成多轮编辑状态的数据构建管线，构建了覆盖 500K 条轨迹、最长 8 轮的 MTEdit 数据集与 MTEdit-Bench 评测基准，微调得到的 Qwen-Image-MTEdit 在开源多轮图像编辑模型中全面领先。

## 研究背景与动机
多轮图像编辑要求模型根据连续指令逐步修改同一图像，相比单轮编辑更贴近真实的人机协同创作流程。现有任务可划分为两类：一是仅依赖上一轮图像与当前指令的逐步编辑（step-wise editing），二是必须利用历史指令与历史图像状态的上下文感知编辑（context-aware editing，包括持续约束、指代消解与简短增量指令）。尽管闭源模型（如 GPT Image 2、Nano Banana 2）和开源模型（如 Qwen-Image-Edit、FLUX.2）在单轮编辑上进展迅速，但高质量、大规模的多轮编辑训练数据与长链条评测依然极度稀缺。

构建多轮编辑数据的常规做法是用强力闭源模型做顺序展开（sequential rollout），将第 $t$ 轮的输出直接作为第 $t+1$ 轮的输入。这一范式存在根本矛盾：每一步重新编码与重绘都会让微小伪影和纹理退化逐轮累积，通常超过 4 轮后就会出现明显的视觉质量漂移（visual-quality drift）与主体失真；与此同时，现有数据集普遍存在轨迹过短（如 MagicBrush 和 ImgEdit 最多 3 轮）、规模偏小或只覆盖单一编辑场景的问题，而现有基准也多停留在 3 轮左右且缺乏专门度量画质漂移的指标。

本文的切入点在于改变多轮样本的合成方式：不再把多轮状态串行喂回模型，而是让强闭源图像模型在单次前向中，将同一源图的多个连续编辑结果作为 $2 \times 2$ 面板联合绘制在同一张高分辨率画布上。**核心 idea：用打包轨迹画布（PTC）在共享视觉上下文中联合生成多轮编辑状态，从源头抑制多轮数据的视觉质量漂移，并配套构建覆盖逐步与上下文感知两类任务的 MTEdit 数据集、MTEdit-Bench 基准及 Qwen-Image-MTEdit 模型。**

## 方法详解

### 整体框架
本文围绕「高质量多轮数据生成 → 多轮评测基准 → 多轮模型微调」三条主线展开。在数据构建阶段，系统先筛选高分辨率且高审美的种子图像，再由 VLM 根据任务类型规划四轮递进编辑并合成 PTC 提示词，交由闭源图像模型一次生成 4K 分辨率的 $2 \times 2$ 打包轨迹画布；随后由 Gemini 3.1 Pro 过滤串扰失败样本并反推每轮用户指令，切分面板并用 SIFT 特征匹配加图像形变完成像素级对齐，若需 8 轮轨迹则以第 4 轮面板为新源图再跑一轮。在模型侧，作者基于 Qwen-Image-Edit-Causal 引入块因果注意力与 3D 交错 RoPE，用教师强制策略联合训练整条多轮轨迹，得到 Qwen-Image-MTEdit。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["公开图库<br/>LAION / Open Images / DenseFusion"] --> B["种子图筛选<br/>短边>=1024 且审美>=8"]
    B --> C["打包轨迹画布生成<br/>VLM规划 -> 闭源模型一次出 4K 2x2 画布"]
    C --> D["画布到多轮轨迹转换<br/>过滤失败画布 -> 反推逐轮指令 -> 切分 + SIFT对齐"]
    D -->|取第4轮面板作新源图| C
    D --> E["MTEdit 数据集<br/>500K 轨迹 / 2.69M 编辑对"]
    E --> F["Qwen-Image-MTEdit<br/>块因果注意力 + 3D 交错 RoPE"]
    F --> G["MTEdit-Bench 评测<br/>IF / CC / DRS + 失败传播"]
```

### 关键设计

**1. 打包轨迹画布生成：以共享视觉上下文替代串行展开**

针对顺序展开在 4 轮后迅速出现斑点、纹理劣化和内容漂移的痛点，作者提出在单次生成中用 4K 正方形画布按 $2 \times 2$ 网格（左上、右上、左下、右下对应第 1 至第 4 轮）同时输出 4 个累积编辑状态。具体流程分两步：先由 VLM 读取经过筛选的种子图（短边 $\ge 1024$、Gemini 3.1 Pro 审美打分 $\ge 8/10$），按目标任务（逐步编辑、持续约束、文本指代或简短指令）设计四步自然递进的编辑并生成完整的 PTC 提示词；再将源图与 PTC 提示词送入 GPT Image 2 或 Nano Banana 2 等闭源模型一次成图。

这种设计之所以有效，是因为四个面板在同一注意力上下文中联合去噪，非编辑区域的构图、光照和主体纹理能够互相锚定，避免了多次串行重采样带来的误差滚雪球。同时，单个面板仍保持约 2K 分辨率，足以满足高质量训练需求；而作者在预实验中发现更密集的 $3 \times 3$ 网格会显著拉高生成难度并降低单格画质，因此 $2 \times 2$ 成为画质与轮数之间的最佳折中。若需构造 8 轮长轨迹，只需将第 4 轮切出的图像作为新源图再执行一次 PTC 管线即可。

**2. 画布到多轮轨迹转换：先过滤反推指令，再做像素级对齐**

拿到 $2 \times 2$ 画布后，直接切分并沿用规划阶段的草稿提示词会面临两类问题：一是画布中不同面板偶尔会互相串扰（例如元素溢出或错位），二是生成结果与原始规划之间可能存在细微偏差，且切分后的面板与源图常有亚像素偏移。因此，转换阶段依次执行四步：先由 Gemini 3.1 Pro 剔除存在面板干扰的失败画布；再将源图与保留的整张画布一并输入 Gemini 3.1 Pro，对照「源图 → 左上 → 右上 → 左下 → 右下」的实际可见变化，一次调用反推出 4 轮贴合真实用户表达的指令（如在文本指代任务中改写为代词/简称，在简短指令任务中压缩为「再亮一点」等短语）；随后按 $2 \times 2$ 网格切分目标图；最后通过 SIFT 特征匹配与图像形变（warping）对每个编辑对做像素级对齐。

相比逐轮切图后再分别请求 VLM 写指令，单次联合反推大幅降低了 API 成本，并保证了相邻轮次指令之间不重复、不编造不可见细节。最终形成的 MTEdit 包含 500K 条轨迹、2.69M 组编辑对（4–8 轮，平均 5.38 轮），覆盖 5 大类 23 小类编辑类型，其中逐步编辑占 56%，上下文感知编辑占 44%（文本指代 25%、简短指令 12%、持续约束 7%）。

**3. MTEdit-Bench 与失败传播评测协议：同时衡量长链条指令遵循与画质漂移**

现有多轮基准大多只有约 3 轮，难以暴露长链条误差累积，也缺乏对画质退化的显式刻画。MTEdit-Bench 覆盖四类子基准：逐步编辑包含 100 条 8 轮手工编写轨迹，持续约束、文本指代与简短指令各包含 50 条 4 轮轨迹。评测采用 Qwen 3.5 Plus 作为 VLM 裁判，输出 0–10 分的指令遵循（$\mathrm{IF}$）与内容一致性（$\mathrm{CC}$），在三个上下文感知子基准中则将完整图文历史交给裁判得到 $\mathrm{IF}^{\ast}$ 与 $\mathrm{CC}^{\ast}$。

为真实反映多轮编辑的因果链特性，基准引入失败传播（failure propagation）规则：一旦某一轮的 $\mathrm{IF}$ 或 $\mathrm{CC}$ 低于 6 分，即判定该轨迹失败，后续所有轮次的 $\mathrm{IF}$ 和 $\mathrm{CC}$ 均置 0。针对视觉质量漂移，基准引入 0–5 分的漂移鲁棒性分数（Drift Robustness Score, $\mathrm{DRS}$），由对迭代退化高度敏感的 VisualQuality-R1 与 RALI 两个无参考画质指标取平均构成：

$$\mathrm{DRS} = \frac{\mathrm{VisualQuality\text{-}R1} + \mathrm{RALI}}{2}$$

$\mathrm{DRS}$ 在失败后不置零，用于独立追踪各轮画质衰减趋势。人工评测显示，三项指标与人类排名的 Spearman 相关系数均在 0.82–0.92 之间，其中逐步子基准的 $\mathrm{DRS}$ 达到 0.92。

**4. Qwen-Image-MTEdit：块因果注意力与 3D 交错 RoPE 联合多轮建模**

为验证 MTEdit 的训练价值并让模型原生支持上下文感知编辑，作者对单轮模型 Qwen-Image-Edit-Causal 做了两项结构改造。首先采用块因果注意力（block causal attention），允许当前轮次关注此前所有轮次的图像状态与文本指令、屏蔽未来轮次；这既防止训练期信息泄漏，又支持在单次前向中对整条轨迹做并行教师强制训练，同时在推理阶段能够复用历史上下文的 KV 缓存。其次，将原有 3D RoPE 替换为 3D 交错 RoPE，按 `[Image] - [Text] - [Image] - ...` 的时间交错顺序编码图文单元，使模型能够清晰区分不同轮次的图像状态并把每条指令精准绑定到对应轮次，从而稳定扩展到更长的编辑序列。

### 损失函数 / 训练策略
Qwen-Image-MTEdit 基于 Qwen-Image-Edit-Causal 在 MTEdit 上进行监督微调，采用教师强制（teacher-forcing）策略联合训练同一轨迹中的多个编辑轮次。优化器使用 AdamW（固定学习率 $5 \times 10^{-5}$，权重衰减 $10^{-2}$，$\beta_1 = 0.9, \beta_2 = 0.999$），在 32 张 H100 GPU 上以单卡 batch size 为 1、bfloat16 混合精度训练 20,000 步。

## 实验关键数据

### 主实验
在 MTEdit-Bench 8 轮逐步编辑子基准上，Qwen-Image-MTEdit 全面超越所有对比开源模型，并在第 4 轮至第 8 轮取得所有模型（含闭源）中最高的 $\mathrm{DRS}$（表 2 节选关键轮次）：

| 模型 | 类型 | Turn 1 (IF / CC / DRS) | Turn 4 (IF / CC / DRS) | Turn 8 (IF / CC / DRS) |
|------|------|------------------------|------------------------|------------------------|
| Nano Banana Pro | 闭源 | 9.75 / 9.79 / 4.17 | 9.53 / 9.06 / 4.19 | 8.83 / 7.51 / 4.05 |
| Nano Banana 2 | 闭源 | 9.65 / 9.58 / 4.19 | 9.31 / 8.53 / 4.20 | 7.99 / 6.80 / 4.20 |
| GPT Image 2 | 闭源 | 9.02 / 8.72 / 4.22 | 8.62 / 7.82 / 4.20 | 7.11 / 5.81 / 4.17 |
| Qwen-Image-Edit-2511 | 开源 | 9.30 / 9.43 / 4.12 | 8.31 / 7.51 / 4.16 | 6.87 / 5.56 / 4.05 |
| FLUX.2-klein-9B | 开源 | 9.09 / 9.19 / 4.15 | 8.06 / 7.53 / 4.20 | 6.07 / 5.43 / 4.12 |
| Qwen-Image-Edit-Causal（基座） | 开源 | 8.89 / 9.21 / 4.18 | 7.75 / 6.38 / 4.17 | 3.17 / 2.41 / 4.06 |
| **Qwen-Image-MTEdit（本文）** | **开源** | **9.74 / 9.54 / 4.23** | **9.35 / 8.82 / 4.33** | **7.45 / 6.42 / 4.33** |

在三个 4 轮上下文感知子基准（附录表 5–7）上，本文模型在第 4 轮同样位居开源第一，且接近甚至局部超越部分闭源模型：持续约束 $\mathrm{IF}^{\ast}/\mathrm{CC}^{\ast}/\mathrm{DRS}$ 达 8.20 / 8.32 / 4.27（次优开源 SenseNova-U1 为 5.82 / 5.68 / 3.96）；文本指代达 8.24 / 8.12 / 4.17（SenseNova-U1 为 6.94 / 6.92 / 3.82）；简短指令达 7.48 / 8.12 / 4.25（SenseNova-U1 为 6.50 / 6.52 / 3.89）。

### 消融实验
在相同基座（Qwen-Image-Edit-Causal）、相同源图与提示词、相同数据规模（Nano Banana 2 生成 10,000 条 8 轮轨迹）与相同训练步数（5,000 步）下，直接对比 PTC 与顺序展开构造数据的下游训练效果（表 3）：

| 数据构建方式 | Turn 1 (IF / CC / DRS) | Turn 4 (IF / CC / DRS) | Turn 6 (IF / CC / DRS) | Turn 8 (IF / CC / DRS) |
|--------------|------------------------|------------------------|------------------------|------------------------|
| **PTC 生成（本文）** | 9.64 / **9.61** / 4.17 | **8.67 / 7.67 / 4.22** | **7.63 / 6.47 / 4.21** | **5.06 / 4.44 / 4.22** |
| 顺序展开（Sequential Rollout） | **9.66** / 9.50 / **4.19** | 7.95 / 7.58 / 4.19 | 4.21 / 6.16 / 4.03 | 4.26 / 3.84 / 3.96 |

此外，对 5,000 条纯合成数据本身的画质漂移对比（附录表 4）显示：顺序展开从 Turn 1 到 Turn 8 的 $\mathrm{DRS}$ 明显下滑（Seedream 5.0 Lite 4.30→3.51，Nano Banana 2 4.32→3.70，GPT Image 2 4.28→3.83），而 PTC 生成的 8 轮轨迹全程稳定在 4.27–4.30。

### 关键发现
- **数据构建范式直接决定长链条上限**：在严格控制变量下，PTC 训练出的模型从第 2 轮起 $\mathrm{IF}$ 全程领先、每一轮 $\mathrm{CC}$ 全程领先，第 8 轮 $\mathrm{DRS}$ 比顺序展开高出 0.26（4.22 vs. 3.96），且视觉上几乎没有毛发/背景伪影。
- **相对基座提升在长轮次极其显著**：Qwen-Image-Edit-Causal 到第 8 轮时 $\mathrm{IF}/\mathrm{CC}$ 崩塌至 3.17 / 2.41，经 MTEdit 微调后跃升至 7.45 / 6.42，同时 $\mathrm{DRS}$ 稳步保持在 4.33，说明模型学到了抗漂移的跨轮保持能力。
- **持续约束仍是长尾难点**：即使在本文模型上，持续约束子基准的 $\mathrm{IF}^{\ast}$ 仍从 Turn 1 的 9.70 下降到 Turn 4 的 8.20，说明跨多轮严格维持全局属性约束仍有较大改进空间。

## 亮点与洞察
- **把多轮时序退化转化为单次空间联合生成**：用 $2 \times 2$ 打包画布替代多步串行调用，不仅在画质上绕开了反复重编码的误差累积，还把闭源图像模型的调用次数压缩为原来的四分之一，一举两得。
- **先成图、再反推用户指令的闭环设计**：不直接拿规划草稿当训练文本，而是让 VLM 看着源图与真实生成的 4 格画布一次性反推逐轮指令，既避免了「图不对文」的噪声，又天然适配文本指代和简短指令等真实交互语风。
- **可复用的数据合成思路**：PTC 这种「空间拼接换时序一致性」的策略可以很容易迁移到多步视频关键帧编辑、UI 多步交互状态生成以及 3D 多视角渐进修改等同样受困于 rollout 漂移的合成数据管线中。

## 局限与展望
- **强依赖闭源前沿模型**：PTC 生成高度依赖 GPT Image 2 / Nano Banana 2 的多格布局与指令遵循能力，且画质筛选和指令反推依赖 Gemini 3.1 Pro，数据生产成本和许可边界受限于闭源 API。
- **面板串扰带来的过滤开销与超长链条瓶颈**：不同面板之间仍会偶尔发生内容串扰，需要额外过滤步骤；同时单次 PTC 只覆盖 4 轮，若扩展到 24 轮等超长序列，多次拼接仍可能重新引入视觉漂移。
- **开源模型架构改动较轻量**：Qwen-Image-MTEdit 主要验证了数据的有效性，在多轮记忆压缩或强化学习后训练方面尚未展开，未来可结合上下文感知 RL（如 Edit-R2 类方法）进一步缩小与顶级闭源模型在 8 轮指令遵循上的差距。

## 相关工作与启发
- **vs Pico-Banana-400K**: 他们采用 Nano Banana 顺序展开构建约 77K 条（最多 6 轮）逐步编辑轨迹，在长链条中容易积累视觉漂移且缺乏上下文感知任务；本文用 PTC 联合生成将规模扩大至 500K 条（最多 8 轮）并同时覆盖逐步与上下文感知编辑，显著缓解画质退化。
- **vs ImgEdit / MagicBrush**: ImgEdit 侧重上下文感知但仅 3 轮且缺少逐步编辑，MagicBrush 依赖人工标注且仅 3K 条轨迹；本文以自动化管线兼顾长链条规模与任务完整性，并补齐了长轮次与画质漂移评测空白。
- **vs VINCIE**: VINCIE 利用视频帧抽取多轮上下文编辑数据，受限于自然视频变化而难以覆盖多样化人工编辑指令；本文通过 5 大类 23 小类编辑体系显式规划多轮意图，指令覆盖面更广。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 用打包轨迹画布（PTC）把串行多轮数据合成转化为空间联合生成，直击 rollout 漂移痛点，思路简洁有效。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 15 个闭源与开源模型、4 类子基准、严格控制变量的 PTC vs. Rollout 消融以及人工排名一致性验证，证据链扎实。
- 写作质量: ⭐⭐⭐⭐☆ 动机清晰、数据管线与评测协议交代详尽，附录完整公开了全部系统提示词。
- 价值: ⭐⭐⭐⭐⭐ 500K 长链条多轮数据集、含画质漂移度量的评测基准以及抗漂移数据范式对多轮图像编辑研究具有很高的实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Multi-turn Consistent Image Editing](../../ICCV2025/image_generation/multi-turn_consistent_image_editing.md)
- [\[NeurIPS 2026\] Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing](../../NeurIPS2026/image_generation/edit-r2_context-aware_reinforcement_learning_for_multi.md)
- [\[CVPR 2026\] FreqEdit: Preserving High-Frequency Features for Robust Multi-Turn Image Editing](../../CVPR2026/image_generation/freqedit_preserving_high-frequency_features_for_robust_multi-turn_image_editing.md)
- [\[ICLR 2026\] EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing](../../ICLR2026/image_generation/edival-agent_an_object-centric_framework_for_automated_fine-grained_evaluation_o.md)
- [\[ICLR 2027\] VibeEdit: Image Editing with Canvas Instructions](vibeedit_image_editing_with_canvas_instructions.md)

</div>

<!-- RELATED:END -->
