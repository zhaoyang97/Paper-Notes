---
title: >-
  [论文解读] Preserve-and-Compose Training for Composed Image Retrieval
description: >-
  [ICLR 2027][多模态VLM][组合图像检索] 本文提出 PACT（Preserve-and-Compose Training）框架和免训练的 Chord 评分规则，在无需目标图像监督和图库重编码的前提下，用目标描述监督修改、用源图像监督跨修改共享的视觉证据，在 CIRCO（ViT-L/14 test mAP@5 达 23.59）和 CIRR（R@1 达 31.24）等组合图像检索基准上取得 SOTA 或领先表现。
tags:
  - "ICLR 2027"
  - "多模态VLM"
  - "组合图像检索"
  - "零样本学习"
  - "视觉保留"
  - "对比学习"
  - "CLIP"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/multimodal_vlm/preserve-and-compose_training_for_composed_image_retrieval/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/multimodal_vlm/preserve-and-compose_training_for_composed_image_retrieval/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Preserve-and-Compose Training for Composed Image Retrieval

**会议**: ICLR 2027  
**arXiv**: [2609.31202](https://arxiv.org/abs/2609.31202)  
**OpenReview**: [https://openreview.net/forum?id=uAL5VSL9fC](https://openreview.net/forum?id=uAL5VSL9fC)  
**领域**: 多模态VLM  
**关键词**: 组合图像检索, 零样本学习, 视觉保留, 对比学习, CLIP  
**网页版**: [https://papernotes.org/ICLR2027/multimodal_vlm/preserve-and-compose_training_for_composed_image_retrieval/](https://papernotes.org/ICLR2027/multimodal_vlm/preserve-and-compose_training_for_composed_image_retrieval/)  

## 一句话总结
本文提出 PACT（Preserve-and-Compose Training）框架和免训练的 Chord 评分规则，在无需目标图像监督和图库重编码的前提下，用目标描述监督修改、用源图像监督跨修改共享的视觉证据，在 CIRCO（ViT-L/14 test mAP@5 达 23.59）和 CIRR（R@1 达 31.24）等组合图像检索基准上取得 SOTA 或领先表现。

## 研究背景与动机
组合图像检索（Composed Image Retrieval, CIR）要求模型将一张参考图像与一段文字修改指令结合起来，检索出既满足文字改动、又保留参考图像关键视觉内容的目标图片。例如指令「让同一个人练习武术」只说明了新动作，而「这个人是谁、长什么样、穿什么衣服」完全藏在参考图像里。直接收集「源图—修改指令—目标图」（ITI）三元组来训练成本极高，因此零样本 CIR（ZS-CIR）转向更廉价的替代监督：早期如 Pic2Word、SEARLE 基于图文对做视觉反演（visual inversion），LinCIR、RTD 采用纯文本三元组（TTT）训练，近期如 MCL、MoTa-Adapter 则构造「源图—修改指令—目标文本描述」（ITT）三元组，用生成的目标描述代替昂贵的目标图像。

然而，目标文本描述天然存在信息缺失。一条类似「一个正在练武术的人」的目标描述虽然表达了动作修改，却往往漏掉参考人物的面貌、衣着等未在指令中提及但检索时至关重要的视觉细节。如果仅把目标描述作为训练终点，组合查询很容易丢弃这些源图特有信息，导致检索结果虽然符合修改词却换成了陌生人或无关场景；反之，若强行让每个修改后的查询直接靠近源图，又会压制修改指令本身的效果。此外，推理阶段主流方法只用组合查询与候选图的余弦相似度排序，完全忽略了候选图相对参考图的「变化方向」是否与指令要求的变化一致。

本文从两个互补的维度切入这一矛盾：训练端给目标描述和源图像分配明确分工——目标描述负责指定要改什么，而同一源图在多条不同修改指令下查询嵌入的均值天然过滤掉了各异的修改词、只留下应当保留的共享视觉信息，因此适合直接与冻结的源图嵌入对齐；同时配合「保留源图但未完成修改」的负例描述防止模型偷懒。推理端则把查询空间的变化向量与图像空间的变化向量做方向对齐。**核心 idea：构建 Preserve-and-Compose Training（PACT）在冻结视觉编码器与图库的前提下联合优化目标描述组合、跨修改视觉保留与负例描述判别，并在推理阶段叠加免训练的 Chord 弦向评分，将绝对相似度与相对参考图的变化一致性结合起来。**

## 方法详解

### 整体框架
PACT 在冻结 CLIP 图像编码器 $E_I$ 与教师文本编码器 $E_T^0$ 的基础上，仅训练一个轻量级图像到伪词（pseudo-word）MLP 映射器 $M_\phi$ 和查询侧文本编码器 $E_T^\theta$ 的注意力 LoRA 参数，完全不改动目标图库嵌入。训练数据为无需目标图像的图像—文本—文本（ITT）三元组，经由离线混合管道构建；训练阶段通过组合损失 $\mathcal{L}_{\rm compose}$ 与保留损失 $\mathcal{L}_{\rm preserve}$（含视觉保留与负例描述判别）协同更新查询编码器；推理阶段直接输出修改查询与恒等查询，通过免训练的 Chord 评分对冻结图库进行排序。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["CC3M 源图与描述<br/>含 DreamLIP 重写描述"] --> B["ITT 三元组数据构建<br/>规则替换 + 多模态 LLM 生成与过滤"]
    B --> C["查询编码器<br/>MLP 伪词映射器 + 文本 LoRA"]
    subgraph S1["目标描述引导的组合学习"]
        direction TB
        C1["恒等查询对齐源描述<br/>修改查询对齐目标描述"]
    end
    subgraph S2["跨修改视觉保留与负例判别"]
        direction TB
        C2["同源多修改查询均值<br/>对比对齐冻结源图嵌入"]
        C3["区分目标描述与<br/>未完成修改的负例描述"]
    end
    C --> S1
    C --> S2
    S1 --> D["更新后的查询编码器"]
    S2 --> D
    D -->|推理时输出修改查询与恒等查询| E["Chord 弦向评分<br/>绝对相似度 + 参考相对变化方向一致"]
    E --> F["冻结图库排序结果"]
```

### 关键设计

**1. ITT 三元组数据构建：无目标图像的高质量多视角监督池**

为了在不采集目标图的前提下同时提供修改目标与同源多修改样本，作者以 CC3M 图像及其源描述（含 DreamLIP 长描述）为起点，分两条路径离线构建 ITT 三元组。第一条是基于源描述的路线：先对颜色、材质、图案、数量等显式属性做词法替换，并用 Qwen3-8B 将精确片段改动改写为自然语言修改指令，再由 Qwen3.5-27B 基于源描述直接提出指令—目标描述对，每张源图提供 1 条描述驱动的修改记录。第二条是图像条件路线：直接把源图输入 Qwen3.5-9B 生成额外的修改指令、目标描述以及专门的负例描述（保留源图关键信息但未满足修改要求），贡献 542,849 条有效记录。

所有候选记录经过严格的自动过滤，剔除格式异常、超长、重复、无实质改动以及在源图支撑度、修改适用性或目标一致性校验中失败的样本，最终得到 313,240 张源图与 856,089 条修改三元组（每张源图最多保留 3 条修改）。再为每张源图补一条空修改的恒等条目（源图、空指令、源描述），组成共 1,169,329 条的组合训练池，为后续同时建模「改前状态」和「同源多改」打下数据基础。

**2. 目标描述引导的组合学习：轻量级适配下同时校准恒等与修改查询**

为了让模型在不重编码图库、不引入推理期大模型的情况下理解组合查询，作者沿用 Pic2Word 的伪词思路但扩展了文本侧适配：冻结的 CLIP 图像编码器提取源图特征后，经轻量级 MLP 映射器转换为伪词嵌入 $u$，填入类似「a photo of $[u]$ but $[m]$」的提示模板中，再送入带注意力 LoRA（秩 16）的文本编码器得到组合查询 $q$；当修改指令为空时，同一编码器输出恒等查询 $q_0$。

在组合目标 $\mathcal{L}_{\rm compose}$ 中，作者将恒等查询与冻结教师文本编码器给出的源描述嵌入对齐，将修改查询与目标描述嵌入对齐，在 512 大小的混合批次上最小化对称 InfoNCE 对比损失（温度 $\tau_c = 0.05$）。把恒等查询纳入同一套对比学习不仅让模型学会把视觉伪词还原到文本语义空间，还直接保证了推理阶段 Chord 评分所需的 $q_0$ 与 $q$ 处于严格对齐的同一语义坐标系中。

**3. 跨修改视觉保留与负例判别：守住源图未言明细节且不压制修改**

仅靠目标描述训练会导致文本未提及的源图视觉细节流失，但若把单个修改查询 $q_{i,k}$ 直接拉向源图嵌入 $r_i$，又会和文本修改目标产生正面冲突。本文的巧妙之处在于利用「同一源图对应多条不同修改」的结构：在专门采样的保留批次中，对同一源图 $I_i$ 出现的多个修改查询（不含恒等查询，且出现次数至少为 2）先求均值并做 L2 归一化，得到共享表示 $z_i$：

$$z_i = \operatorname{normalize}\!\left(\frac{1}{|\mathcal{K}_i|} \sum_{k \in \mathcal{K}_i} q_{i,k}\right)$$

不同修改引入的差异方向在平均过程中彼此抵消，留下的正是各条修改背后共同依赖的源图视觉内容。随后，视觉保留损失 $\mathcal{L}_{\rm visual}$（温度 $\tau_v = 0.03$）将 $z_i$ 与冻结源图嵌入 $r_i$ 做对比对齐（实现中将同批次内重复源图及相似度大于 0.999 的近重复源图均视为正例，避免假负例）。这样，源图以「跨修改共享教师」的方式补足目标描述漏掉的身份、衣着等细节，而不强迫单个查询退回原图。

为了防止视觉保留把模型拉得过于保守而忽略修改指令，作者进一步引入负例描述判别损失 $\mathcal{L}_{\rm negative}$（温度 $\tau_n = 0.07$）。对带有有效负例描述 $c_{i,k}^-$（保留源图内容但未实现修改）的样本，用二元 softmax 对比损失迫使修改查询 $q_{i,k}$ 更接近真实目标描述嵌入 $t_{i,k}$ 而远离负例描述嵌入 $n_{i,k}^-$：

$$\mathcal{L}_{\rm negative} = -\frac{1}{|\mathcal{V}|} \sum_{(i,k) \in \mathcal{V}} \log \frac{\exp(q_{i,k}^\top t_{i,k} / \tau_n)}{\exp(q_{i,k}^\top t_{i,k} / \tau_n) + \exp(q_{i,k}^\top n_{i,k}^- / \tau_n)}$$

视觉保留与负例判别共同构成 $\mathcal{L}_{\rm preserve} = \alpha \mathcal{L}_{\rm visual} + \beta \mathcal{L}_{\rm negative}$，一拉一推，在「保源」与「施改」之间形成精准约束。

**4. Chord 弦向评分：推理期融合绝对匹配与参考相对变化方向**

传统 CIR 检索仅按 $\cos(q, g_j)$ 排序，当候选图中存在多张与目标描述大致相符的近邻时，余弦相似度无法区分哪张候选图相对参考图 $r$ 发生的视觉变化真正对应了指令要求。Chord 评分在单位超球面上同时构造查询侧的弦向量 $q - q_0$（从恒等查询指向修改查询）和图像侧的弦向量 $g_j - r$（从参考图指向候选图），将二者的方向余弦加权叠加到标准相似度上：

$$S_j = \cos(q, g_j) + \lambda \cos(q - q_0, \; g_j - r)$$

由于该规则仅比较变化向量的方向而非模长，且无需修改任何已学习的查询嵌入或图库嵌入，它可以零训练成本即插即用到任意支持恒等查询的现有 CIR 模型上（如 Pic2Word、LinCIR、RTD），对 $N$ 张图库图像的渐近复杂度仍保持 $O(Nd)$。当候选图与参考图完全相同时，参考相对项置零。权重 $\lambda \ge 0$ 仅在验证集（CIRR R@1、CIRCO mAP@5、FashionIQ R@10 均值）上网格搜索选定单个标量后即固定迁移至所有测试集。

### 损失函数 / 训练策略
总训练目标为 $\mathcal{L}_{\rm PACT} = \mathcal{L}_{\rm compose} + \alpha \mathcal{L}_{\rm visual} + \beta \mathcal{L}_{\rm negative}$，默认权重 $\alpha = 1, \beta = 1$，无需额外的显式转移对齐损失。训练分为两阶段：先进行 333 步恒等预热（identity warmup），冻结文本编码器、仅训练 MLP 映射器（学习率 $10^{-4}$，温度 0.07，屏蔽相似度大于 0.999 的非对角源描述），再进行 1,000 步联合训练（映射器学习率 $3 \times 10^{-5}$，文本 LoRA 学习率 $10^{-5}$，rank=16）。

两个批次独立采样且大小均为 512：组合批次从 1,169,329 条恒等与修改混合池中均匀有放回采样；保留批次固定由 256 条描述驱动修改和 256 条图像条件修改组成，其中 128 条描述驱动样本刻意与图像条件样本共享源图，以保证每个批次都能形成充足的同源多修改组。优化器采用 AdamW（权重衰减 0.001，前 100 步线性升温后恒定，BF16 权重 + FP32 动量），结合微批次为 32 的梯度重放（gradient replay）保持大对比批次。ViT-L/14 在单张 RTX 3090 上仅需约 52 分钟（52 min 9 s）、峰值显存 8.19 GiB 即可完成全部训练。

## 实验关键数据

### 主实验
所有主对比基于 ViT-L/14，PACT 报告 5 个随机种子的官方测试集（CIRR、CIRCO）和验证集（FashionIQ、GeneCIS）均值，采用 Chord 评分（$\lambda$ 仅由验证集统一选定并零调参迁移至 GeneCIS）。

| 方法 | CIRR test R@1 | CIRR test R@5 | CIRR test R@10 | CIRCO test mAP@5 | CIRCO test mAP@10 | CIRCO test mAP@25 | FashionIQ Avg R@10 | FashionIQ Avg R@50 |
|------|---------------|---------------|----------------|------------------|-------------------|-------------------|--------------------|--------------------|
| Pic2Word (CVPR 2023) | 23.90 | 51.70 | 65.30 | 8.72 | 9.51 | 10.64 | 24.70 | 43.70 |
| SEARLE-XL (ICCV 2023) | 24.24 | 52.48 | 66.29 | 11.68 | 12.73 | 14.33 | 25.56 | 46.23 |
| CIReVL (GPT-3.5, ICLR 2024) | 24.55 | 52.31 | 64.92 | 18.57 | 19.01 | 20.89 | 28.55 | 48.57 |
| LinCIR (CVPR 2024) | 25.04 | 53.25 | 66.68 | 12.59 | 13.58 | 15.00 | 26.28 | 46.49 |
| PrediCIR (CVPR 2025) | 27.20 | 57.00 | 70.20 | 15.70 | 17.10 | 18.60 | 30.10 | 52.30 |
| RTD (ICCV 2025) | 26.63 | 56.17 | 68.96 | 17.11 | 18.11 | 20.06 | 30.24 | 51.08 |
| MoTa-Adapter (AAAI 2026) | 28.02 | 58.62 | 71.06 | 18.22 | 19.46 | – | 28.76 | 49.53 |
| De-MINDS (AAAI 2026) | 30.00 | 59.70 | **74.50** | 21.00 | 22.40 | 22.70 | 32.20 | **54.50** |
| FlowCIR (ECCV 2026) | 26.20 | 56.10 | 68.60 | 14.90 | 15.70 | 17.30 | 29.70 | 48.90 |
| **PACT (ours)** | **31.24** | **60.39** | 71.66 | **23.59** | **24.52** | **26.89** | **32.43** | 52.29 |

在跨骨干扩展上，PACT 同样在 CIRR 和 CIRCO 保持全面领先：ViT-B/32 下达到 CIRR R@1 30.09、CIRCO mAP@5 16.74；ViT-G/14 下达到 CIRR R@1 40.91、CIRCO mAP@5 31.48（对比 De-MINDS 30.80）。在条件相似度基准 GeneCIS（ViT-L/14 验证集）上，PACT 零调参迁移 $\lambda$ 后在四个边际任务的 R@1 均取最高（Focus 18.15、Change 16.96、Attribute 20.06、Object 15.06）。

### 消融实验
以下为 ViT-L/14 验证集上的训练目标与评分规则消融（Mean 为 CIRR R@1、CIRCO mAP@5、FashionIQ R@10 三项均值；Cosine 与 Chord 使用完全相同的检查点）：

| 配置 | CIRR R@1 | CIRCO mAP@5 | FashionIQ R@10 | 三基准均值 | 说明 |
|------|----------|-------------|----------------|------------|------|
| **PACT (full) + Chord** | **32.50** | **24.18** | **32.43** | **29.70** | 完整模型，三项指标均最优 |
| $\mathcal{L}_{\rm compose}$ only + Chord | 29.47 | 23.80 | 29.19 | 27.49 | 去掉保留目标后均值掉 2.21 |
| $\mathcal{L}_{\rm preserve}$ only + Chord | 28.58 | 16.12 | 29.45 | 24.72 | 仅靠保留无法替代组合监督，CIRCO 大跌 8.06 |
| $\mathcal{L}_{\rm compose} + \alpha\mathcal{L}_{\rm visual}$ + Chord | 30.40 | 23.64 | 30.47 | 28.17 | 单独加入视觉保留带来 +0.68，FashionIQ 提升明显 |
| $\mathcal{L}_{\rm compose} + \beta\mathcal{L}_{\rm negative}$ + Chord | 31.26 | 22.83 | 29.23 | 27.77 | 单独加入负例判别提升 CIRR，但 CIRCO 略降 |
| **PACT (full) + Cosine** | 25.76 | 18.68 | 28.29 | 24.24 | 同检查点下比仅组合训练仍高 +2.72 |
| $\mathcal{L}_{\rm compose}$ only + Cosine | 23.10 | 16.92 | 24.55 | 21.52 | 去掉 Chord 后相对完整模型低 5.46 |

在专门构建的 MovieNet 人物身份保留评测集（200 条跨镜头场景/动作修改查询，6,162 张带官方人物标注的图库）上，Top-1 身份保留率变化如下：

| 方法 | Cosine Top-1 身份保留 (%) | Chord Top-1 身份保留 (%) | 说明 |
|------|---------------------------|--------------------------|------|
| RTD | 64.0 | 64.5 | 强纯文本三元组基线 |
| $\mathcal{L}_{\rm compose}$ only | 58.0 | 62.0 | 仅目标描述监督时身份流失严重 |
| $\mathcal{L}_{\rm compose} + \alpha\mathcal{L}_{\rm visual}$ | 78.5 | 81.5 | 加入视觉保留后直接飙升 +20.5 / +19.5 个百分点 |
| **PACT (full)** | **80.5** | **82.5** | 完整模型最高，超越 RTD 16.5 / 18.0 个百分点 |

### 关键发现
- **组合与保留严格互补，缺一不可**：仅用 $\mathcal{L}_{\rm preserve}$ 会在 CIRCO 上骤降 8.06 分，说明保留损失不能替代目标描述对修改语义的监督；单独加入 $\mathcal{L}_{\rm visual}$ 或 $\mathcal{L}_{\rm negative}$ 均只能收回部分收益，二者联合才在三个基准同时超过仅组合训练，均值净增 2.21 分（Cosine 下净增 2.72 分）。
- **Chord 评分跨模型通用且专治余弦模糊区**：不经重训练直接叠加 Chord，Pic2Word、LinCIR、RTD、PACT 的三基准均值分别提升 0.58、1.93、0.45 和 5.46 分。按正负候选余弦差值分五档（Q1–Q5）的分析表明，余弦差距越小的模糊样本（Q5），Chord 纠错率越高，说明参考相对方向主要在余弦排序难分伯仲时发挥决胜作用。
- **小模型高能效媲美超大参数方案**：PACT-L/14 推理总参数约 443M，在 CIRCO test mAP@5 取得 23.59，不仅远超调用 LLM 推理的 CIReVL（18.57）、CoLLM（20.30）和 3B–7B 规模的 MCL（14.55–17.67），还以至少 5.7× 更少的参数几乎追平基于 ViT-G/14 的 PrediCIR-G/14（23.70）。
- **视觉保留对源图身份保持效果立竿见影**：MovieNet 评测中，加入 $\mathcal{L}_{\rm visual}$ 单独就将 Top-1 身份保留率从 58.0% 拉升到 78.5%（Cosine），证实了跨修改均值对齐源图嵌入确实锁住了文本漏写的视觉身份特征。

## 亮点与洞察
- **用「同源多修改均值」解耦保源与施改的冲突**：把同一源图在不同修改下的查询求平均后再对齐冻结源图，天然利用多条指令的差异相互抵消来提取「不变量」，避免了单条修改查询直接对齐源图导致的修改退化。这种基于组均值的不变性监督无需显式解耦网络结构，非常简洁。
- **把恒等查询 $q_0$ 从辅助训练任务转化为推理期的几何锚点**：训练时把空修改恒等查询与修改查询放在同一对比空间里，推理时自然得到查询空间的变化弦 $q - q_0$，与图像空间的 $g_j - r$ 形成对称的 Chord 评分，解释了为什么 PACT 从 Chord 中获得的收益（+5.46）远高于未显式校准恒等查询的基线（+0.45 至 +1.93）。
- **可迁移的设计范式**：对于任何「参考上下文 + 编辑指令 → 目标表示」的检索或条件生成任务（如多模态文档编辑检索、音频风格迁移检索、3D 资产属性编辑检索），都可以复用「多指令查询均值对齐源模态教师 + 推理期变化方向余弦重排」的两步套路，且无需改动线上已建好的向量索引。

## 局限与展望
- **细粒度姿态与局部动作约束仍受限**：作者在 Appendix F.5 的 MovieNet 失败案例中指出，当修改指令涉及高度细粒度的姿态或局部动作（如「双拳摆出特定姿势」「低头看手腕」）时，PACT 与 RTD 都会退化为仅匹配大场景、人物和衣着而漏掉精细动作，这与底层冻结 CLIP 视觉编码器对细粒度空间/动作表征的局限密切相关。
- **离线合成数据质量与评测公平性边界**：尽管训练阶段仅需约 52 分钟，但前期依赖 Qwen3-8B、Qwen3.5-9B 和 Qwen3.5-27B 离线生成与过滤 85 万余条 ITT 三元组及负例描述，并未统计离线造数据的算力成本，且自动过滤无法保证零噪声；此外，主表中 PACT 使用了 Chord 评分而部分基线保留原始余弦评分（尽管作者在消融中专门给出了同检查点下的 Cosine 对比和跨模型 Chord 评测）。
- **FashionIQ 高召回区间略有让步**：在 FashionIQ R@50 和 CIRR R@10 上，PACT 略逊于 De-MINDS（如 ViT-L/14 下 FashionIQ R@50 为 52.29 vs 54.50，ViT-G/14 下为 66.45 vs 70.50），说明在服饰类高度细粒度的文本属性组合上仍有提升空间。
- **可改进方向**：未来可探索自适应每个查询的 Chord 权重 $\lambda(I, m)$（例如对大幅度场景替换降低参考约束、对局部属性修改提高参考约束），或将 PACT 迁移至具备更强细粒度定位与长文本理解能力的下一代双塔编码器（如 SigLIP 2 / EVA-CLIP）。

## 相关工作与启发
- **vs Pic2Word / SEARLE / LinCIR / RTD（视觉反演与纯文本三元组）**：它们要么仅用图文对学习把图片映射成伪词、缺乏显式编辑监督，要么只在纯文本空间构造三元组（TTT）而脱离真实源图。本文保留真实源图并引入跨修改视觉保留损失，在保留参考人物身份方面（MovieNet 上超 RTD 16.5–18.0 个百分点）具有明显优势，但也需要多模态 LLM 离线生成 ITT 数据。
- **vs MCL / MoTa-Adapter（已有 ITT 方法）**：二者同样使用源图—指令—目标描述三元组，但仍以目标描述作为单一主导监督信号，且 MCL 在推理期依赖 3B–7B 级多模态 LLM。PACT 额外赋予源图「跨修改视觉教师」角色并结合轻量级 CLIP + LoRA，在更小推理开销下在 CIRCO 上大幅领先（23.59 vs 14.55–18.22）。
- **vs PDV / DIPNEC / Slerp（嵌入空间几何方法）**：这些工作在查询构造或表示学习阶段引入方向向量或球面插值，与特定模型耦合较紧；Chord 评分则完全不改变已学查询和图库向量，只在排序期叠加参考相对方向一致性，通用性和工程部署友好度更高。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 跨修改均值视觉保留与免训练 Chord 弦向评分构思清晰巧妙，直击 ITT 目标描述漏细节与余弦排序忽略相对变化两个真痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 CIRR、CIRCO、FashionIQ、GeneCIS 四大基准及 B/32、L/14、G/14 三种骨干，含 5 种子方差统计、严格分离训练与评分的消融，以及自建 MovieNet 身份保留定量与定性评测。
- 写作质量: ⭐⭐⭐⭐⭐ 动机叙述流畅自然，公式节制且推导自洽，附录对采样策略、重复正例处理和评测来源交代极为透明。
- 价值: ⭐⭐⭐⭐⭐ 冻结图库、单卡 3090 不到 1 小时训完且推理无大模型开销，同时 Chord 评分可直接赋能现有 CIR 检索系统，工程落地价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] ReCALL: Recalibrating Capability Degradation for MLLM-based Composed Image Retrieval](../../CVPR2026/multimodal_vlm/recall_recalibrating_capability_degradation_for_mllm-based_composed_image_retrie.md)
- [\[CVPR 2026\] STiTch: Semantic Transition and Transportation in Collaboration for Training-Free Zero-Shot Composed Image Retrieval](../../CVPR2026/multimodal_vlm/stitch_semantic_transition_and_transportation_in_collaboration_for_training-free.md)
- [\[ECCV 2026\] Generating a Paracosm for Training-Free Zero-Shot Composed Image Retrieval](../../ECCV2026/multimodal_vlm/generating_a_paracosm_for_training-free_zero-shot_composed_image_retrieval.md)
- [\[CVPR 2026\] Adapting In-context Generation for Enhanced Composed Image Retrieval](../../CVPR2026/multimodal_vlm/adapting_in-context_generation_for_enhanced_composed_image_retrieval.md)
- [\[CVPR 2025\] CoLLM: A Large Language Model for Composed Image Retrieval](../../CVPR2025/multimodal_vlm/collm_a_large_language_model_for_composed_image_retrieval.md)

</div>

<!-- RELATED:END -->
