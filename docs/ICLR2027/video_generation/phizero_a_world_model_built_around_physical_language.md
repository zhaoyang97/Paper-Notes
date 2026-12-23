---
title: >-
  [论文解读] PhiZero: A World Model Built Around Physical Language
description: >-
  [ICLR 2027][视频生成][物理世界模型] PhiZero 通过自监督学习将视频中的物理世界状态转移压缩为紧凑的离散「物理语言」序列，并采用「先推理、后渲染」范式（VLM 自回归预测物理语言 + 预训练扩散解码器渲染未来视频），在多项物理视频生成与物理理解基准上超越 Wan2.2-14B、Cosmos3-Super 等强基线，并支持动作条件模拟与零样本跨本体/虚实迁移。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "物理世界模型"
  - "物理语言"
  - "先推理后渲染"
  - "离散状态转移"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/phizero_a_world_model_built_around_physical_language/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/phizero_a_world_model_built_around_physical_language/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PhiZero: A World Model Built Around Physical Language

**会议**: ICLR 2027  
**arXiv**: [2607.28624](https://arxiv.org/abs/2607.28624)  
**OpenReview**: [https://openreview.net/forum?id=7kXAUvQqkf](https://openreview.net/forum?id=7kXAUvQqkf)  
**论文**: [Project Page](https://Phi-Zero.github.io/)  
**领域**: 视频生成  
**关键词**: 物理世界模型, 物理语言, 先推理后渲染, 离散状态转移, 视频生成  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/phizero_a_world_model_built_around_physical_language/](https://papernotes.org/ICLR2027/video_generation/phizero_a_world_model_built_around_physical_language/)  

## 一句话总结
PhiZero 通过自监督学习将视频中的物理世界状态转移压缩为紧凑的离散「物理语言」序列，并采用「先推理、后渲染」范式（VLM 自回归预测物理语言 + 预训练扩散解码器渲染未来视频），在多项物理视频生成与物理理解基准上超越 Wan2.2-14B、Cosmos3-Super 等强基线，并支持动作条件模拟与零样本跨本体/虚实迁移。

## 研究背景与动机
以 Sora 2、Veo 3.1、Cosmos 为代表的视频世界模型在画面逼真度上进步显著，但要支撑物理世界中的具身智能（Physical AI），模型必须真正掌握世界演化的动力学规律，而非只生成视觉上合理的像素。然而，主流方法普遍在像素空间或高维连续潜空间中直接预测未来帧，底层的物理动力学隐含在高维外观表征里，模型很容易生成画面精细但违背碰撞、重力或因果关系的输出——例如网球撞到橡皮鸭后，橡皮鸭纹丝不动。

另一方面，人类之所以能泛化地理解物理演化，是因为大脑不会死记硬背逐像素结果，而是从视觉经验中抽象出可复用的结构并用自然语言组织推理。但直接把自然语言搬到物理世界建模上存在根本瓶颈：自然语言粒度太粗，即便通过提示词增强（prompt enhancement）让大模型先写更详细的描述，也难以精确刻画物体形变、液体飞溅、连续转向幅度等细粒度状态变化；而传统的潜在动作（latent action）方法大多绑定在特定机器人本体或受限场景里，无法泛化到开放世界的物理演化。

本文试图在「像素预测太冗余」与「自然语言太粗糙」之间建立一层专门表达世界状态变化的中间符号空间。**核心 idea：从海量无标注开放世界视频中自监督学习一套紧凑离散的「物理语言」（Physical Language）来解耦外观与动力学，将视频世界模型拆解为「先在物理语言空间用 VLM 显式推理未来演化，再由预训练扩散解码器结合首帧渲染视频」的先推理后渲染（reason-then-render）范式。**

## 方法详解

### 整体框架
PhiZero 将条件视频预测 $p_{\theta,\psi}(\mathbf{V},\mathbf{z}\mid I^0, c)$ 分解为两步：先由物理语言推理器 $p_\theta(\mathbf{z}\mid I^0, c)$ 根据当前首帧 $I^0$ 和文本/动作意图 $c$ 自回归推断描述未来演化的离散物理语言序列 $\mathbf{z}$，再由物理语言解码器 $p_\psi(\mathbf{V}\mid I^0, \mathbf{z})$ 结合首帧外观与推断出的状态转移渲染出未来视频 $\mathbf{V}$。为此，系统包含两个先后训练的核心组件：物理语言分词器（Physical Language Tokenizer，含编码器与扩散解码器）先在无标注视频上通过重建学出外观解耦的离散转移词表，随后冻结分词器为物理语言推理器（Physical Language Reasoner）提供离散监督目标。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph S1["物理语言分词器（自监督重建）"]
        direction TB
        V["训练视频 V<br/>(33帧, 4秒)"] --> TE["转移级 Q-Former 与 FSQ 量化<br/>相邻潜状态对→256个离散物理词元 z"]
        TE --> DD["扩散先验解码器与纯噪声预热<br/>首帧 I0 + 物理语言 z → 重建视频"]
    end
    I0["首帧 I0 + 动作/文本意图 c"] --> R["基于预训练 VLM 的物理语言推理器<br/>自回归预测 256 个物理词元 z"]
    TE -.->|冻结提供离散监督目标| R
    R --> Render["扩散解码器渲染未来视频 V<br/>(或对真/假视频算对数似然做理解评测)"]
```

### 关键设计

**1. 转移级 Q-Former 与 FSQ 量化：把连续视频状态变化压缩为紧凑离散的物理语言**

如果直接对整段视频提取全局潜向量，单次编码需要同时吞下整段 4 秒的复杂演化，不仅难以学出细粒度动力学，还会丢失时间顺序。PhiZero 先用初始化自 Wan2.2 VAE 的时空编码器将 33 帧（4 秒、8 FPS）视频压成 9 个时间步的潜状态，然后显式对每一对相邻潜状态 $(\mathbf{x}^i, \mathbf{x}^{i+1})$ 运行共享参数的 Q-Former（含 32 个可学习转移查询），只提取该时间区间内的状态变化：

$$\mathbf{q}_i = \operatorname{QFormer}(\mathbf{Q}; \mathbf{x}^i, \mathbf{x}^{i+1}), \quad \mathbf{z} = \operatorname{FSQ}(\operatorname{Proj}_{\mathrm{down}}(\mathbf{q}))$$

将 8 个相邻区间的特征按时间顺序拼接，再经有限标量量化（FSQ，量化层级为 $(8,5,5,5,5,5)$，词表大小 25K，无需单独维护易坍塌的码本），最终整段 4 秒视频的未来演化只需 $(9-1)\times 32 = 256$ 个离散物理词元表示——相比 Wan2.2-5B VAE 的 44,800 个连续视觉词元压缩超过 170 倍，同时保留了严格的局部时序归纳偏置。

**2. 扩散先验解码器与纯噪声预热：迫使离散瓶颈只记动力学、不记静态外观**

要让仅 256 个离散词元承载丰富的世界演化，就必须避免瓶颈把容量浪费在纹理、背景等静态细节上。PhiZero 直接采用预训练视频扩散模型 Wan2.2-5B 作为解码器，保留其原有架构并用投影后的物理语言上下文替换原本的文本条件，同时将干净的首帧 $I^0$ 作为视觉条件输入。首帧负责锚定静态场景外观，预训练扩散先验负责补全高频纹理与真实感，从而把离散瓶颈彻底解放出来，只编码「从首帧出发发生了什么变化」。

然而，直接用标准流匹配（flow matching）微调预训练扩散解码器会遇到一个隐蔽的捷径问题：扩散模型在中等噪声步上可以看到部分加噪后的目标帧信息，于是倾向于偷懒依赖自身已有的去噪先验，直接忽略新接入的物理语言条件。为此，作者在预训练前三个阶段的初期引入「纯噪声预热」（Pure-noise Warm-up）：将所有未来帧潜变量全部从纯高斯噪声初始化，迫使解码器必须严格依赖首帧与物理语言才能重建视频，预热结束后再恢复标准流匹配噪声调度。此外，在预训练第 4 阶段采用跨分辨率重建（输入 $256\times 448$、解码输出 $512\times 896$），进一步强化瓶颈对动力学而非高频像素的专注度。

**3. 基于预训练 VLM 的物理语言推理器：把世界演化转化为语言模型式的显式自回归推理**

有了离散物理语言词表后，预测未来演化就可以直接借力大视觉语言模型的视觉语义与常识先验。PhiZero 以 Qwen3-VL-4B 为基座，向其词表中扩展 25K 个原子符号分别对应每个 FSQ 索引，输入首帧 $I^0$ 与文本动作意图 $c$，按时间顺序自回归预测长度为 256 的物理语言序列，并以离线提取的真实视频物理语言序列做交叉熵监督：

$$\mathcal{L}_{\mathrm{VLM}} = -\sum_{j=1}^{N} \log p_\theta(z_j \mid I^0, c, z_{<j})$$

这一设计带来三个直接收益：第一，推理阶段只需用 VLM 生成 256 个离散 token，再交由扩散解码器渲染，把「想清楚会发生什么」与「画得像不像」彻底解耦；第二，对给定候选视频，先经分词器编码成物理语言序列，即可用推理器计算其条件对数似然，从而天然统一物理生成与物理理解（判断哪段视频更符合物理/因果规律）；第三，在机器人控制（AGI-Bot RealRobot）或自动驾驶（nuScenes）等下游应用中，只需把 8 FPS 采样的关节/夹爪位姿或自车轨迹序列化为数值文本作为输入条件 $c$，无需改动架构即可实现细粒度动作条件世界模拟，结合滑窗自回归还能支持连续自然语言指令的交互式推演。

### 损失函数 / 训练策略
分词器与推理器均采用分阶段数据筛选与课程学习（均在 128 张 A100 上训练）：
- **物理语言分词器**：从 50K 小时真实视频筛选出 10K 小时无标注视频做 4 阶段课程预训练——先在 $256\times 448$ 下将时长从 1 秒（9 帧）→ 2 秒（17 帧）→ 4 秒（33 帧）逐步拉长（每阶段初期分别配 50K / 20K / 20K 步纯噪声预热），第 4 阶段保持输入 $256\times 448$ 而输出升至 $512\times 896$；随后用美学、运动幅度、VLM 状态转移可观测性二次过滤并混入约 1K 小时仿真视频（Physics101、Phyco、ComPhy、Cosmos3、CLEVRER、Physion/++ 等），构成 5M 条 4 秒片段进行全模型 SFT，最后冻结编码器与量化器仅精调扩散解码器。扩散解码器用 rank=32 的 LoRA 微调，总目标为流匹配损失叠加权重 0.005 的 FSQ 熵正则（防止词表利用不均）与权重 0.1 的 REPA 语义对齐损失。
- **物理语言推理器**：分两阶段训练。阶段 1 在上述 5M 条片段上继续预训练（50K 步，batch size 512，lr $5\times 10^{-5}$），为防文本泄露物理后果，专门提示 VLM 生成的描述只写高层起始动作或交互意图，不剧透中间演化与次生结果；阶段 2 用 VLM 过滤出 800K 条高运动、强物理交互片段，再加入 200K 条仿真数据组成 1M 语料做运动聚焦 SFT（10K 步，lr $1\times 10^{-5}$）。

## 实验关键数据

### 主实验
在 3 个物理视频生成基准与 3 个物理视频理解基准上，PhiZero（基于 4B VLM + 5B 扩散解码器）整体达到 SOTA，甚至在多项物理指标上超过参数量更大的 Wan2.2-14B 与闭源/超大模型 Cosmos3-Super、Sora 2、Veo 3.1：

| 基准 | 任务类型 | 核心指标 | PhiZero (Ours) | 代表强基线 | 相对提升 |
|------|----------|----------|----------------|------------|----------|
| Physics-IQ Verified | 物理结果保真度（生成） | IQ-Score ↑ / S-IoU ↑ / ST-IoU ↑ | **41.2** / **58.2** / **36.8** | Cosmos3-Super (39.5) / Wan2.2-14B (32.2) / Wan2.2-5B (21.2) | 超 Cosmos3-Super +1.7；超同基座 Wan2.2-5B +20.0 |
| PhyGround | 物理定律遵循（生成） | Physics Score ↑ / Overall ↑ | **3.01** / **2.97** | Wan2.2-14B (2.90 / 2.95) / Veo3.1 (2.85 / 2.93) | Physics Score +0.11，Overall +0.02 |
| WorldModelBench | 通用世界建模（生成） | Physics Adherence ↑ / Total ↑ | **4.88** / **8.19** | Runway (4.27 / 8.08) / Wan2.2-5B (4.51 / 7.98) | Physics Adherence +0.37~+0.61，Total +0.11 |
| IntPhys2 | 直觉物理理解（理解） | Overall Acc ↑ (Easy / Med / Hard) | **56.34** (60.98 / **60.50** / 52.38) | Gemini-2.5 Flash (55.63) / V-JEPA (53.75) | Overall +0.71 |
| LikePhys | 物理合理性判别（理解） | Avg. Error ↓ (Rigid ↓) | **41.7** (**29.14**) | Hunyuan-Video (43.6 / 36.34) / Wan2.1-14B (43.8) | Avg. Error 降 1.9，刚体误差降 7.20 |
| YoCausal | 真实世界因果理解（理解） | RSI ↑ / CCI ↑ / Agg. Rank ↓ | 55.54 / **6.20** / **2.0** | Wan2.1-14B (53.24 / 5.91 / 3.5) / Wan2.2-14B (3.5) | CCI 最高，综合排名第 1（2.0 vs 3.5） |

在 500 条 4 秒真实视频（8 FPS、$512\times 896$）的重建评测中，物理语言分词器仅用 **256** 个离散词元即达到 PSNR **28.9** / SSIM **0.903** / LPIPS **0.087**，显著优于相近压缩率甚至更多词元的 Video-LaVIT（270 tokens，PSNR 23.6，LPIPS 0.175）与 VideoFlexTok（576 tokens，PSNR 26.5，LPIPS 0.167）。

### 消融实验
分词器架构与训练策略消融（500 条真实视频重建）及推理器关键设计消融（Physics-IQ Verified）：

| 模块 / 实验 | 配置 | 关键指标 | 说明 |
|-------------|------|----------|------|
| 分词器重建 | Full | PSNR **28.9** / SSIM **0.903** / LPIPS **0.087** | 完整物理语言分词器 |
| 分词器重建 | w/o Diffusion Dec | PSNR 26.6 / SSIM 0.875 / LPIPS 0.119 | 换用确定性解码器掉点最大（PSNR -2.3，LPIPS 恶化 +0.032） |
| 分词器重建 | w/o Pure-noise Warm-up | PSNR 27.9 / SSIM 0.894 / LPIPS 0.091 | 去掉纯噪声预热后 PSNR 降 1.0，易走去噪捷径 |
| 分词器重建 | w/o Trans. Q-Former | PSNR 28.2 / SSIM 0.896 / LPIPS 0.089 | 换用全局 Q-Former 后 PSNR 降 0.7 |
| 推理器生成 | Wan2.2-5B (Baseline) | IQ-Score 21.2 | 直接像素空间预测基线 |
| 推理器生成 | + Prompt Enhancement | IQ-Score 26.6 | 仅靠自然语言细化提示词提升有限（+5.4），仍远低于 PhiZero |
| 推理器生成 | Ours w/o Simulation Data | IQ-Score 37.7 | 去掉仿真数据掉 3.5 分，证明仿真交互可显著惠及真实世界预测 |
| 推理器生成 | Ours w/o Two-stage Training | IQ-Score 39.2 | 联合训练替代两阶段 SFT 掉 2.0 分 |
| 推理器生成 | Ours (Full) | IQ-Score **41.2** | 完整模型，比同扩散基座基线高出 +20.0 |

### 关键发现
- **扩散先验是高压缩解耦的最大功臣**：去掉扩散解码器改用确定性解码器导致重建 PSNR 暴跌 2.3 dB、LPIPS 恶化近 37%，说明只有把高频外观重建外包给预训练扩散先验，256 个离散词元才能腾出容量专注刻画状态转移。
- **自然语言不足以承载细粒度物理推理**：在 Wan2.2-5B 上加 Prompt Enhancement 仅把 IQ-Score 从 21.2 提到 26.6，而改在物理语言空间用 4B VLM 推理直接跃升至 41.2，定量验证了细粒度中间符号表征的必要性。
- **物理语言具备清晰的运动学语义与外观解耦性**：对 nuScenes 驾驶片段和 AGI-Bot 机械臂夹爪动作做 PCA + UMAP 可视化，物理语言表征按真实运动学模式（静止、不同转向流形；夹爪上下开合与清扫）自然聚类；编辑首帧外观（包括用 GPT-Image 2.0 把人换成 Unitree G1 人形机器人、人手换成 Sharpa 灵巧手、或把 LIBERO 仿真首帧转成写实画面）后保持物理语言不变直接解码，即可实现零样本跨本体与 sim-to-real 动作迁移。
- **强弱项分化明显**：在刚体力学（LikePhys Rigid 误差 29.14，远低于 Hunyuan-Video 的 36.34）和物体碰撞/重力形变上优势突出，但在流体动力学（LikePhys Fluid 53.15 vs LTX-Video-2B 的 33.43）以及 IntPhys2 的 Hard 子集（52.38 vs V-JEPA 的 57.42）上仍有提升空间。

## 亮点与洞察
- **用「纯噪声预热」精准破解扩散解码器的条件忽略捷径**：在预训练扩散模型上接新条件瓶颈时，模型在低/中噪声步极易靠自身去噪先验糊弄过去而不去读条件。先强制从纯噪声重建再恢复流匹配调度，是一个简单、通用、可直接迁移到各类扩散自编码器或条件生成任务中的训练 trick。
- **用物理语言自然打通生成、理解与零样本迁移**：把世界演化压成 256 个离散 token 后，自回归 VLM 既能采样生成未来（先推理后渲染），又能直接算条件对数似然做物理合理性与因果判别（统一生成与理解），还能通过「换首帧、留物理语言」做零样本跨本体和虚实迁移——这种一石三鸟的简洁性是全篇最让人眼前一亮的地方。
- **防泄露的起始意图标注策略**：训练推理器时刻意约束 VLM 标注器只描述起始动作与意图、禁止剧透后续物理结果，逼迫推理器真正根据首帧与物理常识去推演后果，这一数据构建思路非常值得其他物理/因果世界模型借鉴。

## 局限与展望
- **经验符号而非显式物理规律**：作者坦承当前物理语言是从数据中学出的经验状态转移符号，尚未直接对齐到可解释的物理变量（如质量、速度、摩擦系数）或形式化物理定律。
- **受限于视觉可观测性与固定时窗**：纯靠观测视频学习难以覆盖触觉交互、微观粒子动力学等视觉不可见或有歧义的物理过程；当前单次建模固定为 4 秒（33 帧），长程推演依赖首尾相接的滑窗自回归，容易累积误差，后续需探索层次化或循环预测架构。
- **下游具身与迁移缺少定量指标，且跨本体迁移仍需源域微调与外部图像编辑**：虽然展示了机器人控制、自动驾驶、跨本体和 sim-to-real 迁移的定性效果，但这些应用未报告定量成功率或控制误差；此外，零样本动作迁移实际仍依赖在源域视频上短暂微调分词器，以及用 GPT-Image 2.0 高质量编辑首帧，真正在端到端机器人策略学习中的闭环收益还有待验证。

## 相关工作与启发
- **vs 直接像素预测视频世界模型（如 Sora 2、Cosmos 3、Wan 2.2）**：后者将动力学隐式揉进高维像素/连续潜空间预测器中；PhiZero 通过离散物理语言把动力学推理显式剥离出来交给 VLM，在 4B+5B 的中等参数规模下就在物理保真度基准上反超 14B 及超大模型，不过单帧视觉细节上限仍受制于所选扩散解码器基座。
- **vs 潜在动作世界模型（如 Genie、LAPA、UniVLA、AdaWorld）**：这类方法同样从无标注视频提取离散潜在动作，但通常绑定于特定机器人本体、游戏或受限控制环境；PhiZero 将类似转移建模思想扩展到开放世界物理现象，并借助预训练 VLM + 扩散先验同时支持通用物理生成、理解与跨领域迁移。
- **vs 显式物理约束 / VLM 轨迹规划视频生成（如 PhysGen、VLIPP、WISA）**：前者依赖外部物理仿真器、预定义刚体变量或显式物体轨迹作为中间表示，难以覆盖液体、火焰、复杂形变等开放现象；PhiZero 不依赖显式物理规则监督，仅靠自监督视频重建学习通用离散转移语言，泛化面更广，但在可解释性与严格物理守恒保证上弱于物理引擎耦合方案。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将外观解耦的离散状态转移表征与 VLM 自回归推理、扩散先验渲染结合成「先推理后渲染」物理世界模型，思路清晰且统一了生成、理解与迁移。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 3 个物理生成基准、3 个物理理解基准、分词器重建与核心消融，数据扎实；但机器人/驾驶控制与跨本体迁移部分缺少定量评测。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、动机自然，公式与文字配合克制，附录对数据配比、课程训练、评测协议交代详尽。
- 价值: ⭐⭐⭐⭐⭐ 展示了无需超大扩散模型即可显著提升物理一致性的可行路径，其纯噪声预热与离散物理语言接口对视频世界模型和具身智能均有较高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Physical Object Understanding with a Physically Controllable World Model](../../CVPR2026/video_generation/physical_object_understanding_with_a_physically_controllable_world_model.md)
- [\[ICLR 2027\] WBench: A Comprehensive Multi-turn Benchmark for Interactive World Model Evaluation](wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati.md)
- [\[ICML 2025\] How Far is Video Generation from World Model: A Physical Law Perspective](../../ICML2025/video_generation/how_far_is_video_generation_from_world_model_a_physical_law_perspective.md)
- [\[ICLR 2027\] Can Video World Models Track Unobserved World States?](can_video_world_models_track_unobserved_world_states.md)
- [\[ICLR 2027\] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory](l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory.md)

</div>

<!-- RELATED:END -->
