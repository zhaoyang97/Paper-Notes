---
title: >-
  [论文解读] Enhancing Autoregressive Video Generation via Representation Adversarial Distillation
description: >-
  [ICLR 2027][视频生成][自回归视频生成] 本文提出表示空间对抗蒸馏框架 Radian，在 on-policy 分布匹配蒸馏（DMD）之外引入基于冻结视觉基础模型（DINOv2）多尺度解码帧特征的真实数据对抗监督，在不改变推理架构和采样步数的前提下，在 Wan2.1-1.3B 的 4 步分块、1 步逐帧及 60 秒长视频生成上均取得最优画质与时序稳定性（4 步 VBench Total 0.8444、VideoAlign Total 0.8033，60 秒 VBench-Long Total 0.8041）。
tags:
  - "ICLR 2027"
  - "视频生成"
  - "自回归视频生成"
  - "分布匹配蒸馏"
  - "表示空间对抗蒸馏"
  - "视觉基础模型"
  - "少步生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_generation/enhancing_autoregressive_video_generation_via_representation_adversarial_distill/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_generation/enhancing_autoregressive_video_generation_via_representation_adversarial_distill/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Enhancing Autoregressive Video Generation via Representation Adversarial Distillation

**会议**: ICLR 2027  
**arXiv**: [2609.40037](https://arxiv.org/abs/2609.40037)  
**OpenReview**: [https://openreview.net/forum?id=usS4ezuqQp](https://openreview.net/forum?id=usS4ezuqQp)  
**论文**: [项目页](https://rslinfy.github.io/Radian-Project-Page)  
**领域**: 视频生成  
**关键词**: 自回归视频生成, 分布匹配蒸馏, 表示空间对抗蒸馏, 视觉基础模型, 少步生成  
**网页版**: [https://papernotes.org/ICLR2027/video_generation/enhancing_autoregressive_video_generation_via_representation_adversarial_distill/](https://papernotes.org/ICLR2027/video_generation/enhancing_autoregressive_video_generation_via_representation_adversarial_distill/)  

## 一句话总结
本文提出表示空间对抗蒸馏框架 Radian，在 on-policy 分布匹配蒸馏（DMD）之外引入基于冻结视觉基础模型（DINOv2）多尺度解码帧特征的真实数据对抗监督，在不改变推理架构和采样步数的前提下，在 Wan2.1-1.3B 的 4 步分块、1 步逐帧及 60 秒长视频生成上均取得最优画质与时序稳定性（4 步 VBench Total 0.8444、VideoAlign Total 0.8033，60 秒 VBench-Long Total 0.8041）。

## 研究背景与动机
流式视频生成（如交互式世界模型、实时数字人、在线视频编辑）需要模型按因果顺序持续吐出视频块并保持极低延迟。以 CausVid、Self Forcing、Causal Forcing 为代表的少步自回归蒸馏方法，通过 KV 缓存复用历史上下文并在学生自身生成轨迹（on-policy rollout）上做分布匹配蒸馏（DMD），显著缩小了训练与推理之间的分布偏差。然而在少步去噪下，早期时间块引入的细微伪影会被当作后续块的生成条件不断放大，导致长程生成中出现细节模糊、结构漂移与运动失稳。

更深层的瓶颈在于现有蒸馏目标的监督空间受限。DMD 通过教师与假分数模型在扩散潜空间中的分数差来对齐分布，从未直接监督 VAE 解码后的 RGB 视频是否接近真实画质。另一路对抗蒸馏方法（如 APT、AAPT、One Forcing 等 DiT-GAN 路线）虽引入了真实数据判别器，但判别直接发生在 VAE 潜变量或 DiT 内部去噪特征上：一方面，这些特征空间与 DMD 所在的扩散空间高度耦合，对抗梯度与蒸馏梯度容易重叠甚至冲突；另一方面，不经过 RGB 解码就无法捕捉纹理糊化、解码伪影或闪烁畸变。

本文的切入角度是把图像对抗蒸馏中「冻结外部视觉基础模型（VFM）特征空间」的思路系统引入自回归视频蒸馏，并针对视频显存瓶颈与训练稳定性重新设计采样、多尺度判别与阶段调度。**核心 idea：在 on-policy DMD 锚定教师先验的同时，对自回归 rollout 稀疏解码出的 RGB 帧提取冻结 DINOv2 多层表示，用轻量密集判别头施加真实数据对抗监督，从而以零推理额外开销向生成器注入与 DMD 正交的感知与语义梯度。**

## 方法详解

### 整体框架
Radian 的目标是在不改动因果学生生成器（Wan2.1-T2V-1.3B）结构和推理去噪预算的前提下，提升少步自回归视频生成的感知真实感与长程稳定性。训练阶段分为三个顺次衔接的阶段：先用因果 ODE 轨迹初始化学生模型，再通过 DMD 稳定化与判别器校准让模型适应自身历史上下文并预热判别器，最后开启联合表示对抗蒸馏，同时优化潜空间 DMD 损失与解码 RGB 表示空间对抗损失；推理时移除教师模型、假分数模型、冻结 VFM 与判别头，仅保留因果学生与原有采样步数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["文本条件 + 高斯噪声"] --> B["三阶段训练与门控调度<br/>ODE初始化 → DMD稳定与判别器校准 → 联合蒸馏"]
    B --> C["因果学生自回归 Rollout<br/>KV缓存分块生成潜序列"]
    C --> D["On-Policy DMD 分支<br/>冻结教师 vs 假分数潜空间对齐"]
    subgraph E["稀疏解码与多尺度密集判别"]
        direction TB
        E1["无放回稀疏采样 M 帧<br/>局部潜邻域经冻结 VAE 解码"]
        E2["冻结 VFM 提取多层特征<br/>全局 token 广播融合空间 patch"]
        E3["轻量 Conv1d 密集判别头<br/>对比真实帧计算 Hinge 对抗损失"]
        E1 --> E2 --> E3
    end
    C --> E1
    D --> F["联合目标更新学生<br/>推理阶段移除辅助模块"]
    E3 --> F
```

### 关键设计

**1. 三阶段训练与门控调度：先稳住因果分布与判别器，再放开联合对抗优化**

直接从随机初始化的判别器向自回归生成器回传对抗梯度，极易破坏刚建立的因果时序建模。Radian 将训练拆为三步：Stage I 沿用预计算 ODE 轨迹做回归初始化（分别兼容双向教师初始化的 Self Forcing 权重或自回归教师初始化的 Causal Forcing 权重），让学生先具备稳定的少步因果求解能力；Stage II 运行 200 轮 on-policy DMD 让学生适应自身 rollout 历史，同时用真实视频和截断梯度的解码学生帧预热判别器，并用可调门控 $g_t=0$ 阻断对抗梯度回流生成器；Stage III 在判别器校准完成后将 $g_t$ 置为 1 并降低学习率，让 DMD 与表示对抗损失联合微调学生。

整个联合阶段中，DMD 与对抗分支分别在各自独立的 on-policy rollout 上计算，避免单条轨迹梯度相互干扰。DMD 负责把学生锚定在冻结 14B 教师的生成先验与文本对齐能力上，对抗分支则基于真实视频持续压低模糊、漂移和畸变模式，两者的分工比单纯依赖对抗后训练更稳定。

**2. 稀疏解码与多尺度密集判别：以低显存代价把像素级感知梯度传回潜空间**

把整段 81 帧视频全量通过冻结 VAE 和视觉编码器并保留反传梯度会带来巨大的激活显存开销。Radian 采用稀疏时间采样：从 21 个潜帧位置中无放回均匀采样 $M=8$ 个位置，按归一化时间坐标映射到真实视频对应帧（81 帧视频中潜索引 $i$ 对应 RGB 第 $4i$ 帧）；对每个采样位置仅解码以它为中心的极短潜邻域，取出中心 RGB 帧并做随机方框裁剪（边长 64/128/192，概率 0.5）与缩放到 $518\times 518$。真实视频和生成视频独立采样、只对齐相对时间位置，使判别器学习分布级真实性而非逐帧配对误差。

在特征提取端，默认冻结 DINOv2-S/14 并同时取出 patch 输入层与第 $\{6,8,10,11\}$ 层的空间 token；每一层都将全局 CLS readout 广播加到所有空间 patch token 上，让局部纹理特征携带全局语义上下文。随后每层各自接一个轻量级无条件密集判别头（谱归一化 Conv1d、局部归一化、LeakyReLU 及带循环填充和 $1/\sqrt{2}$ 残差缩放的 kernel-9 残差块），对所有空间位置输出密集真假 logit，并以 Hinge 损失训练判别器、最大化假样本均值 logit 更新生成器：

$$\mathcal{L}_{\mathrm{adv}}^{\Phi} = -\mathbb{E}_{\hat{\mathbf{z}}\sim p_{\theta}^{\mathrm{AR}}}\left[\left\langle H_{\psi}\left(\mathcal{R}_{\Phi}\left(\mathcal{D}_{\mathrm{VAE}}(\hat{\mathbf{z}})\right)\right)\right\rangle\right]$$

判别器更新时截断生成视频梯度，生成器更新时固定判别头但保留梯度穿透冻结 VFM、预处理与 VAE 解码器（配合激活重计算降低显存）。由于判别器不以文本为条件，它被迫完全依靠视觉外观与结构证据分辨真假，文本对齐则交由条件生成器与 DMD 保证。

**3. 跨视觉基础模型表示空间分析：为何外部紧凑图像 VFM 与 DMD 最互补**

作者在同一因果学生与 DMD 流程下，系统构建了三类对比判别表示接口：图像 VFM（DINOv2、DINOv3、SigLIP2）、视频 VFM（V-JEPA 2.1、VideoMAE 及 DINOv2+VideoMAE 混合）以及扩散内部特征（冻结 Wan-14B 教师加同时间步同噪声潜特征的 DiT-GAN）。梯度方向诊断显示，扩散内部特征的对抗梯度与 DMD 高度耦合，本质上是在重复加强原有蒸馏方向；而外部 VFM（如在 VideoMAE 辅助实验中测得 127 次更新的 GAN-DMD 梯度余弦相似度为 $-0.0234 \pm 0.0534$，中位梯度范数比 0.8381）提供了近似正交且量级相当的互补信号。

进一步对比不同外部编码器发现，视频 VFM 虽能提供跨帧时序约束，但往往通过压低运动幅度来换取一致性；而在图像 VFM 内部，DINOv2-S/14 比更大尺寸的 B/L/G 取得了更好的综合平衡，因为过大编码器的深层特征语义不变性过强，反而丢弃了捕捉渲染伪影所需的局部外观线索。

### 损失函数 / 训练策略
三阶段总目标在 Stage III 写为 $\mathcal{L}_{\mathrm{Radian}}(t)=\lambda_{\mathrm{DMD}}\mathcal{L}_{\mathrm{DMD}}+g_t\lambda_{\mathrm{adv}}\mathcal{L}_{\mathrm{adv}}^{\Phi}$，默认 $\lambda_{\mathrm{DMD}}=\lambda_{\mathrm{adv}}=1$。学生为因果 Wan2.1-T2V-1.3B，冻结教师为双向 Wan2.1-T2V-14B（蒸馏时 CFG 系数 3.0，学生推理关闭 CFG），假分数模型为 1.3B 可训练网络。

训练使用 40K 带标注视频数据（81 帧、$832\times 480$、16 FPS），在 8 张 NVIDIA B300 GPU 上使用 bf16、hybrid FSDP 与激活重计算。外循环每 5 步更新 1 次生成器、其余 4 步更新假分数模型与判别器；分块 4 步配置下 Stage II 跑 200 轮（生成器 LR $2\times 10^{-6}$、判别器 LR $3\times 10^{-5}$），Stage III 跑 600 轮（生成器 LR 降至 $5\times 10^{-7}$、判别器 LR $3\times 10^{-6}$，生成器 EMA 0.99），假分数模型 LR 恒为 $4\times 10^{-7}$。1 步逐帧配置（首帧 4 步增强、后续每帧 1 步）先跑 500 轮纯 DMD 再做 100 轮判别器校准后进入联合训练；60 秒长视频直接将 4 步 Radian 权重接入 Rolling Forcing 推理框架，无需额外长视频训练。

## 实验关键数据

### 主实验
所有定量实验均在 946 条提示词、$832\times 480$ 分辨率、16 FPS 及相同的 15 个随机推理种子下评测并取均值。下表汇总 4 步分块短视频（81 帧）、1 步逐帧短视频（81 帧，$1^\dagger$ 表示首帧 4 步增强）与 60 秒长视频（957 帧）的核心对比结果：

| 设置 / 数据集 | 方法 | NFE | VBench Total ↑ | Quality ↑ | Semantic ↑ | Dynamic ↑ | Imaging ↑ | VideoAlign Total ↑ |
|---|---|---|---|---|---|---|---|---|
| 4 步分块 (5s) | Self Forcing | 4 | 0.8393 | 0.8471 | 0.8082 | 0.6972 | 0.6995 | 0.4995 |
| 4 步分块 (5s) | Causal Forcing | 4 | 0.8400 | 0.8495 | 0.8019 | **0.8694** | 0.6993 | 0.2663 |
| 4 步分块 (5s) | Salt | 4 | 0.8434 | 0.8548 | 0.7982 | 0.7926 | 0.7034 | 0.3936 |
| 4 步分块 (5s) | DiT-GAN | 4 | 0.8411 | 0.8483 | **0.8122** | 0.5954 | 0.6984 | 0.4327 |
| 4 步分块 (5s) | Radian (CD init) | 4 | 0.8439 | **0.8550** | 0.7993 | 0.7972 | 0.7037 | 0.3979 |
| 4 步分块 (5s) | **Radian (本文)** | 4 | **0.8444** | 0.8541 | 0.8054 | 0.8056 | **0.7148** | **0.8033** |
| 1 步逐帧 (5s) | Causal Forcing++ | $1^\dagger$ | 0.8383 | 0.8473 | 0.8025 | - | - | -0.1813 |
| 1 步逐帧 (5s) | One Forcing | $1^\dagger$ | 0.8415 | **0.8533** | 0.7943 | - | - | 0.0448 |
| 1 步逐帧 (5s) | **Radian (本文)** | $1^\dagger$ | **0.8417** | 0.8511 | **0.8040** | - | - | **0.2563** |
| 60 秒长视频 | Rolling Forcing | 5 | 0.7805 | 0.8191 | **0.6260** | 0.4532 | 0.7075 | - |
| 60 秒长视频 | **Radian (本文)** | 4 | **0.8041** | **0.8511** | 0.6160 | **0.6741** | **0.7194** | - |

在 4 步分块设置下，Radian 的 VideoAlign 分项 VQ/MQ/TA 分别达到 0.2134 / 0.2094 / 0.3805，显著高于 Self Forcing（0.0695 / 0.0616 / 0.3683）与 DiT-GAN（-0.0242 / 0.0855 / 0.3715）；在 1 步逐帧设置下，One Forcing 虽有较高 VBench Quality，但定性上存在快速闪烁、异常拉近和结构变形，Radian 将 VideoAlign Total 从 0.0448 提升至 0.2563、Text Alignment 从 0.3168 提升至 0.4105。

### 消融实验
下表汇总表示空间选择（Table 2）、DINOv2 编码器规模（Table 3）与特征层数（Table 4）三组关键消融：

| 消融维度 | 配置 | VBench Total ↑ | Quality ↑ | Semantic ↑ | Dynamic ↑ | VideoAlign Total ↑ | 说明 |
|---|---|---|---|---|---|---|---|
| 表示空间 | DINOv2-S/14 (默认) | **0.8444** | **0.8541** | 0.8054 | **0.8056** | **0.8033** | 综合平衡最佳，梯度稳定 |
| 表示空间 | DINOv3-S/16 | 0.8401 | 0.8498 | 0.8012 | 0.7685 | 0.8006 | MQ 最高 (0.2937)，但梯度激进难稳定 |
| 表示空间 | SigLIP2-B/16 | 0.8391 | 0.8475 | 0.8052 | 0.6343 | 0.6226 | 偏重语义一致性，对渲染伪影敏感度弱 |
| 表示空间 | V-JEPA 2.1-B | 0.8360 | 0.8430 | 0.8078 | 0.5991 | 0.5892 | TA 最高 (0.4119)，但压低动态幅度 |
| 表示空间 | VideoMAE | 0.8372 | 0.8436 | 0.8115 | 0.5213 | 0.5888 | 语义与色彩强，但运动明显保守 |
| 表示空间 | DINOv2 + VideoMAE | 0.8434 | 0.8525 | 0.8070 | 0.6593 | 0.4485 | Multi-Obj 最高 (0.8652)，但 VA 下降 |
| 表示空间 | DiT-GAN (Wan-14B) | 0.8411 | 0.8483 | **0.8122** | 0.5954 | 0.4327 | 与 DMD 耦合强，VQ 为负 (-0.0242) |
| 编码器规模 | DINOv2-S/14 | **0.8444** | **0.8541** | **0.8054** | - | 0.8033 | 最佳综合平衡 |
| 编码器规模 | DINOv2-B/14 | 0.8322 | 0.8404 | 0.7993 | - | **0.8910** | VA 更高但 VBench 掉点明显 |
| 编码器规模 | DINOv2-L/14 | 0.8301 | 0.8366 | 0.8042 | - | 0.3686 | 过大模型丢弃局部外观线索 |
| 编码器规模 | DINOv2-G/14 | 0.8387 | 0.8475 | 0.8035 | - | 0.3257 | 梯度噪声增大，VA 大幅下滑 |
| 特征层数 | 1 层 $\{11\}$ | 0.8182 | 0.8206 | **0.8085** | - | 0.6747 | 过度偏重高层不变语义，细节不足 |
| 特征层数 | 2 层 $\{6,11\}$ | 0.8283 | 0.8389 | 0.7859 | - | 0.6586 | 多尺度监督仍不够充分 |
| 特征层数 | 4 层 $\{6,8,10,11\}$ | **0.8444** | **0.8541** | 0.8054 | - | **0.8033** | 兼顾结构、语义与局部纹理的最佳配置 |
| 特征层数 | 8 层 $\{2,4,6..11\}$ | 0.8381 | 0.8469 | 0.8026 | - | 0.7228 | 浅层冗余纹理引入边际递减 |

### 关键发现
- **外部 VFM 相比扩散内部特征优势显著**：DiT-GAN 的 VideoAlign Total 仅 0.4327（VQ 为 -0.0242），而 DINOv2-S 将其推高到 0.8033，印证了像素解码后在外部表征空间判别更能捕获渲染伪影并与 DMD 形成互补。
- **编码器并非越大越好，层数也存在倒 U 型最优点**：DINOv2 从 S 扩到 L/G 后 VBench 与 VideoAlign 反而下滑，这与 ADD 中 ViT-S 优于 ViT-L 的现象一致；4 层中高层（$\{6,8,10,11\}$ 加 patch 输入层）在结构、语义和局部细节之间达到最优，1 层偏语义、8 层偏浅层纹理。
- **短视频上的局部纠偏能直接转化为长视频收益**：未经过任何 60 秒长视频专门训练，仅将 4 步 Radian 放进 Rolling Forcing 推理框架，VBench-Long Total 即从 0.7805 跃升至 0.8041（且步数从 5 步降为 4 步），Dynamic Degree 从 0.4532 提升至 0.6741，说明压低单步低质模式有效减缓了自回归误差累积。

## 亮点与洞察
- **零推理开销的跨空间互补监督**：所有 VAE 解码、冻结 VFM 特征提取和密集判别头仅存在于训练阶段，推理完全复用原因果生成器与采样预算，却能直接优化解码 RGB 的视觉和运动观感。
- **系统性的表示空间对照与梯度正交性分析**：论文没有止步于「接上 DINOv2 有效」，而是横跨图像 VFM、视频 VFM 与扩散内部特征做了受控实验，并从梯度余弦相似度与多尺度 Jacobian 零空间收缩角度解释了为何外部多层特征能补足 DMD 盲区。
- **可迁移的稀疏解码 + 判别器校准范式**：无放回稀疏采样 8 帧加局部潜邻域解码大幅压缩显存，配合 Stage II 门控阻断对抗梯度先校准判别器的做法，可直接迁移到其他基于潜空间扩散的音频、3D 或多模态流式蒸馏任务。

## 局限与展望
- **缺少对 4 步/1 步及长视频消融以外的核心组件拆解**：正文对特征模型、编码器尺寸和层数做了充分消融，但对稀疏采样帧数 $M$、Stage II 校准轮数、无条件 vs 条件判别器以及门控调度权重 $g_t$ 缺少定量灵敏度实验。
- **视频 VFM 与图像 VFM 融合仍有提升空间**：DINOv2 + VideoMAE 混合方案虽在 Multi-Object 达到最高（0.8652），但 VideoAlign Total 反而从 0.8033 降至 0.4485，表明跨模态判别头的梯度尺度和平衡尚未充分调优，且不同编码器需单独校准学习率与权重。
- **公开实验集中于单一开源主干与 1.3B 规模**：正文定量结果全部基于 Wan2.1-1.3B（附录仅提及在内部专有模型上观察到一致趋势），未来可在更大参数量因果生成器或带显式 3D/物理记忆的世界模型上验证长程效果，并探索自适应梯度归一化的时空混合判别器。

## 相关工作与启发
- **vs Self Forcing / Causal Forcing / Salt**：这些工作通过 on-policy rollout 与缓存一致化改善了自回归 DMD 蒸馏，但监督仍局限于潜空间教师分数差；Radian 在其之上叠加解码帧外部 VFM 对抗监督，显著拉升 VideoAlign 观感并可无缝兼容不同 ODE 初始化。
- **vs APT / AAPT / One Forcing (DiT-GAN)**：它们同样采用对抗蒸馏强化少步视频生成，但判别器工作在潜变量或 DiT 内部特征上，容易与 DMD 梯度耦合且看不见 VAE 解码伪影；Radian 经由稀疏 RGB 解码与冻结外部 VFM 解耦了两个监督空间，在 1 步和 4 步下均更少出现闪烁与形变。
- **vs ADD (图像) / REPA (特征对齐)**：ADD 首次在图像生成中验证了冻结 DINOv2 对抗蒸馏，Radian 解决了视频长序列解码显存、因果 rollout 稳定化以及跨图像/视频/扩散特征空间的受控分析；与 REPA 直接对齐中间 DiT 特征不同，Radian 不改动生成器潜空间，而是对解码后的最终视觉输出做对抗判别。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将外部 VFM 表示对抗蒸馏系统引入自回归视频 DMD，思路清晰且直击潜空间蒸馏盲区，但核心判别范式部分承袭自图像领域的 ADD。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 步分块、1 步逐帧和 60 秒长视频三大设定，统一 15 种子评测并对 7 种表示空间、4 种编码器尺寸和 4 组层数做了扎实消融。
- 写作质量: ⭐⭐⭐⭐⭐ 动机明确、公式与实现细节（附录含完整超参、评测协议与指标定义）交代极为清晰。
- 价值: ⭐⭐⭐⭐⭐ 零推理开销即在多个强基线上带来显著 VideoAlign 与长视频稳定性提升，工程实用价值与方法迁移性都很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] PDMD: Projected Distribution Matching Distillation for Video Diffusion Models](pdmd_projected_distribution_matching_distillation_for_video_diffusion_models.md)
- [\[ICML 2026\] AAD-1: Asymmetric Adversarial Distillation for One-Step Autoregressive Video Generation](../../ICML2026/video_generation/aad-1_asymmetric_adversarial_distillation_for_one-step_autoregressive_video_gene.md)
- [\[NeurIPS 2025\] Autoregressive Adversarial Post-Training for Real-Time Interactive Video Generation](../../NeurIPS2025/video_generation/autoregressive_adversarial_posttraining_for_realtime_interac.md)
- [\[ICLR 2027\] Parallel Decoding Distillation for Fast Image and Video Generation](parallel_decoding_distillation_for_fast_image_and_video_generation.md)
- [\[ICCV 2025\] Adversarial Distribution Matching for Diffusion Distillation Towards Efficient Image and Video Synthesis](../../ICCV2025/video_generation/adversarial_distribution_matching_for_diffusion_distillation_towards_efficient_i.md)

</div>

<!-- RELATED:END -->
