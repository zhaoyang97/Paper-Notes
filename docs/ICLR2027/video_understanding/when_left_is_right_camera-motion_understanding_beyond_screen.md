---
title: >-
  [论文解读] When Left Is Right? Camera-Motion Understanding beyond Screen
description: >-
  [ICLR 2027][视频理解][相机运动理解] 本文提出 **CameraVLM**，在 9B 视频视觉语言模型中引入受位姿监督的相机 token（表征屏外相机运动）与受轨迹监督的光流 token（表征屏内主体/背景运动），并通过两阶段状态-语言对齐训练，在三大相机运动理解基准上大幅超越全部开源与专用模型并追平甚至超越 GPT-6 Astra 与人类平均水平。
tags:
  - "ICLR 2027"
  - "视频理解"
  - "相机运动理解"
  - "视频视觉语言模型"
  - "相机位姿"
  - "点轨迹追踪"
  - "状态-语言对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_understanding/when_left_is_right_camera-motion_understanding_beyond_screen/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_understanding/when_left_is_right_camera-motion_understanding_beyond_screen/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When Left Is Right? Camera-Motion Understanding beyond Screen

**会议**: ICLR 2027  
**arXiv**: [2610.17242](https://arxiv.org/abs/2610.17242)  
**OpenReview**: [https://openreview.net/forum?id=X3rhwUJdfD](https://openreview.net/forum?id=X3rhwUJdfD)  
**论文**: [https://3dagentworld.github.io/CameraVLM/](https://3dagentworld.github.io/CameraVLM/)  
**领域**: 视频理解  
**关键词**: 相机运动理解, 视频视觉语言模型, 相机位姿, 点轨迹追踪, 状态-语言对齐  
**网页版**: [https://papernotes.org/ICLR2027/video_understanding/when_left_is_right_camera-motion_understanding_beyond_screen/](https://papernotes.org/ICLR2027/video_understanding/when_left_is_right_camera-motion_understanding_beyond_screen/)  

## 一句话总结
本文提出 **CameraVLM**，在 9B 视频视觉语言模型中引入受位姿监督的相机 token（表征屏外相机运动）与受轨迹监督的光流 token（表征屏内主体/背景运动），并通过两阶段状态-语言对齐训练，在三大相机运动理解基准上大幅超越全部开源与专用模型并追平甚至超越 GPT-6 Astra 与人类平均水平。

## 研究背景与动机

现代视觉语言模型（如 Qwen3-VL）已经能够解视觉谜题、执行多步视觉推理甚至回答长达数小时的视频问答，但在一个看似极其基础的问题上却频频失守：问模型视频里的相机究竟是向左动还是向右动，大多数开源和商业 VLM 的准确率都徘徊在 50% 上下，几乎等同于抛硬币，而人类可以达到 86%。此前学界沿着两条相互独立的路线尝试补齐这一短板：一条路线补充专用数据与指令微调（如 CameraBench、ACaM），直接把视频映射到固定的运动标签，但往往只在微调所用的基准上有效、跨基准泛化很差；另一条路线引入显式 3D 几何表示（如 DepthLM、DepthVLM、Cambrian-P、VLM-3R、CamInject），监督深度或相机位姿，但在相机运动理解上反而不及甚至差于同体量的通用 VLM。

之所以两条路线各自为战都难以奏效，是因为相机运动理解同时卡在两个物理与语义瓶颈上。第一是画面运动本身的物理歧义：从投影雅可比方程可以看出，图像像素速度同时混杂了场景与相机的平移、相机旋转以及内参变化（如变焦）；在深度近似恒定时，原地摇镜（pan）与横向平移（truck）会产生几乎一致的一阶画面流动，光学变焦（zoom）与前后推拉（dolly）也会产生相似的瞬时尺度缩放，只能依靠跨深度的视差与主体/背景的相对运动才能区分，因此仅编码屏外几何远远不够。第二是空间方向的参考系依赖：同一个跟拍镜头里，相机相对于街道在移动，相对于被跟拍的行人却几乎静止；面对面的两个人视角下，左与右完全相反。具体该用哪一个实体、哪一个参考系和哪一段时间区间来解释运动，是由问题动态指定的，而非视频本身固定决定的，因此把模型训练成孤立的位姿估计器或离散标签分类器无法应对灵活的语言查询。

基于上述分析，本文认为必须同时满足两个条件：表示层把屏外相机几何与屏内跨帧流动耦合起来，对齐层把连续运动状态留在语言模型的推理回路中，按问题指定的参考系进行解读。**核心 idea：在共享 VLM 骨干的输入序列中同时注入位姿监督的相机 token（编码屏外 3D 运动）与轨迹监督的光流 token（编码屏内主体/背景跨帧对应），并配合“冻结语言模型适配接口 + 全量联合微调”的两阶段状态-语言对齐策略，在同一批视频上联合优化 QA、位姿与点轨迹目标。**

## 方法详解

### 整体框架

CameraVLM 基于原生的 Qwen3.5-VL-9B 构建，将相机运动理解形式化为“在给定查询 $Q=(a,b,F,\tau)$（目标实体、参考实体、参考系、时间区间）下解读连续视频动态状态 $S=(S_{\mathrm{camera}}, S_{\mathrm{flow}})$”。在不引入额外视觉骨干的前提下，视频帧先经原生视觉编码器提取特征：一路在每帧视频 token 旁交错插入可学习相机 token，由共享 VLM 骨干做全视频上下文建模后送入 Camera Head 预测逐帧相机参数；另一路从视觉编码器四个中间层抽取未合并特征，经 CoWTracker 风格的光流支路预测全场景网格点的跨帧轨迹、可见性与置信度，再经注意力池化压缩为固定数量的光流 token 拼接到问题 token 之前。最终序列 $X_{\mathrm{VLM}}=[Z_{\mathrm{video+camera}}; Z_{\mathrm{flow}}; Z_Q]$ 由共享骨干统一交互，由 LM Head 依据具体问题给出语言回答。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入视频帧 + 问题"] --> B["原生视觉编码器<br/>提取多层级视觉特征"]
    B --> C["位姿监督的相机状态<br/>每帧交错插入相机 token"]
    B --> D["轨迹监督的光流状态<br/>DPT+CoWTracker 预测网格轨迹<br/>注意力池化压缩为 64 个光流 token"]
    C --> E["共享 VLM 骨干统一上下文建模<br/>video+camera / flow / question 序列"]
    D --> E
    E --> F["Camera Head 迭代回归<br/>平移 / 四元数旋转 / 视场角"]
    E --> G["两阶段状态-语言对齐<br/>冻结适配接口 → 全量联合训练"]
    G --> H["LM Head 输出相机运动回答"]
```

### 关键设计

**1. 位姿监督的相机状态：用共享骨干内的连续相机 token 刻画屏外 3D 运动**

单帧画面无法决定观察者自身的平移、旋转和视场角变化，且若将位姿估计放在独立编码器中，语言模型往往无法有效利用其几何表征。CameraVLM 在每个源视频帧的视觉 token 旁交错插入一个可学习相机 token（位置由首帧查询与共享查询两个可学习嵌入参数化），让它们直接进入共享 VLM 骨干并在全视频范围内执行多模态自注意力，从而汇总跨帧视角变化形成逐帧相机隐状态。

这些隐状态随后投影至 2048 维，送入一个 VGGT 风格的 Camera Head（包含 4 层自注意力与 4 次迭代细化），回归每一帧的相机平移、四元数旋转与视场角（FOV），并施加多阶段位姿回归损失。由于监督直接作用于共享骨干输出的隐状态，语言模型在回答问题时读取的正是被强约束去表达连续 3D 几何的同一套表示，避免了被过早坍缩为 pan/truck/zoom 等固定离散类别。

**2. 轨迹监督的光流状态：用全场景密集点轨迹与注意力池化补足屏内视差线索**

仅有相机位姿不足以把画面变化归因到相机还是前景主体，也难以利用远近景视差区分相似运动（例如前景人物大动作干扰横向移镜的判断）。因此，本文在视觉编码器的四个中间层未合并特征上接入 DPT 解码器（128 通道）与 CoWTracker 追踪头（3 次迭代细化，结合特征扭曲与时空注意力），在均匀分布的 $16\times 16$ 图像网格（256 个锚点）上预测跨帧轨迹、可见性与置信度。

在全图均匀布点而不预设语义区域的好处在于，前景主体与远近背景的运动都能被无偏保留。随后，模型通过 64 个可学习查询做注意力池化，将 256 个锚点的运动状态压缩为 64 个 4096 维的光流 token，并以残差方式锚定到视频平均嵌入上，再送入 VLM 骨干与相机状态、视觉上下文和问题联合解读。推理时无需外部追踪器参与，全部状态 token 在 prefill 阶段一次算完并缓存。

**3. 两阶段状态-语言对齐与多源样本混合：把语言模型留在动态状态的学习回路中**

如果先单独训几何模块再接给 VLM，或者仅用 QA 损失微调，都会出现“几何特征和语言空间脱节”或“训练查询下等价的状态坍缩到一起、换个参考系就失效”的问题。为此，本文把联合目标定义为语言损失、相机损失与光流损失的加权和：

$$\mathcal{L} = \mathcal{L}_{\mathrm{QA}} + \lambda_c \mathcal{L}_{\mathrm{camera}} + \lambda_f \mathcal{L}_{\mathrm{flow}}$$

训练严格拆成两个阶段：第一阶段为“状态接口适配”，冻结语言骨干，只训练相机支路、光流支路并用极小学习率微调视觉编码器，关键在于 $\mathcal{L}_{\mathrm{QA}}$ 的梯度仍穿过冻结的语言模型反向传播到新 token，迫使相机和光流 token 主动对齐到预训练语言模型原有的表示空间；第二阶段为“状态-语言联合适配”，解冻语言骨干，在三项损失上端到端联合优化，并混入通用视频 QA 防止语言能力退化。

此外，为了把“从画面推断的相机状态”与“显式 3D 几何语义”牢牢绑定，训练时混合三类样本：纯视频样本（相机 token 为可学习查询，必须从帧间变化推断）、纯位姿样本（无视频，直接将真值位姿嵌入相机 token，教会语言模型把几何直接翻译为运动描述）以及视频+位姿样本（同时提供两者以打通对应关系）。推理阶段只输入原始视频和问题，不再需要任何外部位姿。

### 损失函数 / 训练策略

相机损失采用对逐帧平移、旋转与视场角的多阶段回归损失；光流损失由像素空间轨迹的 Huber 损失叠加可见性与置信度的二元交叉熵组成。由于 ACaM（27K QA）和 CameraBench（68K QA 与描述）缺乏几何标注，作者离线用 VGGT-$\Omega$ 估计伪相机位姿、用 CoWTracker 生成伪点轨迹，使同一视频片段同时具备语言、位姿和轨迹三重监督；再与 Cambrian-P/S（空间与通用视频 QA + 真值/ViPE 伪位姿，占比 48.39%）、Kubric（合成真值位姿与轨迹，占比 10.75%）及 3DThinker（10K 空间 CoT，占比 7.53%）混合训练。模型基于 Qwen3.5-VL-9B，视频最多均匀采样 128 帧，采用 AdamW 与余弦学习率调度（LM 与视觉塔 $2\times 10^{-6}$、相机模块 $1\times 10^{-4}$、光流模块 $1.5\times 10^{-4}$），批大小 256，两阶段分别训练 20K 和 30K 步，32 张 H100 总耗时约 7.5 天。

## 实验关键数据

### 主实验

在 CameraBench（1,000 条均匀采样是非题）、CineTechBench 和 ShotBench 三个相机运动基准上，CameraVLM（9B）与超过 20 个开源通用、几何感知、相机运动专用以及商业闭源 VLM 对比，并引入 48 人参与的人类评测（含专业影视从业者、CV 学生与研究者）。结果如下表：

| 模型 | 参数量 | CameraBench (%) | CineTechBench (%) | ShotBench (%) | 平均 (%) |
|------|--------|-----------------|-------------------|---------------|----------|
| Qwen3.5 (骨干) | 9B | 63.64 | 54.87 | 46.98 | 55.16 |
| Qwen3.5 + CoT | 9B | 69.20 | 53.98 | 45.47 | 56.22 |
| Cosmos3-Nano | 16B | 70.30 | 67.26 | 57.33 | 64.96 |
| Cambrian-P (几何感知) | 7B | 64.30 | 53.09 | 48.06 | 55.15 |
| CamInject (几何感知) | 8B | 45.50 | 46.90 | 41.81 | 44.74 |
| CameraModel-7B (专用) | 7B | 70.90 | 52.21 | 44.83 | 55.98 |
| ACaM (专用) | 8B | 63.00 | 57.52 | 56.03 | 58.85 |
| ShotVL-7B (专用) | 7B | 66.10 | 42.48 | 61.21 | 56.60 |
| Claude Opus 4.8 | - | 63.49 | 54.87 | 49.03 | 55.80 |
| Gemini 3.5 Flash | - | 66.70 | 61.95 | 58.84 | 62.50 |
| GPT-6 Astra (high) | - | 82.50 | **83.19** | 79.09 | 81.59 |
| 人类平均 (48 人) | - | 76.20 | 77.61 | **87.30** | 80.37 |
| **CameraVLM (本文)** | **9B** | **88.20** | 77.88 | 81.47 | **82.52** |

在合并三套基准的细粒度分类统计中（Table 8），CameraVLM 总体准确率达到 **85.48%**（高于 GPT-6 Astra 的 81.55% 与人类的 73.16%），在几何区分度极高的原语上提升尤为显著，例如 Crane（74.32%）、Dolly（83.88%）、Truck（87.94%）与 Arc（100.00%）。同时，辅助状态评测表明模型确实保留了显式连续运动信息：在 Sintel 相机位姿估计上，CameraVLM 取得全部流式基线中最低的 ATE（0.148）与 RPEt（0.064）；在 TAP-Vid DAVIS 点追踪上，尽管并非作为独立追踪器优化，仍保持 50.0 AJ 与 88.2% 遮挡准确率（OA）。

### 消融实验

为进行受控对比，消融实验中各两阶段变体每阶段训练 10K 步，单阶段变体仅运行 10K 步的状态接口适配阶段（因此绝对数值低于主表的 20K+30K 完整模型）：

| 配置 | CameraBench (%) | CineTechBench (%) | ShotBench (%) | 平均 (%) | 说明 |
|------|-----------------|-------------------|---------------|----------|------|
| Backbone (Qwen3.5) | 63.64 | 54.87 | 46.98 | 55.2 | 未微调基座 |
| w/o Camera & Flow | 67.20 | 57.10 | 42.10 | 55.5 | 仅语言微调，跨基准几乎无增益 |
| One-stage Training | 64.50 | 64.00 | 53.88 | 60.8 | 仅冻结 LM 适配接口，缺少联合微调 |
| w/o Flow | 64.50 | 55.75 | **72.20** | 64.1 | 仅保留相机状态，CineTech 显著落后 |
| **Full Model (10K+10K)** | **68.20** | **67.88** | 70.79 | **69.0** | 双状态 + 两阶段对齐综合最优 |

### 关键发现

- **显式双状态监督缺一不可**：去掉相机和光流监督后（w/o Camera & Flow），平均准确率跌至 55.5%，几乎退回基座水平（55.2%），且在 ShotBench 上甚至出现倒退（42.10%），证明单靠 QA 数据微调极易过拟合特定题型、无法学出可迁移的运动表征；加入相机状态后均值跃升至 64.1%，再补上光流状态进一步把 CineTechBench 推高 12.13 个百分点、整体达到 69.0%。
- **两阶段训练对语言侧“会用状态”至关重要**：仅做第一阶段冻结适配时平均分为 60.8%，解冻语言模型做第二阶段联合对齐后再涨 8.2 个百分点；有趣的现象是，在完全训练好的模型上做推理期状态 token 掩码（Table 6），掩掉光流、相机或两者时平均分仅微调在 81.6%–82.5% 之间，说明经过状态-语言对齐后，动态运动信息已经被内化并分布到共享多模态表示中，而非只停留在局部 token 上。
- **对光流超参钝感、对时序帧数敏感**：在 CineTechBench 超参敏感性测试中（Table 7），改变光流 token 数（16/32/128）、网格密度（8/32）、时间窗口（8/32）或迭代次数（1/5），准确率波动不超过 1.69 个百分点；但将采样帧数从 128 降到 64 和 32 时，准确率分别骤降 4.35 和 7.01 个百分点，说明充足的时序覆盖率是准确判断相机运动的关键。

## 亮点与洞察

- **从投影雅可比出发精准拆解“屏外+屏内”双状态**：论文没有笼统地往 VLM 里塞 3D 特征，而是先用图像雅可比和查询等价类分析证明了为何 pan/truck 与 zoom/dolly 存在一阶歧义，从而自然引出“相机 token 管屏外 3D 轨迹 + 光流 token 管屏内跨帧视差”的互补设计，动机与结构严丝合缝。
- **把状态监督挂在共享骨干内部而非外置估计器**：相机 token 交错插在原视频帧旁，经共享 VLM 骨干交互后再接 Camera Head，使语言推理和几何回归共享同一套隐状态；再加上“冻结 LM 传 QA 梯度”的第一阶段接口适配与纯位姿/纯视频/视频+位姿三类样本混合，让 9B 小模型在推理时不依赖任何外部几何工具就能内化出接近人类与顶配闭源模型的空间运动理解。
- **可迁移的“连续状态 token + 语言在环对齐”范式**：这一思路可直接迁移到具身操作中的物体运动估计、自动驾驶中的自车与他车相对运动理解，以及可控视频生成/编辑中的镜头语言评估——只要任务存在“参考系随问题变化且纯标签易坍缩”的特性，都可以用“连续物理状态监督 + 语言联合对齐”替代离散分类微调。

## 局限与展望

- **伪标签上游误差传递**：ACaM、CameraBench 等视频 QA 数据缺乏真值 3D 标注，依赖离线 VGGT-$\Omega$ 和 CoWTracker 生成伪位姿与伪轨迹，因此上游几何估计器的失败案例（如弱纹理、快速模糊、镜面反射）会直接引入训练噪声。
- **长尾复合运镜与跨镜头叙事覆盖不足**：当前训练数据对罕见复合运动和极端成像条件覆盖有限，且只聚焦于单镜头（shot-level）内部的相机运动，尚未建模剪辑切换（across cuts）或多镜头长序列的影视语言关联。
- **缺乏尺度感知与显式深度监督**：作者在附录也指出，由于缺少度量深度监督，世界坐标系下的物体平移仍存在尺度歧义；未来若引入轻量深度/度量尺度约束，或结合主动采样关键帧机制降低 128 帧输入开销，有望进一步提升对微妙推进与纵深运动的理解。

## 相关工作与启发

- **vs CameraBench / ACaM / ShotVL（相机运动专用微调）**：这些工作主要通过构建专用数据集与指令微调，将视频直接映射到固定运镜标签；CameraVLM 则保留连续的相机与光流状态并由语言按查询动态解读，因此在未针对性过拟合的跨基准评测上领先 23–28 个百分点。
- **vs Cambrian-P / VLM-3R / CamInject（几何感知 VLM）**：现有几何增强 VLM 侧重单帧深度、静态场景结构或外置位姿注入，缺少对屏内前景/背景跨帧流动的显式建模与充分的状态-语言联合对齐，在相机运动基准上平均分仅 42%–55%，而 CameraVLM 通过耦合屏外位姿与屏内点轨迹并让语言深度参与训练，将均值提升至 82.52%。
- **vs 独立视觉几何与追踪模型（VGGT / CoWTracker）**：独立估计器在纯几何或纯追踪指标上精度更高，但与语言语义割裂，无法根据问题指定的参考实体与参考系给出运动解释；CameraVLM 借鉴其头部结构并在共享 VLM 中完成端到端语义对齐，兼顾了可验证的物理状态保留与灵活的语言推理。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 问题切入锐利，从图像雅可比与查询参考系歧义出发，提出“屏外相机 token + 屏内光流 token + 两阶段状态-语言对齐”的完整解法。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 3 大相机运动基准、20+ 强基线、48 人人类评测，并辅以位姿/追踪状态验证、分原语细粒度拆解、推理掩码和帧数敏感性分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰凝练，理论推导（附录 A）、架构阐述与定性定量分析环环相扣，可读性极高。
- 价值: ⭐⭐⭐⭐⭐ 以 9B 参数量打破开源视频 VLM 在空间运动理解上的“抛硬币”困局，为视频理解、具身智能和可控视频生成提供了极具复用价值的表征范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams](live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia.md)
- [\[CVPR 2025\] Beyond Single-Sample: Reliable Multi-Sample Distillation for Video Understanding](../../CVPR2025/video_understanding/beyond_single-sample_reliable_multi-sample_distillation_for_video_understanding.md)
- [\[ICLR 2026\] Go Beyond Earth: Understanding Human Actions and Scenes in Microgravity Environments](../../ICLR2026/video_understanding/go_beyond_earth_understanding_human_actions_and_scenes_in_microgravity_environme.md)
- [\[CVPR 2025\] HuMoCon: Concept Discovery for Human Motion Understanding](../../CVPR2025/video_understanding/humocon_concept_discovery_for_human_motion_understanding.md)
- [\[CVPR 2026\] DarkShake-DVS: Event-based Human Action Recognition under Low-light and Shaking Camera Conditions](../../CVPR2026/video_understanding/darkshake-dvs_event-based_human_action_recognition_under_low-light_and_shaking_c.md)

</div>

<!-- RELATED:END -->
