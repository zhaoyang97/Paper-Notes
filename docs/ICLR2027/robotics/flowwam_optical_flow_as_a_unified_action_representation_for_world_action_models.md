---
title: >-
  [论文解读] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models
description: >-
  [ICLR 2027][机器人][世界动作模型] FlowWAM 将 HSV 编码的稠密光流视频作为世界动作模型的统一视频原生动作表示，在共享预训练视频生成骨干的双流扩散架构中同时支持策略控制、动作条件世界建模与无动作标签人类视频预训练，在 RoboTwin 2.0 达到 92.94%/92.14% 成功率并在 WorldArena 取得 63.71 EWMScore。
tags:
  - "ICLR 2027"
  - "机器人"
  - "世界动作模型"
  - "光流"
  - "具身智能"
  - "双流扩散模型"
  - "机器人操作"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FlowWAM: Optical Flow as a Unified Action Representation for World Action Models

**会议**: ICLR 2027  
**arXiv**: [2607.13017](https://arxiv.org/abs/2607.13017)  
**OpenReview**: [https://openreview.net/forum?id=JH9BScjevX](https://openreview.net/forum?id=JH9BScjevX)  
**论文**: [Project Page](https://flow-wam.github.io)  
**领域**: 机器人/具身智能  
**关键词**: 世界动作模型, 光流, 具身智能, 双流扩散模型, 机器人操作  
**网页版**: [https://papernotes.org/ICLR2027/robotics/flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models/](https://papernotes.org/ICLR2027/robotics/flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models/)  

## 一句话总结
FlowWAM 将 HSV 编码的稠密光流视频作为世界动作模型的统一视频原生动作表示，在共享预训练视频生成骨干的双流扩散架构中同时支持策略控制、动作条件世界建模与无动作标签人类视频预训练，在 RoboTwin 2.0 达到 92.94%/92.14% 成功率并在 WorldArena 取得 63.71 EWMScore。

## 研究背景与动机
世界动作模型（World Action Models, WAM）正成为机器人操作领域中与视觉语言动作模型（VLA）并行的核心范式。相较于主要依赖图文预训练语义先验的 VLA，WAM 借助大规模预训练视频生成模型内蕴的连续时序动力学与物理运动先验，更契合需要精细捕捉机械臂与物体逐帧交互的操作任务。然而，要把视频生成先验真正转化为可执行控制，首先必须回答一个基础表示问题：如何以契合预训练视频模型输入格式的方式编码动作，同时保留足以支撑精准控制的跨帧运动线索？现有方案各存明显短板：数值动作 token（如 DreamZero、Fast-WAM）虽精度高，但处于独立符号空间且强绑定特定机器人的自由度定义，难以跨构型迁移；学习型潜动作（如 Motus）虽降低了对本体动作空间的依赖，却过于抽象，容易丢失空间对齐的稠密运动细节；而近期提出的图像空间条件（如光线图、本体掩码或多视角动作图）本质上仍是静态空间提示，只标明动作发生在哪里，却未刻画可见部件跨帧如何移动，只能作为逐帧外部条件注入，无法与未来视频联合演化。

上述困境背后的核心矛盾在于：数值控制信号与预训练视频生成器的像素空间先验存在天然模态鸿沟，而现有的视觉动作替代品又往往在「时序运动稠密性」「可解码为低层关节控制」以及「无需动作标签即可从海量人类视频扩展」三者之间顾此失彼。与此同时，以往利用光流做操作的工作多将其视为 VLA 的辅助监督目标或独立模块间的手工中间量，始终停留在视频生成骨干之外，未能让光流深度融入视频扩散模型的生成潜空间。

本文观察到，逐像素记录位移并经 HSV 色轮映射为 RGB 图像的光流视频，在数据格式上与普通 RGB 视频完全一致，既能无缝接入冻结的视频 VAE 与扩散 Transformer，又携带空间对齐的跨帧运动方向与幅度信息，而且可直接从无动作标签的第一人称人类视频中提取。**核心 idea：将 HSV 编码的稠密光流确立为世界动作模型的统一视频原生动作模态，在共享预训练视频生成骨干的双流扩散 Transformer 中联合建模 RGB 与光流视频，策略模式下生成未来光流并解码为机器人动作，世界模型模式下固定目标光流以精准引导未来视频生成，并天然支持基于无标签人类操作视频的两阶段预训练。**

## 方法详解

### 整体框架
FlowWAM 以预训练图生视频扩散模型 Wan2.2-TI2V-5B 为共享骨干，将场景 RGB 视频与 HSV 编码的光流视频构建为两条耦合的视觉流，统一建模视觉演化与机器人动作。给定初始参考观测与语言指令，系统可在同一骨干下无缝切换两种工作模式：在策略模式下，模型从高斯噪声联合去噪生成未来 RGB 与未来光流潜变量，再由动作专家读取双流 DiT 的逐层隐状态并结合本体状态解码出可执行动作块；在世界模型模式下，目标轨迹对应的干净光流潜变量被固定为条件输入，模型仅对 RGB 流去噪，从而生成严格遵循指定运动轨迹的未来视频。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["参考图像 + 语言指令<br/>（多视角 T 形拼接）"] --> B["HSV 光流编码与双流共享骨干<br/>共享冻结 VAE + 联合自注意力 DiT"]
    B --> C["统一双模式推理机制<br/>首帧干净 I2V 条件化"]
    C -->|策略模式：双流联合去噪| D["带随机潜变量条件化的动作专家<br/>逐层交叉注意力 + 本体状态"]
    C -->|世界模型模式：固定干净光流流| E["动作条件未来 RGB 视频"]
    D --> F["32 步可执行机器人动作块"]
    G["运动感知重加权与两阶段无动作预训练<br/>Stage 1 人类视频 -> Stage 2 联合微调"] -.->|监督与先验迁移| B
```

### 关键设计

**1. HSV 光流编码与双流共享骨干：消除动作信号与视频先验的模态鸿沟**

为避免引入与视频先验割裂的独立动作分词器，FlowWAM 先将相邻帧间的二维光流场 $\mathbf{f}_t \in \mathbb{R}^{H\times W\times 2}$ 通过 HSV 色轮映射转换为标准三通道 RGB 图像 $F_t$，使色调表征运动方向、饱和度表征归一化后的运动幅度、明度恒定为 1：

$$F_t = \phi(\mathbf{f}_t):\quad \text{H} = \frac{\operatorname{atan2}(v, u) + \pi}{2\pi},\quad \text{S} = \frac{\|\mathbf{f}_t\|}{m},\quad \text{V} = 1$$

实现中幅度上限设为 $m=25\,\text{px}$ 以防大位移饱和，小于 $0.5\,\text{px}$ 的微小位移置零以抑制静止背景噪声；在给定归一化常数下该编码可逆。由于编码后的光流帧与场景帧格式完全一致，两条流共用同一个冻结的 Wan2.2 因果 VAE 编码器，且在 5B 参数的 DiT 中共享全部 Transformer 块，仅各自保留独立的 patch embedding 与输出头（光流流直接由 RGB 权重深拷贝初始化，并在 patch 化后加入可学习的光流流身份嵌入）。每个自注意力层内部将 RGB 与光流 token 拼接做联合自注意力、各自独立施加 RoPE 位置编码后再拆分回原流，从而在不破坏预训练视频生成能力的前提下实现深度时空耦合。对于多相机输入，模型采用 T 形拼接将头部视角（$320\times 256$）与降采样后的左右腕部视角拼成单张 $320\times 384$ 图像，无需额外编码器即可统一处理单视角与多视角观测。

**2. 统一双模式推理机制：同一骨干原生支持策略控制与世界建模**

将光流建模为与 RGB 对等的并行视频流后，策略推理与世界模型预测不再需要两套异构接口，仅取决于光流流是待生成目标还是已知条件。两种模式共享一致的图生视频首帧条件化：两条流的首帧潜变量均固定为参考观测的干净 VAE 编码，后续帧通过迭代去噪生成。在策略模式下，RGB 与光流后续帧同时从高斯噪声初始化并联合去噪（推理 25 步），模型在想象未来场景演化的同时输出稠密像素级运动计划；在世界模型模式下，光流流直接置为目标运动轨迹对应的干净 VAE 编码并在整个采样过程中保持冻结，仅对 RGB 潜变量从噪声去噪。相比稀疏数值动作或静态掩码条件，逐像素稠密光流在每帧每个空间位置都给出明确的运动方向与幅度约束，显著降低了长时序生成中的动作漂移。

**3. 带随机潜变量条件化的动作专家：把稠密光流计划稳健解码为可执行动作**

生成未来 RGB 与光流计划后，仍需将其翻译为机器人底层的连续关节控制指令。FlowWAM 设计了一个约 7.8 亿参数的 AdaLN 扩散 Transformer 作为动作专家，层数与视频 DiT 对齐为 30 层（隐藏维度 1024、16 注意力头、FFN 维度 4096）。动作专家的每一层都对视频 DiT 对应层输出的拼接 RGB 与光流隐状态做交叉注意力，同时交叉关注 T5 语言指令 token（其中拼接了经投影的 14 维归一化关节位置本体 token），并在流匹配目标下由 9 帧像素 rollout（时间步长 4）解码出 32 步连续动作块（推理去噪 50 步，采用 25 步执行重规划窗口）。

此处存在一个关键的训练-推理分布失配：训练时视频 DiT 读取的是干净的真实 VAE 潜变量，而推理时动作专家面对的是双流 DiT 去噪生成的潜变量，难免残留去噪误差。为此，训练中以 $p=0.5$ 的概率向输入视频 DiT 的 RGB 与光流潜变量各自混入独立高斯噪声（噪声水平 $\sigma \sim \mathcal{U}[0,1]$），并将 $\sigma$ 作为辅助嵌入送入动作专家，其余一半步数仍使用干净潜变量。这一随机潜变量条件化迫使动作专家在有噪视觉特征下依然稳定解码，显著提升了闭环执行时的鲁棒性。

**4. 运动感知重加权与两阶段无动作预训练：聚焦交互区域并扩展至人类视频**

操作场景中的光流在空间上高度稀疏，绝大部分像素属于静止背景，若直接对光流流使用均匀 MSE 损失，模型容易被静止区域主导而忽略机械臂与接触物体的精细运动。FlowWAM 基于光流潜变量相对参考帧的通道平均偏差构造逐位置权重，对高运动区域进行放大：

$$w_{\text{motion}} = 1 + \alpha \cdot \frac{\langle|\mathbf{z}^f - \mathbf{z}^f_{\text{ref}}|\rangle_c}{\max \langle|\mathbf{z}^f - \mathbf{z}^f_{\text{ref}}|\rangle_c}$$

其中 $\langle\cdot\rangle_c$ 表示跨通道平均，$\alpha=2.0$ 控制增强幅度，使梯度重点流向运动活跃的机械臂与交互目标区域。此外，由于视频损失仅依赖 RGB 帧与 RAFT 提取的光流，无需任何机器人动作标签，FlowWAM 采用两阶段训练管线：第一阶段在无动作标签的第一人称人类操作数据集 EgoDex 上仅优化双流 DiT 的视频目标，吸收跨场景的操作运动先验；第二阶段加载第一阶段权重并接入动作专家，在机器人演示数据上联合优化视频与动作目标。在 RoboTwin 数据预处理中，作者通过 SAPIEN 按 URDF 回放关节轨迹渲染纯机器人前景并提取头部视角 RAFT 光流（腕部光流区域以常量占位），进一步剥离了背景与光照干扰。

### 损失函数 / 训练策略
双流 DiT 在统一时间步 $t \sim \mathcal{U}[0,1]$ 下采用流匹配（Flow Matching）目标联合预测 RGB 与光流速度场，视频总损失为加权组合 $\mathcal{L}_{\text{video}} = (1-\lambda_f)\mathcal{L}_{\text{RGB}} + \lambda_f\mathcal{L}_{\text{flow}}$，其中首帧干净条件帧不计入损失，并施加轻微高斯扰动（强度 0.1）以模拟自回归 rollout 中最新观测的误差。在带动作标签的第二阶段，动作专家在独立流匹配调度下计算动作块损失 $\mathcal{L}_{\text{action}}$，总目标为：

$$\mathcal{L} = \mathcal{L}_{\text{video}} + \lambda_a \mathcal{L}_{\text{action}}$$

全部训练在 32 张 NVIDIA H100 GPU 上使用 AdamW（权重衰减 $10^{-2}$）完成，冻结 Wan2.2 VAE 与 UMT5-XXL 文本编码器。Stage 1 在 EgoDex（15 fps，$320\times 256$，帧长分桶 $\{17,33,49,65,81\}$）上以学习率 $5\times 10^{-5}$、单卡 batch size 1 预训练；Stage 2 在 RoboTwin 2.0（50 个任务，Clean 50 条 + Random 500 条演示联合训练）上以学习率 $1\times 10^{-4}$、单卡 batch size 16 训练，损失权重 $\lambda_f=0.1$、$\lambda_a=1.0$、运动重加权系数 $\alpha=2.0$。

## 实验关键数据

### 主实验
在 RoboTwin 2.0 全部 50 个双臂操作任务（每任务评估 100 次 rollout）上，FlowWAM 相比直接动作 VLA 与多种 WAM 基线均取得最高平均成功率：

| 方法 | 类型 | RoboTwin Clean (%) | RoboTwin Random (%) |
|------|------|-------------------:|--------------------:|
| $\pi_{0.5}$ | VLA | 42.98 | 43.84 |
| X-VLA | VLA | 72.88 | 72.84 |
| GigaWorld-Policy | WAM | 86.36 | 85.04 |
| Motus | WAM（潜动作） | 88.66 | 87.02 |
| X-WAM | WAM（4D RGB-D） | 89.76 | 90.68 |
| Fast-WAM | WAM（数值动作） | 91.88 | 91.78 |
| FlowWAM (w/o PT) | WAM（光流，无预训练） | 82.40 | 80.80 |
| **FlowWAM (w/ PT)** | **WAM（光流 + EgoDex 预训练）** | **92.94** | **92.14** |

在动作条件世界建模基准 WorldArena（121 帧 @ 24 fps）上，FlowWAM 在综合指标 EWMScore 与轨迹精度上均刷新最佳成绩（表内列举主要代表基线）：

| 方法 | 动作条件 | JEPA Sim. ↑ | Subj. Cons. ↑ | Bg. Cons. ↑ | Traj. Acc. ↑ | Depth Acc. ↑ | Sem. Align. ↑ | EWMScore ↑ |
|------|----------|------------:|--------------:|------------:|-------------:|-------------:|--------------:|-----------:|
| CogVideoX | Text | 94.84 | 80.97 | 88.38 | 34.79 | 91.09 | 89.70 | 58.79 |
| Wan 2.6 | Text | 72.57 | 73.15 | 84.29 | 12.18 | 75.43 | 88.09 | 59.80 |
| ABot-PhysWorld | Text | 90.36 | 80.56 | 89.02 | 31.50 | 71.99 | 89.58 | 62.63 |
| IRASim | Action | 93.72 | 72.82 | 78.69 | 35.92 | 93.50 | 89.43 | 56.15 |
| Ctrl-World | Action | 92.77 | **83.56** | **90.30** | 48.20 | 93.25 | 88.68 | 59.98 |
| GigaWorld-1 | Img-Act | 96.77 | 80.97 | 86.43 | 54.27 | 98.44 | 89.42 | 62.34 |
| **FlowWAM (Ours)** | **Flow** | **97.14** | 82.46 | 89.97 | **64.26** | **98.97** | **89.93** | **63.71** |

在真机实验中，作者在单臂 Franka Research 3（4 个任务）与双臂 ARX 5（3 个任务）共 7 个任务上（每任务 100 条遥操作演示、10 次随机位姿测试）对比基线，FlowWAM 在全部任务上均为最优，平均成功率达 **75.7%**，显著高于 $\pi_{0.5}$（61.4%）和 Motus（57.1%），且在需要双臂协同与长时序规划的 ARX 任务上领先幅度更大。

### 消融实验
下表汇总策略模式（RoboTwin）与世界模型模式（WorldArena 自建验证集，因官方评测需远程提交且无本地真值视频，故绝对值与主表略有差异）的关键消融结果：

| 模式与配置 | 关键指标 | 相对完整模型变化 | 说明 |
|------------|---------:|-----------------:|------|
| 策略模式：FlowWAM (full) | 89.8% | — | 完整配置（RoboTwin 消融设置） |
| 策略模式：w/o 运动感知重加权 | 83.9% | -5.9% | 静止背景主导光流损失，运动区域欠拟合 |
| 策略模式：w/o 随机潜变量条件化 | 82.1% | -7.7% | 动作专家对推理期去噪残留误差敏感 |
| 策略模式：原始 $(u,v)$ 光流张量 | 72.3% | -17.5% | 破坏预训练 VAE/DiT 的 RGB 输入分布 |
| 策略模式：数值动作表示 | 69.8% | -20.0% | 丢失像素级稠密运动计划，掉点最剧烈 |
| 世界模式：FlowWAM (full) | 65.23 | — | HSV 光流条件（WorldArena 验证集 EWMScore） |
| 世界模式：图像掩码条件 (masks) | 57.84 | -7.39 | 仅含静态位置提示，缺跨帧方向与幅度 |
| 世界模式：原始 $(u,v)$ 光流条件 | 56.72 | -8.51 | 含稠密位移但与视频先验格式不兼容 |
| 世界模式：数值动作条件 | 54.18 | -11.05 | 机器人状态与图像空间未对齐 |
| 世界模式：仅文本条件 | 49.31 | -15.92 | 运动轨迹严重欠约束 |

### 关键发现
- **视频原生 HSV 格式与光流模态缺一不可**：策略侧用数值动作替代光流会暴跌 20.0%，即使保留光流但改用原始 $(u,v)$ 张量也会掉点 17.5%；世界模型侧呈现完全一致的排序，证明增益既来自稠密像素位移本身，也来自其与预训练视频 VAE/DiT 的无缝格式对齐。
- **光流可解码性得到直接定量验证**：在 RoboTwin 全部 50 个任务上，FlowWAM 预测光流相对 RAFT 伪真值的误差与策略成功率呈强负相关（Pearson $r = -0.81$），说明策略提升源于模型生成了更准确的运动计划，而非下游动作专家的捷径拟合。
- **无动作人类视频预训练放大效应显著**：EgoDex 预训练将 FlowWAM 在 RoboTwin Clean/Random 上的成功率从 82.40%/80.80% 提升至 92.94%/92.14%（分别提升 +10.54% 与 +11.34%），随机化场景受益更大，验证了光流作为跨人体-机器人共享运动先验的可扩展性。
- **轨迹可控性与几何一致性协同提升**：在 WorldArena 上，FlowWAM 的轨迹精度（64.26）较次优的 GigaWorld-1（54.27）相对提升 18.4%，同时深度精度（98.97）与 JEPA 相似度（97.14）均居首位，且未牺牲主体与背景一致性。

## 亮点与洞察
- **用零新增分词器的方式打通动作与视频先验**：通过可逆 HSV 色轮编码把光流伪装成标准 RGB 视频，直接复用 5B 预训练视频模型的冻结 VAE 与 Transformer 权重，比设计独立动作编码器或潜动作瓶颈更简洁且保真度更高。
- **策略与世界模型在对偶条件化下自然统一**：同一双流 DiT 仅通过「光流流是否固定为干净潜变量」即在策略生成与世界模拟间无缝切换，为未来在单一模型内实现「想象-规划-验证」闭环奠定了干净的接口基础。
- **针对操作光流特性的工程细节非常扎实**：运动感知重加权解决稀疏前景被背景淹没的问题，随机潜变量噪声注入弥合动作专家的训练-推理分布差，两项轻量设计合计贡献了超过 5–7 个百分点的真金白银收益，可直接迁移至其他基于视频潜变量解码控制信号的 WAM 框架。

## 局限与展望
- **预训练规模与长时序规划仍有扩展空间**：作者指出当前无动作预训练仅使用了 EgoDex 人类操作数据，尚未扩展至互联网级视频语料，且单次 rollout 仅覆盖 9 帧像素（32 步动作），面向更长周期任务的层次化光流规划仍待探索。
- **仿真纯机器人光流与真实场景监督存在不对称**：在 RoboTwin Stage 2 中，作者通过 SAPIEN URDF 回放渲染纯机器人前景提取头部视角光流，并对腕部视角以常量占位；而在 EgoDex 或真实世界中直接运行 RAFT 无法剥离背景与被操作物体运动，腕部近景光流也尚未被充分利用，如何统一多视角且解耦前景/背景光流值得进一步研究。
- **推理延迟与闭环控制开销未充分量化**：策略推理需要运行 5B 双流 DiT 的 25 步去噪加上 780M 动作专家的 50 步去噪，计算开销显著高于跳过测试期视频生成的 Fast-WAM，论文未给出端到端控制频率与延迟对比，实时高频部署仍需结合步数蒸馏或异步去噪加速。
- **部分世界模型细项指标与极端运动范围受限**：WorldArena 全表显示 FlowWAM 的单帧画质 IQ（48.87）低于纯文生视频基础模型 Wan 2.6（67.36），且动作差异响应指标 AcF（3.50）整体仍偏低；此外 25 px 的幅度截断与 0.5 px 的噪声阈值在极高速运动或亚像素精细插拔操作中可能引入信息损失。

## 相关工作与启发
- **vs Motus**：两者均利用光流线索并借助无动作人类视频预训练，但 Motus 将光流压缩为抽象的离散/连续潜动作码，而 FlowWAM 直接在视频生成器的像素潜空间中联合建模稠密光流视频；后者保留了更强的空间几何对齐，在 RoboTwin（92.94% vs 88.66%）和真机实验（75.7% vs 57.1%）中均实现明显领先。
- **vs Fast-WAM / X-WAM**：Fast-WAM 以数值动作 token 表示控制并在测试期跳过未来视频想象以换取速度，X-WAM 则引入深度分支做 4D 联合生成但仍使用数值投影动作条件；FlowWAM 以显式稠密光流流替代数值动作，在 RoboTwin 上超越二者，但推理时需完整去噪双流视频，速度上不如 Fast-WAM。
- **vs GigaWorld-1 / Ctrl-World**：在动作条件世界建模中，Ctrl-World 依赖数值动作与位姿记忆检索，GigaWorld-1 使用静态图像空间动作提示；FlowWAM 用跨帧稠密光流作为条件信号，在 WorldArena 轨迹精度上拉开近 10 个百分点的优势（64.26 vs 54.27），印证了时序运动场对物理可控生成的决定性作用。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 HSV 光流确立为 WAM 视频原生统一动作模态并实现双模式无缝切换，视角清晰且极具启发性，但在光流表示与流匹配骨架上属于对成熟组件的精巧整合。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 RoboTwin 50 任务、WorldArena 16 项指标、单/双臂 7 项真机任务、双端消融及 $r=-0.81$ 的可解码性定量验证，唯缺推理延迟对比。
- 写作质量: ⭐⭐⭐⭐⭐ 动机链路紧凑、符号克制、图表与附录实现细节完整透明，读来顺畅无冗余。
- 价值: ⭐⭐⭐⭐⭐ 为打通大规模人类视频预训练与具身世界动作模型提供了一条简洁、可复用且实证效果过硬的技术路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[NeurIPS 2026\] Point Tracking Improves World Action Models](../../NeurIPS2026/robotics/point_tracking_improves_world_action_models.md)
- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)

</div>

<!-- RELATED:END -->
