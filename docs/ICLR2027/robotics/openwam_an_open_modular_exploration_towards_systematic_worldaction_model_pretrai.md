---
title: >-
  [论文解读] OpenWAM: An Open, Modular Exploration Towards Systematic World–Action Model Pretraining
description: >-
  [ICLR 2027][机器人][世界-动作模型] 本文提出开源模块化世界-动作模型研究栈 OpenWAM，通过控制变量实验提炼出“视频生成先验继承—双系统同步去噪协同—人手/机器人单阶段联合预训练”的设计配方，并据此预训练出在 8 个仿真基准与 3 类真机平台上均达一线水准的 OpenWAM-α。
tags:
  - "ICLR 2027"
  - "机器人"
  - "世界-动作模型"
  - "具身预训练"
  - "模块化架构"
  - "视频生成先验"
  - "跨构型机器人操作"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OpenWAM: An Open, Modular Exploration Towards Systematic World–Action Model Pretraining

**会议**: ICLR 2027  
**arXiv**: [2609.07398](https://arxiv.org/abs/2609.07398)  
**代码**: [https://github.com/OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)  
**领域**: 机器人/具身智能  
**关键词**: 世界-动作模型, 具身预训练, 模块化架构, 视频生成先验, 跨构型机器人操作  
**网页版**: [https://papernotes.org/ICLR2027/robotics/openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai/](https://papernotes.org/ICLR2027/robotics/openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai/)  

## 一句话总结
本文提出开源模块化世界-动作模型研究栈 OpenWAM，通过控制变量实验提炼出“视频生成先验继承—双系统同步去噪协同—人手/机器人单阶段联合预训练”的设计配方，并据此预训练出在 8 个仿真基准与 3 类真机平台上均达一线水准的 OpenWAM-α。

## 研究背景与动机
具身智能的核心挑战在于数据结构的严重不对称：记录物理世界动态演化的视频极其丰富，但带可执行动作标注的机器人轨迹却相对稀缺。早期模仿学习方法（如 ACT、Diffusion Policy）只能从有限的机器人演示中同时学习视觉规律与控制策略；近年的视觉-语言-动作（VLA）模型（如 RT-2、OpenVLA、$\pi_0$）则借助预训练 VLM 注入语义与语言知识。相比之下，世界-动作模型（World–Action Model, WAM）选择了一条不同的热启动路径——直接从大规模视频生成模型中继承视觉动力学先验，再通过具身数据将其转化为可执行控制信号。

然而，当前主流 WAM（如 Cosmos Policy、DreamZero、Motus、LingBot-VA）普遍呈现“单体耦合”形态：视频骨干网、视觉编码器、跨模态架构、注意力信息流、推理去噪调度与预训练数据配比被死死绑定在同一套代码里。这种耦合不仅让社区难以复现与扩展，更掩盖了关键科学问题——上游世界知识究竟通过骨干网还是潜空间编码器迁移？名义上的联合预测为何未必带来世界与动作的真正协同？单领域下调出的最优结构在大规模跨域预训练后是否依然成立？

面对这一空白，本文没有急于堆砌又一个黑盒大模型，而是像搭建受控物理实验平台一样，先将 WAM 的全链路彻底解耦，再逐层用控制变量实验厘清设计原则，最后把验证过的配方放大到跨构型多源预训练。**核心 idea：构建模块化开源基础设施 OpenWAM-Infra 将模型、训练、部署与评测解耦，在其上开展三阶段控制实验（OpenWAM-Study）提炼设计原则，并将最终配方扩展为基于约 6,400 小时人手与机器人数据预训练的通用模型 OpenWAM-α。**

## 方法详解

### 整体框架
OpenWAM 由相互递进的三层组成：底层是 **OpenWAM-Infra**，将任意 WAM 抽象为视觉编码器 $E$、流骨干网 $S$ 与可见性注意力掩码 $M$ 的可插拔组合 $C(E,S,M)$，并配以统一训练器、策略服务器与多基准评测协议；中层是 **OpenWAM-Study**，在严格控参条件下依次回答“继承什么先验、如何建立协同、如何跨域扩展”三个问题；顶层是 **OpenWAM-α**，将提炼出的最优配方在 518.5M 帧多源数据上实例化，并通过编译与速度缓存实现真机实时闭环控制。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["多源视频与机器人轨迹<br/>多视角观测 + 指令 + 本体状态"] --> A["模块化可组合架构<br/>C(E,S,M) + 80-D 统一动作空间"]
    A --> B["系统化设计空间实证<br/>先验继承 → 协同机制 → 跨域预训练"]
    B --> C["双系统联合流匹配模型 OpenWAM-α<br/>Wan2.2-5B + 1B ActionDiT + 双向掩码"]
    C --> D["统一部署与推理加速<br/>同步去噪 + DiT 缓存 + CUDA Graph"]
    D --> O["仿真与真机多构型闭环控制<br/>单臂 / 双臂 / 移动操作 / 灵巧手"]
```

### 关键设计

**1. 模块化可组合架构：解耦 WAM 全设计空间并统一跨构型动作接口**

为消除现有单体系统里模块互相干扰的隐患，OpenWAM-Infra 将模型形式化为 $C(E, S, M)$ 三类注册制组件，且组合规则 $C$ 本身不携带额外参数。视觉编码器 $E$ 始终冻结，支持像素重建类（Wan2.2-VAE、FLUX.2-VAE）与语义表征类（DINOv3、V-JEPA 2.1，可外接 S-VAE 压缩维度）；流骨干网 $S$ 统一实现 `prepare`、逐层 `block step`（可拆分为注意力前后两半以插入跨流联合计算）和 `finalize` 协议，原生覆盖 5 个视频骨干（1.3B 至 14B）、Qwen3-VL 理解流以及独立 ActionDiT，进而无痛拼装出单系统（Vanilla、MoE）、双系统（联合自注意力、联合交叉注意力、IDM）与三系统（引入 VLM 理解流）共 6 种架构变体。

跨模态信息流则由 $2\times 2$ 分块可见性注意力掩码 $M$ 精确控制：视频内部固定采用首帧因果掩码以保护干净条件帧不受噪声污染，动作内部采用全双向注意力，跨模态块则可在隔离、仅动作看视频、仅视频看动作与双向可见四种模式间一键切换。面向多构型联合训练，基础设施还定义了语义槽位固定的 80 维统一动作空间（左右对称的两个 34 维机械臂槽位，各含 3 维末端位置、6 维旋转、1 维夹爪与 24 维灵巧手，外加 12 维移动底盘等预留槽位），各数据集通过索引映射将原生动作归一化后散射到对应槽位，并借由有效性掩码屏蔽未填充维度。

**2. 系统化设计空间实证：三阶段控参实验提炼世界-动作协同配方**

依托上述模块化底座，OpenWAM-Study 在 RoboTwin2.0（覆盖全量分布内与 Clean2Random 分布外两套协议）上以递进方式做科学归因，每一步的结论都会成为下一步的固定默认配置。在“先验继承”阶段，视频骨干从 1.3B 扩至 14B 时成功率单调上升（90.14% → 93.79%），其中 Wan2.2-TI2V-5B（92.39%）仅落后 14B 版本 1.40 个百分点却大幅节省算力；在视觉表征上，直接用高维 DINOv3/V-JEPA 2.1 特征训练随机初始化的 DiT 表现不佳，但经 S-VAE 将维度压缩到与 Wan2.2-VAE 相同的 48 维并做 4 倍时序压缩后，DINOv3+S-VAE（90.18%）几乎追平 Wan2.2-VAE（90.30%），表明决定潜空间优劣的关键并非“重建 vs 语义”的阵营划分，而是时空紧凑性与信息密度。

在“协同机制”阶段，单系统因缺乏动作专属容量落后双系统约 7 个百分点，双系统联合自注意力（92.36%）在效果与复杂度间取得最佳平衡；注意力掩码消融证实“动作看视频”是协同的必要条件（缺失该通路掉点约 5%）；而在推理期引入任意异步去噪调度（方差偏移或线性偏移，无论视频领跑还是动作领跑）均不如对角线同步去噪（93.0%），说明 WAM 的收益主要来自联合表征学习而非测试期的“先想象再逆动力学”流水线。进入“跨域预训练”阶段后，600 小时等预算实验揭示了两项反直觉结论：第一，具身预训练对分布内拟合提升有限（+0.68 pp），却能将分布外泛化大幅推高 +12.12 pp，且人手第一视角视频（拓宽视觉分布）与机器人轨迹（锚定可执行动作）在单阶段混合共训下即可充分融合；第二，从零训练时略占优的单向掩码，在经过跨域预训练后会稳定反转为**双向可见（Mutual）更优**，因为大规模数据使视频流也能利用预测动作反过来精准刻画机械臂运动。

**3. 双系统联合流匹配模型 OpenWAM-α：规模化验证跨源具身预训练**

OpenWAM-α 直接将上述配方落地：采用冻结的 Wan2.2-VAE 与 umT5 文本编码器，以预训练 Wan2.2-TI2V-5B 为世界流、独立 1B 参数 ActionDiT 为动作流，在全部 30 层 Transformer 中通过共享的 24 头联合自注意力（双向可见 + 视频首帧因果）交互，语言指令与 80 维本体状态经交叉注意力注入两流，两流各自通过 AdaLN 接收独立噪声时间步。

预训练语料从 1.33B 原始帧（约 14,348 小时）经双层清洗与按源抽样浓缩至 518.5M 帧（6,369 小时），按帧占比构成 30.1% 自建第一视角人手操作视频（71.6K 条长视频、3,006 项任务，动作通道全掩码仅监督世界流）、39.9% 真机数据（AgiBotWorld-Beta、RoboCOIN、DROID，覆盖 17 种真机）与 30.0% 仿真合成数据（InternData-A1）。数据清洗分为视觉级（剔除损坏、模糊、曝光闪烁、人手出画及无效标注）与信号级（剔除动作-状态失配、仅裁切首尾静止段而绝不剪辑段中停顿以免破坏时序连续性、视觉与状态交叉核验传感器抖动或画面卡死），在源头避免低质轨迹污染联合流匹配。

**4. 统一部署与推理加速：自包含检查点与毫秒级闭环服务**

为了杜绝训练与评测间的隐性配置漂移，OpenWAM-Infra 将模型权重、完整模块重建配置、分词器及动作归一化统计量打包进自包含检查点；所有 8 个仿真基准与真机平台均作为瘦客户端通过 WebSocket 接入同一策略服务器，图像裁剪拼图、缺失相机补黑以及 80 维空间的散射/反归一化全部在服务端闭环完成。推理侧同时支持同步阻塞与后台预取异步模式，并叠加四项可独立开关的加速：服务端常驻文本嵌入缓存、控制路径跳过 VAE 视频解码、基于 `torch.compile` 与 CUDA Graphs 的固定形状去噪循环编译，以及相邻步余弦相似度稳定时复用的 DiT 速度缓存。在 RTX 5090 上，10 步同步去噪的端到端块预测耗时由原版压缩 2.45 倍至约 170–175 ms，满足真机实时控制需求。

### 损失函数 / 训练策略
所有架构共享统一的联合流匹配（Flow Matching）训练目标。令 $t=0$ 为纯高斯噪声、$t=1$ 为干净数据，对视频潜变量 $z$ 与连续动作块 $a$ 分别独立采样时间步 $t_v, t_a$ 并构造线性插值 $z_{t_v}=t_v z+(1-t_v)\epsilon_v$ 与 $a_{t_a}=t_a a+(1-t_a)\epsilon_a$，模型单次前向同时预测两流速度 $(\hat{v}_z,\hat{v}_a)$：

$$
\mathcal{L}=\lambda_v \mathbb{E}_{t_v,\epsilon_v}\big[w(t_v)\|\hat{v}_z-(z-\epsilon_v)\|_2^2\big]+\lambda_a \mathbb{E}_{t_a,\epsilon_a}\big[w(t_a)\|m\odot(\hat{v}_a-(a-\epsilon_a))\|_2^2\big]
$$

其中 $\lambda_v=\lambda_a=1$，$w(\cdot)$ 为在中等噪声处取峰值的钟形权重，$m$ 为 80 维动作有效性掩码（人手视频样本中 $m$ 全零，仅回传视频损失），视频首帧干净条件不计入损失。两流时间步均通过方差偏移映射 $f_\rho(u)=\frac{\rho u}{1+(\rho-1)u}$（$\rho=5$）独立采样，使训练覆盖整个 $(t_v,t_a)$ 二维噪声平面，从而保证测试期无论同步或异步调度均处于训练分布内。

预训练使用 16 节点共 128 张 NVIDIA H200 GPU，耗时约 7 天完成 1 个 epoch（155,862 步），全局批大小 3,072（单卡 24 条 33 帧片段，分辨率 $384\times 320$），采用 AdamW 优化器（学习率 $1\times 10^{-4}$、5% 预热余弦退火、权重衰减 0.01）、bfloat16 与 DeepSpeed ZeRO Stage 2；下游各基准与真机任务均从同一预训练权重出发做标准 SFT 微调，推理固定执行 $N=10$ 步同步欧拉积分。

## 实验关键数据

### 主实验
OpenWAM-α 在 8 个仿真基准（覆盖单臂、双臂、移动单臂、移动双臂与灵巧手 5 类构型）和 3 类真机平台上进行了系统评测。

| 基准 / 平台 | 构型类别 | 指标 | OpenWAM-α | 代表 VLA 基线 | 代表 WAM 基线 | 相对定位 |
|---|---|---|---|---|---|---|
| LIBERO | 单臂 | Avg SR (%) | **99.3** | Qwen-RM 99.2 / $\pi_{0.5}$ 96.9 | ABot-M0.5 **99.4** / LingBot-VA 98.5 | 并列第一梯队 |
| LIBERO-Plus | 单臂（扰动 OOD） | Avg SR (%) | 69.2 | Qwen-RM **89.0** / $\pi_{0.5}$ 84.4 | ABot-M0.5 83.4 / Fast-WAM 51.5 | 相机/噪声扰动偏弱 |
| VLABench | 单臂长程推理 | Avg SR (%) | 58.9（ID **83.4**） | Xiaomi-Robotics-1 **59.1** / $\pi_{0.5}$ 48.1 | Bridge-WA 52.8 | WAM 第一，紧逼总榜首 |
| RoboTwin2.0-Full | 双臂（ID） | Avg SR (%) | 93.60 | Qwen-RM 93.85 / $\pi_{0.5}$ 79.75 | ABot-M0.5 **94.10** / LingBot-VA 92.24 | 一线水平 |
| RoboTwin2.0-C2R | 双臂（OOD） | Avg SR (%) | 69.0（Clean **89.4**） | Qwen-RM **77.1** / $\pi_{0.5}$ 58.4 | 4D-WAM 61.7 / Fast-WAM 39.9 | 最强 WAM（+7.3 pp） |
| EBench | 移动双臂 | Overall SR / Score | **49.4 / 64.7** | Qwen-RM 45.6 / 60.0 / $\pi_{0.5}$ 27.1 / 41.0 | Fast-WAM 4.7 / 7.6 | **全场 SOTA** |
| RoboCasa365 | 移动单臂 | Avg SR (%) | 38.2 | Xiaomi-Robotics-1 **57.4** / Qwen-RM 35.9 | ABot-M0.5 40.4 / GigaWorld 20.7 | 领先多数 VLA/WAM |
| RoboDojo（仿真） | 双臂综合 | Avg SR / Score | 11.92 / 17.18 | DM0.5 **19.34** / $\pi_{0.5}$ 6.91 | X-WAM 3.83 / Fast-WAM 2.03 | 最强 WAM（3× 领先） |
| RoboCasa-GR1 | 灵巧手人形 | SR (%) | 60.5 | PhysBrain 1.0 **64.5** / $\pi_{0.5}$ 37.0 | LDA-1B 55.4 / Being-H0.7 49.2 | 最强 WAM（+5.1 pp） |
| 真机单臂（Franka） | 单臂 6 任务 | Avg SR (%) | **82.5**（99/120） | $\pi_{0.5}$ 55.0（66/120） | LingBot-VA 77.5（93/120） | **真机领先** |
| 真机双臂（RoboDojo） | 3 构型 18 任务 | Score / SR (%) | **37.6 / 24.4** | $\pi_{0.5}$ 22.9 / 12.8 / InternVLA-A1 12.0 / 7.2 | — | **官方真机榜首** |
| 真机灵巧手（未见构型） | 21-DoF 手 + 臂 | Put Away Clothes ID/OOD SR | **100% / 85%** | $\pi_{0.5}$ 60% / 45% | — | 跨未见构型全面领先 |

### 消融实验
下表汇总 OpenWAM-Study 在 RoboTwin2.0 上的核心控制变量消融结果：

| 实验维度 | 配置 | 关键指标（SR %） | 说明 |
|---|---|---|---|
| 架构容量（Full） | Single-System Vanilla / MoE | 85.50 / 84.63 | 缺乏独立动作容量，显著落后双系统 |
| 架构容量（Full） | Dual-System Joint Cross-Attn / IDM | 88.25 / 87.95 | 端到端交叉注意力梯度干扰或两阶段割裂 |
| 架构容量（Full） | Dual-System Joint Self-Attn / Tri-System | 92.36 / **92.60** | 独立动作流 + 联合自注意力性价比最优 |
| 训练期掩码（Full，从零） | Isolated / Video Sees Action | 87.41 / 87.63 | 缺少世界→动作通路掉点约 5% |
| 训练期掩码（Full，从零） | Action Sees Video / Mutual | **92.39** / 92.15 | 从零训练时单向略优，但预训练后反转为 Mutual 更强 |
| 视觉表征（Full，随机 DiT） | DINOv3 w/o S-VAE / FLUX.2-VAE | 76.42 / 84.26 | 高维语义特征直接喂给 DiT 存在维度失配 |
| 视觉表征（Full，随机 DiT） | DINOv3 w/ S-VAE / Wan2.2-VAE | 90.18 / **90.30** | 压缩至 48 维后语义编码器几乎追平像素 VAE |
| 预训练配方（C2R，600h） | From Scratch（ID / OOD） | 87.00 / 14.50 | 分布外泛化严重崩溃 |
| 预训练配方（C2R，600h） | Robot Only（ID / OOD） | **88.50** / 23.80 | 分布内精度最高（+1.50 pp），OOD 提升 +9.30 pp |
| 预训练配方（C2R，600h） | Ego → Robot 两阶段（ID / OOD） | 87.10 / 26.50 | 引入人手视频显著扩大 OOD 泛化 |
| 预训练配方（C2R，600h） | Ego + Robot 单阶段共训（ID / OOD） | 87.68 / **26.62** | 综合最优（OOD +12.12 pp），省去阶段切换 |

### 关键发现
- **预训练数据覆盖决定 OOD 上限，且像素潜空间对视角/噪声敏感**：OpenWAM-α 唯一明显失分的是 LIBERO-Plus（69.2%），掉点高度集中在相机扰动（33.8%）和噪声扰动（39.8%）。原因有二：其单臂预训练数据仅 1,100+ 小时（远少于 ABot-M0.5 的 8,000+ 小时和 Being-H0.7 的 5,700+ 小时），且基于 Wan2.2-VAE 的多帧像素未来预测在视角与噪声扰动下会产生误差累积；相比之下，只预测单帧编辑的 ImageWAM（83.1%）或采用 V-JEPA 2.1 语义潜空间的 Being-H0.7（82.1%）明显更抗干扰。
- **VLA 与 WAM 各有优势区间，并非单边碾压**：跨 8 个基准的细粒度对比表明，在分布内（ID）任务上，WAM 凭借额外的视频潜变量监督普遍拟合得更紧（如 OpenWAM-α 在 LIBERO、VLABench ID 与 RoboTwin C2R Clean 上全面压过前三 VLA）；而在分布外（OOD）任务上，长视野视频预测的误差累积使 WAM 普遍弱于顶尖 VLA（如 LIBERO-Plus、RoboTwin C2R Randomized 与 RoboDojo Open）。两者的短板都可通过更大规模、场景更丰富的带动作预训练数据来弥补。
- **信息流最优解随数据规模发生相变**：在无具身预训练时，“动作看视频”单向掩码比双向掩码高 0.24 pp；但经 600 小时跨域预训练后，双向掩码在 Full（+0.16 pp）、C2R ID（+0.70 pp）和 C2R OOD（+0.72 pp）上全面反超。这一现象提醒研究者，小规模从零训练得出的架构结论未必适用于大规模预训练阶段。

## 亮点与洞察
- **把 WAM 研发从“炼丹”变成可复现的受控科学实验**：OpenWAM-Infra 通过 `prepare` / `block step` / `finalize` 协议与自包含检查点，把视觉编码器、骨干网、掩码、调度器和动作空间彻底正交解耦。这种工程抽象不仅排除了消融实验中的隐性混杂因子，也让社区无需重写训练与真机部署管线即可公平对比新想法。
- **揭示“同步去噪优于异步调度”与“语义编码器经压缩可媲美视频 VAE”**：论文用扎实实验挑战了两个常见直觉——其一，测试期让视频先去噪再引导动作并未带来收益，支持了 WAM 主要是联合表征学习而非隐式规划-逆动力学的观点；其二，DINOv3 经 S-VAE 压缩维度后几乎追平 Wan2.2-VAE，为构建抗干扰、紧凑的下一代非像素世界表征指明了可迁移方向。
- **真机未见构型的强迁移验证**：在预训练完全未见过的“吴忌灵巧手 + 天机机械臂”（9 维末端 + 21 自由度灵巧手）平台上，OpenWAM-α 在四项复杂任务（叠塔、收羽毛球、叠衣入筐、拧瓶盖）的 ID 与 OOD 评测中均大幅领先 $\pi_{0.5}$，证明 80 维固定语义槽位与多源共训能有效向新硬件外推。

## 局限与展望
- **像素级视频 VAE 的鲁棒性瓶颈**：尽管 Wan2.2-VAE 当前综合最优，但 LIBERO-Plus 评测清楚暴露出像素重建潜空间对相机位姿变化和图像噪声高度敏感；作者明确指出未来急需研发兼具原生时序压缩、低维紧凑与语义抗噪能力的新型视觉编码器。
- **单臂与 UMI 风格多样化动作数据仍显不足**：当前预训练混合中单臂真机数据来源单一（仅固定视角的 DROID 与合成数据），也未纳入 UMI / DexUMI 类低成本高多样性采集数据；未来补充这类带可执行动作且场景丰富的数据，并结合高保真仿真扩增，有望直接补齐单臂 OOD 短板。
- **研究重心局限于预训练阶段与现有融合形态**：本文主要探索了跨模态注意力与硬路由 MoE 的预训练配方，尚未系统研究后训练强化学习/适配方法，也未探索统一多模态模型中更原生的早期词元融合或软路由 MoE 架构。

## 相关工作与启发
- **vs DreamZero / Cosmos Policy / LingBot-VA**：这些代表性 WAM 分别采用单系统共享参数或双系统架构，但多为紧耦合单体实现，且在训练数据、掩码和采样调度上各自独立；OpenWAM 将其抽象为统一框架下的可比变体，并首次在严格控参下厘清了架构容量、掩码方向和预训练规模间的交互规律。
- **vs StarVLA / XPolicyLab / OpenVLA**：后者为 VLA 社区建立了开源模块化底座、统一部署标准与预训练基线，大幅降低了 VLA 研究门槛；OpenWAM 则填补了 WAM 生态长期缺乏同类开源基础设施、评测协议与强预训练基线的空白，并进一步给出了 VLA 与 WAM 在 ID/OOD 区间互补的系统实证。
- **vs Being-H0.7 / ImageWAM / ABot-M0.5**：这三类 WAM 分别代表语义潜空间（V-JEPA 2.1）、单帧图像编辑式世界预测与超大规模单臂预训练路线；本文通过 LIBERO-Plus 归因对比说明，未来 WAM 的下一代跃迁大概率位于“紧凑语义潜空间 + 多样化动作数据 + VLA 语义泛化优势”的交汇处。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 核心贡献不在单一花哨模块，而在于将 WAM 设计空间系统化、科学化并揭示预训练后的信息流相变与 VLA/WAM 互补规律。
- 实验充分度: ⭐⭐⭐⭐⭐ 从控参消融到 8 个仿真基准、3 类真机（含未见 21-DoF 灵巧手）及 128 张 H200 规模化验证，数据极为扎实全面。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑脉络清晰（Infra → Study → α），每条结论均有严格实验支撑且坦诚剖析 LIBERO-Plus 失败原因。
- 价值: ⭐⭐⭐⭐⭐ 完整开源代码、评测协议、数据清洗配方与强基线权重，对具身智能与世界-动作模型社区具有极高复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[CVPR 2026\] Memory-Augmented Scene Understanding and Exploration for Open-World Aerial Object-Goal Navigation](../../CVPR2026/robotics/memory-augmented_scene_understanding_and_exploration_for_open-world_aerial_objec.md)
- [\[ICLR 2027\] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL](bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)

</div>

<!-- RELATED:END -->
