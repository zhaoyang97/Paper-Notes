---
title: >-
  [论文解读] Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation
description: >-
  [ICLR 2027][机器人][潜空间记忆] Mem4Act 提出了一套面向长视野机器人操作的固定容量潜空间记忆框架，通过多粒度时序聚合、语义问答与关键帧 DINO 特征联合监督以及记忆优先两阶段训练，在保持 512-token 有界记忆接口的同时，在 RoboMME、RMBench 和四项真实世界双臂操作任务上分别达到 49.88%、61.0% 和 81.50% 的成功率。
tags:
  - "ICLR 2027"
  - "机器人"
  - "潜空间记忆"
  - "长视野机器人操作"
  - "视觉-语言-动作模型"
  - "多粒度时序聚合"
  - "两阶段训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation

**会议**: ICLR 2027  
**arXiv**: [2610.22323](https://arxiv.org/abs/2610.22323)  
**OpenReview**: [https://openreview.net/forum?id=0pOYfKBTmN](https://openreview.net/forum?id=0pOYfKBTmN)  
**论文**: [Project Page](https://handsomeyun.github.io/Mem4Act/)  
**领域**: 机器人/具身智能  
**关键词**: 潜空间记忆, 长视野机器人操作, 视觉-语言-动作模型, 多粒度时序聚合, 两阶段训练  
**网页版**: [https://papernotes.org/ICLR2027/robotics/mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation/](https://papernotes.org/ICLR2027/robotics/mem4act_learning_effective_latent_memory_for_long-horizon_robotic_manipulation/)  

## 一句话总结
Mem4Act 提出了一套面向长视野机器人操作的固定容量潜空间记忆框架，通过多粒度时序聚合、语义问答与关键帧 DINO 特征联合监督以及记忆优先两阶段训练，在保持 512-token 有界记忆接口的同时，在 RoboMME、RMBench 和四项真实世界双臂操作任务上分别达到 49.88%、61.0% 和 81.50% 的成功率。

## 研究背景与动机
视觉-语言-动作（VLA）模型在跨本体、多任务机器人操作中进展迅速，但主流策略（如 $\pi_{0.5}$、OpenVLA、X-VLA）仍主要依赖当前帧或极短滑动窗口做决策。在部分可观测的长视野操作中，决定后续动作的关键信息往往在早期就已经消失或被遮挡——例如被杯子盖住的色块颜色、演示视频中的轨迹模式或已经完成的子目标计数。如果直接把全部历史帧喂给视觉-语言骨干，不仅计算与显存开销随轨迹长度线性增长，还容易在长序列上引发因果混淆；而现有的历史压缩手段各有短板：均匀抽帧或关键帧检索（如 FrameSamp、MemER）在超长轨迹下覆盖越来越稀疏，逐帧压缩（如 NativeMEM）或语言摘要（如 RoboMemory）又容易丢失在未来某一步才突然变得关键的细粒度视觉线索。

更深层的矛盾在于，仅仅设计一个固定长度的潜空间记忆模块并不足以让策略真正“记住并用好”历史。作者将长视野潜记忆学习拆解为三个彼此耦合的瓶颈：其一是**覆盖度**，如果所有记忆槽无约束地全局关注整段历史，多个 token 会扎堆关注少数显著片段，遗漏其他时段的关键事件；其二是**记忆内容**，在纯动作监督下，两段语义或视觉状态完全不同的历史可能在当前时刻对应相同的即时动作，导致动作梯度对长期记忆的约束极其微弱；其三是**记忆利用率**，由于轨迹中大量动作仅凭当前帧即可预测，端到端联合训练初期，记忆尚未成形，策略很容易养成忽略历史、退化为反应式控制的捷径习惯。

因此，本文不再把历史当作原样暴露给策略的“上下文”，而是将其显式建模为持续更新、面向控制优化的固定容量潜状态，围绕覆盖度、内容和利用率三点协同设计架构、辅助监督与训练节奏。**核心 idea：用细到粗的多粒度时序窗口注意力将任意长度历史压缩为 512 个潜记忆 token，通过自动生成的历史问答与多关键帧 DINOv3 特征重构直接监督记忆保存语义与感知细节，并采用先预训练记忆、再以低学习率联合微调策略的“记忆优先”两阶段训练，迫使动作策略真正依赖历史记忆。**

## 方法详解

### 整体框架
Mem4Act 基于预训练的 $\pi_{0.5}$（PaliGemma-2B 视觉-语言骨干 + Gemma-300M 流匹配动作专家）构建，在保留原始当前多视角观测和语言指令通路的同时，新增一条独立的潜空间记忆分支。系统仅对第三视角历史帧（RoboMME 为前视相机，RMBench 与真机为头视相机）按固定步长采样，利用与 $\pi_{0.5}$ 共享且全程冻结的 SigLIP So400m/14 编码器提取特征并经 $4\times 4$ 区域均值池化为每帧 16 个视觉 token，叠加本体状态、相对时间（帧龄正弦编码）和执行阶段（区分演示视频与在线执行）嵌入后送入记忆编码器。记忆编码器输出固定 512 个 1024 维潜记忆 token，在训练期同时接受语义问答和关键帧感知重构监督，并在动作专家的每一层通过交叉注意力与特征调制注入控制决策。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["历史第三视角帧 + 本体状态<br/>SigLIP 编码与 4×4 池化（16 token/帧）"] --> B["多粒度时序聚合<br/>32→16→8 时序窗口 + 全局自注意力"]
    B --> C["固定 512-token 潜记忆 Mt"]
    C -->|训练期辅助分支| D["语义问答与关键帧 DINO 特征联合监督<br/>PaliGemma QA + 秩-16 DINOv3 重构"]
    C -->|逐层交叉注意力| E["记忆条件化特征调制动作策略<br/>Scale/Shift 调制 π0.5 动作专家 FFN"]
    F["当前多视角观测 + 语言指令"] --> E
    D -->|Stage 1 预训练记忆| H["记忆优先两阶段训练<br/>Stage 2 以 0.1× LR 联合适配策略"]
    E -->|Stage 2 流匹配联合优化| H
    E --> G["输出未来动作块"]
```

### 关键设计

**1. 多粒度时序聚合：防止记忆槽扎堆冗余，在固定容量内兼顾局部事件与长程上下文**

当历史序列长达上百帧时，让 512 个可学习记忆槽直接对整段历史做无掩码交叉注意力，容易出现大量槽位重复关注少数高显著帧、其余时段覆盖不足的问题。Mem4Act 在三层 Transformer 记忆编码器中施加由细到粗的时序窗口掩码：在第 $\ell$ 层，将已采样的 $N$ 帧历史划分为 $G_\ell$ 个连续等长（最多差 1 帧）的时序窗口，同时把 512 个记忆槽均分为 $G_\ell$ 组，每组记忆槽只对对应时间窗口内的历史 token 做交叉注意力并残差更新，随后接前馈网络。

随着层数加深，窗口数按 $32 \rightarrow 16 \rightarrow 8$ 逐级减少，同一批 512 个记忆槽被重新分组并覆盖更宽的时间跨度——浅层强制把容量均匀分配给局部事件，深层再将局部事件整合为跨阶段的长程依赖。当轨迹初期 $N < G_\ell$ 时，边界取整规则保证每个窗口非空且重复读取均匀分布。三层窗口聚合完成后，再经过一层全局自注意力让全部 512 个记忆槽交换信息，产出最终的固定尺寸潜记忆 $M_t \in \mathbb{R}^{512 \times 1024}$。无论轨迹多长，传递给下游策略的接口长度恒定为 512。

**2. 语义问答与关键帧 DINO 特征联合监督：补齐纯动作监督的信号缺口，同时留住任务事实与视觉细节**

仅靠预测当前动作块无法区分“当前动作相同、但后续依赖的历史状态不同”的轨迹。为此，Mem4Act 利用基准自带或简单标注的子目标边界（仅训练期使用，推理期不需要），自动构造两类互补的辅助监督。在语义侧，基于固定模板和确定性规则，根据任务指令与当前时刻已观测到的子目标边界自动生成记忆问答（覆盖被遮挡属性、已完成步骤、当前进度、下一步计划与演示内容，且严格避免泄露未来演示帧）；将潜记忆投影到 PaliGemma-2B 嵌入空间后，把随机排序的问题串接为提示词，仅在答案 token 位置计算负对数似然损失 $\mathcal{L}_{\mathrm{QA}}$。

在感知侧，纯文本问答难以刻画精确的空间位置与物体外观，而像素级 RGB 重构又容易把容量耗费在静态背景上。Mem4Act 选择重构当前时刻之前已出现的最多 $K$ 个语义关键帧（初始帧与子目标边界帧，RoboMME/RMBench 分别取 $K=16/12$）的冻结 DINOv3 ViT-L/16 特征（$14\times 14$ 网格，维度 $196\times 1024$）。可训练的两层 Perceiver 解码器用带相对时间编码的 $K$ 个查询向量去检索潜记忆，并通过秩-16 因子分解高效输出致密特征：

$$\widehat{\mathbf{D}}_j = \frac{1}{4} C_j B_j + P_{\mathrm{DINO}}, \quad \mathcal{L}_{\mathrm{DINO}} = \frac{1}{|\Omega_{\mathrm{key}}|} \sum_{j \in \Omega_{\mathrm{key}}} \operatorname{MSE}(\widehat{\mathbf{D}}_j, \mathbf{D}_j)$$

其中 $C_j \in \mathbb{R}^{196 \times 16}$ 与 $B_j \in \mathbb{R}^{16 \times 1024}$ 为解码器预测的系数和基特征，$P_{\mathrm{DINO}}$ 为跨关键帧共享的空间偏置。DINO 目标图像直接双三次缩放至 $224\times 224$ 而不加黑边填充，避免大量 patch 浪费在无效区域。

**3. 记忆条件化特征调制动作策略：在不破坏预训练骨干残差流的前提下逐层注入历史信息**

直接把 512 个记忆 token 拼进 VLM 序列会拉长骨干注意力并干扰预训练分布。Mem4Act 保留 $\pi_{0.5}$ 对当前多视角图像（含腕部相机）与语言指令的原有通路，只在动作专家的 18 层 Transformer 中逐层引入记忆条件化特征调制。在每一层，动作隐状态作为 query 通过 4 头交叉注意力检索潜记忆 $M_t$，再经线性映射得到逐特征的缩放系数 $\gamma$ 与偏移量 $\beta$，对前馈分支的归一化输入进行仿射调制并通过门控残差写回：

$$\widetilde{H} = \operatorname{RMSNorm}_{\mathrm{mem}}(H) \odot (1 + \gamma) + \beta, \quad H_{\mathrm{out}} = H + \operatorname{Gate}_\tau\!\left(\operatorname{FFN}(\operatorname{RMSNorm}_{\mathrm{ffn}}(\widetilde{H}))\right)$$

动作块采用标准流匹配目标 $\mathcal{L}_{\mathrm{act}}$ 训练（推理时 10 步积分），机械臂关节以相对当前姿态的归一化位移表示，夹爪采用 $[0,1]$ 绝对指令。由于记忆接口恒定为 512 个槽位，动作预测延迟 $T_{\mathrm{action}}$ 不随历史长度增长。

**4. 记忆优先两阶段训练：打破“策略无视未成形记忆”的鸡生蛋僵局**

如果从第 0 步就联合优化记忆和策略，初始阶段潜记忆几乎是噪声，策略为了快速压低动作损失会迅速学会只看当前观测；一旦策略忽略记忆，回传到记忆编码器的梯度就会进一步枯竭。Mem4Act 将训练拆分为两个阶段：第一阶段完全冻结预训练 VLA 骨干（SigLIP、Gemma-2B、动作专家），仅用 $\mathcal{L}_{\mathrm{QA}} + \mathcal{L}_{\mathrm{DINO}}$ 训练记忆编码器、记忆到 VLM 的投影层及 DINO 解码器（问答梯度穿过冻结的 Gemma-2B 回传至记忆），先让潜记忆具备扎实的历史语义与感知表征。

第二阶段解冻 Gemma-2B 与动作专家，连同记忆模块一起用动作损失和辅助损失联合训练（SigLIP 全程冻结）。关键细节在于，第二阶段既不能完全冻结记忆（否则辅助目标学到的表征无法贴合控制需求），也不能以全学习率剧烈覆盖预训练记忆——作者单独给记忆编码器设置 $0.1\times$ 学习率乘子，在保留历史表征的同时温和地适配动作生成。

### 损失函数 / 训练策略
两阶段总目标函数为：

$$\mathcal{L}_{\mathrm{stage1}} = \lambda_{\mathrm{QA}}^{(1)} \mathcal{L}_{\mathrm{QA}} + \lambda_{\mathrm{DINO}}^{(1)} \mathcal{L}_{\mathrm{DINO}}, \quad \mathcal{L}_{\mathrm{stage2}} = \lambda_{\mathrm{act}} \mathcal{L}_{\mathrm{act}} + \lambda_{\mathrm{QA}}^{(2)} \mathcal{L}_{\mathrm{QA}} + \lambda_{\mathrm{DINO}}^{(2)} \mathcal{L}_{\mathrm{DINO}}$$

其中第一阶段 $\lambda_{\mathrm{QA}}^{(1)}=\lambda_{\mathrm{DINO}}^{(1)}=1.0$；第二阶段 $\lambda_{\mathrm{act}}=1.0$，$\lambda_{\mathrm{QA}}^{(2)}=\lambda_{\mathrm{DINO}}^{(2)}=0.05$ 以平衡数值量级。优化器为 AdamW（$\beta_1=0.9, \beta_2=0.95$，峰值学习率 $5\times 10^{-5}$，1k 步线性预热后余弦衰减至 $5\times 10^{-6}$，第二阶段重启学习率调度）。训练步数分配为：仿真 RoboMME/RMBench 共 80k 步（阶段 1 为 20k 步、阶段 2 为 60k 步，批大小分别为 64 与 128），真机四任务共 40k 步（10k + 30k）。历史采样步长在 RoboMME 上为 $\delta=15$（最多 164 帧、动作块长度 $T=20$），在 RMBench 与真机上为 $\delta=30$（最多 128 帧、动作块长度 $T=50$，真机每执行 16 步重规划）。

## 实验关键数据

### 主实验
Mem4Act 在单臂 16 任务的 RoboMME、双臂 9 任务的 RMBench 以及 YAM 双臂平台 4 项真机任务上均使用**单一多任务联合策略**训练，无需像部分基线那样按任务单独训练模型。

| 基准 / 场景 | 评估规模 | Mem4Act (本文) | 最强对比基线 | 相对提升 |
|---|---|---|---|---|
| RoboMME（16 单臂任务） | 50 rollout/任务 | **49.88%** | FrameSamp+Modul: 44.51%（MemER: 42.38%） | **+5.37%** |
| RMBench 总计（9 双臂任务） | 100 rollout/任务 | **61.0%** | NativeMEM†: 48.7%（Mem-0: 42.0%） | **+12.3%** |
| RMBench $\mathcal{M}(1)$（5 任务） | 单/少量关键观测 | **76.8%** | NativeMEM†: 75.8% | **+1.0%** |
| RMBench $\mathcal{M}(n)$（4 任务） | 多次交互累积记忆 | **41.3%** | Mem-0: 28.5%（NativeMEM†: 14.8%） | **+12.8%**（较 NativeMEM +26.5%） |
| 真机四任务（YAM 双臂） | 50 rollout/任务 | **81.50%** | GPT-6 Astra (xhigh): 42.50%（MME-VLA: 42.00%） | **+39.00%** |

在 RoboMME 四大记忆类别上，Mem4Act 在 Counting（时序，72.50%）、Reference（物体，39.50%）和 Imitation（程序，56.00%）三项均获第一，仅在 Permanence（空间遮挡，31.50%）落后于使用 VLM 显式检索关键帧子目标的 MemER（53.17%）。真机端到端推理延迟为 335 ms/周期（峰值显存 7.2 GiB，单次成功平均耗时 40 s），与 MME-VLA 的 340 ms（7.0 GiB，42.00% 成功率）几乎持平，而零样本远程调用的 GPT-6 Astra 需 19.2 s/周期（成功平均耗时 1038 s）。

### 消融实验
以下消融均在 RoboMME（总预算统一为 80k 步）上完成。

| 消融维度 | 配置 | 关键指标（RoboMME Overall） | 说明 |
|---|---|---|---|
| 时序结构（512 token） | 无时序掩码（全历史） | 33.25% | 槽位注意力冗余，效果最差 |
| 时序结构（512 token） | 单尺度重复 $32\rightarrow 32\rightarrow 32$ | 36.88% | 缺乏跨尺度长程整合 |
| 时序结构（512 token） | 两层 $32\rightarrow 8$ / 较粗 $16\rightarrow 8\rightarrow 4$ / 较细 $64\rightarrow 32\rightarrow 16$ | 43.13% / 45.13% / 47.00% | 均弱于默认三层尺度 |
| 时序结构（512 token） | **默认 $32\rightarrow 16\rightarrow 8$** | **49.88%** | 兼顾局部覆盖与长程依赖 |
| 记忆容量（默认层级） | 128 / 256 / **512** / 1024 token | 40.13% / 44.25% / **49.88%** / 42.75% | 128 token 结构化记忆已超 512 无掩码；1024 过宽反而下降 |
| 辅助监督（两阶段） | 仅 Action（单阶段） | 31.50% | 语义 46.80% / 感知 29.67% / 联合 18.40% |
| 辅助监督（两阶段） | Action + QA | 43.25% | 语义类任务大涨至 58.80% |
| 辅助监督（两阶段） | Action + DINO | 45.38% | 感知类任务大涨至 50.67% |
| 辅助监督（两阶段） | **Action + QA + DINO** | **49.88%** | 语义 61.60%、联合类任务跃升至 37.60% |
| 训练策略与记忆利用率 | 单阶段联合（全损失） | 33.38%（错配历史降至 16.63%，掉 16.75%） | 策略对历史依赖偏弱 |
| 训练策略与记忆利用率 | 两阶段，阶段 2 冻结记忆 | 18.38%（错配降至 6.75%，掉 11.63%） | 预训练记忆未适配控制，表现崩溃 |
| 训练策略与记忆利用率 | 两阶段，阶段 2 记忆 $1.0\times$ LR | 43.25%（错配降至 19.63%，掉 23.62%） | 全学习率会部分破坏预训练表征 |
| 训练策略与记忆利用率 | **两阶段，阶段 2 记忆 $0.1\times$ LR** | **49.88%（错配降至 16.13%，掉 33.75%）** | 准确率最高且对历史错配最敏感 |

### 关键发现
- **时序结构比单纯扩容更关键**：在默认 $32\rightarrow 16\rightarrow 8$ 层级下，仅用 128 个记忆 token 就拿到 40.13%，大幅超越无掩码 512 token 的 33.25%；而把容量继续扩大到 1024 token 反而从 49.88% 掉到 42.75%，说明无节制扩充槽位在有限数据下会稀释监督信号。
- **QA 与 DINO 监督呈现清晰的功能互补**：把 RoboMME 拆为语义、感知和联合三组任务后，QA 在语义组明显占优（58.80% vs 55.60%），DINO 在感知组明显占优（50.67% vs 45.33%），两者叠加后联合组任务从单用 QA 的 25.20% 和单用 DINO 的 28.80% 一举提升到 37.60%。
- **历史错配反事实实验直接证明了记忆利用率提升**：推理时保持当前帧、本体状态和指令不变，仅把历史前缀替换成同任务另一条轨迹的历史；$0.1\times$ LR 两阶段模型的成功率骤降 33.75 个百分点，是单阶段联合训练（16.75%）的两倍，说明两阶段训练确实让策略真正依赖当前回合的专属记忆。
- **轨迹越长，潜记忆相对均匀抽帧的优势越悬殊**：真机成功轨迹平均约 1,200 帧（远超 RoboMME 中位数 430 帧），在同样 512-token 预算下，MME-VLA 最多均匀保留 32 帧，帧间隔被拉大导致 89 次任务级决策错误；而 Mem4Act 将全部采样历史压缩进 512 个潜槽，总失败次数仅 37 次（0 次停滞、仅 3 次不可恢复状态），领先 MME-VLA 高达 39.50 个百分点。

## 亮点与洞察
- **用“覆盖度—内容—利用率”三元视角解构具身记忆**：论文没有把记忆问题笼统归结为“加一个压缩模块”，而是清晰区分了历史上下文与任务潜记忆，并针对三个耦合瓶颈一一给出正交解法，且用历史错配反事实实验量化了“策略到底有没有在用记忆”。
- **低成本自动构造双模态辅助监督**：仅依赖基准已有的子目标时间边界，用确定性规则批量生成无未来泄露的 QA 文本，并配合秩-16 因子分解重构冻结 DINOv3 特征，既省去昂贵的人工 QA 标注，又规避了像素级 RGB 重构浪费容量在静态背景上的弊病。
- **“先立表征、再低学习率适配”的两阶段范式可直接迁移**：冻结预训练骨干用辅助目标把新加模块训熟，再在联合微调时给新模块配 $0.1\times$ 学习率乘子，这一技巧可平滑迁移到任意需要向预训练 VLA/VLM 嫁接外挂状态编码器（如触觉历史、3D 场景记忆、多智能体状态汇总）的任务中。

## 局限与展望
- **空间遮挡追踪（Permanence）仍有明显短板**：在 RoboMME 的 Permanence 子集上，Mem4Act 仅得 31.50%，远低于显式保存关键帧并由 VLM 推理子目标的 MemER（53.17%），说明压缩后的潜空间记忆在精细物体恒存与交换追踪上仍不如显式图像检索保真。
- **训练依赖子目标边界标注**：虽然推理期无需标注，但第一、二阶段的 QA 模板生成与关键帧选取都依赖每条演示轨迹的子目标文本与时间戳；迁移到无结构的大规模遥操作或野外视频数据时，需要引入自动事件分割或无监督关键帧发现来替代人工子目标标注。
- **记忆按步重算且仅覆盖第三视角**：Mem4Act 每个控制周期都会从头编码并聚合第三视角历史（$T_{\mathrm{history}}(H)$ 仍随历史长度增长），虽然真机 1,200 帧内延迟可控（335 ms），但面向更长时域（如数十分钟家务）需要结合增量缓存或流式更新机制；同时当前历史记忆排除了腕部相机，可能丢失近距离精细操作中的遮挡前局部细节。

## 相关工作与启发
- **vs FrameSamp / TokenDrop (MME-VLA)**：两者都在 512-token 预算下通过特征调制向 $\pi_{0.5}$ 注入历史，但 MME-VLA 直接保留稀疏采样或筛选的视觉 token，轨迹变长时覆盖急剧变稀；Mem4Act 用细到粗的多粒度窗口聚合把整段采样历史压缩进 512 个潜槽，并以 QA + DINO 预训练，在延迟几乎相同（335 ms vs 340 ms）的情况下把真机成功率从 42.00% 推高至 81.50%。
- **vs MemER & Mem-0**：MemER 与 Mem-0 采用 VLM 高层规划器配合关键帧检索/子目标分解的显式分层记忆，在空间遮挡类任务（Permanence）上定位准确，但 Mem-0 的每帧 Qwen3-VL-2B 编码带来超 10 倍 FLOPs 开销且多任务联合泛化较弱；Mem4Act 用端到端潜记忆替代显式子目标规划，计算更轻量、在多任务联合与 $\mathcal{M}(n)$ 累积记忆上优势明显。
- **vs NativeMEM & HAMLET**：NativeMEM 仅靠动作损失端到端学习每帧单 token 压缩，HAMLET 用时间对比学习预训练单帧 moment token 但时序记忆模块仍只靠动作损失训练；两者在需要跨多步累积信息的 $\mathcal{M}(n)$ 任务上分别只有 14.8% 和 12.5%，凸显了直接用语义与多关键帧感知目标预训练整个记忆编码器的必要性。
- **vs ReMem-VLA**：ReMem-VLA 通过循环潜查询重构单张历史 RGB 帧来监督记忆，但单帧目标难以刻画跨时间状态演变且像素损失易偏向大面积静态背景；Mem4Act 改为重构多张关键帧的 DINOv3 语义感知特征并叠加 QA 监督，监督信号更聚焦于任务相关变化。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 问题拆解清晰，将多粒度时序窗口、QA+DINOv3 联合监督与记忆优先两阶段训练有机组合，虽单个组件各有渊源但整体协同非常到位。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 29 项仿真与真机长视野任务（单臂+双臂+真机 200 次评测），消融、历史错配反事实检验、推理延迟与失败模式分析一应俱全。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事紧凑、图表信息密度高，附录对模板、超参、基线复现与失败归因交代详尽。
- 价值: ⭐⭐⭐⭐⭐ 为 VLA 模型补齐长视野记忆提供了一条轻量、可扩展且实测有效的工程与算法范式，真机大幅领先同算力基线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] VoLN: Vision-Only Long-Horizon Navigation---Paradigm, Benchmark, and Method](voln_vision-only_long-horizon_navigation---paradigm_benchmark_and_method.md)
- [\[CVPR 2026\] AGiLe: Learning Robust Long-Horizon Manipulation via Affordance-Grounded Bidirectional Latent Planning](../../CVPR2026/robotics/agile_learning_robust_long-horizon_manipulation_via_affordance-grounded_bidirect.md)
- [\[NeurIPS 2025\] RoboCerebra: A Large-scale Benchmark for Long-horizon Robotic Manipulation Evaluation](../../NeurIPS2025/robotics/robocerebra_a_large-scale_benchmark_for_long-horizon_robotic_manipulation_evalua.md)
- [\[AAAI 2026\] Actor-Critic for Continuous Action Chunks: A Reinforcement Learning Framework for Long-Horizon Robotic Manipulation with Sparse Reward](../../AAAI2026/robotics/actor-critic_for_continuous_action_chunks_a_reinforcement_le.md)
- [\[CVPR 2026\] AstraNav-Memory: Contexts Compression for Long Memory](../../CVPR2026/robotics/astranav-memory_contexts_compression_for_long_memory.md)

</div>

<!-- RELATED:END -->
