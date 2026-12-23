---
title: >-
  [论文解读] UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation
description: >-
  [ICLR 2027][模型压缩][在策略蒸馏] 针对多教师在策略蒸馏（M-OPD）中 AdamW 优化器的动量、自适应缩放与权重衰减会导致「梯度无冲突但实际参数更新损害某一领域」的错配问题，本文提出 UP-MOPD，在参数提交前对违背约束的候选更新位移做最小欧氏投影，在医疗-通用整合（60.03）和数学-代码-指令遵循公开基准（32.67）上均取得最优综合表现。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "在策略蒸馏"
  - "多教师蒸馏"
  - "更新投影"
  - "优化器干扰"
  - "能力整合"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/up-mopd_update_projection_in_multi-teacher_on-policy_distillation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/up-mopd_update_projection_in_multi-teacher_on-policy_distillation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation

**会议**: ICLR 2027  
**arXiv**: [2610.08398](https://arxiv.org/abs/2610.08398)  
**OpenReview**: [https://openreview.net/forum?id=LZxfSX1Oqu](https://openreview.net/forum?id=LZxfSX1Oqu)  
**代码**: [https://anonymous.4open.science/r/UP-MOPD/](https://anonymous.4open.science/r/UP-MOPD/)  
**领域**: 模型压缩  
**关键词**: 在策略蒸馏, 多教师蒸馏, 更新投影, 优化器干扰, 能力整合  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/up-mopd_update_projection_in_multi-teacher_on-policy_distillation/](https://papernotes.org/ICLR2027/model_compression/up-mopd_update_projection_in_multi-teacher_on-policy_distillation/)  

## 一句话总结
针对多教师在策略蒸馏（M-OPD）中 AdamW 优化器的动量、自适应缩放与权重衰减会导致「梯度无冲突但实际参数更新损害某一领域」的错配问题，本文提出 UP-MOPD，在参数提交前对违背约束的候选更新位移做最小欧氏投影，在医疗-通用整合（60.03）和数学-代码-指令遵循公开基准（32.67）上均取得最优综合表现。

## 研究背景与动机
大模型后训练通常会产出各有所长的领域专家模型（如数学、代码、指令遵循或医疗垂直专家），如何将这些专家能力整合到单一学生模型中是落地的关键问题。多教师在策略蒸馏（Multi-Teacher On-Policy Distillation, M-OPD）是一条直接路径：由学生自行采样轨迹，再由对应领域的教师在学生访问的状态上提供稠密的词元级监督（如 MiMo-V2-Flash、GLM-5、Open-MOPD 等）。然而，现有 M-OPD 研究主要关注教师信号构造、特权上下文组织或优化预算分配；一旦路由与权重固定，所有领域损失仍共享同一组参数和一个有状态优化器，跨领域干扰依然会导致通用能力（如指令遵循）在吸收垂直领域知识时发生退化。

传统多任务学习方法（如 PCGrad、MGDA、CAGrad）试图在优化器更新之前对冲突梯度进行投影或重加权。这类梯度级干预在纯标量步长 SGD 下确实等价于直接约束参数更新，但在大模型标配的 AdamW 优化器下却存在根本错配：AdamW 会将混合梯度与历史一/二阶矩、逐坐标自适应缩放以及解耦权重衰减结合起来生成候选参数位移。作者通过构造反例证明，即便混合梯度在梯度空间中对所有领域都是严格下降方向，经过正对角预条件缩放后仍可能在一阶上推高某个领域的当前批次损失；反过来，梯度空间判定冲突的步骤经优化器平滑后也可能是安全的。

既然真正改变模型能力的是优化器输出的候选参数位移而非原始梯度，干预点就应该从优化器输入端移到参数提交端。**核心 idea：让原始混合梯度照常更新 AdamW 优化器状态并生成候选参数位移，仅在候选位移一阶损害任一活跃领域时，通过领域维度的低维对偶求解将其欧氏投影到所有活跃领域的联合可行锥内，再经有限精度校验后提交。**

## 方法详解

### 整体框架
UP-MOPD 在标准 M-OPD 训练步的优化器输出与参数提交之间插入一层轻量的更新投影校验模块。在每个包含多领域的训练步中，系统先按常规流程计算混合梯度并调用 AdamW 得到候选参数位移与新优化器状态，同时在同一逻辑批次上回放得到各活跃领域的独立梯度；若候选位移满足所有领域的一阶非增约束则直接提交，否则通过领域维度对偶问题求出最小欧氏修正并经有限精度校验后写入参数，而优化器状态始终保留原始混合梯度的更新结果。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多领域逻辑批次<br/>学生采样 + 教师监督"] --> B["常规反向传播得混合梯度<br/>AdamW 生成候选位移与新状态"]
    A --> C["同批次领域回放<br/>获取各活跃领域梯度"]
    B --> D["提交侧联合更新投影<br/>检验各领域一阶损失变化"]
    C --> D
    D -->|全部非增| F["优化器状态保留与<br/>有限精度提交校验"]
    D -->|存在违约| E["领域维度对偶求解<br/>低维 QP 算最小欧氏修正"]
    E --> F
    F --> G["提交最终参数位移<br/>保留原始混合梯度状态"]
```

### 关键设计

**1. 提交侧联合更新投影：直接约束 AdamW 候选参数位移**

在 M-OPD 中，先对混合梯度做投影（本文构造的对照基线 GP-MOPD）无法保证经过 AdamW 后不伤害子领域。论文用二维反例（Proposition 1）直观揭示了这一点：当两个领域梯度分别为 $g_1=(2,-1)^\top$ 和 $g_2=(0,3)^\top$、等权混合得 $g_0=(1,1)^\top$ 时，$-g_0$ 对两个领域都是严格下降方向；但一旦乘上正对角预条件矩阵 $D=\operatorname{diag}(0.1,1)$，就会出现 $g_1^\top(-Dg_0)=0.8>0$，反而推高第一个领域的损失。为此，UP-MOPD 直接以 AdamW 输出的完整候选位移 $\Delta\theta_0 = \theta_{t+1}^0 - \theta_t$（已包含动量、自适应缩放、权重衰减与全局裁剪）为对象，用 $h_d(\Delta\theta)=g_d^\top\Delta\theta$ 衡量其对活跃领域 $d$ 的一阶损失变化，并求解联合欧氏投影问题：

$$\Delta\theta^\star = \operatorname*{arg\,min}_{\Delta\theta \in \mathbb{R}^P} \frac{1}{2}\|\Delta\theta - \Delta\theta_0\|_2^2 \quad \text{s.t.} \quad G^\top \Delta\theta \le \mathbf{0}$$

其中 $G=[g_d]_{d\in\mathcal{A}_t}$ 为当前活跃领域梯度矩阵。所有半空间的交集构成包含零向量的非空闭凸锥，因此该投影存在唯一解：可行候选保持零改动，违约候选则被拉回距离最近的联合可行点，避免像 PCGrad 那样依赖两两投影顺序。该投影还满足勾股分解 $\|\Delta\theta_0\|_2^2 = \|\Delta\theta^\star\|_2^2 + \|\Delta\theta_0 - \Delta\theta^\star\|_2^2$，保证更新范数不放大且混合损失一阶非增；在纯标量步长 SGD 下它严格退化为 GP-MOPD，从而把两者的差异干净地隔离到优化器非线性变换上。

**2. 领域维度对偶求解：把十亿级参数投影降维到领域个数**

直接在 $P$ 维参数空间求解带不等式约束的二次规划不可行。UP-MOPD 利用拉格朗日对偶将最优修正写成活跃领域梯度的非负线性组合 $\Delta\theta^\star = \Delta\theta_0 - G\lambda^\star$，从而把原问题转化为仅与活跃领域数 $D_t$ 同维的对偶二次规划：

$$\lambda^\star = \operatorname*{arg\,min}_{\lambda \ge \mathbf{0}} \frac{1}{2}\lambda^\top K \lambda - \lambda^\top h, \qquad K = G^\top G,\; h = G^\top \Delta\theta_0$$

由于实际多教师整合中 $D_t$ 通常只有 2 到 3 个，对偶问题小到可以直接枚举所有活跃集求解线性系统（当领域数更多时也可无缝换用通用非负 QP 求解器）。为防止不同领域梯度量纲差异引发病态条件数，实现时先按各领域梯度范数做尺度归一化再还原乘子；即使 $K$ 奇异导致 $\lambda^\star$ 不唯一，原问题修正项 $G\lambda^\star$ 依然唯一。在分布式训练中，各参数分片只需流式累加局部内积并做一次仅含 $O(D_t^2)$ 个标量的 all-reduce，随后共享 $\lambda^\star$ 在本地重构投影位移，完全无需汇总完整参数向量。

**3. 优化器状态保留与有限精度提交校验：避免状态污染与舍入反弹**

如果直接把被截断或投影后的信号喂回优化器，会扭曲一/二阶矩估计。UP-MOPD 让原混合梯度照常完成 AdamW 的状态更新并保留该状态 $\mathcal{M}_t$，仅在写入模型参数时将候选位移替换为投影结果（通过对比优化器调用前后的 FP32 主参数差值获取精确的 $\Delta\theta_0$，天然兼容融合算子内核）。

此外，投影目标在 FP64 下算出，但最终落地到存储精度（如 FP32 主参数）时的舍入误差可能使原本擦边满足的约束重新违约。因此算法在参数物化后用真实落地的位移 $\widehat{\Delta\theta}$ 再次检验 $g_d^\top\widehat{\Delta\theta}\le 0$：若检测到违约，则以与上一轮舍入残差成比例的自适应负裕度（最多两轮，安全系数 $\gamma_r \in \{2, 4\}$）求解一次小型修正投影；若仍失败或出现非有限值，则安全回退至零位移并保留已更新的优化器状态，确保实际提交的每一步都严格满足验证精度下的领域一阶约束。

### 损失函数 / 训练策略
UP-MOPD 不改变底层 M-OPD 目标函数，仅要求损失可微且可按领域分解。在医疗-通用实验中采用采样词元形式的截断策略比率目标（教师与学生对数概率差作为止梯度优势项，响应内先做词元均值再按响应数加权 $q_d=N_d/N$）；在公开三领域实验中采用 Open-MOPD 的稠密 top-256 支持集词元均值蒸馏损失。单领域批次直接走标准 M-OPD 快速通道；多领域批次则在相同样本、掩码与随机状态下回放各领域梯度，并检查重构误差 $e_{\mathrm{dec}}$ 确保各领域贡献严格加和回原始混合梯度。

两套实验均训练 1 个 epoch、关闭全局梯度裁剪与额外 KL/熵正则、使用恒定学习率 $10^{-6}$ 与投影阈值 $\epsilon=0$：医疗-通用设定基于 Megatron 与 Qwen3-4B-Instruct-2507（22,564 条混合提示，1,410 步，批大小 16 提示 × 4 回复，AdamW $\beta=(0.9,0.98)$，权重衰减 0.1）；公开三领域设定基于 verl 与 SmolLM3-3B MixSFT 及 RL-Math/RL-Code/RL-IF 三个冻结教师（86,931 条提示，679 步，批大小 128，AdamW $\beta=(0.9,0.999)$，权重衰减 0.01）。

## 实验关键数据

### 主实验
在医疗-通用能力整合（Qwen3-4B，取最后 3 个检查点均值）上，UP-MOPD 在 8 项指标均值上达到 60.03，在几乎完整保留医疗教师 HealthBench-Hard 能力（38.57 vs 39.06）的同时，将指令遵循 IFEval-loose 相比标准 M-OPD 提升 2.96 分、PubMedQA 提升 2.66 分。

| 方法 | HealthBench-Hard | MedMCQA | PubMedQA | MMLU-Med | GPQA | IFEval | AIME24 | AIME25 | 均值 |
|------|------|------|------|------|------|------|------|------|------|
| Qwen3-4B 通用教师 | 6.38 | 57.26 | 76.60 | 78.32 | 42.42 | 86.88 | 54.00 | 43.33 | 55.65 |
| 医疗教师 | 39.06 | 59.07 | 70.00 | 80.09 | 57.68 | 73.38 | 47.33 | 42.00 | 58.58 |
| M-OPD | 38.73 | 59.77 | 71.67 | 79.54 | 47.81 | 77.94 | **53.78** | 43.78 | 59.13 |
| GP-MOPD | **38.79** | **59.80** | 73.00 | **79.85** | 48.28 | 78.93 | 52.89 | 40.44 | 59.00 |
| **UP-MOPD（本文）** | 38.57 | 59.37 | **74.33** | 79.54 | **48.38** | **80.90** | 53.33 | **45.78** | **60.03** |

在公开三领域基准（SmolLM3-3B，Open-MOPD 评测协议，含数学/代码/指令遵循共 6 项任务）上，UP-MOPD 取得最高总均值 32.67，超出 Open-MOPD 1.82 分、超出 GP-MOPD 1.04 分，同时在 LiveCodeBench v5（25.15）与代码均值（23.15）上领先，并在 IFEval（76.28）上追平指令遵循专家教师。

| 方法 | AIME24 | AIME25 | Math Avg. | LCB5 | LCB6 | Code Avg. | IFEval | IFBench | IF Avg. | Total |
|------|------|------|------|------|------|------|------|------|------|------|
| MixSFT（初始学生） | 13.33 | 17.78 | 15.56 | 15.57 | 17.71 | 16.64 | 69.44 | 16.00 | 42.72 | 24.97 |
| ParamMerge-TA* | 21.93 | 22.76 | 22.34 | 21.74 | 23.14 | 22.44 | 71.53 | 21.67 | 46.60 | 30.46 |
| Naive M-OPD* | 20.92 | 21.60 | 21.26 | 17.53 | 20.99 | 19.26 | 68.61 | 18.67 | 43.64 | 28.05 |
| RouteOPD*（3独立学生） | 22.34 | 23.96 | 23.15 | 22.28 | 21.14 | 21.71 | 75.60 | **24.00** | **49.80** | 31.55 |
| Open-MOPD | 21.11 | 23.33 | 22.22 | 22.16 | 20.00 | 21.08 | 74.49 | **24.00** | 49.25 | 30.85 |
| GP-MOPD | 22.22 | **26.67** | 24.45 | 22.16 | **21.71** | 21.94 | 75.35 | 21.67 | 48.51 | 31.63 |
| **UP-MOPD（本文）** | **26.67** | 24.44 | **25.56** | **25.15** | 21.14 | **23.15** | **76.28** | 22.33 | 49.31 | **32.67** |

（注：带 `*` 行引自 Gao et al., 2026；RL-Math/RL-Code/RL-IF 单领域教师总均值分别为 29.97 / 26.89 / 27.58。）

### 消融实验
在医疗-通用设定下系统对比不同干预位置与冲突处理方式（评测协议同表 1）：

| 配置 | HealthBench-Hard | PubMedQA | GPQA | IFEval | AIME25 | 8 项均值 | 说明 |
|------|------|------|------|------|------|------|------|
| M-OPD | 38.73 | 71.67 | 47.81 | 77.94 | 43.78 | 59.13 | 无投影、无裁剪基线 |
| M-OPD + Grad. Clip | 38.31 | 73.47 | 48.35 | 73.20 | **45.78** | 59.04 | 全局梯度裁剪，IFEval 大跌 4.74 分 |
| Reweighting w/ rejection | **39.11** | 73.27 | 45.25 | 76.77 | 44.89 | 59.02 | 搜索混合权重并拒绝无解更新 |
| Reweighting w/o rejection | 38.16 | 72.87 | 47.44 | 78.99 | 45.11 | 59.56 | 无解时取最小归一化违约混合权重 |
| Update Rejection | 38.68 | 73.87 | 45.99 | 80.77 | 44.67 | 59.15 | 违约时直接丢弃参数更新但保留状态 |
| GP-MOPD | 38.79 | 73.00 | 48.28 | 78.93 | 40.44 | 59.00 | 在进入 AdamW 前做联合梯度投影 |
| **UP-MOPD（完整方法）** | 38.57 | **74.33** | **48.38** | **80.90** | **45.78** | **60.03** | 提交侧最小欧氏投影，综合最优 |

### 关键发现
- **梯度判定与更新判定存在显著分歧**：在主训练 1,391 个双领域训练步中，基于混合梯度方向 $-g_0$ 与基于 AdamW 候选位移 $\Delta\theta_0$ 的一阶约束检查在 **9.99%** 的步骤上结论相反——其中 **1.65%** 的步骤通过了梯度检查但实际更新违约，**8.34%** 的步骤梯度显示冲突但经优化器处理后实际可行，直接解释了为何 GP-MOPD（59.00）不及 UP-MOPD（60.03）。
- **投影比直接拒绝保留了绝大部分有效进展**：对 Update Rejection 取消的 645 步候选更新做离线投影分析，全部 645 步均存在非零可行解；相对修正幅度中位数仅为 **1.77%**（95 分位 3.25%），却保留了高达 **96.26%**（范围 89.35%–100.14%）的预测医疗损失下降量，因而 UP-MOPD 均值比 Update Rejection 高出 0.88 分。
- **收益核心来自对原有指令遵循能力的保持**：在 IFEval 初始学生通过的 470/541 条样本中，M-OPD 后期平均遗忘 69.3 条（保留 400.7 条），而 UP-MOPD 仅遗忘 50.3 条（保留 419.7 条），且在多约束提示与排除类（+14.29）、语法（+6.94）、模板（+4.29）约束上优势最明显。
- **计算开销可控但非零**：在 8 张 H200 GPU 上，UP-MOPD 的单步记录耗时为 94.76±10.08 s，约为标准 M-OPD（66.55±6.58 s）的 **1.42 倍**（Actor 训练时间从 11.57 s 增至 39.69 s），与 GP-MOPD（92.94 s）和 Update Rejection（92.58 s）基本持平，主要额外开销来自各领域梯度回放。

## 亮点与洞察
- **精准定位优化器带来的「梯度-更新鸿沟」**：论文没有继续堆砌新的多任务梯度启发式，而是用极简的二维正对角缩放反例和真实轨迹的 9.99% 分歧率，证明在 AdamW 时代约束梯度不等于约束更新，把问题切入点精准推进到参数提交侧。
- **对偶降维与工程闭环兼顾**：把十亿参数空间里的凸锥投影压缩成 $D_t \times D_t$ 的微型对偶 QP，通信只需 $O(D_t^2)$ 标量，并认真处理了 FP32/FP64 舍入反弹的二轮自适应裕度修复与零位移兜底，是少见的同时做到理论干净、分布式友好、数值稳健的优化组件。
- **可迁移到任意共享优化器的多目标后训练**：只要目标函数可按任务或领域分解（例如多目标 RLHF/GRPO 对齐、持续微调防遗忘、多模态联合后训练），都可以直接复用这种「保留原混合梯度状态 + 提交前做低维对偶更新投影」的范式。

## 局限与展望
- **多领域扩展成本**：当前实验仅覆盖 2 个与 3 个教师；每增加一个活跃领域就需要一次额外的同批次梯度回放，当教师数量扩大到十余个时，计算开销以及多个半空间交集过紧导致的步长萎缩（甚至频繁触发零位移）仍有待研究。
- **仅保证当前批次的一阶局部非增**：约束基于当前逻辑批次的一阶泰勒近似，在有限步长下存在二阶平滑余项，且无法从理论上保证跨批次的长期防遗忘；实验中在多指标 Benjamini-Hochberg 校正后，单检查点上的成对差异也未达到统计显著性（如中间检查点 IFEval +3.14 分校正后 $p=0.1454$），需要更大规模或多随机种子验证稳健性。
- **改进方向**：未来可探索按步采样或低秩/分层近似来降低多教师梯度回放成本，或将欧氏度量替换为结合优化器二阶曲率的加权度量 $M$（附录 C.4 已给出形式化扩展），以进一步贴合自适应优化器的几何结构。

## 相关工作与启发
- **vs PCGrad / MGDA / CAGrad**：经典多任务梯度手术方法在进入优化器前修改梯度，在 SGD 下有效但无法防住 AdamW 动量与自适应缩放重新引入的领域冲突；UP-MOPD 将联合投影后移到优化器输出端，并在相同设定下通过 GP-MOPD 对照验证了提交侧投影的实证优势。
- **vs Open-MOPD / MiMo-V2-Flash**：现有 M-OPD 工作侧重于平衡不同领域的有效优化预算、词元级监督或特权上下文构造；UP-MOPD 与它们正交，作用于预算与监督固定之后的共享参数更新阶段，在 Open-MOPD 公开协议上直接叠加即可再提 1.82 分。
- **vs GEM / A-GEM**：持续学习方法通过维护历史回放缓冲区构建参考梯度半空间来防止遗忘；UP-MOPD 无需额外缓冲区，而是直接利用当前多领域批次的瞬时梯度构建联合可行锥，实现零额外数据存储的实时干扰抑制。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 敏锐抓住 AdamW 下「梯度可行≠更新可行」的盲区并提出提交侧联合投影，切入点干净有力。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖医疗-通用与公开三领域两套模型/框架及详尽消融、轨迹与统计检验，仅受限于单次运行与 2–3 教师规模。
- 写作质量: ⭐⭐⭐⭐⭐ 理论反例、对偶推导、分布式与有限精度实现细节及局限坦诚度俱佳，结构清晰易读。
- 价值: ⭐⭐⭐⭐☆ 方法与现有 M-OPD 管线正交、工程可落地性强，对多领域后训练能力整合具有直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation](from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio.md)
- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[ICLR 2027\] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)
- [\[ECCV 2024\] UNIC: Universal Classification Models via Multi-teacher Distillation](../../ECCV2024/model_compression/unic_universal_classification_models_via_multi-teacher_distillation.md)
- [\[CVPR 2026\] SigLino: Efficient Multi-Teacher Distillation for Agglomerative Vision Foundation Models](../../CVPR2026/model_compression/siglino_efficient_multi-teacher_distillation_for_agglomerative_vision_foundation.md)

</div>

<!-- RELATED:END -->
