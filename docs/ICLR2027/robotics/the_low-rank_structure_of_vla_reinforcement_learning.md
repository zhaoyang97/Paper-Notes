---
title: >-
  [论文解读] The Low-Rank Structure of VLA Reinforcement Learning
description: >-
  [ICLR 2027][机器人][视觉-语言-动作模型 (VLA)] 本文首次从参数空间揭示了流匹配 VLA 模型（如 $\pi_{0.5}$、GR00T N1.5/N1.6）在强化学习后训练中的低秩结构：由于在线 RL 仅在离散去噪时间步上更新，参数变化高度集中在动作专家的「时间步模块（Timestep Modules）」且呈极低秩（$r_{95}\approx 6\text{--}30$），其中平移向量（shift vector）主导了新方向的学习，可用于高达 99.6% ROC-AUC 的任务成败探测，并在测试时免训练引导 RL 策略再提升 2.0%–4.0%。
tags:
  - "ICLR 2027"
  - "机器人"
  - "视觉-语言-动作模型 (VLA)"
  - "强化学习后训练"
  - "低秩参数更新"
  - "时间步模块 (Timestep Modules)"
  - "表征引导 (Steering)"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/the_low-rank_structure_of_vla_reinforcement_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/the_low-rank_structure_of_vla_reinforcement_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Low-Rank Structure of VLA Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2609.34599](https://arxiv.org/abs/2609.34599)  
**OpenReview**: [https://openreview.net/forum?id=xmJrldZD2r](https://openreview.net/forum?id=xmJrldZD2r)  
**领域**: 机器人  
**关键词**: 视觉-语言-动作模型 (VLA), 强化学习后训练, 低秩参数更新, 时间步模块 (Timestep Modules), 表征引导 (Steering)  
**网页版**: [https://papernotes.org/ICLR2027/robotics/the_low-rank_structure_of_vla_reinforcement_learning/](https://papernotes.org/ICLR2027/robotics/the_low-rank_structure_of_vla_reinforcement_learning/)  

## 一句话总结
本文首次从参数空间揭示了流匹配 VLA 模型（如 $\pi_{0.5}$、GR00T N1.5/N1.6）在强化学习后训练中的低秩结构：由于在线 RL 仅在离散去噪时间步上更新，参数变化高度集中在动作专家的「时间步模块（Timestep Modules）」且呈极低秩（$r_{95}\approx 6\text{--}30$），其中平移向量（shift vector）主导了新方向的学习，可用于高达 99.6% ROC-AUC 的任务成败探测，并在测试时免训练引导 RL 策略再提升 2.0%–4.0%。

## 研究背景与动机
视觉-语言-动作模型（VLA）通常先在大规模图文与动作数据上预训练，再通过行为克隆（BC）或强化学习（RL）做任务特定的后训练。随着真实机器人示教采集成本高企，在仿真环境中用在线 RL（如 PPO / Flow-SDE）微调流匹配动作专家（$\pi_{0.5}$、GR00T N1.5/N1.6、SmolVLA 等）已成为主流方案。在大语言模型（LLM）领域，已有大量研究从参数空间刻画了 RL 后训练诱导出的稀疏或低秩更新结构，从而指导了 LoRA 等参数高效微调策略；但在结构迥异、依赖多步流匹配去噪的现代 VLA 上，RL 究竟改写了哪些参数、学习信号以何种几何形式编码在参数空间里，此前几乎是黑盒。

这一认知空白带来了直接的工程与理论错配。例如主流 VLA-RL 框架（如 RLinf）的默认 LoRA 配置直接沿用 LLM 习惯，只覆盖注意力与前馈网络投影层，完全忽略了动作专家里负责把标量去噪时间步 $\tau$ 映射为隐藏状态调制向量的「时间步模块（Time MLP 与 AdaRMS / AdaLayerNorm）」。更反直觉的是，时间步模块的输出完全不依赖图像观测、语言指令或当前任务进度，按常理似乎只承担辅助的时间编码职责，而非承载任务策略改进的主力。

本文跳出端到端指标评估，从参数更新密度、有效秩、因果模块替换、奇异方向分析到表征探测与测试时引导，对多家族流匹配 VLA 进行了系统剖析。**核心 idea：在线 RL 仅在少量离散去噪时间步上采样与更新，迫使时间步模块（尤其是 AdaRMS 的平移向量）在极低秩子空间内吸收了大部分 RL 性能增益，这一几何结构不仅解释了为何针对时间步模块的 LoRA 更高效，还提供了可直接用于成败探测与测试时自适应引导的因果控制方向。**

## 方法详解

### 整体框架
本文构建了一套自底向上的「参数空间诊断 → 机制归因 → 表征利用」分析与干预流程，覆盖 $\pi_{0.5}$、GR00T N1.5/N1.6 与 SmolVLA 在 LIBERO、ManiSkill、MetaWorld 和 CALVIN 上的 BC 与 RL 检查点。整体链路从比较权重差 $\Delta W = W_{\mathrm{trained}} - W_{\mathrm{reference}}$ 的更新密度与有效秩出发，定位到时间步模块的异常低秩集中现象；随后通过模块替换与低秩奇异方向截断验证因果贡献；再对 AdaRMS 权重做 SVD 并解耦缩放（scale）、平移（shift）、门控（gate）三类输出，阐明离散时间步训练的成因与平移向量的主导地位；最后将 RL 诱导的平移更新 $\Delta b = b_{\mathrm{RL}} - b_{\mathrm{base}}$ 作为探针与引导方向，落地到靶向 LoRA、任务成败预测及测试时自适应引导。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["流匹配 VLA 检查点<br/>(Base / BC / RL)"] --> B["参数更新定位与因果归因<br/>更新密度、r95 有效秩、模块替换与 SVD 截断"]
    B --> C["离散时间步特化分析<br/>SVD 输入奇异方向与时间步响应对比"]
    C --> D["调制输出解耦与平移向量探测<br/>Scale/Shift/Gate 方向变化 + 线性探针与任务几何"]
    D --> E["靶向微调与测试时自适应引导<br/>Timestep-LoRA 与基于 Δb 的推理期干预"]
```

### 关键设计

**1. 参数更新定位与因果归因：识别时间步模块的低秩集中效应**

现有 VLA-RL 研究大多把动作专家视作整体优化，未能区分注意力/MLP 层与时间步调制层在 RL 下的行为差异。本文对每个权重矩阵的更新 $\Delta W = W_{\mathrm{trained}} - W_{\mathrm{reference}}$ 同时度量两项指标：以 $|\Delta W_{ij}| > 10^{-5}$ 定义的**更新密度**，以及解释 95% 更新能量（平方 Frobenius 范数）所需的最少奇异值个数，即**有效更新秩**：

$$r_{95}(\Delta W) = \min\left\{r : \frac{\sum_{i=1}^{r}\sigma_i^2}{\sum_i \sigma_i^2} \ge 0.95\right\}$$

在 $\pi_{0.5}$ 上，时间步模块仅占动作专家参数的 27.58%（其中 AdaRMS 占 98.23%），但其更新密度高达 70%–95%，而注意力和 MLP 均低于 5%；更重要的是，RL 下时间步模块的有效秩骤降至 6–30（GR00T 仅 3–4、SmolVLA 时间输入块仅 7–8），比 BC（250–650）低一个数量级，而注意力和 MLP 在 RL 下依然保持高秩。值得注意的是，RL 训练的图像/视频 DiT 模型（FLUX、SeFi-Image、Wan2.2）90%–99% 的更新能量仍落在注意力和 MLP，时间步模块需要 29%–80% 的可用秩，说明该低秩结构是 VLA 动作策略特有的现象。

为了验证这种不依赖图像与文本的极简更新是否真的承载了 RL 收益，作者设计了双向模块替换与奇异方向截断实验：从 RL 检查点出发，分别仅保留 RL 训练的时间步模块（`Timestep Modules only`）或仅保留其余模块（`MLP+Attn only`），并进一步对时间步模块的 $\Delta W$ 做 SVD，仅保留前 4 个奇异方向重构权重或反向剔除前 4 个方向。结果证明，时间步模块及其前 4 个主奇异方向以不到三成的参数量保留了绝大部分 RL 增益。

**2. 离散时间步特化分析：揭示低秩结构源自在线 RL 的离散去噪调度**

为何 BC 与 RL 在同一套时间步模块上呈现出相差一个数量级的有效秩？作者对比了两种训练范式的时间步采样机制：标准流匹配 BC 在连续区间 $\tau \sim \mathcal{U}(0,1)$（或连续 Beta 分布）上均匀训练动作专家，而基于 PPO 的在线 RL 只对策略 rollout 实际生成的轨迹计算梯度，因此动作专家只会在推理所用的 $K$ 个固定离散去噪时间步（例如 3 步 $\tau \in \{0, \frac{1}{3}, \frac{2}{3}\}$ 或 5 步）上接受监督。

为验证这一假设，作者提取每个 AdaRMS 更新矩阵 $\Delta W_\ell$ 的前三个输入右奇异向量 $v_i$，计算它们与不同 $\tau$ 对应的条件向量 $c_\tau = \mathrm{TimeMLP}(\phi(\tau))$ 之间的归一化绝对余弦相似度，并额外引入「离散时间步 BC」作为对照实验。实验清晰显示：标准 BC 的奇异方向响应在 $[0,1]$ 上平滑分布，而 RL 与离散时间步 BC 都在训练用到的离散去噪时刻出现尖锐峰值，且离散时间步 BC 同样呈现出低秩更新。这意味着 AdaRMS 更新只需针对少数几个离散时间点生效，自然坍缩到极低秩子空间。

**3. 调制输出解耦与平移向量探测：定位承载任务结果与任务关系的几何方向**

在 $\pi_{0.5}$ 中，AdaRMS 将时间步条件向量 $c_\tau$ 线性映射为缩放 $s_\ell$、平移 $b_\ell$ 与门控 $g_\ell$ 三个向量，按 $z_\ell = (1+s_\ell)\odot \mathrm{RMS}(h_\ell) + b_\ell$ 和 $h'_\ell = h_\ell + g_\ell \odot F_\ell(z_\ell)$ 调制隐藏状态。为了查清三者谁在吸收 RL 信息，作者逐时间步计算每个输出的基线值与 RL 变化量（$\text{RL} - \text{base}$）之间的绝对余弦相似度：缩放与门控的更新高度贴合基线方向（主要是幅度重标定），唯有平移向量 $b_\ell$ 显著偏离原方向、引入了全新的表示维度。

沿着这一线索，作者将每个「子层-时间步」对的平移更新 $\Delta b = b_{\mathrm{RL}} - b_{\mathrm{base}}$ 视为表征空间中的探测方向：在 rollout 过程中将各子层输入隐藏状态投影到 $\Delta b$ 上并在整个回合内取平均，用所有子层-时间步的投影均值组成特征向量，训练 $\ell_2$ 正则化逻辑回归探针预测回合最终成败（按任务 70:30 划分训练/测试集）。不仅如此，作者还在 LIBERO-Spatial 的 10 个子任务上分别训练单任务 RL 策略，对比任务间的平移向量绝对余弦相似度与跨任务迁移增益的 Spearman 相关性，证明平移更新的几何结构直接编码了任务间的迁移关系。

**4. 靶向微调与测试时自适应引导：把参数洞察转化为训练与推理收益**

基于前述发现，作者给出了两条轻量级实用路径。在训练端，针对 RLinf 默认 LoRA 列表漏掉 Time MLP 和 AdaRMS 投影层的缺陷，直接将 rank=32 的 LoRA 仅挂载在时间步模块上（`Time MLP + AdaRMS`），相比传统 `Attn + FFN` 配置收敛更快且最终成功率更高。

在推理端，作者提出了免额外 RL 训练的自适应表征引导（Adaptive Steering）：选取训练集上探针 F1 最高的单个「子层-时间步」对及其平移更新方向 $\Delta b$；在测试 rollout 时实时监测隐藏状态在 $\Delta b$ 上的投影，仅当投影偏离成功回合均值时才施加干预，并将其沿 $\Delta b$ 方向移动至刚好达到成功均值的最小偏移量。这种按需触发的最小干预避免了全局固定系数过度扰动正常轨迹，在已收敛的 RL 策略上依然能稳定提点。

### 损失函数 / 训练策略
- **基础 RL 与探索机制**：采用 $\pi_{\texttt{RL}}$ 范式下的 PPO 配合 Flow-SDE 探索，折扣因子 $\gamma=0.99$，GAE $\lambda=0.95$，裁剪阈值 $\varepsilon=0.2$；Actor 学习率 $5\times 10^{-6}$，Critic 学习率 $1\times 10^{-4}$。
- **自研与公开检查点设置**：$\pi_{0.5}$ 在 LIBERO-Spatial/Object/Goal 上采用 5 步去噪、全局 batch size 2048、64 并行环境训练 120–150 步；GR00T N1.5/N1.6 采用 4 步去噪；ManiSkill、MetaWorld、CALVIN 使用 RLinf 公开的 Flow-SDE PPO 检查点，SmolVLA 使用社区 GRPO 检查点。
- **探针超参**：$\ell_2$ 正则化系数在 $\{10^{-4}, 3\times 10^{-4}, \dots, 100\}$ 范围内通过训练集交叉验证选取；所有实验运行在 4 张 NVIDIA H100 80GB GPU 上。

## 实验关键数据

### 主实验

表 1（模块替换，成功率 %）：尽管时间步模块仅占动作专家 14.83%–27.58% 的参数，单独保留其 RL 更新在所有模型与基准上均显著优于保留其余全部注意力与 MLP 参数；在 $\pi_{0.5}$ 上几乎追平完整 RL（平均仅差 5.4%，在 MetaWorld 上甚至反超 0.4%）。

| 条件 | $\pi_{0.5}$ LIBERO | $\pi_{0.5}$ ManiSkill | $\pi_{0.5}$ MetaWorld | $\pi_{0.5}$ CALVIN | GR00T N1.5 LIBERO | GR00T N1.6 LIBERO-Spatial | 平均 |
|------|--------------------|-----------------------|-----------------------|--------------------|-------------------|---------------------------|------|
| Base | 87.7 | 42.2 | 42.8 | 61.8 | 54.4 | 75.6 | 60.8 |
| Full RL | 96.5 | 89.1 | 69.2 | 87.7 | 90.3 | 85.0 | 86.3 |
| **Timestep Modules only** | **95.1** (-1.4) | **87.5** (-1.6) | **69.6** (+0.4) | **87.0** (-0.7) | **61.3** (-29.0) | **84.8** (-0.2) | **80.9** (-5.4) |
| MLP+Attn only | 90.5 (-6.0) | 49.4 (-39.7) | 54.6 (-14.6) | 62.7 (-25.0) | 57.9 (-32.4) | 84.6 (-0.4) | 66.6 (-19.7) |
| 时间步模块参数占比 | 27.58% | 27.58% | 27.58% | 27.58% | 14.83% | 16.50% | — |

表 2（$\pi_{0.5}$ 平移向量线性探测与测试时自适应引导）：在 30% 留出任务测试集上，基于 $\Delta b$ 的线性探针在 Base 与 RL 策略上均能高精度预测成败（ROC-AUC 最高 99.6%）；沿最优单位置 $\Delta b$ 做自适应引导可在已训练好的 RL 策略上全线再涨 2.0%–4.0%。

| 基准 | 探针 Base (F1 / AUC) | 探针 RL (F1 / AUC) | 引导前 RL (%) | 随机方向引导 (%) | **自适应 Shift 引导 (%)** |
|------|----------------------|--------------------|---------------|------------------|---------------------------|
| LIBERO-Spatial | 97.1 / 99.6 | 96.3 / 96.6 | 86.7 | 87.2 ± 0.3 | **90.0 (+3.3)** |
| LIBERO-Object | 98.2 / 98.6 | 97.3 / 97.4 | 94.7 | 94.7 ± 0.0 | **96.7 (+2.0)** |
| LIBERO-Goal | 77.5 / 98.9 | 74.9 / 68.0 | 90.7 | 90.7 ± 0.0 | **94.7 (+4.0)** |
| ManiSkill | 95.8 / 99.6 | 98.3 / 98.3 | 90.0 | 88.4 ± 3.4 | **92.0 (+2.0)** |
| MetaWorld | 58.3 / 74.2 | 81.1 / 90.1 | 66.7 | 64.1 ± 1.8 | **68.7 (+2.0)** |

### 消融实验

表 3（$\pi_{0.5}$ 时间步模块 SVD 前 4 奇异方向截断，成功率 %）：仅保留时间步模块更新的前 4 个奇异方向即可维持绝大多数 RL 增益（ManiSkill 上甚至达到 88.4%），一旦剔除这 4 个方向，六个基准中有五个直接跌破未经过 RL 的 Base 基线。

| 配置 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | ManiSkill | MetaWorld | CALVIN |
|------|----------------|---------------|-------------|-----------|-----------|--------|
| Base | 85.0 | 95.4 | 82.8 | 42.2 | 42.8 | 61.8 |
| Timestep Modules only | 94.8 | 99.0 | 91.4 | 87.5 | 69.6 | 87.0 |
| **w/ Top-4 Singular Directions Only** | **90.4** | **96.6** | **89.4** | **88.4** | **66.6** | **86.7** |
| w/o Top-4 Singular Directions | 79.6 | 51.8 | 78.4 | 53.8 | 22.6 | 48.7 |

表 4（LIBERO-Spatial 靶向 LoRA 对比，rank=32，成功率 %）：相比默认忽略时间步模块的 `Attn + FFN`，仅微调 `Time MLP + AdaRMS` 不仅在前期快速拉升（第 20 步领先 6.6%），峰值与终点表现也全面胜出。

| LoRA 目标模块 | Step 0 | Step 20 | Step 40 | Step 60 | Step 80 | Step 100 |
|---------------|--------|---------|---------|---------|---------|----------|
| **Time MLP + AdaRMS** | 85.0 | **90.0** | **91.8** | 90.8 | **94.2** | **93.0** |
| Attn + FFN（默认基线） | 85.0 | 83.4 | 89.4 | **91.6** | 92.0 | 91.4 |

### 关键发现
- **极低秩主方向承载因果增益**：即使把能量阈值提高到 99%，$\pi_{0.5}$ 的 AdaRMS 更新在 RL 下仍只需 8.2%–9.3% 的可用秩（BC 需 35.3%–46.0%）；在 $\pi_{0.5}$ 上仅靠前 4 个奇异方向即可保住主要性能，剔除后五个基准跌破 Base，说明增益高度集中在极低维子空间。
- **单位置平移方向即具强可分性且提前预警**：仅用单个「子层-时间步」的 $\Delta b$ 方向做线性探测，在 LIBERO-Spatial/Object 和 ManiSkill 的 Base 策略上即可达到 96.9%–99.0% ROC-AUC；且轨迹级探针曲线显示，成功与失败回合的信号在执行早期就开始分离，无需等到回合结束。
- **跨任务几何与迁移对齐**：在 LIBERO-Spatial 的 10 个子任务上，单任务 RL 平移向量的两两绝对余弦相似度与跨任务迁移增益相似度呈显著正相关（平均 Spearman $\rho=0.504$，最高达 $0.794$）。
- **架构与任务差异**：在 GR00T N1.5 LIBERO 上，单靠时间步模块（61.3%）与完整 RL（90.3%）仍有 29.0% 差距（尽管仍优于 `MLP+Attn only` 的 57.9%），表明当策略需要更大幅度跨组件协同时，仅靠时间步调制不足以覆盖全部提升；而对 Base 策略施加全局缩放系数 $\alpha$ 引导 $\Delta b$ 可恢复 46.1%–89.5% 的 RL 增益（随 $\alpha$ 过大而回落）。

## 亮点与洞察
- **反直觉的参数定位发现**：证明了完全不看图像和指令的「时间步模块」竟然吸收了流匹配 VLA 强化学习的大部分增益，并精准揪出 RLinf 等主流框架默认 LoRA 漏配 Time MLP/AdaRMS 的工程盲区，给出了立即可用的降本增效方案。
- **直击本质的机制归因**：没有停留在「RL 更新低秩」的表象，而是通过「连续 BC vs. 离散 BC vs. 在线 RL」的对照实验与 SVD 输入方向可视化，将低秩现象精确归因于在线 RL 仅在固定离散去噪步数上反向传播的动力学特性，并与图像/视频 DiT 形成鲜明对照。
- **从参数空间到表征空间的闭环利用**：发现 AdaRMS 三输出中只有平移向量在创造新方向后，直接把权重差 $\Delta b$ 转化为零样本几何探针和免训练自适应引导向量，不仅能早停预警失败，还能在已收敛 RL 策略上再榨出 2%–4% 的成功率，思路可自然迁移到多任务策略组合与残差 RL 设计。

## 局限与展望
- **全仿真与单一 RL 算法覆盖**：主要实验集中在 LIBERO、ManiSkill、MetaWorld、CALVIN 等仿真操作基准，且主力检查点基于 PPO + Flow-SDE（仅 SmolVLA 涉及 GRPO），在真机物理交互、长程灵巧操作以及其他离线/异策略 RL 算法上的普适性尚待验证。
- **部分架构上时间步模块占比不足**：在 GR00T N1.5 的 LIBERO 套件上，仅保留时间步模块距离完整 RL 仍有 29.0% 的差距（附录也指出公开检查点存在低精度训练噪声），且像 SmolVLA 这类无 AdaNorm、时间步输入块仅占 0.52% 的架构尚未做模块替换与引导验证。
- **离散时间步 BC 与多任务组合的后续空间**：作者指出离散时间步 BC 本身也能诱导出类似的低秩结构，未来值得系统比较离散与连续时间步 BC 在数据效率和稳定性上的优劣，以及探索直接对不同任务的平移向量 $\Delta b$ 做线性加权以实现免训练的多任务技能组合。

## 相关工作与启发
- **vs LLM 参数空间 RL 研究（Mukherjee et al., 2025; Cai et al., 2026; LoRA without regret）**：LLM 领域发现 RL 更新在全网呈现稀疏或低秩特征并指导了 LoRA；本文首次把这一视角迁移到流匹配 VLA，揭示了与 LLM 截然不同的机制——低秩并非均匀分布于注意力/MLP，而是由离散去噪调度驱动并高度坍缩在时间步调制层。
- **vs 流匹配 VLA 在线 RL（$\pi_{\texttt{RL}}$、SimpleVLA-RL、RLinf-VLA）**：前者关注如何用 Flow-SDE 等方法稳定高效地跑通在线 RL 训练；本文则是对这些训练产物的机制解构，指出默认 LoRA 配置遗漏了最关键的 Time MLP 和 AdaRMS，并提供了可叠加在任何已训练 RL 策略之上的测试时引导方法。
- **vs VLA 表征探测与残差 RL（SAFE、Residual RL、RL Token）**：既有工作通过外挂分类器做失败检测，或冻结 VLA 训练轻量残差模块来适配新任务；本文发现无需复杂外部网络，直接沿 RL 平移更新方向 $\Delta b$ 投影即可实现高达 99.6% ROC-AUC 的成败预测，同时也从参数空间解释了为何极轻量的残差调制就足以逼近全参 RL。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从参数空间揭示流匹配 VLA 强化学习的低秩时间步模块结构及其离散去噪成因，视角极其敏锐且结论反直觉。
- 实验充分度: ⭐⭐⭐⭐☆ 横跨四大 VLA 家族、四大操作基准以及图像/视频 DiT 对照，因果替换、SVD 截断、探测、靶向 LoRA 与引导闭环扎实，唯真机实验与无 AdaNorm 架构的因果验证略欠。
- 写作质量: ⭐⭐⭐⭐⭐ 问题链条环环相扣（在哪里更新 → 是否有因果 → 为何低秩 → 编了什么 → 如何利用），逻辑清晰克制、图表信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 对 VLA 高效后训练（修正 LoRA 目标层）、在线失败预警、测试时免训练提点以及残差 RL 理论解释均具直接指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning](../../ICLR2026/robotics/simplevla-rl_scaling_vla_training_via_reinforcement_learning.md)
- [\[ICLR 2027\] P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning](p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi.md)
- [\[ICLR 2027\] FastOPD: On-Policy Distillation for Lightweight VLA Deployment](fastopd_on-policy_distillation_for_lightweight_vla_deployment.md)
- [\[ICML 2026\] Neural Low-Discrepancy Sequences](../../ICML2026/robotics/neural_low-discrepancy_sequences.md)
- [\[NeurIPS 2026\] VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models](../../NeurIPS2026/robotics/vla-replica_a_low-cost_reproducible_benchmark_for_real-world_evaluation_of_visio.md)

</div>

<!-- RELATED:END -->
