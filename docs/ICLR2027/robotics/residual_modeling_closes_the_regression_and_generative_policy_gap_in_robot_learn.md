---
title: >-
  [论文解读] Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning
description: >-
  [ICLR 2027][机器人][机器人策略学习] 本文从统计残差建模视角揭示了机器人模仿学习中 MSE 直接回归策略落后于扩散/流匹配生成式策略的根因——演示数据的动作残差具有输入依赖的尺度变化和重尾分布，并提出单次前向推理的异方差 Student-t 回归策略（HT-Policies），在多个仿真与真机基准上追平甚至超越生成式策略，同时实现最高 17.83 倍的整模型推理加速。
tags:
  - "ICLR 2027"
  - "机器人"
  - "机器人策略学习"
  - "模仿学习"
  - "异方差 Student-t 回归"
  - "残差建模"
  - "视觉-语言-动作模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/residual_modeling_closes_the_regression_and_generative_policy_gap_in_robot_learn/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/residual_modeling_closes_the_regression_and_generative_policy_gap_in_robot_learn/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Residual Modeling Closes the Regression and Generative Policy Gap in Robot Learning

**会议**: ICLR 2027  
**arXiv**: [2610.12231](https://arxiv.org/abs/2610.12231)  
**OpenReview**: [https://openreview.net/forum?id=fKq8qGzBwD](https://openreview.net/forum?id=fKq8qGzBwD)  
**论文**: [Project Page](https://projects.thelabone.org/regression-policy/)  
**领域**: 机器人  
**关键词**: 机器人策略学习, 模仿学习, 异方差 Student-t 回归, 残差建模, 视觉-语言-动作模型  
**网页版**: [https://papernotes.org/ICLR2027/robotics/residual_modeling_closes_the_regression_and_generative_policy_gap_in_robot_learn/](https://papernotes.org/ICLR2027/robotics/residual_modeling_closes_the_regression_and_generative_policy_gap_in_robot_learn/)  

## 一句话总结
本文从统计残差建模视角揭示了机器人模仿学习中 MSE 直接回归策略落后于扩散/流匹配生成式策略的根因——演示数据的动作残差具有输入依赖的尺度变化和重尾分布，并提出单次前向推理的异方差 Student-t 回归策略（HT-Policies），在多个仿真与真机基准上追平甚至超越生成式策略，同时实现最高 17.83 倍的整模型推理加速。

## 研究背景与动机
在从演示中学习（Learning from Demonstration）的机器人操作任务中，扩散模型和流匹配模型（Flow-Policies，如 Diffusion Policy、$\pi_{0.5}$、GR00T N1.7）往往显著优于使用均方误差（MSE）训练的直接动作回归策略（MSE-Policies）。社区长期将这一性能差距归因于人类演示的多模态性：生成式策略可以拟合多个动作模式，而 MSE 回归会在不同模式间取平均，导致输出落在无效动作区域。然而，近期 Minimal Iterative Policy（MIP）以及本文在 VLA 与世界动作模型（WAM）上的验证都发现，将 Flow-Policy 多次采样得到的动作块直接取平均并不会损害任务成功率，这说明“避免模式平均”并非生成式策略占优的决定性原因。

作者转而从统计建模与优化动力学的角度重新审视这一差距。在 RoboCasa-GR1、Bridge、Fractal 和 RoboMimic Tool-Hang 等真实与仿真演示数据上，无论是 MSE-Policy 还是 Flow-Policy，其动作预测残差都呈现出远重于高斯分布的长尾特征。这些重尾一方面来自观测依赖的尺度变化（例如大范围接近目标与精细插孔阶段的误差量级截然不同），另一方面即便按观测自适应归一化后，残差尾部依然重于高斯分布。由于 MSE 隐含固定尺度的高斯残差假设，其对预测动作的梯度正比于残差大小，导致优化过程中极少数大残差样本占据了压倒性的梯度权重，从而压制了其余大多数常规状态的拟合。相比之下，流匹配网络在训练时以加噪演示动作作为条件输入，使低噪声时间步（$t>0.5$）下的速度场预测残差具备高斯尾部上界，从而在各残差分位区间内实现更均衡的梯度分配。

这一诊断直接引出了本文的切入点：既然生成式策略的核心优势来自更合理的残差建模与均衡梯度分配，而非多步迭代采样本身，那么只需将真实数据的残差结构显式写入直接回归的似然目标中，就能在单次前向传播下复现这一优化优势。**核心 idea：提出异方差 Student-t 动作回归策略（HT-Policies），通过联合预测动作块均值与输入依赖的残差尺度，并采用维度自适应自由度（$\nu = 4d$）的多元 Student-t 负对数似然损失，在无需迭代采样的前提下抑制大残差样本的梯度主导效应，同时支持对预训练流匹配 VLA/WAM 骨干的无缝单步微调。**

## 方法详解

### 整体框架
HT-Policies 面向机器人动作块（action chunk）监督学习，输入为当前多模态观测（RGB 图像、机器人本体状态及语言指令），在单次前向传播中直接输出长度为 $H$、有效维度为 $d=HD_a$ 的动作块预测，训练阶段同时预测一个输入依赖的标量残差尺度用于构造似然损失，推理阶段则完全跳过尺度分支与多步去噪采样。该方法既可直接用于 U-Net、Transformer 等从头训练策略，也可零结构改造成本地复用预训练流匹配策略（如 $\pi_{0.5}$、GR00T N1.7、Cosmos 3）的骨干权重。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["观测输入 o<br/>图像 + 本体状态 + 指令"] --> B["预训练流匹配骨干复用<br/>零动作与纯噪声端单步读取"]
    B --> C["输入依赖残差尺度预测<br/>并行输出动作块与正标量尺度"]
    C --> D["异方差 Student-t 似然损失<br/>维度自适应自由度均衡梯度"]
    D -->|反向传播更新策略| B
    C -->|推理阶段仅取动作均值| E["单次前向输出动作块"]
```

### 关键设计

**1. 预训练流匹配骨干复用：把多步速度场网络无损转化为单步动作回归器**

现代通用机器人基础模型（如 $\pi_{0.5}$、GR00T N1.7、Cosmos 3）大多基于流匹配目标预训练，若完全重新预训练回归模型成本过高。作者利用流匹配路径的解析性质实现了无缝迁移：对于线性插值路径 $x_\tau=(1-\tau)\epsilon+\tau a$ 与速度目标 $a-\epsilon$，在纯噪声端点 $\tau=0$ 处有 $x_0=\epsilon$，此时平方误差下的最优速度场满足 $v^*(x,0,o)=\mathbb{E}[a\mid o]-x$。

因此，只需将预训练流匹配网络的动作输入固定为零向量、时间步固定为纯噪声端点（正向路径取 $\tau=0$ 读出 $f_\theta(o)=v_\theta(0,0,o)$；反向路径 $x_t=(1-t)a+t\epsilon$ 取 $t=1$ 读出 $f_\theta(o)=-v_\theta(0,1,o)$），模型在微调伊始便天然输出条件均值动作。除替换训练目标并新增一个轻量尺度头外，其余架构与官方微调超参均可原样沿用；对于 Cosmos 3 这类联合视频-动作世界模型，视频分支仍保留流匹配监督，仅将动作分支切换为单步回归并在联合注意力下共享表征更新。

**2. 输入依赖残差尺度预测：显式刻画不同任务阶段的动作误差量级**

实证分析表明，机器人动作残差随动作幅度与任务进度剧烈变化，固定尺度假设会误把高不确定性阶段的正常波动当成异常大误差。为此，HT-Policies 在共享骨干的动作特征之后并联一个轻量尺度预测头，为每个观测及其对应动作块输出一个共享的正标量尺度 $\sigma_\theta(o)$（通过 `softplus` 激活保证正性，在 GR00T N1.7 上对有效监督通道求均值并加 $10^{-3}$ 下界）。

由于该尺度头是从头初始化的，为了避免微调初期因尺度失配引发梯度震荡，作者根据微调前在数据批上的初始动作残差 RMS 来校准尺度头最后一层的偏置项，使初始预测尺度与真实误差量级对齐。该尺度头仅参与训练期似然计算，推理部署时可直接跳过，不增加任何额外推理开销。

**3. 异方差 Student-t 似然损失：用维度自适应自由度同时抑制尺度变化与重尾梯度主导**

仅引入异方差高斯似然仍无法消除归一化后残存的重尾分布，大残差样本依旧会拉偏均值估计。HT-Policies 假设动作残差 $r = f_\theta(o) - a \in \mathbb{R}^d$ 服从零均值、尺度为 $\sigma_\theta(o)$、自由度为 $\nu$ 的多元 Student-t 分布，最小化如下负对数似然（省略常数项）：

$$\ell_{\mathrm{HT}}(o,a) = \frac{d}{2}\log\sigma_{\theta}^{2}(o) + \frac{\nu+d}{2}\log\!\left(1+\frac{\|r\|_{2}^{2}}{\nu\sigma_{\theta}^{2}(o)}\right)$$

该目标对预测动作 $f_\theta(o)$ 的梯度可分解为尺度缩放与重尾降权两项：

$$\nabla_{f_{\theta}(o)}\ell_{\mathrm{HT}} = \frac{r}{\sigma_{\theta}^{2}(o)}\,w\!\left(\frac{\|r\|_{2}^{2}}{\sigma_{\theta}^{2}(o)}\right), \qquad w(s)=\frac{\nu+d}{\nu+s}$$

其中 $1/\sigma_\theta^2(o)$ 按状态固有不确定性压低高方差状态的权重，而 $w(s)$ 在固定尺度下随归一化残差平方 $s$ 增大而单调衰减，从而限制极端异常样本的梯度影响。为了使重尾降权强度在不同动作块维度 $d$（从 56 维到 350 维不等）下保持一致，作者将自由度重参数化为 $\nu = cd$，从而使权重 $w(s)=(c+1)/(c+s/d)$ 仅依赖于逐维平均归一化平方误差 $s/d$。跨数据集消融验证 $c=4$（即 $\nu=4d$）是一个稳健的通用默认值；当 $c\to\infty$ 时该目标退化为异方差高斯回归。

### 损失函数 / 训练策略
整体优化采用端到端联合训练，直接最小化逐样本的 $\ell_{\mathrm{HT}}(o,a)$，由均值分支与尺度分支共同向共享骨干回传梯度。对于预训练 VLA/WAM 微调，完全沿用原版 Flow-Policy 的优化器、学习率调度与数据增强配方（如 $\pi_{0.5}$ 在 LIBERO 上使用 AdamW、global batch 32、30k 步、BF16；GR00T N1.7 冻结 2B VLM 骨干仅微调动作头，在 RoboCasa-GR1 上训练 60k 步、Bridge/Fractal 上训练 20k 步；Cosmos 3 在 LIBERO-10 上保留视频流匹配损失并训练 2k 步），唯一额外调整的超参仅在 Fractal 上将尺度头学习率设为 $1.5\times 10^{-4}$（其余参数 $10^{-4}$）。

## 实验关键数据

### 主实验
作者在四套仿真基准（RoboMimic、RoboCasa-GR1、LIBERO、SIMPLER）和三项真实 PiperX 机械臂操作任务（Push-T、Insert-T、Peel-Note）上系统验证了从头训练与预训练微调两种范式。

表 1 展示了从头训练的对比结果（RoboMimic 报告 9 任务 × 3 种子在状态与图像观测下等权平均的 `best/last10` 成功率；RoboCasa-GR1 为冻结 VLM 特征上随机初始化 GR00T N1.7 动作头的成功率）：

| 基准 | 骨干网络 | Diffusion / Flow (%) | MSE (%) | HT (本文, %) | 相对 MSE 提升 |
|------|----------|----------------------|---------|--------------|--------------|
| RoboMimic | U-Net | 93.8 / 84.7 | 81.7 / 72.3 | **95.3 / 85.6** | +13.6 / +13.3 |
| RoboMimic | Transformer | **94.3 / 84.1** | 82.6 / 74.6 | 91.9 / 82.9 | +9.3 / +8.3 |
| RoboCasa-GR1 | GR00T N1.7 Head | 14.0 | 5.8 | **33.5** | +27.7 |

表 2 展示了在预训练 VLA 与 WAM 上微调的 10 评估种子平均成功率（%）：

| 模型 | 基准 | Flow (官方参考) | Flow (复现) | MSE | HT (本文) | 相对 MSE 提升 |
|------|------|-----------------|-------------|-----|-----------|--------------|
| $\pi_{0.5}$ | LIBERO (4 套件均值) | 96.9 | **97.09 ± 0.04** | 96.72 ± 0.09 | 96.97 ± 0.07 | +0.25 |
| GR00T N1.7 | RoboCasa-GR1 (24 任务) | 44.5 | 42.34 ± 0.68 | 35.55 ± 0.67 | **50.01 ± 0.51** | +14.46 |
| GR00T N1.7 | SIMPLER / Bridge | 62.3 | 62.06 ± 0.40 | 58.51 ± 0.37 | **62.31 ± 0.65** | +3.80 |
| GR00T N1.7 | SIMPLER / Fractal | 72.5 | **67.83 ± 0.39** | 60.60 ± 0.43 | 65.25 ± 0.44 | +4.65 |
| Cosmos 3 | LIBERO-10 | 95.2 | 95.60 ± 0.90 | 95.10 ± 0.26 | **96.50 ± 0.45** | +1.40 |

表 3 展示了单卡 NVIDIA RTX 5090（batch size = 1）下的推理效率对比（延迟单位 ms）：

| 模型 | 方法 | 动作头延迟 ↓ | 整模型延迟 ↓ | 吞吐量 (FPS) ↑ | 整模型加速比 |
|------|------|-------------|-------------|----------------|-------------|
| GR00T N1.7 | Flow (4 步) / HT (1 步) | 29.30 / **7.92** | 46.20 / **24.52** | 21.65 / **40.78** | **1.88×** |
| $\pi_{0.5}$ | Flow (10 步) / HT (1 步) | 62.50 / **6.42** | 123.58 / **67.94** | 8.09 / **14.72** | **1.82×** |
| Cosmos3-Nano | Flow (30 步) / HT (1 步) | 1266.10 / **65.96** | 1271.76 / **71.34** | 0.79 / **14.02** | **17.83×** |

### 消融实验
在 GR00T N1.7 / RoboCasa-GR1（60k 步、24 任务、单评估种子）上对不同回归损失目标的系统消融结果如下：

| 回归目标配置 | 成功率 (%) ↑ | 说明 |
|--------------|-------------|------|
| MSE（固定尺度高斯） | 37.80 | 基准固定尺度回归，受大残差梯度主导 |
| $L_1$（逐坐标固定尺度） | 27.00 | 逐维独立惩罚导致效果反而低于 MSE |
| RMSE（径向范数固定尺度） | 46.00 | 联合考虑整个动作块残差范数后大幅提升 |
| Huber（固定尺度） | 38.10 | 仅截断尾部梯度，提升有限 |
| Student-t（固定尺度，$\nu=928$） | 39.50 | 仅建模重尾、未建模异方差尺度 |
| Heteroscedastic Gaussian（异方差高斯） | 42.50 | 仅建模输入依赖尺度，提升 +4.70 |
| Heteroscedastic $L_1$ | 44.50 | 加入输入依赖尺度后较固定 $L_1$ 提升 +17.50 |
| Heteroscedastic Huber | 40.70 | 加入异方差尺度后优于固定 Huber |
| Heteroscedastic RMSE | 47.67 | 次优组合，验证了联合范数与异方差的协同 |
| **Heteroscedastic Student-t (HT)** | **51.50** | 同时建模异方差尺度与重尾分布，效果最优 |

### 关键发现
- **异方差与重尾建模缺一不可**：在所有测试的损失家族中，引入输入依赖的标量尺度都能一致提升成功率；在固定或学习尺度下，联合作用在动作块欧氏范数上的目标（RMSE、HT）显著优于逐坐标独立惩罚的 $L_1$，而同时结合异方差与 Student-t 重尾建模的 HT 取得最高分（51.50%）。
- **数据似然与控制成功率高度正相关**：在 8 种回归目标上，经全局标量校准后的平均对数似然与闭环任务成功率呈强正相关（Spearman $\rho=0.86$，Pearson $r=0.83$），且 HT-Policies 的分位梯度分布从训练第 5k 步起就与低噪声流匹配（$t>0.5$）一样均衡，直接印证了“残差统计失配 → 梯度失衡 → 性能下降”的因果链条。
- **自由度 $\nu=4d$ 具有跨任务普适性**：在 RoboCasa-GR1（$d=232$）、Bridge（$d=56$）和 LIBERO（$d=350$）三个动作维度差异悬殊的基准上，成功率均在 $c=\nu/d=4$ 处达到峰值，表明中等强度的重尾降权最有利于策略拟合。
- **兼具更快收敛与可观推理加速**：在仿真和真机三项任务（Push-T、Insert-T、Peel-Note）上，HT-Policies 不仅在更少训练步数内达到高成功率，还在真机上大幅抹平 MSE 与生成式策略的差距；对需要 30 步去噪的世界动作模型 Cosmos3-Nano，单步 HT 推理带来 17.83× 整模型加速（A800 上为 16.74×）。

## 亮点与洞察
- **用统计诊断推翻“多模态决定论”的刻板印象**：作者没有停留在经验猜想，而是先在多个 VLA/WAM 上验证“对 Flow 采样动作块取平均不掉点”，再通过归一化尾部分布与分位参数梯度范数定量定位到真正瓶颈是重尾残差导致的梯度集中。这种“先做统计体检、再对症换似然”的研究范式非常干净且具说服力。
- **用解析参考预测器解释流匹配为何抗重尾**：文章构造了一个极简的平凡基线 $\tilde{v}(a_t,t,o)=a_t/t$，证明其速度残差严格服从 $\mathcal{N}(0, I_d/t^2)$，与底层动作分布是否重尾无关，并实证验证训练好的流匹配网络在低噪声区间继承了这一高斯尾部上界，从而从理论上打通了“去噪目标”与“鲁棒回归”之间的联系。
- **预训练流匹配模型的零代价单步读取**：利用 $\tau=0$ 纯噪声端点处最优速度场等于条件均值减去输入这一性质，仅通过置零输入并外挂一个极轻量的标量尺度头，即可把任意现成流匹配 VLA/WAM 转化为单步高速回归策略，且闭式似然与可控噪声采样（附录 A.3 中 pass@8 达 100%）使其天然适合后续强化学习微调。

## 局限与展望
- **尚未建立预测误差到闭环控制失效的理论桥梁**：作者坦承当前分析聚焦于网络拟合与梯度分配，尚未解释为何少数关键状态上的微小动作误差会导致整个长程控制任务灾难性失败，未来需要结合稳定性约束模仿学习等控制理论工具进一步剖析。
- **无法显式表征真正强多模态的动作分布**：HT-Policies 本质上仍是单峰条件均值回归器，在存在强互斥多模态策略（例如左右绕障概率各半且中间存在障碍物）的场景下，仍会面临模式平均风险，因此它更适合作为低多模态或单主导模式任务的高效替代方案。
- **RL 后训练与逐通道/时间步异方差尚未充分探索**：目前整个动作块共享单一标量尺度 $\sigma_\theta(o)$，未能区分平移、旋转与夹爪通道或近远期时间步的噪声差异；此外，尽管闭式 Student-t 似然为在线/离线 RL 微调提供了便利，但完整的 RL 后训练实验仍留待后续工作验证。

## 相关工作与启发
- **vs Diffusion Policy / Flow-Matching VLA（$\pi_{0.5}$、GR00T N1.7、Cosmos 3）**：传统生成式策略通过多步去噪迭代采样生成动作，计算开销大且似然难以闭式求解；HT-Policies 通过显式建模异方差与重尾残差，用单次前向传播即可获得相当甚至更优的成功率，同时大幅降低推理延迟，但在极端多模态动作分布下表达能力弱于生成式策略。
- **vs Minimal Iterative Policy (MIP)**：MIP 同样质疑多模态假设，通过两步确定性去噪迭代将动作拉回数据流形来缩小与流匹配的差距；HT-Policies 进一步把推理步数压到单步，从统计残差建模和梯度均衡角度给出更清晰的理论解释，在 RoboMimic 十项任务的最佳骨干均值上与 MIP 持平（91.3%/85.5% vs 91.5%/86.1%）。
- **vs OpenVLA-OFT ($L_1$ 回归) 与 Heteroscedastic Gaussian**：$L_1$ 回归虽有一定鲁棒性，但逐坐标惩罚在复杂机器人基准上表现不稳定甚至弱于 MSE，而异方差高斯仍易受重尾样本拖累；HT-Policies 将联合范数重尾似然与输入依赖尺度结合，在多个大中小模型上展现出更一致的收益。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从残差重尾与梯度分配视角重新解释生成式与回归式机器人策略的差距，洞察深刻且切中要害。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 个主流仿真基准、3 项真机任务、从头训练与 3 类大型 VLA/WAM 微调，并配有详尽的梯度诊断、似然相关性与效率测试。
- 写作质量: ⭐⭐⭐⭐⭐ 诊断—机理—方法—验证逻辑环环相扣，公式推导克制清晰，附录实验记录极其扎实。
- 价值: ⭐⭐⭐⭐⭐ 改动极小却能把主流预训练流匹配机器人大模型加速数倍至十余倍并保持高精度，工程与学术价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] How to Instruct Your Robot: Dense Language Annotations Power Robot Policy Learning](../../NeurIPS2026/robotics/how_to_instruct_your_robot_dense_language_annotations_power_robot_policy_learnin.md)
- [\[ICLR 2026\] Masked Generative Policy for Robotic Control](../../ICLR2026/robotics/masked_generative_policy_for_robotic_control.md)
- [\[ICLR 2027\] DiscoDemo: Discovering Efficient and Diverse Robot Demonstrations for Imitation Learning](discodemo_discovering_efficient_and_diverse_robot_demonstrations_for_imitation_l.md)
- [\[ICLR 2027\] Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining](beyond_validation_loss_coverage_and_reliability_dynamics_in_robot_policy_pretrai.md)
- [\[ICLR 2027\] FastOPD: On-Policy Distillation for Lightweight VLA Deployment](fastopd_on-policy_distillation_for_lightweight_vla_deployment.md)

</div>

<!-- RELATED:END -->
