---
title: >-
  [论文解读] Counterfactual Predictions in Scientific Emulators Without Controlled Experiments
description: >-
  [ICLR 2027][因果推理][反事实预测] 本文提出 ReRoute 框架，将预训练科学仿真器中被干预变量的输入钳位到固定参考值，仅通过已知的一阶物理机制通路重新注入该变量的变化，并仅用原始事实数据轻量微调，在无需受控干预实验数据的前提下将强分布偏移下的气候反事实误差降低 18.2%–31.8%。
tags:
  - "ICLR 2027"
  - "因果推理"
  - "反事实预测"
  - "科学仿真器"
  - "因果可识别性"
  - "机制引导微调"
  - "气候仿真"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/causal_inference/counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/causal_inference/counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Counterfactual Predictions in Scientific Emulators Without Controlled Experiments

**会议**: ICLR 2027  
**arXiv**: [2610.02252](https://arxiv.org/abs/2610.02252)  
**OpenReview**: [https://openreview.net/forum?id=4WswWFZt6y](https://openreview.net/forum?id=4WswWFZt6y)  
**领域**: 因果推理  
**关键词**: 反事实预测, 科学仿真器, 因果可识别性, 机制引导微调, 气候仿真  
**网页版**: [https://papernotes.org/ICLR2027/causal_inference/counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/](https://papernotes.org/ICLR2027/causal_inference/counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/)  

## 一句话总结
本文提出 ReRoute 框架，将预训练科学仿真器中被干预变量的输入钳位到固定参考值，仅通过已知的一阶物理机制通路重新注入该变量的变化，并仅用原始事实数据轻量微调，在无需受控干预实验数据的前提下将强分布偏移下的气候反事实误差降低 18.2%–31.8%。

## 研究背景与动机
数据驱动的科学仿真器（如傅里叶神经算子 FNO、球面气象/气候模型 FourCastNet 与 ACE2 系列）已能以极低算力代价逼近复杂物理系统，但科学研究往往不止于观测分布内的预测，还需要回答从未发生过的反事实（what-if）问题：如果历史大气 $\mathrm{CO}_2$ 浓度从未上升，气候会如何演变？如果在物理输运系统中独立改变扩散系数与平流速度，流场会如何响应？由于真实观测或历史模拟数据中的外部驱动因子往往高度共变（例如历史气候中海表温度 SST 升高、海冰消退与 $\mathrm{CO}_2$ 上升同步发生），高容量神经网络极易把一个因子当作另一个因子的代理变量。这类捷径在常规同分布验证集上完全不可见，一旦反事实查询打破因子间的历史相关性，仿真器就会给出违背物理规律的响应。

这一困境的核心矛盾在于：解耦共变驱动因子最直接的做法是用物理模拟器生成受控实验数据（例如 Clark et al. 2026 生成的随机 $\mathrm{CO}_2$ 模拟），但在许多真实科学场景中，获取受控干预数据不仅计算代价极其高昂、还会继承模拟器自身的建模偏差，更关键的是对于 ERA5 这类真实历史再分析资料根本不存在“受控反事实地球”。与此同时，传统物理信息神经网络或混合建模方法往往要求掌握完整的控制方程或全局动力学结构，难以直接作为轻量插件适配大规模预训练仿真器。

本文的切入角度是利用科学领域中普遍存在的“局部机制知识”：即便无法写出整个系统复杂下游反馈的解析式，领域知识往往精确刻画了被干预变量首次进入系统的一阶通路（如辐射传输对 $\mathrm{CO}_2$ 扰动的瞬时加热响应）。**核心 idea：提出 ReRoute 机制引导适配框架，将预训练骨干网络中目标变量的输入固定为参考值，把该变量的全部变化改道至已知的一阶机制通路中，并在原事实数据上轻量微调骨干网络以承接下游动力学，从而在零受控干预数据下实现有因果可识别性保障的反事实预测。**

## 方法详解

### 整体框架
ReRoute 面向已训练好的科学仿真器 $G_{\theta_0}$，目标是在不引入新受控数据的条件下回答针对特定外部驱动变量 $\mathbf{s}$ 的反事实查询 $f^*(\mathbf{x}, \mathbf{s}', \mathbf{z})$（其中 $\mathbf{x}$ 为当前系统状态，$\mathbf{z}$ 为其余外部条件）。在适配阶段，ReRoute 将骨干网络看到的 $\mathbf{s}$ 强制替换为固定参考值 $\mathbf{s}_0$，把事实值 $\mathbf{s}$ 相对于 $\mathbf{s}_0$ 的一阶直接效应通过已知通路 $\Gamma(\mathbf{s}_0, \mathbf{s})$ 以加性残差形式注入输出，并在原始事实训练集上微调骨干参数 $\theta$；在反事实推理阶段，骨干网络继续保持参考输入 $\mathbf{s}_0$ 不变，仅把查询值 $\mathbf{s}'$ 送入通路 $\Gamma(\mathbf{s}_0, \mathbf{s}')$，下游相互作用与长期反馈则通过自回归迭代由微调后的骨干自然演化出来。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：当前状态 x<br/>目标驱动 s 或 s'、其余条件 z"] --> B["参考值钳位与已知机制通路重路由<br/>骨干固定 s0，通路计算 Γ(s0, s)"]
    B --> C["领域特定机制通路构造<br/>PDE 精确一步差分 / 离线 RRTMG 辐射缩放"]
    C --> D["参考条件微调与自回归传播<br/>原始事实数据 MSE 微调，输出反馈至下一时刻"]
    D -->|训练阶段：s = 事实值| E["更新骨干参数 θ"]
    D -->|反事实推理：s = 查询值 s'| F["输出反事实轨迹预测"]
```

### 关键设计

**1. 参考值钳位与已知机制通路重路由：切断骨干对目标驱动的虚假捷径依赖**

预训练仿真器之所以在反事实查询下失效，是因为骨干网络 $G_\theta(\mathbf{x}, \mathbf{s}, \mathbf{z})$ 可以自由地把 $\mathbf{s}$ 与共变条件 $\mathbf{z}$ 混在一起使用，导致直接修改输入通道 $\mathbf{s}$ 时触发错误的关联响应。ReRoute 的做法是从架构入口处剥夺骨干直接观察 $\mathbf{s}$ 变化的能力：选定一个固定的参考值 $\mathbf{s}_0$，令骨干始终接收 $(\mathbf{x}, \mathbf{s}_0, \mathbf{z})$，同时引入一个满足 $\Gamma(\mathbf{s}_0, \mathbf{s}_0)=0$ 的确定性已知通路 $\Gamma(\mathbf{s}_0, \mathbf{s})$，将模型输出重构为：

$$
f_\theta(\mathbf{x}, \mathbf{s}, \mathbf{z}) = G_\theta(\mathbf{x}, \mathbf{s}_0, \mathbf{z}) + \Gamma(\mathbf{s}_0, \mathbf{s})
$$

这里 $\Gamma$ 只需要描述把 $\mathbf{s}$ 从 $\mathbf{s}_0$ 改变到目标值时对系统产生的“一阶直接冲击”，完全不必刻画后续复杂耦合过程。由于骨干网络再也看不到 $\mathbf{s}$ 的变化，它被迫把原本借由 $\mathbf{s}$ 解释的其余信号全部归因回状态 $\mathbf{x}$ 与其他边界条件 $\mathbf{z}$，从结构上阻断了伪相关捷径。

**2. 领域特定机制通路构造：兼顾状态无关的离线辐射传输与状态依赖的物理算子**

不同科学系统的一阶进入机制形态各异，ReRoute 展示了两种代表性通路构造。在气候仿真器 ACE2 中，作者以训练集的气候平均态为背景，利用辐射传输方案 RRTMG（通过 CliMT 实现）离线计算参考浓度 $\mathbf{s}_0$ 与扰动浓度下的瞬时辐射加热差，按对数浓度比归一化得到固定的空间系数场 $q_k^{\log}$。推理或训练中给定任意 $\mathrm{CO}_2$ 浓度 $\mathbf{s}_t$，仅需按 $\log(\mathbf{s}_t/\mathbf{s}_0)$ 线性缩放即可得到各大气层 6 小时温度增量以及大气顶和地表长波通量增量，全程无需在线调用物理辐射模块：

$$
\Delta T_k = \frac{g\,\Delta t}{c_p\,\Delta p_k} q_k^{\log} \log\!\left(\frac{\mathbf{s}_t}{\mathbf{s}_0}\right)
$$

在二维平流-扩散方程中，作者进一步测试了超出理论基本假设的拓展情形——状态依赖通路与多变量联合重路由。利用傅里叶空间中的精确一步演化算子 $\Phi^h_{c,D}(u_t)$，每一步根据当前预测场 $u_t$ 动态计算 $\Gamma(u_t; c, D) = \Phi^h_{c,D}(u_t) - \Phi^h_{c_0, D_0}(u_t)$，既可单独重路由扩散系数 $D$，也可同时钳位并联合重路由 $(c, D)$。

**3. 参考条件微调与自回归传播：仅靠原始事实数据学会下游动力学并演化长期反馈**

钳位参考值并接入 $\Gamma$ 后，模型从预训练权重 $\theta_0$ 出发，直接在原始观测/事实训练集 $P_{\mathrm{train}}$ 上最小化重路由输出与事实标签的均方误差。因为通路 $\Gamma$ 参数固定不变，梯度只会更新骨干网络 $G_\theta$，使其校准到“在 $\mathbf{s}_0$ 条件下预测除去一阶直接效应后的剩余动力学”。

对于多步演化的自回归仿真器（如 6 小时步长的 ACE2 或 PDE 神经算子），每一步的预测态 $\widehat{\mathbf{x}}_{t+1} = G_\theta(\widehat{\mathbf{x}}_t, \mathbf{s}_0, \mathbf{z}_t) + \Gamma(\mathbf{s}_0, \mathbf{s}'_t)$ 会作为下一步输入反馈给骨干。因此，虽然 $\Gamma$ 仅注入单步瞬时一阶变化，但该变化改变了 $\widehat{\mathbf{x}}_{t+1}$ 的状态，进而通过微调后的骨干 $G_\theta$ 逐层触发水分、环流、地表通量乃至平板海洋等全部非线性下游反馈。

**4. 形式化因果可识别性与 Lean 4 机器验证：明确无需受控数据即可恢复干预分布的边界**

作者在附录 A 中建立了一套非循环结构因果模型（SCM）理论，严格证明了 ReRoute 的因果可识别性（Theorem 3.1 / Theorem A.1）。证明依赖四条显式结构假设：源变量 $S$ 的直接子节点集合 $D$ 及其接口响应 $\Gamma(s_0, \cdot)$ 已知；每个直接子节点满足源加性机制 $X_j = r_j(X_{\mathbf{pa}(j)\setminus S}, U_j) + \Gamma_j(s_0, S)$（允许下游变量间存在任意潜变量混淆和非加性交互）；源外生性 $U_s \perp U_X$；以及目标确定性条件（若两个容许下游响应核在观测通路分布 $\mu$ 下几乎处处相等，则在目标点 $\Gamma_\star = \Gamma(s_0, \bar{s})$ 也必须相等）。

基于上述条件，干预分布 $P(X \mid \operatorname{do}(S=\bar{s}))$ 可由观测分布与 $\Gamma$ 唯一识别，作者还将目标确定性细分为三类情形（正测度点自动成立、支撑内零测度点由连续性保证、支撑外点依赖容许函数类 $\mathfrak{C}$ 的结构外推）。整套核心识别证明已使用 mathlib 与 Causalean 在 Lean 4 中形式化并完成机器检验（跨 4 个模块约 900 行代码）。

### 损失函数 / 训练策略
ReRoute 使用与预训练一致的事实回归损失进行轻量微调：

$$
\mathcal{L}_{\mathrm{train}}(\theta) = \mathbb{E}_{P_{\mathrm{train}}}\!\left[\left\|G_\theta(\mathbf{X}, \mathbf{s}_0, \mathbf{Z}) + \Gamma(\mathbf{s}_0, \mathbf{S}) - \mathbf{Y}\right\|^2\right]
$$

在平流-扩散任务中，FNO 骨干（4 层 FNO 块、64 隐藏通道、16 傅里叶模式）采用 10 步自回归目标微调，并在 100 步滚动（微调步长的 10 倍）上评测。在气候任务中，两个 ACE2 预训练模型（ACE2S-SHiELD+$_{\text{no-RC}}$ 与 ACE2-ERA5）均在 2 张 NVIDIA A100 GPU 上完成微调，单次运行不足 24 小时即收敛；其中 ACE2-ERA5 采用 2 步自回归 MSE 损失、AdamW 优化器（学习率 $2\times 10^{-6}$、零权重衰减、前 60 步 0.1→1 倍线性预热、批大小 4）及指数移动平均（EMA）权重验证。相比为 ACE2S-SHiELD+ 重新在随机 $\mathrm{CO}_2$ 模拟数据上训练的方案，ReRoute 的微调算力开销降低 18 倍（尚不含生成物理受控模拟数据的巨大成本）。

## 实验关键数据

### 主实验
表 1 汇总了 ACE2S-SHiELD+$_{\text{no-RC}}$ 在四种气候强迫场景下的通道平均归一化空间 RMSE（$\alpha$，越低越好），以及 ACE2-ERA5 在 2001–2010 留出期内的热带气旋年均频次（TempestExtremes v2.1 追踪，越接近 ERA5 真实值 40.3 越好）。

| 基准与场景 | 指标 | 本文 (ReRoute) | 基线 (Pretrained) | 变化 / 提升 |
|---|---|---|---|---|
| ACE2S-SHiELD+ AMIP 事实 (2012–2020, 5 次实现) | 聚合误差 $\alpha$ ↓ | **0.0327** | 0.0359 | ↓ 8.9% |
| ACE2S-SHiELD+ 固定 $\mathrm{CO}_2$ 轻度偏移 (1979–2020, 5 次) | 聚合误差 $\alpha$ ↓ | 0.0330 | **0.0311** | 基本持平 (+0.0019) |
| ACE2S-SHiELD+ 突变 $4\times\mathrm{CO}_2$ 耦合强偏移 (36 成员) | 聚合误差 $\alpha$ ↓ | **0.1324 ± 0.0101** | 0.1619 ± 0.0116 | **↓ 18.2%** |
| ACE2S-SHiELD+ 随机 $\mathrm{CO}_2$ 留出强偏移 (5 次实现) | 聚合误差 $\alpha$ ↓ | **0.0775** | 0.1135 | **↓ 31.8%** |
| ACE2-ERA5 留出期热带气旋气候态 (2001–2010) | 年均气旋数 (ERA5=40.3) | **43.6 / yr** | 49.8 / yr | 偏差缩小 65.3% |

表 2 展示了可控二维平流-扩散系统（训练参数相关性 $r=0.989$）在 100 步自回归滚动下的反事实响应 RMSE（$\mathcal{E}_{\mathrm{cf}}$，剥离事实与反事实共有误差，直接度量干预变化量的预测精度）。

| 评测子集 (100 步滚动) | 指标 | ReRoute 联合 $(c,D)$ | ReRoute 仅 $D$ | 预训练 FNO 基线 | 最佳降幅 |
|---|---|---|---|---|---|
| 380 个远离训练对角线的参数点均值 | $\mathcal{E}_{\mathrm{cf}}$ ↓ | **0.0082** | 0.0130 | 0.0784 | **↓ 89.6%** |
| 代表性极端分布外点 ($c=0.5, D=0.018$) | $\mathcal{E}_{\mathrm{cf}}$ ↓ | **0.0079** | 0.0108 | 0.1182 | **↓ 93.3%** |

### 消融实验
论文通过“单变量 vs 多变量联合重路由”以及“不同偏移强度分层评测”验证了通路覆盖范围与分布偏移程度对增益的影响（表 3）。

| 配置 / 变体 | 关键指标 | 说明 |
|---|---|---|
| FNO Baseline（无重路由） | 100 步均值 $\mathcal{E}_{\mathrm{cf}} = 0.0784$ | 远离训练对角线时出现大尺度空间相干误差 |
| ReRoute 仅重路由扩散系数 $D$ | 100 步均值 $\mathcal{E}_{\mathrm{cf}} = 0.0130$ | 相比基线下降 83.4%，但平流项 $c$ 仍需骨干外推 |
| ReRoute 联合重路由 $(c, D)$ | 100 步均值 $\mathcal{E}_{\mathrm{cf}} = 0.0082$ | 相比基线下降 89.6%，在全参数网格上误差最低 |
| ACE2-ERA5 固定 1940 年 $\mathrm{CO}_2$（81 年滚动） | $\Delta T_{2m}$ 全球空间响应 | 基线出现大范围虚假降温；ReRoute 显著恢复由 SST 与海冰驱动的地表增暖 |

### 关键发现
- **分布偏移越极端，ReRoute 的优势越突出**：在标准 AMIP 和轻度偏移场景下，ReRoute 保持了与预训练模型相当甚至略优的技能；而在打破历史 SST–$\mathrm{CO}_2$ 关联的突变 $4\times\mathrm{CO}_2$ 与随机 $\mathrm{CO}_2$ 强偏移下，误差分别大幅降低 18.2% 与 31.8%。
- **增益并非空间误差抵消，且远超微调步长**：在平流-扩散任务中，局部场级残差直接缩小一个数量级以上；尽管仅用 10 步目标微调，在 100 步滚动（10× 步长）上误差增长依然远慢于基线。
- **多变量联合重路由显著优于单变量重路由**：在平流-扩散中，只重路由 $D$ 虽已降错 83.4%，但骨干仍受制于 $c$ 的强相关外推；联合重路由 $(c, D)$ 进一步把误差压至 0.0082。
- **真实再分析数据上首次免受控数据解耦**：在缺乏任何随机 $\mathrm{CO}_2$ 模拟的 ERA5 历史再分析上，ReRoute 不仅消除了固定 $\mathrm{CO}_2$ 试验中的虚假陆地与高纬降温，还顺带改善了留出期热带气旋的频次与空间分布。

## 亮点与洞察
- **“只需局部一阶接口、不需完整物理方程”的轻量适配范式**：相比需要完整控制方程的 PINN 或耗费海量算力生成受控模拟的常规方案，ReRoute 只利用科学家最确信的一阶进入通路，把其余复杂耦合交给预训练骨干从事实数据中保留，极大降低了因果反事实适配的门槛。
- **从工程技巧到 Lean 4 机器验证的闭环**：论文没有停留在启发式残差注入，而是给出了清晰的 SCM 可识别性定理，并用约 900 行 Lean 4 代码对递归良定性、路径测度分解与目标确定性进行了机械验证，把外推依赖的假设摊在明面上。
- **极高的跨领域迁移潜力**：只要能写出被查询变量的一阶物理/化学/生理入口（例如化学反应中催化剂浓度与反应物比例的解耦、营养学中热量与宏量营养素配比的干预），都可以直接套用“钳位参考值 + 注入 $\Gamma$ + 原数据微调”三步流程改造现有科学预训练模型。

## 局限与展望
- **理论覆盖范围窄于实验应用**：当前的因果可识别性证明仅针对单一目标变量与状态无关（state-independent）的一阶加性通路，尚未在理论上覆盖状态依赖通路与多变量联合重路由（尽管平流-扩散实验表明二者在实践中有效）。
- **对一阶机制通路精度的依赖**：方法假设已知的 $\Gamma(\mathbf{s}_0, \mathbf{s})$ 近似精确；在机制本身存在明显建模误差或未观测到全部直接子节点（违反接口完备性）的领域，通路误设可能削弱甚至误导微调后的骨干。
- **缺乏对近似/含噪通路的系统敏感性测试**：平流-扩散使用了精确解析通路，气候实验使用了成熟的 RRTMG 离线线性化，未来值得定量评估在 $\Gamma$ 存在可控扰动或非线性高阶项缺失时 ReRoute 的鲁棒边界，并探索将理论扩展到状态依赖与多控制联合干预。

## 相关工作与启发
- **vs 受控模拟数据增强（Clark et al. 2026, ACE2-SOM）**：后者通过物理模拟器生成随机 $\mathrm{CO}_2$ 轨迹来从数据侧打破 SST–$\mathrm{CO}_2$ 共变，需要模拟器权限与高昂算力且无法直接用于 ERA5 真实再分析；ReRoute 用离线已知辐射通路替代受控数据，以 1/18 的微调算力即可取得显著解耦效果，且可直接落地于纯观测再分析模型。
- **vs 混合物理建模与 PINN（Raissi et al. 2019, PINO, 硬约束气候模型）**：传统物理信息方法通常把全局控制方程或守恒律写进损失或网络结构，改动大、需要完整动力学知识；ReRoute 属于更局部的“查询驱动机制外推”，仅编码目标变量的入口通路，作为即插即用的微调层适配既有大模型。
- **vs 因果表示学习与环境不变性（Schölkopf et al. 2021, Yao et al. 2025）**：因果表示学习试图从多环境数据中学习对任意分布偏移都不变的通用表示，往往需要多环境支持或强归纳偏置；ReRoute 放弃对任意偏移的泛化诉求，转而以更窄、更可检验的局部科学机制假设换取特定查询的强外推能力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将参考值钳位、一阶机制通路重路由与 Lean 4 机器验证的因果识别结合，精准切中科学仿真器反事实预测痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 横跨精确可控 PDE、耦合气候模型与真实 ERA5 再分析，覆盖标准到极端偏移，若补充通路误设的鲁棒性消融会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定清晰、符号克制、理论与实验呼应紧密，附录与复现细节详尽。
- 价值: ⭐⭐⭐⭐⭐ 18 倍算力节省且摆脱对受控模拟数据的依赖，对气候、物理及更广泛的 AI for Science 预训练仿真器具有直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Designing Time Series Experiments in A/B Testing with Transformer Reinforcement Learning](../../ICLR2026/causal_inference/designing_time_series_experiments_in_ab_testing_with_transformer_reinforcement_l.md)
- [\[ICLR 2026\] CaTs and DAGs: Integrating Directed Acyclic Graphs with Transformers for Causally Constrained Predictions](../../ICLR2026/causal_inference/cats_and_dags_integrating_directed_acyclic_graphs_with_transformers_for_causally.md)
- [\[AAAI 2026\] Learning Subgroups with Maximum Treatment Effects without Causal Heuristics](../../AAAI2026/causal_inference/learning_subgroups_with_maximum_treatment_effects_without_causal_heuristics.md)
- [\[ICLR 2026\] Matching without Group Barrier for Heterogeneous Treatment Effect Estimation](../../ICLR2026/causal_inference/matching_without_group_barrier_for_heterogeneous_treatment_effect_estimation.md)
- [\[ICML 2025\] Position: Causal Machine Learning Requires Rigorous Synthetic Experiments for Broader Adoption](../../ICML2025/causal_inference/position_causal_machine_learning_requires_rigorous_synthetic_experiments_for_bro.md)

</div>

<!-- RELATED:END -->
