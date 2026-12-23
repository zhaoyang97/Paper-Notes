---
title: >-
  [论文解读] Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction
description: >-
  [ICLR 2027][物理/科学计算][测试时预测] 本文建立循环线性注意力与（扩展）动态模态分解（DMD/EDMD）之间的理论等价性，并将其推广为将隐空间单步预测回归与梯度下降迭代嵌入循环深度的 Test-Time Forecasting（TTF）框架，使参数量极轻的 ODE/PDE 模型在测试时能泛化到未见且更难的系统参数与长程自回归推演。
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "测试时预测"
  - "循环深度"
  - "上下文学习"
  - "动力系统"
  - "Koopman 算子"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction

**会议**: ICLR 2027  
**arXiv**: [2610.19552](https://arxiv.org/abs/2610.19552)  
**OpenReview**: [https://openreview.net/forum?id=y9TdCNCSPF](https://openreview.net/forum?id=y9TdCNCSPF)  
**领域**: 物理/科学计算  
**关键词**: 测试时预测, 循环深度, 上下文学习, 动力系统, Koopman 算子  
**网页版**: [https://papernotes.org/ICLR2027/physics/test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/](https://papernotes.org/ICLR2027/physics/test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/)  

## 一句话总结
本文建立循环线性注意力与（扩展）动态模态分解（DMD/EDMD）之间的理论等价性，并将其推广为将隐空间单步预测回归与梯度下降迭代嵌入循环深度的 Test-Time Forecasting（TTF）框架，使参数量极轻的 ODE/PDE 模型在测试时能泛化到未见且更难的系统参数与长程自回归推演。

## 研究背景与动机
数据驱动的动力系统预测支撑着天气、物理仿真、生理与经济等诸多领域。近年来，在异构动力系统混合集上预训练的基础模型已经能在推理阶段直接预测从未见过的常微分方程（ODE）、偏微分方程（PDE）和时间序列，这种能力通常被归因于上下文学习（ICL）。然而，与离散语言建模中已经形成较丰富的机制可解释性研究不同，连续值动力系统预测模型究竟如何涌现出可泛化的上下文预测策略，至今缺乏清晰认识。

更现实的矛盾在于参数规模与泛化机制的脱节：现有动力系统基础模型往往动辄 10M-100M 参数，但已有研究表明 Transformer 基础模型在语言、视觉、DNA 与时序领域普遍存在显著参数冗余，剪掉一半参数后往往仍能保持性能；与此同时，传统神经算子评测多固定方程参数、只换未见初始条件，难以检验模型面对分布外（OOD）更强对流或更强混沌系统参数时的自适应预测能力。本文因此追问：不依赖庞大参数规模，能否仅靠参数共享的循环深度（recurrent depth）在动力系统预测中原生涌现上下文学习？

作者从最易剖析的线性动力系统（LDS）切入，发现对动态模态分解（DMD）最小二乘目标做预测空间梯度下降，恰好等价于带输入注入和短卷积的循环线性注意力层。由此自然引出本文的**核心 idea：把测试时单步预测回归的梯度下降迭代显式或隐式地映射为模型隐空间的循环深度（Test-Time Forecasting, TTF），使轻量模型在推理阶段通过增加循环步数自适应完成未见动力系统的辨识与推演。**

## 方法详解

### 整体框架
TTF 针对参数化单步预测器 $\mathcal{F}_{\bm{\theta}}(\bm{x}_t)\approx\bm{x}_{t+1}$，在给定长度为 $T$ 的上下文轨迹 $\bm{X}=[\bm{x}_1,\dots,\bm{x}_T]^\top$ 后，先由预训练慢权重编码器 $\phi$ 将轨迹映射到隐空间 $\bm{\Phi}$，再在隐空间中执行 $L$ 次循环更新以隐式或显式地最小化上下文单步预测误差，最后由解码器 $\chi$ 映射回原状态空间输出下一步预测，并在推理阶段以滑动窗口方式自回归推演。框架分为两条互补路径：预测空间循环的隐式 TTF（iTTF）和参数空间循环的显式 TTF（eTTF），并配合随机循环深度与截断反向传播进行端到端预训练。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["上下文轨迹输入 X"] --> B["慢权重编码器 ϕ<br/>映射至隐空间轨迹 Φ"]
    B -->|预测空间循环| C["隐式 TTF (iTTF)<br/>短卷积 + 循环线性注意力迭代 L 步"]
    B -->|参数空间循环| D["显式 TTF (eTTF)<br/>快权重内循环优化 L 步"]
    C --> E["慢权重解码器 χ<br/>输出下一步预测与自回归推演"]
    D --> E
    E -->|训练期随机深度与 TBPTT| F["随机循环深度训练与风险分解"]
```

### 关键设计

**1. 隐式 TTF (iTTF)：用短卷积与循环线性注意力等价实现 DMD/EDMD 梯度下降**

现有 Transformer 预测架构中的输入注入、深度可分离短卷积、残差重加权与门控等组件多依赖经验试错，缺乏针对动力系统上下文学习的统一解释。作者从仿射线性动力系统 $\dot{\bm{x}}=\bm{A}\bm{x}+\bm{b}$ 出发，将其增广为 $d+1$ 维齐次 LDS 后，证明经典 DMD 最小二乘目标 $\min_{\bm{M}}\frac{1}{2}\|\bm{X}_-\bm{M}^\top-\bm{X}_+\|_F^2$ 的全批量梯度下降迭代，在通过 $\bm{Z}_\ell=\bm{X}\bm{M}_\ell^\top$ 投影到预测空间后，可以写成单层线性注意力的重复迭代，并经非线性编码器 $\phi$ 自然推广到扩展动态模态分解（EDMD）：

$$\bm{Z}_{\ell+1}=\bm{Z}_\ell+\eta\,\texttt{LA}\bigl(\bm{\Phi},\,\bm{s}_-\star\bm{\Phi},\,\bm{\omega}\star[\bm{Z}_\ell\,|\,\bm{\Phi}]\bigr)$$

其中 $\texttt{LA}(\bm{Q},\bm{K},\bm{V})=(\bm{Q}\bm{K}^\top)\bm{V}$ 为线性注意力，$\bm{s}_-$ 与 $\bm{\omega}$ 是沿时间维作用的窗口长度为 2 的短卷积核，分别实现前移错位取键 $\bm{\Phi}_-$ 以及对拼接状态 $[\bm{Z}_\ell\,|\,\bm{\Phi}]$ 构造预测残差 $\bm{\Phi}_+-\bm{S}_-\bm{Z}_\ell$。这一等价不仅解释了循环 Transformer 中拼接式输入注入与前置短卷积为何对稳定性与检索至关重要，还进一步在统一视角下推导出多种现代 Transformer 变体：加入 Tikhonov 正则对应 $\frac{L-1}{L}\bm{Z}_\ell+\frac{1}{L}\texttt{Block}(\bm{Z}_\ell)$ 的锐度控制残差；加入标量势能并用梯度分裂求解对应权值共享的 FFN 或 GLU 模块；在内层预测器上加非线性激活 $\sigma(\bm{\Phi}\bm{A})$ 则在一阶展开下自然得到带值门控与输出门控的门控注意力。

**2. 显式 TTF (eTTF)：以快权重内循环优化突破闭式更新限制**

当动力学高度非线性或需要时空算子（如 Fourier Neural Operator, FNO）时，预测空间往往不存在闭式的 iTTF 更新规则。eTTF 将内层预测器参数 $\bm{\theta}$ 视为推理时在线更新的快权重（fast weights），而编码器 $\phi$、解码器 $\chi$ 及快权重初值 $\bm{\theta}_0$ 作为外循环预训练的慢权重（slow weights）$\bm{\Theta}$。给定隐空间上下文轨迹 $\bm{\Phi}$，每次循环直接在参数空间执行一步基于整段上下文轨迹的优化更新：

$$\bm{\theta}_{\ell+1}=\bm{\theta}_\ell-\eta\nabla\mathcal{L}(\bm{\theta}_\ell;\bm{\Phi})$$

其中实际训练与推理中内层优化器采用 AdamW（显著优于朴素 GD），而在线性 EDMD 特殊情形下也可直接采用 `torch.lstsq` 闭式求解作为性能上限。最终原空间单步预测器为 $\chi\circ\mathcal{F}_{\bm{\theta}_L}\circ\phi$，使得模型能够在测试时针对任意未见方程参数先完成隐空间系统辨识，再执行长程推演。需要注意的是，由于快权重梯度需沿 batch 维归约，eTTF 在同一 batch 内必须只包含来自同一系统的轨迹窗口，batch 大小 $B$ 因而具有“测试时可用同系统上下文轨迹条数”的物理含义。

**3. 随机循环深度训练与风险分解：赋予自适应测试时计算并拆解泛化来源**

如果模型只按固定深度训练，推理时往往无法随循环次数 $L$ 单调提升精度。为此，作者借鉴循环深度语言模型做法，在预训练外循环中从对数正态泊松分布采样循环步数 $L\sim\text{Poisson}(e^r)+1,\;r\sim\mathcal{N}(\log\bar{r}-\frac{1}{2}\sigma^2,\sigma)$，并采用截断反向传播（TBPTT）仅穿过最后 $\tau$ 个内循环步，从而将 eTTF 二阶反传所需的 Hessian-向量积（HVP）开销控制在 $\tau$ 步以内。

在理论上，作者对单步总体风险 $\mathcal{R}=\mathbb{E}[\|\bm{x}_{T+1}-\chi\circ\mathcal{F}_{\bm{\theta}_L}\circ\phi(\bm{x}_T)\|_2^2]$ 给出上界分解（Proposition 3.1）：当解码器 $\chi$ 满足 $L_\chi$-Lipschitz 时，$\mathcal{R}$ 被三项控制——衡量编解码重构误差的 **Embedding Risk**、衡量最优隐空间预测器近似误差的 **Latent Model Risk**，以及衡量 $L$ 步迭代逼近最优快权重程度的 **Test-Time Regression Risk**。这一分解直接指导了外循环训练损失的设计：除主预测 MSE 外，额外引入前向/后向隐空间重构惩罚以压低 Embedding Risk，并证明在 Koopman 不变子空间与可逆编码假设下，EDMD 基线的总体风险随 $L\to\infty$ 趋于 0。

### 损失函数 / 训练策略
- **内外循环目标**：外循环慢权重目标为 $\min_{\bm{\Theta}}\mathbb{E}_{L\sim\mu,\bm{X}\sim\mathcal{D}}[\mathcal{J}(\bm{\Theta};\bm{\theta}_L,\bm{X})]$，内外循环主损失均采用单步预测 MSE；结合风险分解，在 Duffing 与 KS 等任务中外循环叠加前向与后向隐空间重构损失（权重 $10^{-3}\sim 10^{-2}$）以保持动力学自洽。
- **优化器与调度**：外循环采用二阶/预条件优化器 SOAP 或 PSGD-Kron 配合 WSD（Warmup-Stable-Decay）学习率调度与梯度裁剪，训练 30K-50K 步；eTTF 内循环统一采用 AdamW（部分实验如 Duffing eTTF 推理时支持当相对内层损失下降低于 $10^{-5}$ 时早停）。
- **推理策略**：除 Advection-Diffusion 仅在第一步适应快权重并复用于后续 128 步推演外，其余任务在滑动窗口自回归推演的每一步均执行 $L$ 次循环重拟合，以检验循环步数 $L$ 带来的测试时计算缩放效果。

## 实验关键数据

### 主实验
论文在 2 类 ODE（8 维仿射 LDS、4 维受迫 Duffing 混沌振子）和 3 类 1D 周期 PDE（Advection-Diffusion、Korteweg-De Vries、Kuramoto-Sivashinsky，空间分辨率 $N=256$）上评估；每个系统沿难度参数构造约 200 个系统实例并划分为较易的 ID（训/测单步）和未见且更难的 OOD（长程自回归推演，同时为未见系统参数与未见初始条件）。注：原文主实验结果均以趋势曲线图（Fig. 2-6、Fig. 14）呈现而未附具体数值表，下表依据正文与附录文字汇总各任务设置、参数规模与核心结论。

| 任务（类型） | OOD 划分与推演步数 | TTF 代表模型（参数量） | 对比基线（参数量） | 核心实验结论（原文图表） |
|---|---|---|---|---|
| 仿射 LDS (ODE, $d=8$) | 随机留出 53/213 个未见系统；128 步推演 | 单层短卷积线性注意力 iTTF（620 参数） | 同结构不同循环步数 $L\in\{2^1,\dots,2^7\}$ | 谱误差 $\varepsilon_{\mathrm{spec}}(k)$ 随循环数线性下降，特征值收敛到单位圆附近真值，学到的卷积核与理论闭式核高度一致（Fig. 2, 9） |
| 受迫 Duffing (ODE, 4D) | 50 个最强受迫系统 $\gamma\in[0.376,0.450]$；256 步推演 | EDMD iTTF / EDMD eTTF / MLP eTTF | 原空间逐次 DMD（test-time regression） | EDMD iTTF 随循环数单调降误差，$L=1$ 仅锁死单吸引盆而 $L=32$ 覆盖完整混沌吸引子；精确闭式求解的 EDMD eTTF 达到性能上限（Fig. 3, 14） |
| Advection-Diffusion (PDE) | $Pe=c/\nu\in[10^3,10^8]$ 上半段（$c$ 10x、$\nu$ 32x 外推）；128 步推演 | 极简 1 层 7 模态 FNO eTTF（17 参数） | 随机初始化 / 恒等初始化 / 预训练初始化 | 仅 17 参数即在 OOD 上完成上下文系统辨识，快权重反推的 $Pe$ 收敛至真值；恒等与预训练初始化随迭代逼近 fp32 机器精度（Fig. 4） |
| Korteweg-De Vries (PDE) | 80 个最低色散系统 $\beta\in[0.150,0.319]$；32 步推演 | 1 块 FNO eTTF（38K 参数，上下文 8 步） | 等参数 1 块 FNO（38K）、等深度 16 块 FNO（545K）、线性编解码回归、Persistence | FNO eTTF 在 OOD 中位 nRMSE 与 spectral nRMSE 上显著优于 38K 与 545K 固定深度 FNO，增加 $L$ 改善孤子早期误差与波数能量比（Fig. 5） |
| Kuramoto-Sivashinsky (PDE) | 50 个最大域长系统 $L_x\in[65.2,80]$；64 步推演 | 2 块 FNO eTTF（82,130 参数，上下文 64 步） | 等参数 2 块 FNO（82K）、等深度 16 块 FNO（613K）、线性编解码回归、Persistence | 随循环数 $L$ 展现强缩放与紧凑 IQR，明显领先 613K 固定深度 FNO；但过高 $L$ 会在高波数段出现能量过估计（Fig. 6） |

### 消融实验
原文围绕非线性编解码器、快权重初始化、内层预测器归纳偏置及测试时 batch 大小做了四类关键消融/对照分析：

| 消融维度 / 配置 | 涉及任务 | 关键表现与说明 |
|---|---|---|
| 去掉非线性编解码器（Test-Time Regression 基线，仅原空间或线性编解码） | Duffing、KdV、KS | 在 Duffing MLP eTTF 上，加入非线性编解码器可在相近 nRMSE 下将谱 Hellinger 误差降低近 4 倍；在 KdV/KS 上同样验证非线性隐空间提升是泛化关键 |
| 快权重初始化：恒等 / 预训练 vs 随机初始化 | Advection-Diffusion (17 参数 FNO eTTF) | 恒等与预训练初始化随迭代数超线性收敛至近 fp32 机器精度，而随机初始化即使调高内层学习率与权重衰减仍会失败（Fig. 4B） |
| 内层模型与求解器：EDMD eTTF vs EDMD iTTF vs MLP eTTF | Duffing（256 步推演） | 精确最小二乘的 EDMD eTTF 最强（性能上限），EDMD iTTF 次之，MLP eTTF 略弱于前两者——说明 MLP 归纳偏置与内层优化器调参更敏感（Fig. 3, 14） |
| 测试时同系统轨迹数（Batch Size $B\in[1,16]$）与内循环步数 $L$ | KS（FNO eTTF，OOD 16 条轨迹子集） | $B$ 越大代表测试时可用的同系统上下文示例越多，与增加 $L$ 共同降低 nRMSE 与 spectral nRMSE（Fig. 7） |

### 关键发现
- **循环深度即测试时系统辨识**：在 Advection-Diffusion 上可直接由 FNO 快权重解析反推出对流速度 $c$ 与扩散系数 $\nu$，结果显示随着内循环步数 $L$ 增加，推断出的 Péclet 数逐步收敛到 OOD 真实值，为“循环深度实现上下文动力学学习”提供了直接物理解释。
- **极高参数效率与 OOD 推演优势**：仅用 38K（KdV）和 82K（KS）参数的轻量 FNO eTTF，在同时面对未见更难方程参数与未见初始条件时，超越参数量高出 7-14 倍（545K/613K）的 16 块固定深度 FNO。
- **过迭代的高频失稳风险**：在强混沌的 KS 方程上（$L_x=80$），虽然增加循环步数 $L$ 总体降低推演误差，但能量比 $R_t(k)$ 分析表明过多迭代会令高波数模态过度充能，提示未来需要自适应早停或频谱正则。
- **iTTF 与 eTTF 的工程权衡**：eTTF 灵活性强、可适配任意可微神经算子，但依赖二阶 HVP、无法使用 `torch.compile` 且存在 batch size 依赖；iTTF 无需二阶反传、可编译加速且 batch 无关，在具备闭式更新时推理更高效。

## 亮点与洞察
- **打通 Koopman/DMD 与现代循环 Transformer 的数学桥梁**：将 DMD/EDMD 的梯度下降直接改写为带拼接输入注入与 2-tap 短卷积的线性注意力迭代，并顺带用正则化、势能梯度分裂和非线性激活统一推导出锐度控制残差、权值共享 FFN/GLU 与门控注意力，赋予常见经验设计清晰的优化视角。
- **极具说服力的“17 参数系统辨识”探针实验**：作者刻意构造了一个仅 17 参数的极简 FNO eTTF，利用 AD 方程在傅里叶空间对角化的性质直接读出快权重编码的物理无量纲数 $Pe$，把抽象的上下文学习变成了可精确检验的物理量收敛过程。
- **面向科学计算的测试时计算迁移思路**：TTF 把“训练单步预测器 + 测试时按动力学刚性/难度分配循环步数”的范式引入 ODE/PDE 代理模型；其中随机深度预训练 + 截断反向传播 + 前后向隐空间重构损失的组合，可直接迁移到流场、气象或分子动力学等其他连续场预测模型中。

## 局限与展望
- **训练与推理开销高于固定深度模型**：循环深度训练配方本身计算量偏高；eTTF 外循环需要二阶 Hessian-向量积、无法享受 `torch.compile` 加速，且内循环使用 AdamW 会带来额外的动量缓冲区显存开销，多层卷积型内层预测器开销尤为高昂。
- **eTTF 的 batch 依赖与单系统约束**：标准实现要求同一 batch 内全部窗口来自同一动力系统，否则内层梯度会把不同系统的动力学混在一起；若要 batch 无关则需 `vmap` 付出 $B\times M$ 的参数梯度代价。
- **实验规模与表格细节有限**：当前验证集中在低维 ODE 与 1D 周期 PDE（$N=256$），尚未拓展到 2D/3D 复杂几何 PDE 或真实多变量时间序列基准；此外正文与附录未给出定量汇总表，读者难以直接精确读取各方法的具体数值差距。
- **未来改进方向**：为空间延展的 PDE 推导无需二阶反传的 iTTF 闭式更新规则；基于内层损失或频谱能量比设计自适应早停与按步变深度调度，抑制 KS 等混沌系统的高波数过充能。

## 相关工作与启发
- **vs Looped Transformers for Language（如 Geiping et al., 2025）**：它们在离散语言建模中采用 prelude-recurrent-coda 与随机深度训练实现测试时推理；本文将其对应到连续动力系统的编码器-循环更新-解码器结构，并给出 DMD/EDMD 优化视角下的理论解释。
- **vs Test-Time Training（TTT，如 Sun et al., 2025; Wang et al., 2026）**：TTT 通常沿序列时间维做测试时梯度下降以更新压缩记忆；TTF 则将全上下文轨迹视为一个 batch，沿网络深度维执行梯度下降迭代，更契合非因果的科学计算与时序编码器范式。
- **vs Deep Learning EDMD / Koopa（如 Lusch et al., 2018; Liu et al., 2023）**：传统深度 EDMD 多针对单个动力系统拟合线性可观测量，而 Koopa 可视为线性预测器配最小二乘求解的特定 eTTF 特例；TTF 将其推广到跨系统预训练、支持任意非线性神经算子（如 FNO）以及隐式/显式两种循环深度实现。
- **vs Recurrent-FNO（Abdul Majid et al., 2026）**：Recurrent-FNO 同样使用权值共享的循环 FNO 块控制精度-代价权衡，但主要评估固定方程参数下的未见初始条件；本文聚焦同时面对未见更难系统参数与未见初始条件的 OOD 上下文泛化。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 DMD/EDMD、循环深度 Transformer 与测试时快权重优化统一在 TTF 框架下，理论联系与架构推导非常扎实。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 2 类 ODE 与 3 类 PDE 的 OOD 参数外推与多项机制消融，但局限于低维/1D 合成基准且缺少定量数值表格。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑从线性 toy setting 递进到非线性 PDE 与理论风险界，附录推导详尽清晰，读起来非常顺畅。
- 价值: ⭐⭐⭐⭐☆ 为轻量级、支持自适应测试时计算的科学计算与动力学基础模型提供了清晰的理论与设计蓝图。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Test-Time Accuracy-Cost Control in Neural Simulators via Recurrent-Depth](../../ICLR2026/physics/test-time_accuracy-cost_control_in_neural_simulators_via_recurrent-depth.md)
- [\[ICLR 2027\] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds](walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m.md)
- [\[ICLR 2027\] Generative Forecasting from Coarse Observations: Does Cascading Help?](generative_forecasting_from_coarse_observations_does_cascading_help.md)
- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[ICLR 2027\] Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems](identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems.md)

</div>

<!-- RELATED:END -->
