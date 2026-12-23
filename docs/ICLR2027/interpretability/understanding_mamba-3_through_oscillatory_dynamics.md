---
title: >-
  [论文解读] Understanding Mamba-3 through Oscillatory Dynamics
description: >-
  [ICLR 2027][可解释性][状态空间模型] 本文将 Mamba-3 的输入相关旋转状态转移解释为二阶欠阻尼振荡系统，通过阻尼态受控对比、从头预训练与相位因果干预证明：学习到的振荡相位不仅显著提升状态追踪能力，还通过抑制历史状态与新写入信息的同向累积并维持读写相位一致来改善长上下文语言建模与长度外推。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "状态空间模型"
  - "Mamba-3"
  - "振荡动力学"
  - "欠阻尼系统"
  - "长上下文建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/understanding_mamba-3_through_oscillatory_dynamics/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/understanding_mamba-3_through_oscillatory_dynamics/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Understanding Mamba-3 through Oscillatory Dynamics

**会议**: ICLR 2027  
**arXiv**: [2610.13341](https://arxiv.org/abs/2610.13341)  
**OpenReview**: [https://openreview.net/forum?id=UYCXBMnJQj](https://openreview.net/forum?id=UYCXBMnJQj)  
**代码**: [https://shutian-liang.github.io/oscillationmamba/](https://shutian-liang.github.io/oscillationmamba/)  
**领域**: 可解释性  
**关键词**: 状态空间模型, Mamba-3, 振荡动力学, 欠阻尼系统, 长上下文建模  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/understanding_mamba-3_through_oscillatory_dynamics/](https://papernotes.org/ICLR2027/interpretability/understanding_mamba-3_through_oscillatory_dynamics/)  

## 一句话总结
本文将 Mamba-3 的输入相关旋转状态转移解释为二阶欠阻尼振荡系统，通过阻尼态受控对比、从头预训练与相位因果干预证明：学习到的振荡相位不仅显著提升状态追踪能力，还通过抑制历史状态与新写入信息的同向累积并维持读写相位一致来改善长上下文语言建模与长度外推。

## 研究背景与动机
选择性状态空间模型（SSM）通过循环隐状态更新实现线性时间序列处理与常数显存自回归推理，是 Transformer 注意力机制的高效替代方案。在 Mamba-1 和 Mamba-2 中，状态转移由输入相关的乘性衰减主导：前者为对角衰减、后者在每个 head 内共享标量衰减，齐次传播只缩放隐状态幅值而不改变其方向。Mamba-3 进一步通过复数域转移在循环更新中引入了输入相关旋转（数据驱动的旋转位置编码），在衰减的同时旋转二维状态对，使固定系数下的齐次演化从纯衰减变为螺旋轨迹。

然而，这种旋转在“信息保留”之外究竟提供了什么计算机制，尤其是为何能帮助状态追踪与长上下文预测，此前仍缺乏清晰解释。如果仅凭直觉将其归因于“二维状态耦合”或“多了一组可学习参数”，就无法区分旋转本身带来的振荡模式与普通非振荡二阶耦合之间的本质差异，也难以弄清预训练大语言模型中的学习相位究竟在循环计算中承担什么功能。

本文从动力系统视角切入，将 Mamba-3 的离散衰减-旋转转移精确映射为连续时间二阶线性系统，使其自然落入欠阻尼振荡区间，并与临界阻尼、过阻尼等非振荡二阶系统置于同一参数化框架下受控对比；随后结合从头预训练与预训练模型上的相位干预，系统拆解振荡对状态追踪、长上下文外推与循环状态累积的因果作用。**核心 idea：将 Mamba-3 的输入相关旋转诠释为二阶欠阻尼振荡动力学，揭示振荡相位在保持二维模态几何的同时，通过调节历史状态与新写入更新之间的相长累积并维护读写相位一致性，驱动状态追踪与长上下文语言建模增益。**

## 方法详解

### 整体框架
本文并非提出全新架构，而是构建了一套“动力系统理论映射 → 受控阻尼态对比 → 预训练模型相位因果干预 → 状态累积与读写一致性诊断”的四阶段分析框架。该框架先从数学上把 Mamba-3 的衰减-旋转更新重写为二阶欠阻尼方程，再在相同二阶耦合维度下对比欠阻尼、临界阻尼和过阻尼变体，最后在预训练与从头训练的语言模型中通过多维度相位扰动与隐状态统计量定位振荡的真实机制，并将这一视角推广到 DeltaNet、KDA、MDN 等线性注意力架构。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Mamba-3 离散转移<br/>衰减 ρ_t × 输入相关旋转 R(θ_t)"] --> B["二阶欠阻尼动力学重参数化<br/>映射为连续时间二阶系统与 ω_0, ζ"]
    B --> C["阻尼态谱几何与受控对比<br/>引入 κ_t 统一欠/临界/过阻尼并测状态追踪"]
    C --> D["预训练模型相位因果干预<br/>层窗口消融与相位移除/反转/打乱"]
    D --> E["循环状态累积与读写相位一致性分析<br/>检验余弦对齐、RMS 范数与 B/C 相位匹配"]
    E --> F["动力学结论与线性注意力推广"]
```

### 关键设计

**1. 二阶欠阻尼动力学重参数化：将 Mamba-3 的衰减-旋转更新统一纳入经典阻尼振荡框架**

针对“Mamba-3 复数旋转的动力学本质不清”这一起点，作者考察单个二维旋转状态对在步长 $\Delta_t$ 内的齐次传播 $z_{t+1}=\rho_t R(\theta_t)z_t$。将衰减率定义为 $a_t=-\log\rho_t/\Delta_t$、角频率定义为 $\nu_t=\theta_t/\Delta_t$，则离散衰减-旋转正是连续生成元 $A_t^{\mathrm{rot}}=-a_t I+\nu_t J$（其中 $J^2=-I$）在区间内的精确矩阵指数流。把二维耦合一阶方程消去辅助坐标后，主状态坐标满足标准阻尼二阶微分方程：

$$\ddot{H}+2a\dot{H}+(a^2+\nu^2)H=0,\qquad \omega_0=\sqrt{a^2+\nu^2},\quad \zeta=\frac{a}{\sqrt{a^2+\nu^2}}$$

只要衰减率 $a>0$ 且角频率 $\nu\neq 0$，阻尼比就严格满足 $0<\zeta<1$，说明 Mamba-3 的齐次动力学天然处于欠阻尼振荡态：衰减因子决定包络，而学习到的相位直接控制振荡频率 $|\nu|$ 与旋转方向。这一等价转换把原本孤立的复数旋转技巧接入了经典的二阶系统谱理论，并且作者在附录中用同样的方法分析 Linear Attention、DeltaNet、Gated DeltaNet、KDA、Complex KDA 与 Momentum DeltaNet（MDN），指出前四者均无振荡模态，而 Complex KDA 与 MDN 在特定门控条件下可涌现欠阻尼模态。

**2. 阻尼态谱几何与受控对比：剥离“二维状态耦合”与“真正振荡”的贡献**

仅在 Mamba-3 上去掉旋转无法排除“只要耦合两个状态维度就有效”的混淆因素。为此，作者在二阶系统里引入共享谱中心 $-a_t$ 周围的模态控制参数 $\kappa_t$，将连续生成元统一写成：

$$A_t(\kappa_t)=\begin{bmatrix}0 & 1 \\ -(a_t^2-\kappa_t) & -2a_t\end{bmatrix},\qquad \lambda_\pm = -a_t \pm \sqrt{\kappa_t}$$

固定相同状态维度、步长与输入输出接口，令 $\kappa_t=-\nu_t^2<0$ 恢复 Mamba-3 的欠阻尼态，$\kappa_t=0$ 得到临界阻尼，$\kappa_t=r_t^2\in(0,a_t^2)$ 得到过阻尼。理论谱分析进一步表明，在固定自然频率 $\omega_0$ 时，过阻尼的两个实特征值分离，快模态相对慢模态以指数速度消失，导致渐近模态坍缩；临界阻尼衰减最快且传播算子渐近退化为秩 1；唯独欠阻尼拥有一对模长相等的共轭复特征值（$|\mu_+|=|\mu_-|=e^{-a\Delta}$），在统一径向衰减下保持二维长度与夹角几何不坍缩，为循环状态追踪提供了持久的二维表征空间。

**3. 预训练模型相位因果干预：定位学习相位在不同语言任务与长上下文中的依赖程度**

为了验证振荡在真实大语言模型中究竟服务于哪类能力，作者在官方预训练 1.5B Mamba-3（SISO 与 MIMO）上设计了两层因果干预。第一层是跨任务层窗口消融：沿模型深度滑动连续层窗口并将窗口内旋转角置零，对比依赖局部事实回忆的 Relation 任务与依赖广域语境的 LAMBADA 任务，以检验相位依赖是否具有任务选择性。

第二层是长上下文 PG-19 上的细粒度相位结构扰动：在保持衰减因子完全不变的前提下，分别执行相位打乱（在每个 head 和 token 内随机置换不同旋转对的相位增量）、相位移除（全部旋转角置零）和相位反转（相位增量取负），并以衰减置换（层内 head 间循环置换衰减系数、保留相位）作为参照基线。这组对比能直接区分“相位存在本身”“相位与特定状态对的绑定关系”以及“旋转方向”各自的因果贡献。

**4. 循环状态累积与读写相位一致性分析：揭示旋转调节记忆写入与读取的底层机制**

针对“为何相位移除会让长上下文困惑度飙升数十倍”这一现象，作者从写入累积和读写对齐两个角度对循环隐状态做定量诊断。在状态更新 $S_t=\alpha_t S_{t-1}+U_t$ 中，分别测量保留历史与新写入项的 Frobenius 余弦相似度 $c_t$ 以及隐状态的 RMS 范数；结合稳态常输入推导 $\|z_\infty\|=\|u\|/|1-\rho e^{i\theta}|$ 可见，纯实衰减在 $\rho\approx 1$ 时会沿同一方向不断相长叠加导致范数膨胀，而旋转通过不断改变历史状态方向，用复数间隙 $|1-\rho e^{i\theta}|$ 替代纯径向间隙 $1-\rho$ 来抑制过度累积。

此外，为了检验写入矩阵 $B$ 与读出矩阵 $C$ 是否依赖共享的相位坐标系，作者在 64K 窗口前段保持原生相位演化，仅在最后 100 个预测 token 上分别移除 $B$ 侧旋转、$C$ 侧旋转或同时移除两侧旋转。通过观察单侧移除的剧烈退化与双侧同步移除后的显著恢复，直接验证了循环记忆访问对读写相位一致性的强依赖。

### 损失函数 / 训练策略
本文的受控实验包含三条标准训练/评测协议：在状态追踪任务（Parity、Mod 3、无括号模算术）上采用序列长度课程学习（最大长度从 40 线性增至 160，测试长度外推至 224），使用 AdamW 训练 $10^4$ 步、batch size 256、$d_{\mathrm{model}}=d_{\mathrm{state}}=64$，其中 Parity/Mod 3 用 1 层、模算术用 3 层，过阻尼变体通过 $r_t=c a_t\tanh(\nu_t)$ 保证严格处于过阻尼谱区。在从头语言模型预训练上，采用 Mamba-3 MIMO（187M 为 12 层 $d_{\mathrm{model}}=768$，444M 为 24 层 $d_{\mathrm{model}}=1024$，均设 $d_{\mathrm{state}}=128$、MIMO rank 4、Llama-3.1 tokenizer），在 FineWeb-Edu 100B tokens 上以 2K 上下文长度训练，仅切换旋转通道比例为 $0$（无振荡）或 $0.5$（默认振荡），使用 BF16 混合精度与余弦学习率调度。预训练模型干预则直接在官方 1.5B SISO/MIMO checkpoint 上按 PG-19 窗口协议（每窗口仅计分最后 100 tokens，隐状态统计跳过前 2,000 tokens 瞬态）执行。

## 实验关键数据

### 主实验
在状态追踪受控实验中（测试长度 224），欠阻尼（Mamba-3）在三项任务上全面领先所有非振荡二阶变体及静态/无旋转基线：

| 模型 / 阻尼态 | Parity (Scaled Acc %) | Mod 3 (Scaled Acc %) | Arith. w/o Brackets (Scaled Acc %) |
|---------------|-----------------------|----------------------|------------------------------------|
| Mamba-2 | 3.91 | 0.04 | 36.76 |
| Mamba-3 w/o rotation | 3.03 | 0.78 | 48.95 |
| Mamba-3 w/ Static rotation | 4.05 | 0.85 | 25.49 |
| Overdamped | 3.27 | 0.58 | 81.60 |
| Critically Damped | 3.22 | 0.32 | 1.97 |
| **Underdamped (Mamba-3)** | **100.0** | **95.26** | **95.68** |

在 FineWeb-Edu 100B tokens（2K 训练长度）从头预训练对比中，振荡变体在两个规模上均取得更低的验证集与 LAMBADA 困惑度，并在 444M 规模上同步显现出 LongBench-E 与标准下游任务的明显增益：

| 参数规模 | 动力学配置 | FW-Edu PPL ↓ | LAMBADA PPL ↓ | LAMBADA Acc ↑ | 标准基准均分 ↑ | LongBench-E 均分 ↑ |
|----------|------------|--------------|---------------|---------------|----------------|--------------------|
| 187M | w/o oscillation | 16.32 | 38.04 | 31.73 | 43.63 | 9.76 |
| 187M | **w/ oscillation** | **16.18** | **32.97** | **33.59** | 43.43 | 9.53 |
| 444M | w/o oscillation | 12.68 | 18.38 | 41.01 | 50.18 | 10.61 |
| 444M | **w/ oscillation** | **12.60** | **17.19** | **42.83** | **51.08** | **13.22** |

在 PG-19 长上下文外推（最高 64K）上，振荡模型在 187M 与 444M 均持续低于无振荡模型，且 444M 在 16K–64K 处的优势显著拉大；在 CodeParrot、MATH-Hard、TriviaQA 与 SlimPajama 的 4K 外推评测中，444M 振荡模型在全部 4 个数据集上均获得更低困惑度（187M 在其中 3 个更低、仅 MATH-Hard 略高）。

### 消融实验
在官方预训练 1.5B Mamba-3（SISO 与 MIMO）上执行 PG-19 相位结构干预，结果表明学习相位对长上下文预测至关重要，且 SISO 上退化随长度急剧放大：

| 模型 | 干预方式 | 2K PPL | 16K PPL | 64K PPL |
|------|----------|--------|---------|---------|
| SISO | Native | 21.09 | 21.41 | 20.60 |
| SISO | Decay permutation | 114.52 (5.43×) | 126.51 (5.91×) | 125.27 (6.08×) |
| SISO | Phase shuffle | 50.24 (2.38×) | 96.05 (4.49×) | 149.37 (7.25×) |
| SISO | Phase removal | 67.99 (3.22×) | 285.66 (13.34×) | 851.49 (41.33×) |
| SISO | Phase reversal | 152.27 (7.22×) | 597.91 (27.93×) | 1526.52 (74.10×) |
| MIMO | Native | 21.12 | 21.47 | 20.52 |
| MIMO | Decay permutation | 25.87 (1.22×) | 25.94 (1.21×) | 24.89 (1.21×) |
| MIMO | Phase shuffle | 64.43 (3.05×) | 70.44 (3.28×) | 65.72 (3.20×) |
| MIMO | Phase removal | 197.17 (9.34×) | 320.40 (14.92×) | 309.36 (15.08×) |
| MIMO | Phase reversal | 74.34 (3.52×) | 78.76 (3.67×) | 73.89 (3.60×) |

进一步统计 PG-19 隐状态与最后 100 token 读写相位干预结果如下：

| 诊断实验 | SISO（原生 → 干预） | MIMO（原生 → 干预） | 说明 |
|----------|---------------------|---------------------|------|
| 历史-更新余弦相似度 (16K / 64K) | 0.293 → 0.429 / 0.294 → 0.474 | 0.241 → 0.488 / 0.242 → 0.499 | 去相位后同向累积显著增强 |
| 隐状态 RMS 范数 (16K / 64K) | 7.635 → 8.899 / 7.621 → 9.437 | 10.073 → 12.022 / 10.078 → 12.047 | 去相位导致状态幅值持续膨胀 |
| 仅移除写入 $B$ 相位 (64K PPL) | 20.60 → 186.28 (9.04×) | 20.52 → 100.41 (4.89×) | 单侧破坏读写坐标系 |
| 仅移除读出 $C$ 相位 (64K PPL) | 20.60 → 250.90 (12.18×) | 20.52 → 117.68 (5.74×) | 单侧破坏读写坐标系 |
| 同时移除 $B$ 与 $C$ 相位 (64K PPL) | 20.60 → 42.79 (2.08×) | 20.52 → 59.46 (2.90×) | 恢复局部一致性后大幅回血 |

### 关键发现
- **欠阻尼振荡与输入相关性缺一不可**：在相同二阶耦合结构下，过阻尼虽然在无括号算术上拿到 81.60%，但在 Parity（3.27%）和 Mod 3（0.58%）上彻底失败，临界阻尼在三项任务上几乎全军覆没；而固定旋转（Static rotation）同样无法完成计数。附录对二维状态对的可视化显示，Mamba-3 学到了近似理想的模计数相位码：输入 0 几乎不旋转（Parity $0.50^\circ$、Mod 3 $0.21^\circ$），输入 1 则旋转接近 $180^\circ$（$179.51^\circ$）或 $120^\circ$（$119.78^\circ$）。
- **相位对上下文推理高度敏感，但对局部事实回忆影响很小**：层窗口相位移除在 LAMBADA 上引发显著掉点且随移除层数增多而加剧，而在 Relation 事实预测上变化轻微，甚至移除部分中间层相位时偶有小幅上升。
- **规模效应明显**：187M 时振荡主要体现在困惑度与长度外推优势，LongBench-E 与标准下游均分与无振荡持平；扩到 444M 后，LongBench-E 均分从 10.61 跃升至 13.22（尤其在 SAMSum 10.36→19.61、TREC 11.00→18.33、LCC 19.58→28.58、RepoBench-P 17.19→24.31 等长程摘要/代码/少样本任务上提升突出）。
- **旋转通过抑制相长累积稳住长程状态**：预训练模型移除相位后，保留历史与新写入的余弦对齐度与 RMS 范数同步上升，与理论推导的复数间隙调节效应一致；但从头训练的无振荡模型也能在 64K 保持稳定困惑度，说明振荡是提升长上下文质量的强增益机制，而非长度外推稳定性的唯一必要条件。

## 亮点与洞察
- **优雅的物理-序列建模统一视角**：把 Mamba-3 离散复数旋转精确写成二阶欠阻尼微分方程并构造 $\kappa_t$ 单参数谱族，使“欠阻尼 vs 临界阻尼 vs 过阻尼”成为严格同构的受控消融，避免了对架构差异的牵强归因。
- **直指机制的读写相位一致性实验**：仅在 64K 序列最后 100 token 分别移除 $B$、$C$ 或同时移除两者，用极干净的“单侧崩溃、双侧回血”反事实结果证明了旋转不仅是状态正则化，更是模型动态维护的读写坐标编码。
- **可迁移的架构设计维度**：附录将同一齐次二阶分析推广至 DeltaNet、Gated DeltaNet、KDA、Complex KDA 和 MDN，清晰指出衰减控制“保留多少信息”、振荡相位控制“如何组合与寻址信息”，为在线性注意力中系统性引入可控欠阻尼模态提供了直接理论路线。

## 局限与展望
- **理论分析聚焦于区间冻结的齐次传播**：二阶等价推导与谱几何证明假设单步内系数冻结且忽略外部输入项 $U_t$，尚未完整刻画多步时变输入耦合下的非线性共振或相位同步现象。
- **从头预训练规模与训练长度受限**：受控预训练仅覆盖 187M 和 444M 参数、100B tokens 及 2K 训练上下文；虽然 444M 已显现下游长上下文跃升，但在数十亿参数、长上下文续训（如 32K/128K）场景下振荡的边际收益仍待验证。
- **无振荡模型的稳定外推机制尚待解释**：作者明确指出，从头训练的无振荡模型虽然困惑度较差，但并未像预训练模型去相位那样崩溃，其自身如何通过衰减分配或写入正交化控制状态范数仍是开放问题。
- **改进方向**：结合 Complex KDA 或 MDN 的分析，在主流线性注意力架构中设计显式可调阻尼比 $\zeta_t$ 的轻量振荡模块，并在长上下文续训与真实检索/推理任务上验证其性价比。

## 相关工作与启发
- **vs LinOSS / D-LinOSS / CoRNN**：这些工作直接从谐振子或带耗散的二阶振荡器出发构建新的状态空间模型或 RNN；本文不另起炉灶，而是反向将主流的 Mamba-3 纳入二阶欠阻尼框架，并首次在大规模语言模型预训练与 1.5B 预训练权重干预上验证振荡的语言建模机制。
- **vs Selective RoPE 与负特征值线性 RNN（Grazzi et al., 2025）**：已有工作证明复数或负特征值能突破正谱线性 RNN 的状态追踪瓶颈并改善长度外推；本文进一步区分了实谱二阶耦合（过阻尼/临界阻尼）与复谱欠阻尼振荡，并在自然语言隐状态上量化了相位对相长累积和读写一致性的调节作用。
- **vs Mamba 长度外推与状态范数控制研究（Lu et al., 2025; Shen et al., 2026）**：前人发现循环状态范数增长是 Mamba 长度外推失效的关键诱因；本文补充了“输入相关相位旋转可通过复数间隙 $|1-\rho e^{i\theta}|$ 在不牺牲保留率 $\rho$ 的情况下抑制范数膨胀”这一内生机制。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 以二阶欠阻尼动力学统一解释 Mamba-3 旋转与线性注意力演化，视角凝练且直击本质。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖状态追踪受控消融、187M/444M 100B tokens 从头预训练以及 1.5B 多维因果干预，证据链闭合。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰克制，实验设计与理论假设环环相扣，读起来非常顺畅。
- 价值: ⭐⭐⭐⭐☆ 为 SSM 与线性注意力架构把“振荡相位”确立为独立于衰减的一等设计维度，启发意义强。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Is One Layer Enough? Understanding Inference Dynamics in Tabular Foundation Models](../../ICML2026/interpretability/is_one_layer_enough_understanding_inference_dynamics_in_tabular_foundation_model.md)
- [\[ICLR 2027\] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks](multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks.md)
- [\[ICLR 2026\] Concept-TRAK: Understanding how diffusion models learn concepts through concept attribution](../../ICLR2026/interpretability/concept-trak_understanding_how_diffusion_models_learn_concepts_through_concept_a.md)
- [\[ICLR 2027\] Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data](subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait.md)
- [\[ICML 2026\] Memorization Dynamics of Fill-in-the-Middle Pretraining](../../ICML2026/interpretability/memorization_dynamics_of_fill-in-the-middle_pretraining.md)

</div>

<!-- RELATED:END -->
