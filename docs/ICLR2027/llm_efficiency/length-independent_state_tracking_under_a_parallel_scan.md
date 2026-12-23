---
title: >-
  [论文解读] Length-Independent State Tracking Under a Parallel Scan
description: >-
  [ICLR 2027][LLM效率][状态追踪] 本文证明在有限精度扰动下，所有仿射循环网络（SSM、线性注意力、门控线性 RNN）至多只能以长度无关的方式实现定长后缀自动机，并提出基于离散转移表组合的非仿射并行扫描架构 NFSM，在代数群、幺半群和文本状态追踪任务上实现可认证的任意长度零误差追踪。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "状态追踪"
  - "并行扫描"
  - "有限精度"
  - "神经有限状态机"
  - "线性循环神经网络"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/length-independent_state_tracking_under_a_parallel_scan/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/length-independent_state_tracking_under_a_parallel_scan/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Length-Independent State Tracking Under a Parallel Scan

**会议**: ICLR 2027  
**arXiv**: [2609.32447](https://arxiv.org/abs/2609.32447)  
**OpenReview**: [https://openreview.net/forum?id=U4SXtm1SBf](https://openreview.net/forum?id=U4SXtm1SBf)  
**代码**: [https://julienbrandoit.github.io/length-independent-state-tracking/](https://julienbrandoit.github.io/length-independent-state-tracking/)  
**领域**: LLM 效率  
**关键词**: 状态追踪, 并行扫描, 有限精度, 神经有限状态机, 线性循环神经网络  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/length-independent_state_tracking_under_a_parallel_scan/](https://papernotes.org/ICLR2027/llm_efficiency/length-independent_state_tracking_under_a_parallel_scan/)  

## 一句话总结
本文证明在有限精度扰动下，所有仿射循环网络（SSM、线性注意力、门控线性 RNN）至多只能以长度无关的方式实现定长后缀自动机，并提出基于离散转移表组合的非仿射并行扫描架构 NFSM，在代数群、幺半群和文本状态追踪任务上实现可认证的任意长度零误差追踪。

## 研究背景与动机
状态追踪（state tracking）要求模型在序列输入不断到达时持续维护并更新内部记忆变量，是代词消解、代码执行追踪和部分可观测环境信念维护的基础。现代高效序列模型——包括 Mamba 等状态空间模型（SSM）、DeltaNet 等线性注意力以及 minGRU 等门控线性 RNN——为了绕过传统 RNN 的 $O(L)$ 串行训练深度，普遍采用关于隐状态的仿射递推 $h_t = A_{x_t} h_{t-1} + b_{x_t}$，从而借助并行扫描（parallel scan）将计算深度压低到 $O(\log L)$。已有理论工作在精确算术或对数精度假设下表明，引入负特征值、酉转移、Householder 乘积或列 one-hot 字典（如 Mamba-、AUSSM、PD-SSM）可以显著扩展仿射递推的理论表达能力，甚至覆盖任意有限自动机。

然而，一旦落到真实硬件的有限精度与梯度训练环境中，这些模型在训练长度附近表现良好，超出训练长度几百步后便迅速崩塌到随机水平。本文指出，这种崩塌并非单纯的优化问题，而是有限精度与仿射结构之间无法消除的几何冲突：浮点舍入和并行扫描本身的运算重排会在每一步向隐状态注入有界扰动 $\eta > 0$。要让有限状态追踪在固定精度下对任意长度都保持正确（即长度无关），单步更新必须同时做到两件事——在每个状态单元内部收缩以抹除上一步的数值误差，同时在全局保持不同状态单元彼此分离。但仿射递推在空间上只提供单一速率 $A_w$：谱半径 $\rho(A_w) \ge 1$ 会让扰动不断累积放大，而 $\rho(A_w) < 1$ 在压缩误差的同时也会以指数速度抹平不同状态间的距离，导致任何宽度或深度的仿射循环网络都无法在有限精度下追踪非定长（nondefinite）自动机。

面对这一限制，本文换了一个视角重新审视并行扫描：并行扫描真正要求的不是「更新映射必须仿射」，而是「复合映射拥有有界比特表示与低成本合并算法」。如果让非线性直接作用在上一时刻的隐状态上，构造出具有精确恢复（exact restoration）能力的多稳态吸引子动力学，每个输入符号在吸引子索引上就等价于一张离散转移表。**核心 idea：提出神经有限状态机（NFSM），用作用于隐状态的 argmax 恢复算子配合输入生成的 logit 矩阵直接学习离散转移表，在以整数查表（gather）完成 $O(\log L)$ 精确并行扫描的同时，在每一步彻底消除数值扰动，实现任意有限自动机的长度无关追踪。**

## 方法详解

### 整体框架
本文先从理论上给出有限精度下长度无关状态追踪的充要条件，再据此构造出满足并行扫描预算的非仿射循环模块 NFSM。在一个 NFSM 层中，输入 token 经共享骨干网络编码后送入 $r$ 个并行运行的头（head）；每个头根据当前输入生成一张 $d_i \times d_i$ 的 logit 矩阵，通过列向 `argmax` 抽取该输入对应的离散转移表，再用 $O(\log L)$ 深度的并行扫描对整条序列的转移表做精确整数查表合并，得到每一步的吸引子索引并查表输出对应的值向量。对于状态因子相互依赖的复杂任务，只需将多个 NFSM 层串联堆叠（并在层间加入宽度为 2 的因果卷积），使上层转移表依赖下层当前和前一步的吸引子输出，从而形成类似 Krohn-Rhodes 分解的级联结构。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入序列与编码<br/>(token embedding + 骨干)"] --> B["精确恢复单头更新<br/>输入生成 logit 矩阵 θ_x → 列向 argmax 得转移表 σ_x"]
    B --> C["转移表并行扫描<br/>O(log L) 深度精确 gather 合并 σ_y ∘ σ_x"]
    C --> D["多头直积与多层级联<br/>并行头拆分状态通道 / 堆叠层传递依赖"]
    D --> E["直通 Gumbel-Softmax 训练<br/>前向全整数索引 + 反向伴随扫描与首错加权"]
    E --> F["输出状态预测与<br/>可提取认证的转移表"]
```

### 关键设计

**1. 有限精度双速率定理与精确恢复单头更新：同时实现局部误差抹除与全局状态分离**

在每一步存在幅度不超过 $\eta$ 的扰动下，长度无关实现等价于在隐空间中存在有界可解码区域 $U = \bigsqcup_{q \in Q} U_q$，使得对任意状态 $q$ 与符号 $x$ 都满足 $\Phi_x(U_q) \oplus \bar{B}_\eta \subseteq U_{\delta_x(q)}$。这意味着单步映射必须兼顾两个方向相反的几何要求：单元内部直径至少收缩 $2\eta$（局部收缩），不同目标单元之间至少保持 $2\eta$ 距离（全局分离）。仿射递推对信号差和误差施加同一个线性算子 $A_w$，无法兼得二者，因此在 $\rho(A_w) < 1$ 时至多实现只依赖固定长度后缀的定长自动机（definite automata），且堆叠任意多层非线性 MLP 也无法改变每层时间递推的仿射本质，稳健容量仍为 0。

为打破单速率局限，NFSM 的单个头在 $\mathbb{R}^d$ 上维护以标准基向量 $\mathbf{1}_1, \dots, \mathbf{1}_d$ 为吸引子的多稳态动力学。输入 $x$ 经线性映射生成 logit 矩阵 $\theta_x \in \mathbb{R}^{d \times d}$，单步更新同时包含执行与恢复两个环节：

$$\Phi_x(h) = \mathrm{rd}\bigl(\theta_x \, \mathrm{rd}(h)\bigr), \qquad \mathrm{rd}(h) \coloneq \mathbf{1}_{\arg\max_j \mathbf{1}_j^{\mathsf{T}} h}$$

其中内层 $\mathrm{rd}$ 将带有扰动的上一时刻隐状态拉回其所在吸引子锥的基向量 $\mathbf{1}_k$，与 $\theta_x$ 相乘后取该矩阵的第 $k$ 列作为转移打分，外层 $\mathrm{rd}$ 再取最大分量位置 $\sigma_x(k) = \arg\max_j (\theta_x)_{jk}$ 并直接复位到基向量 $\mathbf{1}_{\sigma_x(k)}$。这种「先四舍五入复位、再查表跳转」的非仿射机制在一步之内彻底抹除数值漂移（局部收缩率为 0），而不同基向量之间天然保持固定欧氏距离；只要 $\theta_x$ 每列的 logit 间隔大于数值误差的两倍，转移表就会在任意长度下严格不变。

**2. 转移表并行扫描：用有界表示预算替代仿射假设，实现零漂移 $O(\log L)$ 扫描**

传统观点认为只有仿射递推才能使用并行扫描，但本文指出并行扫描真正依赖的只是复合映射集合 $M_\Phi$ 具有有界比特表示 $\zeta: M_\Phi \to \{0,1\}^b$ 和低成本合并算法。而且，浮点加法与乘法并不满足严格结合律，仿射模型在并行扫描树上重排运算顺序本身就会制造新的数值误差，进一步暴露出无恢复机制的脆弱性。

NFSM 将每个符号的更新直接表示为 $d$ 个吸引子索引上的转移表 $\sigma_x \in T_d$（全变换幺半群）。一张表只需 $b = d\lceil\log_2 d\rceil$ 比特（逼近信息论下界 $\lceil d\log_2 d\rceil$），两张表的复合 $(\sigma_y \circ \sigma_x)(k) = \sigma_y(\sigma_x(k))$ 仅是一次 $O(d)$ 复杂度的整数索引 `gather` 操作。由于整条序列的局部转移表可以按输入完全并行生成，再利用 $O(\log L)$ 深度扫描树合并，且整数查表严格满足结合律，因此并行扫描轨迹与串行递推逐比特完全一致，彻底消除了扫描本身引入的精度损失。

**3. 多头直积与多层级联：低成本扩展大状态空间与复杂依赖**

如果用单个头直接追踪大型自动机（例如阶数为 7920 的 Mathieu 群 $M_{11}$），$d^2$ 规模的 logit 矩阵开销会迅速膨胀。NFSM 通过两种正交结构压缩状态表示：层内设置 $r$ 个独立更新的头，各维护 $d_i$ 个吸引子索引，将联合状态表示为直积空间 $\prod_i \{1,\dots,d_i\}$ 中的元组，使表示预算和 logit 数从指数级降为各头之和（$\sum_i d_i^2$）。例如对 $n$ 元置换群 $S_n$，可用 $n-1$ 个各含 $n$ 状态的头分别追踪每个元素的去向，无需构建 $n!$ 维的单头。

当不同状态分量之间存在单向或时序依赖（如文本任务中先解析句首人名再决定交换哪两位人物的物品）时，单层直积无法表达这种耦合。NFSM 通过堆叠多层形成级联结构：下层并行扫描完成后，其吸引子对应的值向量经宽度为 2 的因果卷积（保留相邻两步信息以防非单射重置丢失上一步状态）送入上层，上层据此生成条件转移表并再执行一次 $O(\log L)$ 并行扫描。$s$ 层堆叠的总并行深度为 $O(s \log L)$，既保留扫描效率又具备类似 Krohn-Rhodes 级联的表达力。

**4. 直通 Gumbel-Softmax 训练与可验证转移表提取**

由于 `argmax` 不可微，NFSM 在训练阶段采用直通（straight-through）Gumbel-Softmax 估计器：前向传播对按温度 $\nu$ 缩放的 logit 加上独立标准 Gumbel 噪声后仍取硬 `argmax`，保证前向全程维持离散整数表与精确扫描；反向传播则通过反向并行扫描计算列 one-hot 转移矩阵的伴随梯度 $\lambda_t(k) = \bar{g}_t(k) + \lambda_{t+1}(\sigma_{t+1}(k))$，并仅用 softmax 雅可比更新当前轨迹实际命中的那一列 logit。

在推理阶段去掉 Gumbel 噪声后，NFSM 的每一层都可以对有限字母表直接逐符号提取真实的离散转移表。通过从初始联合索引出发广度优先遍历全部可达状态并核对读出结果，可以在有限时间内完成对模型任意长度正确性的数学认证，而不必像仿射模型那样依赖有限长度上的抽样外推。

### 损失函数 / 训练策略
所有模型在共享的 128 维骨干上使用 AdamW 优化器（学习率 $10^{-3}$ 余弦衰减至 $10^{-4}$，权重衰减 $10^{-4}$，梯度裁剪 1.0）训练，代数任务批大小 256、序列长度 64，文本任务 TSO 批大小 64、序列长度 256，NFSM 采样温度 $\nu = 0.5$。状态追踪训练的一个关键细节是「首错后衰减掩码」：一旦序列在位置 $t^\star$ 出现首个状态错误，后续错误多由错误前驱状态连带造成，因此对 $t > t^\star$ 的交叉熵按 $e^{-\lambda(t - t^\star)}$（$\lambda = 3$）指数降权，将梯度集中在真正出错的转移上。此外，NFSM 在首错位置额外加入探索正则项 $\mathcal{E}^{(b)}$，惩罚对应 logit 列标准差超出 Gumbel 噪声标准差 $\sigma_G = \pi/\sqrt{6}$ 的部分，防止错误列过早锐化而停止探索：

$$\mathcal{L} = \frac{1}{B} \sum_{b=1}^{B} \left[ \frac{\sum_t w_t^{(b)} \mathrm{CE}(q_t^{(b)})}{\sum_t w_t^{(b)}} + \mathrm{CE}(a^{(b)}) + \beta_s \mathcal{E}^{(b)} \right], \qquad w_t^{(b)} = e^{-\lambda(t - t^\star)_+} \kappa_{q_t^{(b)}}$$

其中 $\kappa_q$ 为类别平衡权重，$\mathrm{CE}(a^{(b)})$ 仅用于 TSO 末尾问答，$\beta_s$ 从 0.03 余弦衰减至 0.003。基线模型采用相同损失（不含 $\mathcal{E}^{(b)}$）。

## 实验关键数据

### 主实验
实验在三类基准上对比 1 层（代数任务）或 2 层（TSO）NFSM 与三个 4 层、隐状态宽度 256 的仿射基线：Mamba-（收缩分支 $\rho < 1$）、AUSSM（等距分支 $\rho = 1$）和 PD-SSM（输入端 hardmax 选字典但隐状态仍收缩 $\rho < 1$）。下表汇总各模型在 5 个随机种子上的中位失效长度 $L_{\max}$（基线按准确率跌破 90% 计，NFSM 按更严格的跌破 100% 计；`×` 表示全部 5 个种子均未学会；`†` 表示提取出的转移表与目标自动机完全同构，已认证对任意长度成立）。

| 任务（可达状态数） | 类型 | NFSM（1/2 层） | Mamba-（4 层） | AUSSM（4 层） | PD-SSM（4 层） |
|---|---|---|---|---|---|
| $\mathbb{Z}_2$ (2) | 阿贝尔群 | $\ge 1\text{M}^\dagger$ (5/5) | 4352 (5/5) | 144 (5/5) | 110 (5/5) |
| $\mathbb{Z}_{16}$ (16) | 阿贝尔群 | $\ge 1\text{M}^\dagger$ (5/5) | 85 (4/5) | 135 (5/5) | 98 (5/5) |
| $S_3$ (6) | 非阿贝尔群 | $\ge 1\text{M}^\dagger$ (5/5) | 186 (5/5) | 128 (5/5) | 133 (5/5) |
| $S_4$ (24) | 非阿贝尔群 | $\ge 1\text{M}^\dagger$ (5/5) | 105 (4/5) | 89 (5/5) | 131 (5/5) |
| $A_5$ (60) | 不可解单群 | $\ge 1\text{M}^\dagger$ (5/5) | $\times$ (0/5) | 82 (5/5) | 187 (5/5) |
| $M_{11}$ (7920) | 不可解 Mathieu 群 | $\ge 32\text{k}^\dagger$ (5/5) | $\times$ (0/5) | $\times$ (0/5) | $\times$ (0/5) |
| $\mathrm{DFF}_5$ (3) | 定长触发器（5 步） | $\ge 1\text{M}^\dagger$ (5/5) | $\ge 1\text{M}$ (5/5) | 96 (5/5) | $\ge 256\text{k}$ (5/5) |
| $\mathrm{FF}$ (3) | 非定长触发器 | $\ge 1\text{M}^\dagger$ (5/5) | 178 (5/5) | 119 (5/5) | 133 (5/5) |
| $\mathrm{TSO}_3$ (44) | 文本物体追踪 | $\ge 1\text{M}$ (5/5) | 1501 (2/5) | $\times$ (0/5) | 363 (5/5) |
| $\mathrm{TSO}_4$ (202) | 文本物体追踪 | $\ge 1\text{M}$ (5/5) | $\times$ (0/5) | $\times$ (0/5) | 1922 (1/5) |
| $\mathrm{TSO}_5$ (1132) | 文本物体追踪 | $\ge 128\text{k}$ (5/5) | $\times$ (0/5) | $\times$ (0/5) | 321 (1/5) |

（注：`≥32k` 与 `≥128k` 受单张 GPU 显存上限而非准确率下降限制。）

### 消融实验
论文通过「多头提取认证」与「种子间失效长度方差分析」验证了多头因式分解的有效性以及仿射基线外推长度的不可预测性（详见附录表 5 与表 6）：

| 任务 | NFSM 多头配置 $(d_i)$ | 联合索引总数 $\prod d_i$ | 提取到的可达索引 / 任务状态 | 认证结果 | 仿射基线最佳种子跨度 $[\min; \max]$ |
|---|---|---|---|---|---|
| $\mathbb{Z}_2$ | $(2)$ | 2 | 2 / 2 | 5/5 种子精确同构 | Mamba-: $[326; \ge 512\text{k}]$ |
| $S_3$ | $(3, 2)$ | 6 | 6 / 6 | 5/5 种子精确同构 | AUSSM: $[100; 216]$ |
| $S_4$ | $(4, 3, 2)$ | 24 | 24 / 24 | 5/5 种子精确同构 | PD-SSM: $[101; 171]$ |
| $A_5$ | $(5, 12)$ | 60 | 60 / 60 | 5/5 种子精确同构 | PD-SSM: $[141; 288]$ |
| $M_{11}$ | $(11, 11, 11, 11)$ | 14,641 | 7,920 / 7,920 | 5/5 种子精确同构 | 全基线未收敛 |
| $\mathrm{FF}$ | $(3)$ | 3 | 3 / 3 | 5/5 种子精确同构 | Mamba-: $[143; 1738]$ |

### 关键发现
- **定长边界（$\mathrm{DFF}_5$ vs $\mathrm{FF}$）精准验证定理 4.1**：$\mathrm{DFF}_5$ 强制每 5 步内必出现一次重置或置位，属于定长自动机；收缩分支的 Mamba- 和 PD-SSM 在其上分别坚持到 $\ge 1\text{M}$ 和 $\ge 256\text{k}$ 步不失效，但一旦换成允许任意长恒等输入的 $\mathrm{FF}$，两者立刻在 178 和 133 步失效；而等距分支的 AUSSM 因为无法抑制扰动累积，在两个任务上均在约百步内失效。
- **隐空间 PCA 几何直击两种失效模式**：在 $\mathbb{Z}_5$ 恒定输入 $(+1)^T$ 下，Mamba- 的 5 个状态簇在约 100 步后坍缩到分类边界上的单一点（丧失全局分离），AUSSM 的状态簇虽未坍缩却逐渐交错混杂（丧失局部收缩），而 NFSM 在所有时间窗口内始终锁定 5 个离散吸引子点。
- **多头自动学出代数商结构与可解释寄存器**：在 $S_3$ 上，$(3, 2)$ 两头自发学会一头追踪元素 1 的像、另一头追踪置换奇偶性；在 $M_{11}$ 上，4 个 11 态头恰好遍历 14,641 个联合索引中合法的 7,920 个群元素，无冗余状态。在 2 层 $\mathrm{TSO}_4$ 上，第 2 层各头分别精确追踪每个物品的当前持有者，第 1 层则协同充当句法解析器传递句首主语。
- **并行扫描实际运行高效**：在单张 A100 上测试训练步（前向+反向），当 $d = 16$、序列长度从 $2^6$ 增至 $2^{17}$ 时，NFSM 的并行扫描比串行循环快得多且在四种模型中最快；在 $L = 2^{12}$、$d \in [4, 64]$ 时同样最快，虽然因需计算 $d^2$ 个 logit 随 $d$ 增长快于对角模型，但在全部测试宽度下仍快于同样计算 $d \times d$ 矩阵的 PD-SSM。

## 亮点与洞察
- **把「并行扫描兼容性」从仿射限制重构为「表示预算」**：论文跳出线性/仿射递推的思维定式，指出并行扫描只需要复合映射可压缩到有界比特并在低成本内合并，这一视角直接统一了整数转移表扫描与连续状态恢复。
- **揭示收缩型线性 RNN 的「未声明上下文窗口」**：作者把有限精度下的几何衰减转化为极具实践意义的推论——任何基于收缩仿射递推的语言模型都存在一个由学得门控和浮点底噪共同决定的隐式有效窗口，且超窗后静默退化，没有任何溢出信号。
- **从「抽样外推」升级到「形式化认证」**：由于 NFSM 推理时每步严格执行离散转移表，训练后的有限自动机可以直接从权重中无损提取并穷举验证，这在神经序列模型中非常罕见，也为神经符号可解释性及长程控制（如 POMDP 强化学习中的持久信念状态）提供了直接可迁移的模块。

## 局限与展望
- **仅覆盖有限状态追踪，无法处理无界记忆**：理论与架构都建立在有限变换幺半群 $T_n$ 上，像无模计数、任意深度括号匹配等需要状态数随序列长度增长的任务超出当前框架，如何在动态增长的状态空间中定义恢复机制仍是开放问题。
- **状态容量需预先设定且存在带宽瓶颈**：头数与每头状态数 $d_i$ 需要作为超参预先指定，过度配置容量与梯度优化难度之间的权衡尚未系统刻画；此外，当前基于 $d^2$ 稠密 logit 的实现受显存带宽限制，作者指出未来可编写融合 CUDA 核或借鉴低秩字典混合（$\theta_x = \sum_\ell (\omega_x)_\ell \Theta_\ell$）降低显存占用。
- **实验集中在合成与受控文本任务**：目前尚未在真实大规模语言模型预训练、连续高维特征输入（此时无法枚举字母表做完全认证）或长周期部分可观测强化学习中验证与混合注意力/SSM 骨干结合后的端到端收益。

## 相关工作与启发
- **vs Mamba- / DeltaNet / AUSSM（仿射并行扫描架构）**: 这些方法通过引入负特征值、广义 Householder 反射或酉旋转来扩大精确算术下的转移幺半群表达力，但隐状态更新依然是仿射单速率的，在有限精度和并行扫描重排下只能落在 $\rho < 1$（丢失远期状态）或 $\rho = 1$（累积扰动）两条失效分支上；NFSM 把非线性 `argmax` 恢复直接作用在隐状态上，根除了这一精度瓶颈。
- **vs PD-SSM（Terzic et al., 2025）**: PD-SSM 同样使用列 one-hot 转移矩阵，但其 `hardmax` 只作用在输入端用于挑选矩阵，状态更新本身仍带有模小于 1 的对角收缩因子且对 $h_{t-1}$ 仿射，因此不具备误差恢复能力；NFSM 把离散恢复放在隐状态回路上，用更少的层数和参数实现了任意长度精确追踪。
- **vs DEER / ParaRNN（牛顿迭代并行非线性 RNN）**: 这类方法用并行牛顿法近似求解任意非线性 RNN 的整条轨迹，但求解器容差会叠加到每步误差 $\eta$ 中，且不对动力学施加多稳态恢复约束；NFSM 则通过设计精确可复合的离散表，实现与串行执行逐比特一致的无误差并行扫描。
- **vs Memory Recurrent Units（BMRU / CMRU）**: MRU 通过假设状态在步间收敛到吸引子来隐式构造逐坐标触发器转移表，但单层无法跨状态置换（连 $\mathbb{Z}_2$ 都无法实现）；NFSM 将任意全变换表 $T_d$ 显式参数化并支持多头直积与多层串联，覆盖全部有限自动机。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将有限精度状态追踪归结为「局部收缩+全局分离」的双速率几何冲突，并用离散转移表并行扫描构造出非仿射 NFSM，理论与架构兼具高度原创性。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖阿贝尔群、不可解单群（含 7920 阶 $M_{11}$）、定长与非定长触发器及文本 TSO，配合转移表认证、PCA 轨迹与 A100 耗时测试，唯缺真实大规模语言建模场景验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、定理与直觉高度呼应，从冯·诺依曼恢复器官到 Krohn-Rhodes 分解的脉络梳理清晰，附录证明与工程细节极为扎实。
- 价值: ⭐⭐⭐⭐⭐ 精准解释了现代 SSM 与线性注意力长程状态追踪崩塌的本质原因，并给出兼顾并行扫描效率与任意长度可靠性的新架构范式，对高效序列建模极具启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Kalman Linear Attention: Parallel Bayesian Filtering For Efficient Language Modelling and State Tracking](../../ICML2026/llm_efficiency/kalman_linear_attention_parallel_bayesian_filtering_for_efficient_language_model.md)
- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[ICLR 2027\] Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat.md)
- [\[ICLR 2027\] Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling](early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p.md)
- [\[AAAI 2027\] TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving](../../AAAI2027/llm_efficiency/topas_workflow-aware_prefix-state_scheduling_for_multi-agent_llm_serving.md)

</div>

<!-- RELATED:END -->
