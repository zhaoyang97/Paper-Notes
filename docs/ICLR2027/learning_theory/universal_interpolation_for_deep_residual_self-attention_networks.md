---
title: >-
  [论文解读] Universal interpolation for deep residual self-attention networks
description: >-
  [ICLR 2027][学习理论][通用插值] 本文从几何控制论与李代数秩视角证明：仅用两个独立高斯初始化且权重完全冻结的单头非因果残差 softmax 自注意力块，即可在连续深度与有限深度下对任意批量大小和序列长度实现通用插值；同时精确刻画了因果掩码引入的首 token 线性守恒障碍及其在受限核空间上的恢复条件。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "通用插值"
  - "残差自注意力网络"
  - "李代数秩"
  - "Transformer"
  - "几何控制论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/universal_interpolation_for_deep_residual_self-attention_networks/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/universal_interpolation_for_deep_residual_self-attention_networks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Universal interpolation for deep residual self-attention networks

**会议**: ICLR 2027  
**arXiv**: [2610.01981](https://arxiv.org/abs/2610.01981)  
**OpenReview**: [https://openreview.net/forum?id=u02SERBXpM](https://openreview.net/forum?id=u02SERBXpM)  
**代码**: [https://github.com/sibyllema/attention_universality](https://github.com/sibyllema/attention_universality)  
**领域**: 学习理论  
**关键词**: 通用插值, 残差自注意力网络, 李代数秩, 循环 Transformer, 几何控制论  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/universal_interpolation_for_deep_residual_self-attention_networks/](https://papernotes.org/ICLR2027/learning_theory/universal_interpolation_for_deep_residual_self-attention_networks/)  

## 一句话总结
本文从几何控制论与李代数秩视角证明：仅用两个独立高斯初始化且权重完全冻结的单头非因果残差 softmax 自注意力块，即可在连续深度与有限深度下对任意批量大小和序列长度实现通用插值；同时精确刻画了因果掩码引入的首 token 线性守恒障碍及其在受限核空间上的恢复条件。

## 研究背景与动机
通用逼近能力是神经网络架构能够受益于缩放定律的定性前提。经典表达力理论（如 Cybenko、Hornik 等人的工作）以及随机特征模型通常依赖“无限宽”极限来保证逼近能力；而在 Transformer 领域，既有记忆化与插值研究（如 Yun et al., 2020；Kajitsuka & Sato, 2024；Alcalde et al., 2026）允许网络权重随目标数据集自由调整，或依赖宽度随数据量增长的前馈层。与此同时，近期大语言模型实践中兴起了以循环深度（recurrent-depth）和参数共享为核心的架构，例如 Looped Transformers、Mixture-of-Recursions 与 Hyperloop Transformers，它们通过反复复用极少数固定模块来获得有效深度。

这一实践趋势引出了一个与“无限宽随机特征”对偶的理论问题：当可用变换被事先冻结为一个与数据无关的有限字典，且不允许按样本修改参数时，纯粹依靠深度组合、模块选择顺序、符号与标量步长，残差自注意力网络是否足以将任意一批 $N$ 条长度为 $n$ 的 token 序列精确映射到任意目标序列集合？虽然 Agrachev & Letrouit (2026) 在无穷维一般等变向量场空间中证明了两个“泛型”向量场足以同时插值任意数量的点云，但他们明确指出将该结论推广到结构高度受限的标准 softmax 自注意力机制仍是开放问题。

本文正面回答了这一问题，将连续深度残差自注意力写成批次提升后的受控常微分方程，并打通了连续深度与有限深度残差层之间的无误差迁移桥梁。**核心 idea：利用几何控制论中的 Chow–Rashevskii 李代数秩判据，结合有限见证维数计数与 Ax–Schanuel 超越性定理，证明在固定参数字典下（非因果单头宽 $r \ge d$ 时仅需 2 个冻结高斯注意力块），深度复合产生的迭代李括号足以在全测度连通域上张成整个批次切空间，从而在连续深度和有限深度下同时实现通用插值；并揭示因果掩码会锁死首 token 的线性关系，使全局插值在 $N>d$ 时彻底失效。**

## 方法详解

### 整体框架
本文将残差自注意力网络建模为批次空间 $\mathbb{R}^{Nnd}$ 上的受控动力系统：输入是由 $N$ 条序列（每条含 $n$ 个 $d$ 维 token）拼接而成的批次向量 $X \in \mathcal{M}_N \subseteq \mathbb{R}^{Nnd}$，输出为任意合法目标批次 $Y \in \mathcal{M}_N$。整个理论体系分四步推进：首先在连续深度 ODE 框架下给出精确插值与通用插值的李代数秩充要判据，并通过欧拉离散化与局部隐函数修正将两者无损迁移至有限深度残差层；其次针对非因果多头注意力，证明 $2Nnd$ 个冻结高斯块在允许跨序列共享 token 的配置域 $\mathcal{B}_{N,n,d}$ 上实现通用插值；接着在核心定理中将字典规模压缩到与 $N,n$ 无关的常数 2，证明仅需两个冻结高斯单头块即可在全测度连通域 $\mathcal{R}_{N,n}$ 上完成通用插值；最后转向因果自注意力，精确计算其李代数秩以证明 $N>d$ 时的全局插值障碍，并在保持首 token 线性核不变的子流形连通分量上恢复通用插值。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入批次 X 与目标批次 Y<br/>N 条序列 × n 个 d 维 token"] --> B["控制论判据与有限深度迁移<br/>Chow-Rashevskii 秩条件 → 欧拉+局部修正"]
    B -->|非因果多头设定| C["多头非因果随机字典通用插值<br/>2Nnd 冻结高斯块 + 上下文分离"]
    C -->|压缩至常数词典 r≥d| D["两块冻结单头深度无关通用插值<br/>有限李见证 + Ax-Schanuel 排奇异超面"]
    B -->|因果掩码设定| E["因果掩码线性障碍与受限恢复<br/>首 token 核守恒 + 2R 块分量插值"]
```

### 关键设计

**1. 控制论判据与有限深度迁移：从连续深度李代数秩到离散残差层无误差插值**

标准残差层 $Z^{k+1} = Z^k + c_k f_{\theta_{j_k}}^{(N)}(Z^k)$ 可视为连续深度 ODE $\dot{Z}(s) = g(s)(Z(s))$ 的前向欧拉离散，其中批次提升场 $f_\theta^{(N)}$ 将同一组注意力权重同时作用于批次内全部 $N$ 条序列。论文首先严格区分了“精确插值”（允许参数随目标数据集变化）与“通用插值”（在看到数据前先冻结有限字典 $\{\pm f_{\theta_1}^{(N)}, \dots, \pm f_{\theta_m}^{(N)}\}$，仅按任务选择模块索引、符号与持续时间/标量增益），并依据 Chow–Rashevskii 定理指出：只要所选向量场及其迭代李括号在连通开域 $\mathcal{M}_N$ 的每一点都张成整个 $\mathbb{R}^{Nnd}$，即满足全李代数秩条件，就保证连续深度插值；对实解析的 softmax 注意力场而言，该秩条件同时也是必要条件。

然而，直接对连续插值轨迹做欧拉离散必然残留非零截断误差。为把结论真正落回有限深度残差网络，作者在 Propositions 2.9–2.10 中构造了一套两阶段有限深度修正机制：先在目标点 $Y$ 附近利用流映射共轭 $C_\ell^{a_\ell} = \Psi_\ell^{-1} \circ \varphi_{i_\ell}^{a_\ell} \circ \Psi_\ell$ 从李括号张成空间中提取出 $D=Nnd$ 个线性无关的流方向，再把每段流离散为 $q$ 步欧拉残差层得到 $E_q(Z, a)$。借助增广变分系统的 $C^1$ 一致收敛性、压缩映射不动点与隐函数定理，作者证明当 $q$ 足够大时，存在 $Y$ 的一个开邻域 $\mathcal{U}_Y$，落入其中的任意状态都能被固定长度的有限残差层通过微调标量步长精确送达 $Y$。随后只需用足够细的欧拉网格逼近连续轨迹使其终点落入 $\mathcal{U}_Y$，再拼接修正层即可实现零误差有限深度插值。

**2. 多头非因果随机字典通用插值：用 $2Nnd$ 个冻结高斯块覆盖允许共享 token 的配置域**

在非因果设定下，注意力天然具有序列内置换等变性与奇函数对称性，因此合法配置域 $\mathcal{B}_{N,n,d}$ 仅排除零 token、同序列内共线 token 对以及互为带符号置换的序列对（跨序列允许共享相同 token），其真子集 $\mathcal{A}_{N,n,d}$ 进一步要求全局任意两个 token 均不共线。作者先在 Lemma 3.1 中通过构造秩一得分矩阵 $W_t^\pm = a(t\alpha \pm q/\|q\|^2)^\top$ 并令 $t \to \infty$，利用非目标查询在 softmax 极限下收敛到同一极值键而互相抵消、目标查询保留非零差异的特性，证明单头秩一注意力在 $\mathcal{A}_{N,n,d}$ 上每一点直接张成全空间 $\mathbb{R}^{Nnd}$。

为了把“逐点存在”升级为“独立于数据的一次随机采样全局生效”，论文引入了基于联合实解析映射的随机张成原理（Theorem I.2）：对维数为 $D=Nnd$ 的配置空间，将投影矩阵参数与配置空间联合考察，通过 Hausdorff 维数计数证明随机抽取 $m_N = 2D = 2Nnd$ 个独立高斯初始化多头块时，使矩阵降秩的“坏字典”集合测度为零，从而几乎必然在 $\mathcal{A}_{N,n,d}$ 上一致满秩。接着，为跨越到允许跨序列共享 token 的更大域 $\mathcal{B}_{N,n,d}$，作者利用上下文分离引理（Lemma J.2）证明：只要两条序列不互为带符号置换，其 softmax 重心差异就不恒为零，因此同一批 $2D$ 个冻结块中必有某个块能沿极短流（或单层小步长残差步）把任意初始共线对推入 $\mathcal{A}_{N,n,d}$；再由解析流拉回保持李代数秩不变，最终在 $\mathcal{B}_{N,n,d}$ 上建立连续与有限深度的通用插值（Theorem 3.3 与 Corollary 3.4）。

**3. 两块冻结单头深度无关通用插值：有限李见证与 Ax–Schanuel 定理消除字典规模依赖**

前述 $2Nnd$ 的字典规模仍随批量大小线性增长，而本文最核心的突破（Theorem 3.5 与 Corollary 3.7）证明：当采用单头非因果注意力且头宽 $r \ge d$（涵盖标准单头 $r=d$）时，仅需随机初始化并冻结 **2 个**高斯注意力块，就能同时对所有 $N \ge 1, n \ge 2$ 在一个全测度连通开子域 $\mathcal{R}_{N,n} \subseteq \mathcal{B}_{N,n,d}$ 上实现连续与有限深度通用插值。这一证明包含两个精巧环节。首先，作者构造了一组单位圆第一象限上的批次见证 $X$ 与可逆矩阵对 $(W_1,V_1,W_2,V_2)$：让第一个注意力块在低温极限 $W_1 = TI$ 下逼近对角线性场 $L_\Lambda$，使第二个块的迭代李括号 $\operatorname{ad}_{L_\Lambda}^k H$ 产生彼此不同的指数衰减率与幂次，从而证明存在非零有限阶李行列式，再由联合解析性推知随机抽取的 2 个块对可数个 $(N,n)$ 同时在几乎处处满李秩。

仅有“几乎处处满秩”还不足以应用 Chow–Rashevskii 定理——若降秩奇异集 $\Sigma_{\theta,N,n}$ 是余维 1 的超曲面，它会把空间切分成互不连通的区域，阻碍任意两点间的轨道连接。为此，论文动用了代数微分与超越数论中的重武器：先由 Hilbert 基定理证明 $\Sigma_{\theta,N,n}$ 由有限个解析方程定义且沿两块注意力的流保持不变；再假设存在余维 1 的光滑奇异超曲面片 $H$，结合复解析 Ax–Schanuel 定理（Theorem L.6）计算状态坐标与 $2Nn^2$ 个二次得分指数的超越次数，推导出提升环 $A = \mathbb{C}[X, z^{\pm 1}]$ 中必存在同时在两块清除分母导子下不变的不可约因子 $P$；随后证明这样的 $P$ 只能退化为单项式 $z^\beta p(X)$，意味着非零多项式 $p(X)$ 在 $H$ 上恒为零，而 Lemma L.4 通过泛型矩阵条件与指数线性无关性彻底排除了任何不变代数超曲面的存在。由此得出 $\dim_{\mathbb{R}} \Sigma_{\theta,N,n} \le Nnd - 2$，移除余维至少为 2 的奇异集不会破坏连通性，从而完成两块冻结注意力的通用插值证明。

**4. 因果掩码线性障碍与受限恢复：首 token 核守恒定律与 $2R$ 块分量插值**

在自回归语言模型普遍采用的因果掩码（$J_i = \{1, \dots, i\}$）下，情况发生本质变化：每个序列的第 1 个 token 只能关注自身，因此无论多头数量与头宽如何，其更新严格退化为线性映射 $[f_{\mathbf{W},\mathbf{V}}^{\mathrm{c}}(x)]_1 = (\sum_{h=1}^H V_h) x_1$。把全批次首 token 排成矩阵 $X_1 \in \mathbb{R}^{d \times N}$，则在任意连续或有限深度下，演化后的首 token 矩阵必形如 $M X_1$，这意味着输入批次中首 token 之间的任何线性关系（如 $x_1^3 = x_1^1 + x_1^2$）在每一层都被刚性守恒。

作者在 Proposition 3.8 中给出了因果注意力在 $\mathcal{A}_{N,n,d}$ 上的精确李代数秩公式（且迭代李括号无法增大该秩）：

$$\dim \mathcal{S}_X^{\mathrm{c}} = N(n-1)d + d\,\operatorname{rank} X_1$$

可见所有后续位置（$i \ge 2$）的 $N(n-1)d$ 个自由度完全不受限，但首 token 仅提供 $d\,\operatorname{rank} X_1$ 个方向。一旦批量大小 $N > d$，首 token 必然线性相关，满秩 $Nnd$ 永不可达，从而排除了全配置空间上的精确与通用插值。为恢复正结果，论文将输入与目标限定在具有相同首 token 核空间 $K = \ker X_1$ 的受限类 $\mathcal{A}_{N,n,d}^K$ 中，其环境线性空间维数为 $R = N(n-1)d + d(N - \dim K)$；在每个连通分量上，上述秩恰好满秩，只需预先固定 $K$ 并采样 $2R$ 个独立高斯秩一单头块即可实现连续与有限深度下的通用插值（Corollaries 3.9–3.10）。

## 实验关键数据

### 主实验
虽然本文以理论证明为主，作者同时将 Marcotte et al. (2023) 的符号李代数秩计算改造为基于 PyTorch 嵌套雅可比-向量积（float64 自动微分）的数值工具，并在 Appendix M 中系统检验了头宽 $r < d$ 时的字典规模猜想：达到泛型全李秩是否需要 $m \ge t \coloneqq \lceil d/r \rceil$ 个冻结高斯单头非因果块。实验覆盖 8 组 $(d,r) \in \{(3,1),(3,2),(4,1),(4,2),(4,3),(6,1),(6,2),(6,3)\}$、4 组 $(N,n) \in \{(1,2),(2,2),(1,4),(2,3)\}$、3 个随机种子与 2 种投影方差 $v \in \{1, 1/d\}$，共 576 组实验（批次总维数 $6 \le D \le 36$），最大李括号深度 $k \le 6$、词数上限 4096，以奇异值相对阈值 $\varepsilon = 10^{-8}$ 为主判据并同步记录 $10^{-6}, 10^{-10}$ 的敏感性。

| 投影方差 $v$ | 冻结块数 $m$ | 主阈值 $10^{-8}$ 满秩数 | 三档阈值全满秩数 ($10^{-6}, 10^{-8}, 10^{-10}$) | 说明 |
|--------------|--------------|--------------------------|--------------------------------------------------|----------------|
| $1$ | $t - 1$ | 0 / 96 | 0 / 96 | 结构性欠秩（输出像空间维数 $\le mr < d$） |
| $1$ | $t$ | 94 / 96 | 89 / 96 | 临界阈值基本全部满秩，仅 2 例主阈值停滞 |
| $1$ | $t + 1$ | 96 / 96 | 96 / 96 | 超出阈值 1 块后 100% 稳定满秩 |
| $1/d$ | $t - 1$ | 0 / 96 | 0 / 96 | 结构性欠秩 |
| $1/d$ | $t$ | 96 / 96 | 90 / 96 | 缩放方差下主阈值 100% 满秩 |
| $1/d$ | $t + 1$ | 96 / 96 | 96 / 96 | 100% 稳定满秩 |

### 消融实验
为验证结论在更大批次维数下的扩展性以及临界点数值条件数的影响，作者开展了 $D = 96$（固定 $d=3, r=1, m=3=t, v=1/d$，种子 0）的高维先导实验，并针对上表 $v=1, m=t$ 中 2 例未满秩样本进行了更深李括号阶数 $k$ 的续算分析：

| 实验配置 | 参数设置 $(d, r, N, n, m)$ | 括号阶数 $k$ | 数值秩 $(10^{-6}, 10^{-8}, 10^{-10})$ | 说明 |
|----------|----------------------------|--------------|----------------------------------------|------|
| 高维先导（长批短序列） | $(3, 1, 16, 2, 3), D=96$ | $k=5$ | $(93, 95, 96)$ | 续算至 $k=6$ 得 $(92, 95, 96)$，相对条件数略变差 |
| 高维先导（均衡形状） | $(3, 1, 8, 4, 3), D=96$ | $k=5$ | $(94, 96, 96)$ | 主阈值与 $10^{-10}$ 均达满秩 96 |
| 高维先导（短批长序列） | $(3, 1, 4, 8, 3), D=96$ | $k=5$ | $(96, 96, 96)$ | 三档阈值全部精确满秩 |
| 临界缺口复查 1 ($v=1$) | $(4, 1, 2, 2, 4), D=16$ | 原停→$k=5$ | 主停 15/16 → $10^{-10}$ 满秩 16/16 | 属于边界条件数导致的过早数值平台 |
| 临界缺口复查 2 ($v=1$) | $(6, 3, 2, 3, 2), D=36$ | $k=6$→$k=7$ | 35/36 → 主阈值满秩 36/36 | 提高一阶李括号即补齐最后 1 维 |

### 关键发现
- 阈值 $m = \lceil d/r \rceil$ 呈现锐利相变：当 $m = t - 1$ 时全部 192 组实验因输出投影总像空间维数不足 $d$ 而必然 0% 满秩；一旦达到 $m = t$，全部 64 种 $(v, d, r, N, n)$ 组合至少有一个种子在三档阈值下均达到满秩，且 $m = t + 1$ 时 192 组 100% 满秩。
- 方差缩放显著改善临界态数值条件数：将投影方差从 $1$ 缩放到 $1/d$ 后，$m=t$ 在主阈值 $10^{-8}$ 下的满秩率由 94/96 升至 96/96，说明标准 $1/d$ 缩放能缓解嵌套李括号的病态奇异值衰减。
- 相同总维数 $D=96$ 下，序列越长（$(4,8)$ vs $(16,2)$）数值条件数越好、更容易在较浅括号阶数达到全阈值满秩，反映序列内更多 token 交互提供了更丰富的非线性切向方向。

## 亮点与洞察
- 将“无限宽随机特征模型”的深度对偶形式化为冻结随机注意力字典的通用插值，仅用 2 个固定单头块便打破了字典规模对批量大小 $N$ 和序列长度 $n$ 的依赖，为 Looped Transformers 等参数共享架构提供了坚实的表达力理论底座。
- 证明技术极具巧思：为防止降秩奇异集切断连通域，作者首次将超越数论中的复解析 Ax–Schanuel 定理引入神经网络控制论，直接压低实解析奇异集维数至 $\le D-2$，这套“有限李见证 + Ax–Schanuel 排超曲面”框架对其他解析激活/注意力动力系统具有很强的可迁移性。
- 因果掩码的分析一针见血地指出了纯自注意力中首 token 线性更新的拓扑缺陷（$N>d$ 时全局插值彻底失效），同时也顺带在 Appendix G 中为无偏置 width-1 ReLU ResNet 给出了仅需 $2d^2$ 个固定生成元、与 $N$ 无关且无离散化误差的通用插值构造。
- 利用 PyTorch 嵌套 JVP 替代传统符号微分计算高阶李括号秩，使得数值探索高维非线性向量场的李代数维数变得高效可扩展，可直接复用于其他架构的守恒律与可控性检验。

## 局限与展望
- 本文属于存在性与定性表达力定理，并未给出实现插值所需的网络总深度 $L$、控制时长 $S$ 或标量增益范数关于批量大小 $N$、序列长度 $n$ 与维度 $d$ 的定量上界；字典规模越小（如压缩到 2 块），所需深度可能急剧膨胀，两者之间的精确权衡留待后续研究。
- 两块冻结注意力的核心定理要求单头且头宽 $r \ge d$，并且允许通用插值域 $\mathcal{R}_{N,n}$ 依赖所采样的随机权重矩阵（尽管是全测度开连通集）；对多头窄头宽 $r = d/H < d$ 时的 $m \ge \lceil d/r \rceil$ 阈值目前仅有数值支持，尚未给出完整证明（且需控制对应满秩域的连通性）。
- 架构层面仅研究纯残差自注意力（无 MLP、无 LayerNorm、无位置编码），且通用插值依赖按任务精确选择标量步长与模块切换序列，从“存在控制序列”到“梯度下降能否高效学出该控制以及泛化性质如何”仍有很大鸿沟。

## 相关工作与启发
- **vs Agrachev & Letrouit (2026)**：他们证明在无穷维一般等变向量场空间中两个泛型向量场足以同时插值任意点云，但未覆盖标准 softmax 注意力；本文在有限维结构化参数空间中首次把双生成元通用插值落地到标准残差 softmax 自注意力，并补充了有限深度残差迁移与因果掩码刻画。
- **vs Cuchiero et al. (2020) / Cai & Duan (2025)**：前者为一般神经 ODE 构造了 5 个固定向量场，后者针对带偏置的仿射+ReLU 系统证明插值；本文不仅在无偏置 ReLU ResNet 上给出 $2d^2$ 固定生成元的精确有限深度插值，更将固定字典理论推进到含跨 token 交互的序列级自注意力网络。
- **vs Yun et al. (2020) / Kajitsuka & Sato (2024) / Alcalde et al. (2026)**：这些经典 Transformer 逼近/插值工作允许每层参数随目标函数或数据集调整，且常依赖 MLP 或宽前馈解码器；本文聚焦纯注意力与参数冻结复用设定，直接呼应 Looped Transformers 的深度缩放范式。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次证明两个冻结高斯单头自注意力块即可实现任意批量与序列长度的通用插值，并将 Ax–Schanuel 定理创造性地用于排除降秩超曲面障碍。
- 实验充分度: ⭐⭐⭐⭐ 作为纯理论论文，补充了 576 组低维与 $D=96$ 高维的 PyTorch 嵌套 JVP 李秩数值实验以验证窄头宽阈值猜想，且开源复现代码。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定清晰（精确 vs 通用、连续 vs 有限深度、非因果 vs 因果），主文脉络流畅，附录证明严谨完备并对跨领域数学工具做了面向 ML 读者的细心阐释。
- 价值: ⭐⭐⭐⭐⭐ 为循环深度与参数共享 Transformer 奠定了深度侧通用表达力的理论基石，提出的控制论与李秩分析范式具有长期参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Inherent Trade-offs when Enforcing Correct Data Symmetries in Multi-head Self-attention](inherent_trade-offs_when_enforcing_correct_data_symmetries_in_multi-head_self-at.md)
- [\[ICLR 2027\] "Deep lifts": Neural networks can generalize even with the dumbest optimizer](deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer.md)
- [\[ICLR 2026\] Poly-attention: a general scheme for higher-order self-attention](../../ICLR2026/learning_theory/poly-attention_a_general_scheme_for_higher-order_self-attention.md)
- [\[ICLR 2027\] Universal Online Convex Optimization With Delayed Feedback](universal_online_convex_optimization_with_delayed_feedback.md)
- [\[ICLR 2026\] On Universality of Deep Equivariant Networks](../../ICLR2026/learning_theory/on_universality_of_deep_equivariant_networks.md)

</div>

<!-- RELATED:END -->
