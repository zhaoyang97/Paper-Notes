---
title: >-
  [论文解读] Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training
description: >-
  [ICLR 2027][预训练][注意力机制] 本文揭示了 BF16 FlashAttention-3 在预训练后期出现千倍梯度爆炸的根源——分数梯度舍入破坏了 softmax 反向传播的零行和守恒律并沿均值 Key 泄漏误差，并提出仅增加 4.7% 单步开销的规范投影方法 GProj，将 Query/Key 梯度误差降至与 FP32 注意力相当的水平并恢复从头训练的最终损失。
tags:
  - "ICLR 2027"
  - "预训练"
  - "注意力机制"
  - "BF16 训练稳定性"
  - "规范投影"
  - "注意力反向传播"
  - "数值精度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training

**会议**: ICLR 2027  
**arXiv**: [2609.34272](https://arxiv.org/abs/2609.34272)  
**OpenReview**: [https://openreview.net/forum?id=LJvGaCWmFh](https://openreview.net/forum?id=LJvGaCWmFh)  
**领域**: 预训练  
**关键词**: FlashAttention, BF16 训练稳定性, 规范投影, 注意力反向传播, 数值精度  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/](https://papernotes.org/ICLR2027/llm_pretraining/broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/)  

## 一句话总结
本文揭示了 BF16 FlashAttention-3 在预训练后期出现千倍梯度爆炸的根源——分数梯度舍入破坏了 softmax 反向传播的零行和守恒律并沿均值 Key 泄漏误差，并提出仅增加 4.7% 单步开销的规范投影方法 GProj，将 Query/Key 梯度误差降至与 FP32 注意力相当的水平并恢复从头训练的最终损失。

## 研究背景与动机
BF16 混合精度与融合注意力算子（如 FlashAttention-3，FA3）已成为大规模语言模型预训练的标准配置。这些算子通常只在随机、良态输入上与高精度参考做一次数值核验，随后便在数万亿 token 的训练中被默认信任。然而，当作者使用 FA3 从头预训练一个 450M 参数的 Transformer（50B token）时，训练在前 25B token 一切正常，随后却在没有任何 NaN 或溢出的情况下发生梯度范数千倍暴涨，最终损失比同等设置的 FP32 注意力高出 0.2 nats。更隐蔽的是，冻结 33.6B token 处的模型权重并保持所有前向激活逐比特不变，仅将最受影响的两层（第 5、11 层）注意力反向传播改用 FP32 重算，多余的梯度范数几乎完全消失——故障并不在模型结构或优化器，而是潜伏在注意力反向传播的数值误差中。

社区此前已定位过其中一部分原因（通道一）：FA3 在前向 softmax 中用一条融合乘加（FMA）把「缩放」与「减行最大值」合并，导致最大分数不再精确映射为零，进而污染缓存的 BF16 输出 $O$，使反向传播通过 $D = u^\top \widehat{o}$ 估计的行统计量产生偏差。采用「先减最大值再缩放」（FA3-SBS）即可修补该通道并阻止梯度范数爆炸。但作者发现，仅靠前向修复远远不够：即便前向完全修复，受影响层的 Query 梯度相对误差仍超过 200%，且训练依然会把这些层的注意力分数推向 $4\text{--}5\times 10^4$ 的极端区间（而精确梯度训练下不足 10）。换言之，存在第二条前向修复无法触及的误差通道——精确注意力满足键平移不变性，对应的守恒律是 softmax 分数梯度每一行的和严格为零；FA3 在与 Key 相乘前将分数梯度截断为 BF16，打破了零行和，使残余行质量 $\rho \neq 0$ 乘上均值 Key $\mu_k$ 形成「泄漏」误差。随着训练后期 Key 范数增大且注意力趋近 one-hot，真实梯度趋近于零，单步 BF16 舍入即可将真实信号淹没数个数量级。

现有补救方案（FMA 修复、FP32 缓存输出、动态 softmax 偏移或 SageBwd 的 Key 平滑）要么只作用于前向，要么只缩小 $\mu_k$ 却未消除非零行质量 $\rho$。本文的切入点是在 BF16 截断之后直接修复守恒律本身。**核心 idea：提出规范投影（GProj），利用算子实际参与矩阵乘的 BF16 概率质量 $m$ 与分数梯度行质量 $\rho$，在截断后以 $\lambda = \rho/m$ 对每行施加两次秩一修正，分别在反向第一遍消除 $dQ$ 的均值 Key 泄漏、在第二遍消除 $dK$ 误差，从而在不改变前向缓存格式的前提下将梯度精度拉回 FP32 水平。**

## 方法详解

### 整体框架
GProj 针对 Hopper 架构上的 BF16 FlashAttention-3 算子设计，保留原生 BF16 矩阵乘、FP32 累加器以及原有的 BF16 输出 $O$ 与 FP32 log-sum-exp（LSE）缓存格式，不额外保存任何 $O(N^2)$ 中间矩阵。整个计算流分为三个紧密衔接的环节：前向阶段使用减最大值再缩放（FA3-SBS）消除缓存输出引入的通道一误差；反向传播第一遍在原有 tile 循环内同步统计 BF16 分数梯度 $t$ 与 BF16 概率 $r$ 的行质量，完成 $dQ$ 的秩一投影修正并保留 FP32 精度的 $dK$ 累加器；随后执行轻量的第二遍扫描，利用已汇聚的逐行投影系数 $\lambda$ 对 $dK$ 累加器扣除对应秩一泄漏后再转换回 BF16。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：BF16 Q, K, V, dO<br/>与 FP32 LSE"] --> B["前向减最大值再缩放（FA3-SBS）<br/>显式舍入减行最大值后再缩放，消除通道一"]
    B --> C["基于实际概率质量的规范投影<br/>Pass 1 统计行质量 ρ 与 m，单遍修正 dQ"]
    C --> D["第二遍 Key 梯度修正<br/>复用 ρ/m 与 FP32 dK 累加器，扣除 dK 泄漏"]
    D --> E["输出：BF16 dQ, dK, dV"]
```

### 关键设计

**1. 前向减最大值再缩放（FA3-SBS）：阻断 FMA 抵消引发的缓存输出误差**

原生 FA3 前向 softmax 通过单条 `fma(x, a, -round(m * a))` 合并最大值扣除与底数缩放，由于乘积未独立舍入，最大分数对应的指数参数未必严格为 0，在 BF16 概率与 FP32 分母混用时会使缓存输出 $\widehat{o}$ 偏离真值，进而让反向行统计量 $\widehat{\delta} = u^\top \widehat{o}$ 产生误差 $e_\delta$，沿着均值 Key 注入 $E_\delta = -\alpha e_\delta \mu_k$ 的梯度偏移。

GProj 沿用仅改动一行的 FA3-SBS 前向：在乘以缩放因子 $\alpha \log_2 e$ 之前，先用显式 FP32 减法计算 $x_{ij} - x_{i,\max}$。这一改动使所有单键退化情形严格恢复 $o_0 = v_0$，并确保进入反向传播的缓存输出 $O$ 不再携带通道一的大幅偏差，为后续截断投影提供准确的前置中心化。

**2. 基于实际概率质量的规范投影：在 BF16 截断后恢复零行和守恒律并修正 $dQ$**

即便前向完全精确，FA3 反向仍需将分数梯度 $g$ 转为 BF16 操作数 $t$ 再与 $K$ 相乘。舍入后行和 $\rho = \sum_j t_j$ 不再为零，导致矩阵乘误差分解为普通舍入误差与均值 Key 泄漏项 $\alpha \rho \mu_k$。当训练后期注意力高度集中（近似 one-hot）且 Key 范数远大于 Key 间离散度 $\sigma_k$ 时，真实梯度趋近于零而泄漏项随 $\|\mu_k\|/\sigma_k$ 线性放大，这是任何前向修复或仅中心化输入 Key 的平滑方法都无法消除的。

GProj 直接对已截断的 BF16 操作数 $t$ 沿算子实际使用的 BF16 概率 $r = \mathrm{BF16}(P)$ 做零和子空间投影 $t^\perp = t - \lambda r$。关键细节在于投影系数必须除以 $r$ 的**实际**行质量 $m = \sum_j r_j$（即 $\lambda = \rho / m$），而非假设 $m=1$，因为 BF16 概率本身之和未必为 1，直接用 $\lambda = \rho$ 会残留 $\rho(1-m)$ 的泄漏。由于矩阵乘对 $t^\perp$ 呈线性，算子无需显式构造 $t^\perp$，只需在原有反向 Pass 1 中并行累加 $rK$、$\rho$ 与 $m$，在循环结束后执行一次 FP32 秩一减法再转回 BF16：

$$dQ = \alpha\big(tK - \lambda \odot (rK)\big), \qquad \lambda = \frac{\rho}{m}$$

理论上，因为精确分数梯度 $g$ 本身满足 $\mathbf{1}^\top g = 0$，该投影算子 $\Pi_r = I - r\mathbf{1}^\top / m$ 对真值恒等，仅剔除截断误差 $e = t - g$ 的行质量分量，将 Query 梯度误差上界收敛到仅依赖 Key 离散度的 $|\alpha| u_b \sigma_k \sigma_a$，彻底恢复对公共 Key 平移的不变性。

**3. 第二遍 Key 梯度修正：延迟扣除依赖全局行质量的 $dK$ 泄漏**

Key 梯度 $dK = \alpha t^\top Q$ 同样受非零行质量 $\rho$ 污染，其理想投影形式为 $dK = \alpha\big(t^\top Q - r^\top(\lambda \odot Q)\big)$。然而，$dK$ 在 FlashAttention 反向中是按 Key tile 并行、跨所有 Query 行累加的，而每行的投影系数 $\lambda_i = \rho_i / m_i$ 必须等该 Query 行遍历完所有 Key tile 后才能最终确定，因此无法在第一遍中即时扣除。

为此，GProj 在 Pass 1 结束时不急于将 $dK$ 截断为 BF16，而是保留 FP32 精度的原生累加器 $dK^{\mathrm{acc}}$，随后启动独立的 Pass 2：按 Key tile 并行重算各块 BF16 概率 $\widetilde{r}$，读取已存的逐行 $\rho_i, m_i$ 计算 $\lambda_i$ 并缩放 Query 行，累加修正项 $C = \sum \widetilde{r}^\top \mathrm{BF16}(\lambda \odot Q)$，最后在 FP32 中做完 $dK^{\mathrm{acc}} - C$ 再一次性转为 BF16。这避免了一次额外舍入，且完全不改动 $O$、$dQ$ 与 $dV$；尽管重算 $\widetilde{r}$ 和截断 $\lambda_i q_i$ 引入了微小差异，实测已将 $dK$ 中位误差从 13.3% 压低至 0.371%，与 FP32 注意力完全持平。

### 一个完整示例
用一个前向完全精确的四键构造（论文第 3.4 节与附录 A）可以直观看到通道二泄漏与 GProj 的作用。设 $q = 0$、缩放因子 $\alpha = 1/8$、上游梯度 $u = (1, 1)$、$\eta = 3/1024$，四个 Key 为 $k_j = (65536, j - 1)$（$j = 1, 2, 3, 4$），四个 Value 依次为 $(4, 4\eta)$、$(-4, 0)$、$(-4\eta, 0)$、$(0, 0)$。所有输入与前向输出均可在 BF16 中精确表示：均匀注意力 $p_j = 1/4$，输出 $o = (-\eta, \eta)$，行统计量 $u^\top o = 0$ 毫无误差，精确分数梯度为 $g = (1 + \eta, -1, -\eta, 0)$。由于四个 Key 的第一维完全相同，真实 Query 梯度的第一维严格为 $0$。

然而，当把 $g$ 转换为 BF16 时，$1 + 3/1024$ 被舍入为 $1$，其余三项精确保留，得到 $t = (1, -1, -\eta, 0)$，行质量变为 $\rho = -\eta = -3/1024$。直接计算 $\alpha \sum_j t_j k_j$ 时，第一维结果变成 $(1/8) \times (-3/1024) \times 65536 = -24$，而非 $0$——即便前向与缓存输出 100% 精确也无济于事。改用 GProj 后，算子测得 $r = (1/4, 1/4, 1/4, 1/4)$、$m = 1$、$\lambda = \rho / m = -\eta$，从原结果中减去 $\alpha \lambda \sum_j r_j k_j$ 的第一维分量 $-24$，最终精确返回 $0$。

## 实验关键数据

### 主实验
在从 450M FA3 预训练中捕获的 8 组真实注意力输入（第 5、11 层，23.1B 与 33.6B token 检查点）上，各算子相对 FP64 精确 VJP 的全张量相对 $L_2$ 误差中位数如下（FA3-SBS、GProj-Q 与 GProj 共享逐比特一致的前向输出）：

| 方法 | $dQ$ 误差 (%) | $dK$ 误差 (%) | $dV$ 误差 (%) | 说明 |
|------|---------------|---------------|---------------|------|
| FA3 | 773 | 85.6 | 0.369 | 原生 BF16 算子，双通道误差叠加 |
| QY-shift (source-faithful) | 1307 | 264 | 80.5 | 动态偏移规则在大 logit 下发生下溢 |
| FA3-SBS | 219 | 13.3 | 0.334 | 仅修通道一，Query 梯度仍错超两倍 |
| GProj-Q | 0.342 | 13.3 | 0.334 | 仅加 $dQ$ 投影，不改 $O, dK, dV$ |
| GProj | **0.342** | **0.371** | 0.334 | 完整双遍投影，追平 FP32 注意力 |
| FP32 attention (eager) | 0.384 | 0.371 | 0.165 | BF16 接口、FP32 重算参考 |
| FP32 attention (fused) | 0.385 | 0.371 | 0.165 | 融合 FP32 基线 |

在 16 张 H200 上进行的 450M Full-AttnRes 模型 50.0B token 从头匹配训练（同随机种子与数据顺序，仅替换注意力实现）及单步开销（单卡 H200、序列长度 4096）对比如下：

| 注意力方案 | 末段 0.84B 平均 Loss | 末段中位梯度范数 | 首次 gnorm > 10 | 33.6B L5/L11 Logit 尺度 | 单步耗时 vs FA3 |
|------------|----------------------|------------------|-----------------|-------------------------|-----------------|
| FA3 | 1.866 | 30.705 | 29.9B | 12,843 / 51,057 | +0.00% (227.4 ms) |
| Key smoothing | 1.903 | 233.384 | 33.2B | 10,905 / 17,272 | — |
| FA3-SBS | 1.679 | 0.112 | 从未 | 39,205 / 49,158 | — |
| GProj | **1.665** | **0.087** | **从未** | **8 / 7** | **+4.73%** (238.1 ms) |
| FP32 attention (fused) | 1.665 | 0.097 | 从未 | 7 / 7 | +33.43% (308.3 ms) |
| FP32 attention (eager) | 1.665 | 0.097 | 从未 | 7 / 7 | +216.43% (719.4 ms) |

### 消融实验
在 58 项综合数值压力测试（覆盖公共 Key 平移、packed 变长序列、单键退化、tile 边界、极小上游梯度与 4096 长序列）及多后端对比中，各组件与后端的表现如下：

| 配置 / 后端 | 合成套件 $dQ$ 中位 / 最大误差 (%) | 合成套件 $dK$ 中位 / 最大误差 (%) | 真实捕获 $dQ$ / $dK$ 中位误差比 | 说明 |
|-------------|-----------------------------------|-----------------------------------|---------------------------------|------|
| FA3 | 0.2601 / 4794.33 | 0.2537 / 4.1051 | 7.729 / 0.8555 | 6/96 单键违例，平移误差线性增长 |
| FA3-SBS | 0.2601 / 4794.53 | 0.2535 / 4.1050 | 2.187 / 0.1327 | 消除单键违例，但保留通道二泄漏 |
| GProj | **0.2238 / 2.4938** | **0.2219 / 2.7565** | **0.0034 / 0.0037** | 60/60 全通过，零目标维误差降四阶 |
| FA2 (2.8.3.post1) | — | — | 7.729 / 0.8555 | 复现 FA3 双通道问题（6/96 违例） |
| SDPA cuDNN / flash / efficient | — | — | 2.15–2.22 / 0.127–0.133 | 前向同 FA3-SBS，反向仍存通道二误差 |

### 关键发现
- **梯度误差本身驱动了极端 Logit 增长**：在完全匹配的从头训练中，仅改变反向传播的 FA3-SBS 与 GProj 走向截然不同——FA3-SBS 在 33.6B token 时仍将第 4、5、11 层推入 logit 尺度近 $5\times 10^4$、99.6% 行满足 $p_{\max} > 0.999$ 的病态区间且末段损失漂移高出 0.01–0.02 nats，而 GProj 与 FP32 注意力全程维持最大 logit 尺度不超过 27、0% 极端尖锐行。这说明梯度数值误差与大 logit 之间存在正反馈。
- **问题横跨主流融合注意力后端**：除 FA3 外，FA2 在相同捕获输入上完全复现 FA3 的误差与 6/96 单键违例；PyTorch 的 cuDNN、flash 与 efficient SDPA 后端虽无前向 FMA 漏洞，但反向中位 $dQ$ 相对误差仍高达约 2.2（220%），证实通道二截断泄漏是融合 BF16 注意力的共性缺陷。
- **前向/输入侧启发式方法存在根本局限**：Key smoothing 只把崩溃推迟约 3B token（29.9B → 33.2B），因为注意力坍缩到单个大 Key 时该 Key 自身成为有效均值，全局去均值无法消除；QY-shift 的 $2r$ 动态偏移在大 logit 近并列时触发指数下溢并落入 $10^{-10}$ 截断阈值，导致训练在 6.3B token 处尖峰后停滞于 2.28–2.30 损失。
- **低成本与零显存增长**：在 4096 序列长度下，GProj 仅增加 4.73% 完整训练步耗时（远低于融合 FP32 的 +33.43% 与 eager FP32 的 +216.43%），峰值显存与 FA3 同为 9.191 GiB，不增加前向保存状态。

## 亮点与洞察
- **用守恒律与对称性破缺诊断低精度算子**：作者没有停留在「修完 FMA 不炸梯度就结束」，而是从平移不变性导出 $\mathbf{1}^\top g = 0$ 守恒律，一眼看穿为何所有前向修复都在通道二失效。这一思路把看似玄学的训练后期发散还原成可证明、可复现的代数结构破缺。
- **基于消费操作数真实质量 $\rho/m$ 的投影设计**：GProj 没有在理论概率 $p$ 上做文章，而是直接统计实际进入矩阵乘的 BF16 概率质量 $m = \sum_j r_j$ 并以 $\lambda = \rho/m$ 投影，精准消除了 $m \neq 1$ 导致的残余泄漏，且无需显式物化 $O(N^2)$ 投影矩阵。
- **可迁移的通用算子审计范式**：在算子实际相乘的低精度操作数上检验精确数学恒等式（如零行和、平移不变性），并构造四键解析反例进行单元验证，可直接推广至 FP8/FP4 注意力、SSM 或归一化层等其他低精度融合核的数值审计与修复。

## 局限与展望
- **覆盖范围受限**：当前 GProj 内核仅面向 Hopper GPU（SM90a）、BF16 精度、头维度 $d = 64$ 以及 450M 参数模型验证；更大参数规模（如 7B–70B+）、不同头维度（如 $d = 128$）以及 FP8/FP4 注意力上的稳定性与速度表现尚待实测。
- **长上下文开销随注意力占比上升**：4.73% 的额外耗时是在 4096 序列长度下测得的；由于 GProj 需要额外的 $rK$ 乘加和 $dK$ 第二遍扫描，当上下文拉长至 32K–128K、注意力主导单步时间时，其相对开销会相应增大。
- **未修正 $dV$ 且 Pass 2 存在微小重算偏差**：GProj 保留原生 $dV$ 计算（误差约 0.334%，高于 FP32 的 0.165%），同时 Pass 2 重算 $\widetilde{r}$ 与截断 $\lambda_i q_i$ 使 $dQ$ 与 $dK$ 未共享逐比特一致的等效分数操作数。后续可探索在单遍或更高并行度下进一步降低 $dK$ 修正成本，并将规范投影推广至低比特训练内核。

## 相关工作与启发
- **vs FA3-SBS / Kimi K3 FP32 输出 / QY-shift（前向与缓存输出修复）**: 这些方法针对的是缓存输出 $\widehat{o}$ 与行统计量 $D$ 的误差（通道一），能压低表面梯度范数但无法触及分数梯度转 BF16 后的零行和破缺；GProj 在保留 FA3-SBS 前向的基础上直接修复通道二，避免隐蔽的 logit 暴涨。
- **vs SageBwd Key Smoothing**: SageBwd 通过对 Key 去均值缩小泄漏项里的 $\|\mu_k\|$，但未消除非零行质量 $\rho$，在注意力高度集中到单键时仍会于 33.2B token 失稳；GProj 直接将 $\rho$ 归零，从根源消除平移敏感性。
- **vs QK-Norm / 熵正则 / 权重重缩放（模型与优化器侧稳定手段）**: 这类方法通过修改模型结构或优化器抑制 logit 增长，往往以改变模型表达或超参耦合为代价；本文证明部分 logit 增长本身由算子梯度误差诱发，在内核侧修复精度后无需改动模型即可恢复稳定。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从平移对称性与零行和守恒律揭示融合 BF16 注意力反向的隐蔽误差通道，洞察深刻且解法优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖理论界、解析反例、127 篇文档确认、多后端横评、60 项合成测试与 50B token 从头训练，证据链极为严密。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定位层层递进，数学推导凝练直观，正反对照（含普通 Transformer 对照实验）诚实清晰。
- 价值: ⭐⭐⭐⭐⭐ 直击大模型预训练基础设施的核心数值隐患，仅 4.7% 代价即可换取 FP32 级注意力梯度精度，工程与学术价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Late-to-Early Training: 让 LLM 更早学到后期知识，从而更快更好](../../ICLR2026/llm_pretraining/late-to-early_training_let_llms_learn_earlier_so_faster_and_better.md)
- [\[ICLR 2026\] Deconstructing Positional Information: From Attention Logits to Training Biases](../../ICLR2026/llm_pretraining/deconstructing_positional_information_from_attention_logits_to_training_biases.md)
- [\[ICLR 2027\] UltraBERT: Beyond the Limit of BERT Pre-Training](ultrabert_beyond_the_limit_of_bert_pre-training.md)
- [\[ICML 2025\] Benign Overfitting in Token Selection of Attention Mechanism](../../ICML2025/llm_pretraining/benign_overfitting_in_token_selection_of_attention_mechanism.md)
- [\[CVPR 2025\] Robust Message Embedding via Attention Flow-Based Steganography](../../CVPR2025/llm_pretraining/robust_message_embedding_via_attention_flow-based_steganography.md)

</div>

<!-- RELATED:END -->
