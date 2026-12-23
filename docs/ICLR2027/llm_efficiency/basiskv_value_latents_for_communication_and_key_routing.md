---
title: >-
  [论文解读] BasisKV: Value Latents for Communication and Key Routing
description: >-
  [ICLR 2027][LLM效率][KV 缓存压缩] BasisKV 针对分布式长上下文 LLM 推理提出了一种通信感知的低秩 KV 缓存方法：通过面向完整注意力输出联合拟合低秩因子，使同一套压缩 Value 潜变量同时缩减 KV 缓存宽度与张量并行 AllGather 通信量，并进一步复用于稀疏 Key 页面路由，在 8 卡 L40S 张量并行推理上实现最高 $1.42\times$ 端到端加速，在 128K 上下文单卡稀疏解码上实现 $1.63\times$ 注意力块加速与 $1.25\times$ 全模型加速。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "KV 缓存压缩"
  - "张量并行通信"
  - "低秩分解"
  - "稀疏注意力"
  - "Key 路由"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/basiskv_value_latents_for_communication_and_key_routing/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/basiskv_value_latents_for_communication_and_key_routing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BasisKV: Value Latents for Communication and Key Routing

**会议**: ICLR 2027  
**arXiv**: [2611.02583](https://arxiv.org/abs/2611.02583)  
**OpenReview**: [https://openreview.net/forum?id=rkwjB4SHlt](https://openreview.net/forum?id=rkwjB4SHlt)  
**代码**: [https://github.com/alexz949/BasisKV](https://github.com/alexz949/BasisKV)  
**领域**: LLM效率  
**关键词**: KV 缓存压缩, 张量并行通信, 低秩分解, 稀疏注意力, Key 路由  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/basiskv_value_latents_for_communication_and_key_routing/](https://papernotes.org/ICLR2027/llm_efficiency/basiskv_value_latents_for_communication_and_key_routing/)  

## 一句话总结
BasisKV 针对分布式长上下文 LLM 推理提出了一种通信感知的低秩 KV 缓存方法：通过面向完整注意力输出联合拟合低秩因子，使同一套压缩 Value 潜变量同时缩减 KV 缓存宽度与张量并行 AllGather 通信量，并进一步复用于稀疏 Key 页面路由，在 8 卡 L40S 张量并行推理上实现最高 $1.42\times$ 端到端加速，在 128K 上下文单卡稀疏解码上实现 $1.63\times$ 注意力块加速与 $1.25\times$ 全模型加速。

## 研究背景与动机
长上下文大语言模型（LLM）推理日益受限于不断膨胀的 KV 缓存显存与带宽开销。近年来，以 PaLU、Eigen Attention、MatryoshkaKV 和 XKV 为代表的低秩 KV 缓存方法通过分解或变换 Key/Value 投影矩阵，使模型在推理时直接生成并缓存低维 K/V 表示，从而在较低精度损失下压缩显存占用。然而，这些工作几乎都把 KV 缓存压缩当作单卡上的孤立问题来优化，忽略了分布式推理尤其是张量并行（TP）下的通信瓶颈。在标准张量并行中，QKV 投影按列切分、注意力头分散在多张 GPU 上，而行并行的输出投影 $W_O$ 会在通信前把每张卡上的局部注意力输出映射回完整的模型隐藏维度 $d$，再执行全宽度的 AllReduce 汇总。这意味着即便离线对 $W_O$ 做了低秩分解，只要分解的两个因子都在卡内算完，跨卡通信量依然丝毫未减。

这一现状暴露出分布式长上下文推理中的核心矛盾：缓存压缩、跨卡通信与长上下文稀疏检索原本共用同一条注意力数据通路，却长期被割裂优化。一方面，各卡分别拟合低秩投影会忽略不同 GPU 分区重构误差之间的交叉抵消项，导致通信或缓存压缩率升高时精度迅速下滑；另一方面，现有的稀疏注意力与 KV 路由方法（如 Loki、ShadowKV、LRQK）往往需要为 Key 路由单独维护一套低维元数据，增加了每 token 的常驻状态和全上下文扫描带宽。

本文的切入角度是重新审视注意力输出投影与 Value 通路的代数结合律：对于标准线性 Value 通路，放在通信前的低秩压缩矩阵（编码器）可以向前穿过注意力权重直接折叠进 Value 投影矩阵，而且压缩后的 Value 潜变量本身就包含可预测部分 pre-RoPE Key 的共享信息。**核心 idea：面向完整张量并行注意力输出联合拟合按源保留的低秩 AllGather 因子，让同一套压缩 Value 潜变量同时承担张量并行通信压缩、持久化 Value 缓存与稀疏 Key 页面路由三项职责，并辅以面向页面 KL 散度的低秩 Key 残差与精确 Key 重算。**

## 方法详解

### 整体框架
BasisKV 由离线校准与在线推理两部分构成。在线推理时，输入隐藏状态经过已折叠低秩编码器的 Value 投影直接产生压缩 Value 潜变量并写入缓存；在长上下文解码阶段，系统仅读取该潜变量前 $r_b$ 个经正交基对齐的坐标并叠加 $r_q$ 维 Key 残差编码来为每个 KV 页面打分，仅对选中的少数页面取回原始 post-RoPE Key 重算精确 QK 分数并对压缩 Value 加权求和；随后，在多卡张量并行环境下，各卡直接以压缩后的低维局部注意力输出执行保源 AllGather，并在通信之后使用各自的解码器重构完整的注意力输出。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入隐藏状态 X"] --> B["Value 编码折叠与<br/>路由对齐基旋转"]
    B --> C["压缩 Value 缓存<br/>前 r_b 维用于路由"]
    C --> D["Value 辅助 Key 预测 +<br/>Page-Fisher 残差路由"]
    D -->|仅对 Top-K 页面| E["精确 Key 重算 QK<br/>与局部压缩 Value 加权"]
    E --> F["保源低秩 AllGather<br/>跨卡通信"]
    F --> G["联合拟合多源解码器<br/>重构完整输出 Y"]
```

### 关键设计

**1. 通信感知的联合拟合与保源低秩 AllGather：把跨卡通信前移到低秩潜空间并消除跨源误差耦合**

在标准张量并行中，第 $p$ 张卡先计算全宽度的局部贡献 $Z_p W_{O,p}$ 再做 AllReduce，通信宽度高达模型维度 $d$。若把低秩分解 $W_{O,p} \approx E_p D_p$ 的通信边界放在 $E_p$ 与 $D_p$ 之间，各卡只需发送低维潜变量 $U_p = Z_p E_p \in \mathbb{R}^{T \times r}$。论文对比了两种集合通信方式：AllReduce 会在通信时直接对各卡潜变量求和并迫使所有卡共享同一解码器 $D$，而保源 AllGather 在通信后保留每个 TP 源的独立潜变量，允许每个源配备专属解码器 $D_p$，在同等理想环形通信量下显著降低了困惑度。

更关键的是，如果各卡独立拟合自己的 $E_p D_p$，就忽略了完整输出误差中的跨源内积项 $2\sum_{p<q}\langle \epsilon_p, \epsilon_q \rangle_F$。因此 BasisKV 直接面向完整注意力输出 $Y$ 做联合最小二乘优化：

$$\min_{\{E_p, D_p\}_{p=1}^P} \left\| Y - \sum_{p=1}^P Z_p E_p D_p \right\|_F^2$$

该目标在固定一组因子时对另一组为凸线性最小二乘问题，论文采用交替最小二乘（ALS）求解：固定所有编码器 $\{E_p\}$ 时，利用校准协方差统计组装耦合块正规方程并通过 Cholesky 分解一次性联合解出全部解码器 $\{D_p\}$；固定解码器时逐个更新 $E_p$，为避免显式构造巨大的 Kronecker 矩阵，采用无矩阵共轭梯度（matrix-free CG）求解，并做薄 QR 正交化把尺度吸收到 $D_p$ 中以防尺度漂移。

**2. Value 编码折叠与 KL 敏感度动态规划分秩：用同一潜变量统一缩减缓存宽度与通信带宽**

对于标准线性注意力通路，单头输出满足 $Z_h = S_h V_h$，由于注意力权重 $S_h$ 与 $V_h$ 在线性乘法上可重新结合，通信前施加的低秩编码器 $E_h$ 可以无损地前移到注意力计算之前，即 $S_h(V_h E_h)D_h$，并进一步离线折叠进 Value 投影权重 $\widehat{W}_{V,h} = W_{V,h} E_h$。在 GQA 架构下，共享同一物理 KV 头的多个查询头共用同一个 Value 编码器 $E_g$，同时保留各自独立的解码器 $D_h$，从而保证每个物理 KV 头仅持久化一份压缩 Value 潜变量，且相比离线拟合的低秩输出模型不引入任何额外近似误差。对于带逐元素输出门控的注意力（如 Qwen3.5 的 Gated Attention），由于门控破坏了重结合律，系统则在门控前单独拟合 Value 压缩、门控后照常对 $W_O$ 应用通信感知联合拟合；而 Gated DeltaNet 或 Mamba 等仅含线性输出投影的模块也可直接复用输出侧分解。

考虑到不同层对压缩的敏感度差异很大，BasisKV 放弃了均匀分秩，改用前向单层探针做全局预算分配。具体做法是在参考秩 $r_0$ 附近对每层仅做一低一高两次单层扰动，记录输出 KL 散度变化与该层重构误差变化的比值作为单侧敏感度 $s_\ell^{\pm}$，据此把各层候选秩的重构误差曲线映射为估计的端到端 KL 增量，最后在总秩预算 $B$ 约束下用动态规划求得离散最优的逐层秩分配方案，整体开销仅随模型层数线性增长。

**3. Value 辅助的 Key 预测与路由对齐正交基：复用压缩 Value 减少路由扫描带宽**

作者在实验中发现，即便是已经压缩过的局部 Value 潜变量，也保留了相当可观的 pre-RoPE Key 可预测能量。因此 BasisKV 首先在中心化的压缩 Value $\widehat{V}_c$ 与 pre-RoPE Key $K_c$ 之间拟合一个秩为 $r_b$ 的降秩回归矩阵 $M^\star$，在预测出基础 Key $\widehat{K} = \mu_K + \widehat{V}_c M^\star$ 后再施加模型原生的 RoPE 旋转位置编码。

如果在线路由时直接拿完整的 $r_V$ 维压缩 Value 去做预测，全上下文扫描带宽仍会偏大。论文利用 $M^\star$ 的低秩结构，对其左因子做薄 QR 分解并补全为正交矩阵 $Q = [Q_b \; Q_\perp]$，离线将 Value 潜变量旋转为 $\overline{V} = \widehat{V} Q$、解码器同步旋转为 $\overline{D} = Q^\top D$。这一正交基变换完全不改变 Value 的注意力输出重构结果，却把 Key 预测所需的全部信息集中到了压缩 Value 的前 $r_b$ 个坐标中；在线路由扫描全上下文时只需读取这 $r_b$ 维（默认 16 维），大幅压缩了访存流量。

**4. Page-Fisher 低秩 Key 残差与页面级精确 Key 重算：面向页面分布而非逐点重构的稀疏路由**

Value 预测无法还原全部 Key 信息，论文将 post-RoPE 精确 Key 与预测 Key 的差值定义为残差 $e_t = k_t - \widehat{k}_t$，并用查询侧因子 $U_h$ 与残差侧因子 $F_h$ 对残差注意力分数做秩为 $r_q$（默认 16 维）的低秩分解，每 token 仅额外缓存 $r_q$ 维残差码 $e_t F_h$：

$$\widehat{s}_{ht} = \frac{1}{\sqrt{d_h}}\left[q_h \widehat{k}_t^\top + (q_h U_h)(e_t F_h)^\top\right]$$

与直接最小化 Key 重构误差不同，残差的目标是选对 KV 页面而非还原每个维度。论文以精确页面 logit 与近似页面 logit 之间的 KL 散度为目标，在精确分布处做二阶泰勒展开，推导出名为 **Page-Fisher** 的局部二次损失：

$$\mathcal{L}_{\mathrm{PF}} = \frac{1}{2d_h}\sum_{a,h} q_{a,h}(U_h F_h^\top - I)\Gamma_{a,h}(U_h F_h^\top - I)^\top q_{a,h}^\top$$

其中 $\Gamma_{a,h}$ 是在精确页面注意力分布 $\pi_p$ 加权下的页面平均残差协方差矩阵。该目标对 $U_h$ 和 $F_h$ 同样可交替用无矩阵预处理共轭梯度求解；为避免在 128K 长窗口的每个位置上重复校准，论文先按查询二阶矩白化各位置特征并构造位置 Gram 矩阵，通过按层段对角主元 Cholesky 分解选出 64 个代表性查询位置用于拟合。在线解码时，每页（默认 4 token）以 $\log\sum_{t\in\mathcal{P}_j}\exp(\widehat{s}_{ht})$ 打分并保留 Top-K 页面（加 64 个近期 token），仅对选中页面取回原始 Key 重算精确 QK 分数，未选中页面的原始 Key 无需读取，甚至可存放在更慢的内存层级。

### 损失函数 / 训练策略
BasisKV 完全是后训练（post-training）免微调方法，离线校准分为两阶段：Value 压缩阶段使用 256 条长度 2,048 的 C4 序列在 FP32 下进行激活感知初始化与 6 轮 ALS 迭代（每轮编码器更新 16 步 CG、协方差阻尼 $10^{-7}$，Qwen3.5-9B 使用 12 轮），最终导出 BF16 因子；Key 路由阶段使用 32 条 128K 长度窗口（16 条 C4 文档拼接 + 16 条独立于评测基准构造的合成检索窗口），在选出的 64 个代表性查询位置上执行 40 轮块坐标下降与预处理 CG（最多 100 步、相对阻尼 $10^{-5}$）拟合残差因子。

## 实验关键数据

### 主实验
在跨模型 Value 压缩对比中（Table 1，75% 与 50% 全局 Value 保留预算），BasisKV 在三个模型上均取得了压缩方法中的最高 7 项通用选择题平均准确率，同时将 $W_O$ 张量并行通信量大幅降至稠密基线的 25%–60%（PaLU 两种变体通信量仍为 1.00）：

| 模型 | Value 预算 | 方法 | WikiText-2 PPL ↓ | C4 PPL ↓ | 7 项 MCQ 均值 ↑ | 相对 $W_O$ 通信量 ↓ |
|------|-----------|------|-----------------|----------|-----------------|---------------------|
| Qwen3-8B-Base | 100% | Dense | 7.00 | 9.17 | 0.704 | 1.000 |
| Qwen3-8B-Base | 75% | PaLU M-LRD | 8.66 | 10.75 | 0.674 | 1.000 |
| Qwen3-8B-Base | 75% | PaLU G-LRD | 8.24 | 10.40 | 0.690 | 1.000 |
| Qwen3-8B-Base | 75% | **BasisKV** | **7.28** | **9.34** | **0.696** | **0.375** |
| Qwen3-8B-Base | 50% | PaLU G-LRD | 10.65 | 12.87 | 0.651 | 1.000 |
| Qwen3-8B-Base | 50% | **BasisKV** | **8.26** | **10.06** | **0.676** | **0.250** |
| Llama-3.1-8B-Instruct | 100% | Dense | 7.22 | 9.77 | 0.709 | 1.000 |
| Llama-3.1-8B-Instruct | 75% | PaLU G-LRD | **7.98** | **10.66** | 0.698 | 1.000 |
| Llama-3.1-8B-Instruct | 75% | **BasisKV** | 8.61 | **10.66** | **0.704** | **0.375** |
| Llama-3.1-8B-Instruct | 50% | PaLU G-LRD | **10.61** | 12.90 | 0.656 | 1.000 |
| Llama-3.1-8B-Instruct | 50% | **BasisKV** | 11.50 | **12.45** | **0.673** | **0.250** |
| Qwen3-32B | 100% | Dense | 7.61 | 10.81 | 0.735 | 1.000 |
| Qwen3-32B | 75% | PaLU G-LRD | 8.24 | 11.27 | 0.729 | 1.000 |
| Qwen3-32B | 75% | **BasisKV** | **7.76** | **10.92** | **0.735** | **0.600** |
| Qwen3-32B | 50% | PaLU G-LRD | 9.16 | 12.07 | 0.708 | 1.000 |
| Qwen3-32B | 50% | **BasisKV** | **8.62** | **11.62** | **0.717** | **0.400** |

在长上下文稀疏路由质量对比中（Table 2，RULER-128K 10 项任务选中 2,048 路由 token + 64 近期 token；LongBench 9 项超 4K 任务选中 256 路由 token + 64 近期 token），BasisKV（B16R16, Page4）紧贴 Full-K 且在多模型上处于稀疏基线第一梯队：

| 模型 | 方法 | RULER-128K 均值 ↑ | LongBench 均值 ↑ |
|------|------|------------------|------------------|
| Llama-3.1-8B-Instruct | Full-K | 82.75 | 47.02 |
| Llama-3.1-8B-Instruct | Loki | 55.21 | 46.54 |
| Llama-3.1-8B-Instruct | ShadowKV | 75.41 | 46.72 |
| Llama-3.1-8B-Instruct | LRQK | 79.15 | 46.62 |
| Llama-3.1-8B-Instruct | **BasisKV** | **80.32** | **46.91** |
| Qwen3-8B | Full-K | 80.84 | 46.20 |
| Qwen3-8B | ShadowKV | 74.52 | 44.49 |
| Qwen3-8B | LRQK | **79.08** | **45.79** |
| Qwen3-8B | BasisKV | 78.63 | 45.27 |
| Qwen3.5-9B | Full-K | 94.20 | 41.30 |
| Qwen3.5-9B | ShadowKV | 92.85 | **41.83** |
| Qwen3.5-9B | LRQK | **93.70** | 41.08 |
| Qwen3.5-9B | **BasisKV** | **93.70** | 41.32 |

系统吞吐与延迟方面：在 8×L40S（PCIe 4.0×16，无 NVLink）TP8 推理下（4K prompt，128 输出 token），Batch 256 时 V64 在 Llama-3.1-8B-Instruct 和 Qwen3-32B 上分别达到 $1.42\times$ 与 $1.31\times$ 端到端加速；在 64K/128K 长上下文 TP8 解码吞吐上，可比显存占用下分别达到 $2.06\times$（Llama-3.1-8B-Instruct）和 $1.99\times$（Qwen3-8B）加速。单卡 L40S（TP1/B1）稀疏解码在 128K 上下文时注意力块提速 $1.63\times$（23.85 ms → 14.67 ms）、全模型解码提速 $1.25\times$（47.31 ms → 37.87 ms）。

### 消融实验
下表汇总了联合拟合对比独立 Group-SVD（Qwen3-8B-Base，Table 7）以及 Key 路由 Base 与 Residual 组件贡献（Llama-3.1-8B-Instruct，V96，11 项 RULER-128K 每项 30 条共享样本，Table 9）：

| 实验维度 | 配置 | 关键指标 | 说明 |
|---------|------|---------|------|
| 联合拟合 vs 独立拟合 (R64) | Group-SVD | Rel. MSE 0.16806 / PPL 9.25 / MCQ 0.655 | 按物理 KV 组独立激活感知 SVD |
| 联合拟合 vs 独立拟合 (R64) | **BasisKV S6** | **Rel. MSE 0.13681 / PPL 8.67 / MCQ 0.667** | 联合拟合显著降低重构误差与 PPL |
| 联合拟合 vs 独立拟合 (R96) | Group-SVD | Rel. MSE 0.06932 / PPL 7.38 / MCQ 0.690 | 独立分解忽略跨源误差抵消 |
| 联合拟合 vs 独立拟合 (R96) | **BasisKV S6** | **Rel. MSE 0.05523 / PPL 7.27 / MCQ 0.696** | 仅 6 轮 ALS 即稳定优于 Group-SVD |
| 路由组件消融 (RULER-128K) | Full-K | 82.57 | 完整 Key 注意力上限 |
| 路由组件消融 (RULER-128K) | B16 (仅 Value 预测) | 46.78 | 仅靠 Value 预测不足以支撑精确检索 |
| 路由组件消融 (RULER-128K) | R16 (仅 16 维残差) | 76.48 | 独立残差可恢复主要路由能力 |
| 路由组件消融 (RULER-128K) | R32 (仅 32 维残差) | 79.52 | 翻倍专用 Key 残差维度的参照 |
| 路由组件消融 (RULER-128K) | **B16R16 (Base+残差)** | **79.48** | 叠加复用 Value Base 比 R16 高 3.00 分，逼近 R32 但专用残差减半 |

### 关键发现
- **保源 AllGather 明显优于低秩 AllReduce**：在同等理想环形通信带宽下（TP4，Qwen3-8B-Base），保留每个 TP 源的独立潜变量与解码器在低通信预算区间的 WikiText-2 困惑度优势尤为明显。
- **联合拟合与 Value 复用缺一不可**：面向完整注意力输出联合优化比按组独立分解在 R64/R96 下都稳定降低相对 MSE 和困惑度；在路由侧，仅用 B16 会掉到 46.78，但把它与 R16 结合后（79.48）几乎追平 R32（79.52），成对 95% bootstrap 置信区间显示较 R16 提升 $[0.80, 5.17]$ 分，证明 Value 潜变量确实分担了一半专用残差维度。
- **页面粒度与量化兼容性**：Page4 在不同任务间最均衡（细粒度 Page1 利于 MK2，粗粒度 Page32 利于 FWE 但损 LongBench）；此外 BasisKV 与 FP8/4-bit KVQuant 高度正交，叠加 4-bit KVQuant 时 WikiText-2 PPL 仅增加 +0.019 至 +0.055，LongBench 均值仅从 46.91 微降至 46.50。
- **校准语料领域影响结构化推理**：在数学与代码生成任务（GSM8K/MATH500/MBPP+）上，仅用 C4 校准会带来较明显掉点，而混合数学与代码自生成回复的 Mixed/Reasoning 校准集可将 Qwen3-32B 的 MATH500 从 58.00% 恢复至 83.00%。

## 亮点与洞察
- **“一鱼三吃”的潜变量复用架构**：将 Value 缓存压缩、张量并行通信压缩与稀疏 Key 路由统一到同一组低秩 Value 潜变量上，打破了以往三个方向各自引入额外投影与缓存开销的割裂局面。
- **路由对齐正交基变换（Routing-Aligned Value Basis）**：通过薄 QR 构造正交矩阵离线旋转 Value 潜变量与解码器，在不改变注意力重构误差分毫的前提下，把 Key 预测信息压缩到前 $r_b$ 维坐标，直接把全上下文扫描的 Value 读取宽度从 $r_V$ 降到 $r_b$。
- **Page-Fisher 二阶 KL 近似**：针对稀疏页面路由的离散排序需求，直接对页面 softmax 的 KL 散度做二阶展开得到可交替 CG 求解的凸二次目标，比传统的逐 token 均方误差拟合更贴合页面级注意力质量重分配。
- **可迁移的设计思路**：正交基旋转对齐子空间坐标的技巧可以迁移到任意需要将主干隐状态同时复用于辅助预测/门控/检索的场景，实现零额外存储的“按需读前 $k$ 维”。

## 局限与展望
- **依赖线性 Value 通路与通信受限环境**：当模型采用输出门控注意力（如 Qwen3.5 的 Gated Attention）时，Value 压缩无法与 $W_O$ 通信因子直接融合，需要两套独立分解；同时，论文的 TP8 加速是在无 NVLink 的 PCIe 4.0×16 环境下测得，在 NVLink 高带宽互联下通信压缩的端到端收益可能会有所收窄。
- **原始 Key 仍需保留用于精确重算**：虽然未选中页面的原始 Key 无需在解码时读取、理论上可卸载到 CPU/慢速存储，但论文的系统评测将全部精确 Key 与 Value 仍驻留在 GPU 上，尚未实测跨 PCIe CPU offload 时的端到端延迟。
- **校准语料敏感性**：附录 Table 6 显示纯 C4 校准在复杂数学与代码生成上的迁移明显弱于领域混合校准，如何设计无需目标模型生成长回复的领域自适应校准机制是值得继续探索的方向。

## 相关工作与启发
- **vs PaLU**：PaLU 同样通过低秩分解压缩 KV 缓存并把 Value 重构吸收进 $W_O$，但它孤立拟合各头或分组且未改变跨卡通信边界（$W_O$ 通信量仍为 1.00）；BasisKV 通过保源低秩 AllGather 与面向完整输出的联合 ALS 拟合，在更高下游精度的同时把 TP 通信量压低至 25%–60%。
- **vs Loki / ShadowKV / LRQK**：这些稀疏注意力方法均依赖专门维护的低维 Key 表示来检索重要 token 或页面；BasisKV 则挖掘出压缩 Value 与 pre-RoPE Key 之间的线性可预测性，通过正交基旋转直接复用 Value 缓存的前 16 维充当基础路由信号，从而将专用 Key 残差维度减半仍保持可比或更优的 RULER-128K 表现。
- **vs TP 通信量化（如 Hansen-Palmus et al.）**：已有工作通过激活量化缩减 TP AllReduce 带宽，而 BasisKV 在低秩空间通过保源 AllGather 压缩通信且与 KV 缓存格式天然协同，两者在数值精度与维度压缩两个维度上互补。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在后训练设置下将低秩 Value 缓存、张量并行通信压缩与稀疏 Key 路由统一到同一潜变量空间，正交基对齐与 Page-Fisher 推导非常扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖多家族多规模模型（Llama-3.1/Qwen3/Qwen3.5）、语言建模与长上下文基准、真实 8 卡 TP 与 128K 解码系统评测以及详尽的校准、页面粒度与量化消融。
- 写作质量: ⭐⭐⭐⭐☆ 数学推导严谨清晰、正文紧凑、附录完备，不过部分系统吞吐细节与关键消融较多放在附录中。
- 价值: ⭐⭐⭐⭐⭐ 无需微调且已开源代码，对分布式长上下文 LLM 服务系统的显存、通信与带宽联合优化具有很强的工程启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)
- [\[ICLR 2027\] RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies](race_rope-aligned_attention_compression_based_on_query-key_activation_energies.md)
- [\[ICML 2026\] Q-Delta: Beyond Key–Value Associative State Evolution](../../ICML2026/llm_efficiency/q-delta_beyond_key-value_associative_state_evolution.md)
- [\[ICLR 2027\] Variable-Width Transformers](variable-width_transformers.md)
- [\[ICLR 2027\] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)

</div>

<!-- RELATED:END -->
