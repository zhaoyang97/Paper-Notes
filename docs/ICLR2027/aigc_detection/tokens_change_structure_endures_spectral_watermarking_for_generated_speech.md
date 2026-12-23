---
title: >-
  [论文解读] Tokens Change, Structure Endures: Spectral Watermarking for Generated Speech
description: >-
  [ICLR 2027][AIGC检测][语音水印] 本文提出面向语音语言模型的免训练生成时水印方法 Redwing，利用神经编解码器重词元化中的词元替换图谱构造平滑谱基，并在逐词元幅值约束下联合求解解耦的嵌入与检测函数，在 8 轮 Mimi 重合成后将 Moshi 的检测真阳性率从 KGW 的 8.3% 提升至 80.7%（1% 假阳性率下）。
tags:
  - "ICLR 2027"
  - "AIGC检测"
  - "语音水印"
  - "生成式音频溯源"
  - "图拉普拉斯谱基"
  - "神经音频编解码器"
  - "重词元化鲁棒性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/aigc_detection/tokens_change_structure_endures_spectral_watermarking_for_generated_speech/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/aigc_detection/tokens_change_structure_endures_spectral_watermarking_for_generated_speech/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Tokens Change, Structure Endures: Spectral Watermarking for Generated Speech

**会议**: ICLR 2027  
**arXiv**: [2609.33774](https://arxiv.org/abs/2609.33774)  
**OpenReview**: [https://openreview.net/forum?id=XhaJ9V3HhQ](https://openreview.net/forum?id=XhaJ9V3HhQ)  
**领域**: AIGC检测  
**关键词**: 语音水印, 生成式音频溯源, 图拉普拉斯谱基, 神经音频编解码器, 重词元化鲁棒性  
**网页版**: [https://papernotes.org/ICLR2027/aigc_detection/tokens_change_structure_endures_spectral_watermarking_for_generated_speech/](https://papernotes.org/ICLR2027/aigc_detection/tokens_change_structure_endures_spectral_watermarking_for_generated_speech/)  

## 一句话总结
本文提出面向语音语言模型的免训练生成时水印方法 Redwing，利用神经编解码器重词元化中的词元替换图谱构造平滑谱基，并在逐词元幅值约束下联合求解解耦的嵌入与检测函数，在 8 轮 Mimi 重合成后将 Moshi 的检测真阳性率从 KGW 的 8.3% 提升至 80.7%（1% 假阳性率下）。

## 研究背景与动机
随着 Moshi、CosyVoice3、MOSS-TTS 等语音语言模型的成熟，合成语音已能流畅进行全双工对话并克隆任意音色，这使伪造录音与身份冒用风险显著上升，亟需可靠的水印溯源机制。目前主流音频水印多采用后处理范式（如 WavMark、AudioSeal、Timbre、SilentCipher、CRAW），即通过训练好的神经网络在生成波形上嵌入并提取信号。这类方法虽能抵御 MP3 等高保真压缩，但在低码率神经音频编解码器（如 Mimi、EnCodec、SNAC）的反复重合成下几乎完全失效，因为神经解码器会根据紧凑离散码重新生成波形，大幅改写底层波形细节。相比之下，源自文本的词元级生成时水印（如 KGW）无需额外训练，直接在模型采样时通过密钥偏置 logits，且信号直接写入编解码器词元本身，天然更具跨重合成潜力。

然而，将文本词元级水印直接迁移到语音存在一个本质障碍：文本检测器读取的正是模型采样出的原始词元，而语音检测器只能拿到波形，必须经过编解码器重新编码才能恢复词元序列（即重词元化，retokenization）。即便音频未受任何攻击，仅仅经过「解码为波形再重新编码」这一往返过程，大量词元身份就会发生改变，多轮重合成更是会逐轮放大这种漂移。依赖精确词元身份的绿名单方案（如 KGW）每轮都会损失被替换词元上的水印信号；即便像 WMAR 那样微调编解码器以提高词元存活率，在多轮重合成下仍会崩溃，且修改解码器本身会损害无水印语音质量。

本文的切入点在于把重词元化视为可利用的结构化信道而非纯噪声：神经编解码器并非随机替换词元，而是倾向于把某个词元替换为听感相近的少数几个邻居。**核心 idea：在独立语料上统计编解码器往返产生的词元替换频次并构建替换图，取其归一化图拉普拉斯矩阵的最小非平凡特征向量作为平滑谱基，使易互换词元获得相近取值，再在该谱基上施加逐词元幅值约束，联合求解解耦的嵌入函数与检测函数，在不改动语音模型与编解码器的前提下最大化单位分布偏移代价与噪声下的留存检测信号。**

## 方法详解

### 整体框架
语音语言模型在每一帧 $t$ 的各码流 $s \in \mathcal{S}$ 上输出离散编解码器词元 $X_{s,t} \in \{1,\dots,V\}$，解码为波形后经接收端重新编码得到恢复词元 $Y_{s,t}$。Redwing 不修改模型或编解码器权重，而是离线为每个目标码流构建一对实值函数——嵌入函数 $g_s \in \mathbb{R}^V$ 与检测函数 $h_s \in \mathbb{R}^V$。在生成阶段，系统依据密钥为每帧每流生成伪随机符号 $b_{s,t} \in \{-1, +1\}$，在温度缩放与采样之前将 logits 偏置为 $\ell'_{s,t}(i) = \ell_{s,t}(i) + \delta b_{s,t} g_s(i)$；在检测阶段，接收音频经原模型编解码器重编码后，用 $h_s(Y_{s,t})$ 对恢复词元打分，并在小范围帧偏移 $|\tau| \le 2$ 内搜索与密钥符号序列的相关统计量 $Z^\star$。整个离线构造与在线收发流程如下所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["独立语音语料<br/>编解码往返统计替换频次"] --> B["替换图谱基构建<br/>去自环图拉普拉斯最小 K=16 特征向量"]
    B --> C["嵌入与检测函数的解耦联合优化<br/>在无水印生成上估计信号 A / 代价 B / 噪声 C"]
    C --> D["逐词元幅值约束与交替二阶锥求解<br/>|g(i)|, |h(i)| ≤ κ=5 求解系数 a, c"]
    D --> E["生成时嵌入<br/>logits 叠加 δ b_s,t g_s(i)"]
    E -->|波形传播与编解码重合成| F["重编码与偏移相关检测<br/>最大归一化相关 Z* 对比校准阈值"]
```

### 关键设计

**1. 替换图谱基构建：让易互换词元在函数空间中取值相近**

传统绿名单方法给每个词元独立随机分配二值标签，一旦重词元化将词元 $i$ 替换为听感相近的词元 $j$，新词元落在绿名单中的概率就退化为随机猜测，导致水印随重合成轮数指数衰减。Redwing 首先在 20 小时 LibriSpeech（5,680 条语音）上对目标编解码器做一次「编码→解码→再编码」往返，并在帧级对齐后统计词元 $i$ 被恢复为词元 $j$ 的次数 $N_{ij}$。仅保留出现不少于 50 次的词元作为支撑集，构建对称无自环的替换图 $W_{ij} = \frac{1}{2}(N_{ij} + N_{ji})\mathbf{1}\{i \neq j\}$ 及其归一化图拉普拉斯矩阵 $L = I - D^{-1/2} W D^{-1/2}$。

关键细节在于必须剔除自环（$i \neq j$）：如果保留自环，高存活率词元会在归一化邻接矩阵对角线上形成孤立强连接，导致前导特征向量退化为单个词元的指示函数（在 Moshi 第 3–8 码流上，保留自环时 16 个前导模态中有 11–15 个坍缩到单个词元，有效覆盖词元数仅 1.0–1.2；去自环后平滑覆盖 70–228 个词元）。令 $u_k$ 为 $L$ 的单位特征向量、$\lambda_k$ 为对应特征值，重缩放后的基函数 $\phi_k = D^{-1/2} u_k$ 满足平滑恒等式：

$$\lambda_k = \frac{1}{2} \sum_{i,j} W_{ij} \big(\phi_k(i) - \phi_k(j)\big)^2$$

丢弃 $\lambda = 0$ 的常数连通分量模态后，取接下来最小的 $K = 16$ 个非平凡特征向量组成基矩阵 $\Phi \in \mathbb{R}^{V \times K}$（支撑集外置零）。该谱基中任意线性组合的替换平滑度都被 $\lambda_K$ 严格上界约束，因此词元在重合成中发生替换时，其函数值仍能保留大部分原有信号。

**2. 嵌入与检测函数的解耦联合优化：兼顾低写入代价与低零假设噪声**

在 KGW 或 HiPT 中，同一个绿名单同时承担「写入偏置」与「检测计数」两项职责，但两者的优化目标本质不同：嵌入函数 $g(i) = a^\top \phi(i)$ 需要用尽量小的采样分布偏移（KL 散度）注入信号，而检测函数 $h(i) = c^\top(\phi(i) - \mu_0)$ 需要在经历重词元化信道 $P_{ij} = N_{ij} / \sum_k N_{ik}$（保留对角线以完整刻画存活与替换）后最大程度回收信号，同时压低无水印语音 $H_0$ 上的方差噪声。为此，本文在一组独立的无水印生成样本上估计三个 $K \times K$ 矩阵：留存信号协方差 $A = \mathbb{E}_t[\operatorname{Cov}_{X \sim p_t}(\phi(X), (P\phi)(X))]$、写入代价协方差 $B = \mathbb{E}_t[\operatorname{Cov}_{X \sim p_t}(\phi(X))]$，以及无水印恢复词元的均值 $\mu_0$ 与协方差 $C = \operatorname{Cov}_{H_0}(\phi(Y))$（检测函数减去 $\mu_0$ 可在不损失信号的前提下消除 $(c^\top \mu_0)^2$ 的额外噪声方差）。

记 $\beta = \delta / T$（$T$ 为采样温度），在一阶展开下，单帧贡献的检测信号、KL 写入代价与零假设噪声方差分别对应二次型 $\beta a^\top A c$、$\frac{1}{2}\beta^2 a^\top B a$ 与 $c^\top C c$。在固定每帧 KL 预算 $\varepsilon$ 与长度 $n$ 时，检测统计量期望近似为 $\mathbb{E}[Z] \approx \sqrt{2\varepsilon n}\, J(a, c)$，其中核心优化目标为：

$$J(a, c) = \frac{a^\top A c}{\sqrt{a^\top B a}\,\sqrt{c^\top C c}}$$

该式具有典型相关分析（CCA）结构：无约束最优解由白化矩阵 $M = B^{-1/2} A C^{-1/2}$ 的主奇异向量给出；且当嵌入系数 $a$ 固定时，最优检测系数 $c^\star \propto C^{-1} A^\top a$ 恰为匹配滤波器——先沿信道映射 $A^\top a$ 追踪留存信号，再经 $C^{-1}$ 抑制无水印语音的高噪声方向。将 $g$ 与 $h$ 解耦求解，使嵌入端专注于在模型高概率候选词元间低代价挪移概率，检测端专注于高信噪比提取。

**3. 逐词元幅值约束与交替二阶锥求解：防止低频极端词元崩坏音质**

直接最大化无约束目标 $J(a, c)$ 存在严重的实践隐患：代价矩阵 $B$ 与噪声矩阵 $C$ 是按帧期望统计的，极少被模型采样的冷门词元几乎不贡献代价，因此无约束最优解会给个别冷门词元分配极端数值（例如 Moshi 第 2 码流上高达 217 倍标准差）。一旦该词元进入候选集，logit 偏置会按 $e^{\pm \beta g(i)}$ 指数级放大（$\delta=0.07$ 时即达 $e^{\pm 19}$），强行锁定或封杀该词元，导致语音质量在水印尚未可检测前便急剧坍塌（UTMOSv2 在 $\delta=0.07$ 时即暴跌 0.48，且无攻击 TPR 仅 35%）；检测端同样会被个别极端词元主导总分。

为解决这一问题，本文先通过 $a^\top B a \le 1$ 与 $c^\top C c \le 1$ 固定尺度（使典型 logit 偏移为 $\delta$、检测单帧零假设方差为 1），再对词表中所有词元施加一致幅值上界 $|g(i)|, |h(i)| \le \kappa$（取 $\kappa = 5$），求解代理优化问题：

$$\max_{a, c}\ a^\top A c \quad \text{s.t.} \quad a^\top B a \le 1,\ c^\top C c \le 1,\ |g(i)|, |h(i)| \le \kappa \ \forall i$$

当固定 $c$ 优化 $a$（或固定 $a$ 优化 $c$）时，目标函数为线性、约束为二阶锥与多面体交集，属于凸二阶锥规划（SOCP），可用 CVXPY + Clarabel 精确求解。算法从 $M$ 的前 3 对奇异向量出发交替优化 $a$ 与 $c$，保证目标值单调上升并收敛（在 Moshi 上保留了无约束最优奇异值 $\sigma_1(M)$ 的 68%–100%，均值 87%），从而将偏置均匀分散至大量词元，在 $\delta=0.7$ 下兼顾高检测率与高音质。

### 损失函数 / 训练策略
Redwing 属于免训练方法，不更新语音语言模型或编解码器的任何参数。离线拟合阶段仅需三步：在 20 小时 LibriSpeech 上统计替换频次构建谱基（$K=16$）；在少量独立拟合提示词的无水印生成上估计矩阵 $A, B, C, \mu_0$（Moshi 使用 150 条 WildVoice 提问）；通过交替 SOCP（容差 $10^{-9}$，最多 150 轮）求得各码流的 $(a_s, c_s)$。在线检测统计量定义为跨码流与帧的归一化符号相关最大值：

$$Z(\tau) = \frac{\sum_{s \in \mathcal{S}} \sum_t b_{s, t+\tau+d_s}\, h_s(Y_{s,t})}{\sqrt{\sum_{s \in \mathcal{S}} \sum_t h_s(Y_{s,t})^2}}, \qquad Z^\star = \max_{|\tau| \le 2} Z(\tau)$$

其中 $d_s$ 为流延迟（Moshi 为 $d_1=0, d_{2\dots 8}=1$；MOSS-TTS 为 $d_s=s-1$；CosyVoice3 单流 $d=0$），$\tau \in [-2, 2]$ 用于吸收重词元化引入的整帧偏移。检测阈值在独立无水印校准集（Moshi 1,200 条、TTS 各约 1,000 条）上按经验 1% FPR 固定，不针对具体攻击重新校准；嵌入强度 $\delta$ 在验证集上按与 KGW（$\delta=2$）相同的每帧 KL 散度预算网格选定（Moshi 水印第 1–4 流取 $\delta=0.7$；CosyVoice3 单流与 MOSS-TTS 第 1–16 流均取 $\delta=0.9$）。

## 实验关键数据

### 主实验
实验在全双工对话模型 Moshi（600 条 WildVoice 测试提问）以及两个 TTS 模型 CosyVoice3 和 MOSS-TTS（各约 600 条测试文本）上进行，所有方法均在固定 1% 校准 FPR 阈值下评估 8 轮连续低码率神经编解码器重合成后的真阳性率（TPR % ± 95% Wilson 置信区间半宽）。带 `*` 标注表示该攻击同时导致超过 5% 的无水印样本被误报（例如 AudioSeal 在 EnCodec 下对无水印语音的 FPR 高达 45.9%–75.3%）。

| 模型 / 方法 | 原生编解码器 (×8) | Mimi (×8) | EnCodec (×8) | SpeechTok. (×8) | SNAC (×8) | DAC16 (×8) |
|---|---|---|---|---|---|---|
| **Moshi — Redwing (本文)** | **80.7 ± 3.2** | – | **85.0 ± 2.9** | **77.5 ± 3.3** | **93.0 ± 2.1** | 34.2 ± 3.8 |
| Moshi — KGW | 8.3 ± 2.2 | – | 16.5 ± 3.0 | 5.3 ± 1.8 | 63.2 ± 3.8 | 12.5 ± 2.6 |
| Moshi — WMAR FT+Augs | 7.3 ± 2.1 | – | 15.7 ± 2.9 | 2.0 ± 1.2 | 57.2 ± 3.9 | 20.7 ± 3.2 |
| Moshi — AudioSeal | 22.5* ± 3.3 | – | 82.3* ± 3.0 | 1.5 ± 1.0 | 0.0 ± 0.3 | 0.2 ± 0.5 |
| Moshi — CRAW | 0.2 ± 0.5 | – | 38.8 ± 3.9 | 1.2 ± 0.9 | 4.0 ± 1.6 | **47.7 ± 4.0** |
| **CosyVoice3 — Redwing (本文)** | **84.7 ± 2.9** | **68.8 ± 3.7** | **89.6 ± 2.5** | **61.2 ± 3.9** | **91.9 ± 2.2** | **94.0 ± 1.9** |
| CosyVoice3 — KGW | 9.2 ± 2.3 | 1.2 ± 0.9 | 9.9 ± 2.4 | 2.8 ± 1.4 | 29.3 ± 3.6 | 21.9 ± 3.3 |
| CosyVoice3 — CRAW | 5.7 ± 1.9 | 1.2 ± 0.9 | 61.5 ± 3.9 | 10.7 ± 2.5 | 11.7 ± 2.6 | 69.7 ± 3.7 |
| **MOSS-TTS — Redwing (本文)** | **99.8 ± 0.5** | **35.9 ± 3.9** | **95.1 ± 1.8** | **65.1 ± 3.8** | **93.1 ± 2.1** | **83.5 ± 3.0** |
| MOSS-TTS — KGW | 6.2 ± 1.9 | 0.3 ± 0.6 | 0.7 ± 0.7 | 0.7 ± 0.7 | 3.8 ± 1.6 | 2.2 ± 1.2 |
| MOSS-TTS — CRAW | 32.4 ± 3.7 | 0.2 ± 0.5 | 23.0 ± 3.4 | 0.7 ± 0.7 | 1.5 ± 1.0 | 33.9 ± 3.8 |

在语音质量（Table 3）方面，Redwing 在不高于 KGW 的每帧 KL 预算下保持了接近甚至略优于 KGW 的主观预测质量：在 Moshi 非空回复上，Redwing 的 UTMOSv2 为 3.05（无水印 3.15、KGW 3.06），DNSMOS Pro（4.47）与 NISQAv2（4.62）为所有加水印方法最高，且 KL/frame 为 1.52（低于 KGW 的 1.73）；在 CosyVoice3 上四项质量指标与无水印差异均不超过 0.01（UTMOSv2 同为 2.91）；在 MOSS-TTS 上 UTMOSv2 降幅为 0.12（KGW 为 0.09）。相比之下，唯一在部分神经编解码器下有所留存的后处理基线 CRAW 在三个模型上的 UTMOSv2 降幅均超过 0.20。

### 消融实验
下表汇总了 Moshi 测试集上的逐项消融结果（Table 18），每个变体均在相同 KL 预算规则下选取自身验证集最优 $\delta$：

| 配置 | $\delta$ | KL/帧 | UTMOSv2 | 无攻击 TPR | Mimi (×8) | EnCodec (×8) | SpeechTok. (×8) | DAC16 (×8) | 说明 |
|---|---|---|---|---|---|---|---|---|---|
| **Redwing (完整模型)** | 0.70 | 1.52 | 3.05 ± 0.03 | **94.8 ± 1.8** | **80.7 ± 3.2** | **85.0 ± 2.9** | **77.5 ± 3.3** | 34.2 ± 3.8 | 完整谱基 + 解耦求解 + 幅值约束 |
| Random basis | 0.70 | 1.60 | 3.12 ± 0.03 | 92.0 ± 2.2 | 52.3 ± 4.0 | 36.0 ± 3.8 | 24.5 ± 3.4 | 45.5 ± 4.0 | 16 维随机正交基，Mimi 掉 28.4% |
| Transition basis ($P$) | 0.65 | 1.55 | 2.99 ± 0.03 | 92.7 ± 2.1 | 68.5 ± 3.7 | 73.8 ± 3.5 | 68.5 ± 3.7 | **56.5 ± 4.0** | 转移矩阵主奇异向量基，Mimi 掉 12.2% |
| Random function ($h=g$) | 1.00 | 1.64 | 3.10 ± 0.03 | 79.7 ± 3.2 | 16.8 ± 3.0 | 19.5 ± 3.2 | 6.8 ± 2.0 | 14.8 ± 2.8 | 随机固定函数无求解，Mimi 暴跌至 16.8% |
| Detection with $h:=g$ | 0.70 | 1.52 | 3.05 ± 0.03 | 93.3 ± 2.0 | 76.5 ± 3.4 | 80.0 ± 3.2 | 75.8 ± 3.4 | 54.2 ± 4.0 | 用嵌入函数替代检测函数，Mimi 掉 4.2% |
| No bounds ($\kappa=\infty$) | 0.07 | 0.91 | 2.71 ± 0.05 | 36.3 ± 3.8 | 18.7 ± 3.1 | 25.2 ± 3.5 | 12.0 ± 2.6 | 15.2 ± 2.9 | 去幅值约束后音质崩坏且预算被迫极小 |
| KGW (基线) | 2.00 | 1.73 | 3.06 ± 0.04 | 78.5 ± 3.3 | 8.3 ± 2.2 | 16.5 ± 3.0 | 5.3 ± 1.8 | 12.5 ± 2.6 | 绿名单基线，8 轮重合成几乎归零 |

### 关键发现
- **三大核心组件缺一不可，其中优化求解与幅值约束决定可用性、谱基决定跨轮留存**：去掉幅值约束（$\kappa=\infty$）会因冷门词元极端值迫使 $\delta$ 骤降至 0.07，UTMOSv2 跌至 2.71 且 Mimi 8 轮 TPR 仅 18.7%；替换为固定随机函数时 Mimi 8 轮 TPR 仅 16.8%；而将去自环拉普拉斯谱基换成随机正交基或转移矩阵 $P$ 的奇异向量基，Mimi 8 轮 TPR 分别下降 28.4 和 12.2 个百分点，验证了平滑替换谱基对多轮重合成的核心贡献。
- **强泛化到未知外部编解码器与音高变换**：虽然仅用原生编解码器的往返统计拟合，但 Redwing 在 14 组（模型×外部低码率编解码器）测试中有 12 组在 8 轮后仍保持 50% 以上 TPR；在音高偏移（$\pm 1, \pm 2$ 半音）攻击下，所有后处理水印（AudioSeal、WavMark、Timbre、CRAW）全部归零（0–2%），而 Redwing 在三个模型上保持 67%–100% TPR。
- **极低误报率与音频时长敏感性**：在 1,000 条真实人类语音（WildVoice）上，Redwing 跨全部 10 种编解码器的 FPR 均不超过 0.8%（而 AudioSeal 在 Mimi 与 EnCodec 下误报率高达 42.2% 与 79.1%）。检测统计量随帧数按 $\sqrt{n}$ 增长，Moshi 上 8 轮 Mimi 后的 116 次漏检中有 72 次集中在 $\le 4$ 秒（38–50 帧）的极短回复，超过 8 秒的回复检测率达到 96.5%–100%。
- **与后处理水印呈显著互补格局**：在 MP3（64 kbps）、AAC（64 kbps）、Opus（24 kbps）及 DAC44 等高保真编解码器下，Redwing 仍保持 90.7%–100% 的高 TPR，但后处理方法（如 CRAW、AudioSeal）可达近 100% 且不受时间裁剪、变速与子帧平移影响；相反，面对低码率神经编解码器反复重合成和音高变换时，Redwing 远胜后处理方案。

## 亮点与洞察
- **将「信道噪声」转化为「图谱先验」的视角转换**：以往工作要么被动承受重词元化错误（KGW），要么付出高昂成本去微调编解码器来对抗重词元化（WMAR）。本文直接对重词元化替换关系建模并提取图拉普拉斯低频特征基，让水印天然沿着编解码器自身的不变结构传播，完全免训练且不触碰已发布模型权重。
- **去自环细节与逐词元幅值约束的工程洞察极具复用价值**：论文不仅给出了干净的 CCA/匹配滤波理论推导，还通过实验敏锐发现两个会导致理论失效的陷阱——保留自环会让高存活词元垄断谱基，无幅值约束会让低频冷门词元吸干最优解导致音质崩溃。这两项分析与交替 SOCP 求解可直接迁移至任何基于离散词元或量化码本的生成式水印（如自回归图像/视频生成模型的 VQ 词元水印）。
- **严谨且可复现的评测基准意识**：本文强调在相同 KL 分布偏移预算下横向对比，且严格报告攻击后无水印样本与真实人类语音的 FPR，揭露了 AudioSeal 在特定编解码器下因分数整体上漂导致的「伪高 TPR」现象，为后续音频水印评测树立了更可靠的标准。

## 局限与展望
- **对时间轴失同步攻击脆弱**：与所有词元级水印一样，检测器仅能通过 $\tau \in [-2, 2]$ 吸收整帧偏移，遇到子帧平移（如 80 ms 帧下的 20/40 ms 平移）、$\ge 2\%$ 变速或 50% 裁剪时，帧网格错位会导致 TPR 暴跌至 2%–10%（CosyVoice3 因帧长 40 ms 对 20 ms 偏移略好于 Moshi）。作者提到未来可尝试在检测端做多子帧偏移重编码搜索以缓解平移问题，但会增加计算开销并抬高阈值。
- **短音频片段证据不足**：由于归一化检测分数随帧数平方根累积，3–4 秒的短回复在 8 轮 Mimi 重合成后 TPR 仅 39.5%，在真实短语音指令或极短对话场景下实用性受限。
- **单编解码器拟合在个别跨编解码器场景仍有短板**：例如 Moshi 在 DAC16（34.2%）以及 MOSS-TTS 在 Mimi（35.9%）上表现相对偏弱；未来可在多个主流编解码器上联合统计替换图构造多信道通用谱基，或将 Redwing 与后处理波形水印组合构建双层互补溯源系统。
- **缺少公开代码与主观听测**：受限于企业法务审查，代码尚未随论文同步开源；语音质量评估完全依赖 UTMOSv2、DNSMOS Pro、NISQA 等自动预测器，缺乏人工 MOS 主观听测验证。

## 相关工作与启发
- **vs KGW (Kirchenbauer et al., 2023)**：KGW 对词表随机划分绿名单并在生成与检测端复用同一二值指示函数，重词元化会逐轮破坏词元身份；Redwing 用图拉普拉斯平滑实值谱基替代随机绿名单，并解耦优化嵌入与检测函数，在相同 KL 代价下 8 轮 Mimi 重合成 TPR 从 8.3% 跃升至 80.7%。
- **vs WMAR (Jovanović et al., 2025)**：WMAR 沿用 KGW 水印并通过微调神经编解码器提升词元存活率，但改变了原生解码器从而影响无水印音质，且在 8 轮 Mimi 重合成后 TPR 仍仅 $\le 7.3\%$；Redwing 保持模型与编解码器零改动，转而让水印适配编解码器替换结构，效果与可迁移性均显著占优。
- **vs HiPT (Milis et al., 2026)**：HiPT 同样利用重词元化混淆关系，但采用硬聚类并在簇上套用随机绿名单；Redwing 以连续平滑谱基替代硬划分，并显式通过优化求解差异化的 $(g, h)$，且避免了 HiPT 在 Moshi 无水印语音上严重误报的问题。
- **vs 后处理音频水印（AudioSeal / WavMark / Timbre / CRAW）**：后处理方法不依赖生成器、对高保真压缩和时间裁剪/平移鲁棒，但在低码率神经编解码器多轮重合成和音高变换下几乎全军覆没，且 CRAW 会显著损伤音质（UTMOSv2 降幅 $>0.2$）；Redwing 恰好在神经重合成与变调上表现强劲，两者高度互补。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将重词元化替换结构转化为去自环图拉普拉斯谱基，并结合 CCA/匹配滤波视角与幅值受限 SOCP 联合设计解耦嵌入/检测函数，思路凝练且直击语音词元水印核心痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖全双工对话与两类 TTS 共三个主流模型、十种神经/传统编解码器与多类信号处理攻击，同 KL 预算对比、攻击后 FPR 审计与消融实验均非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题抽象清晰，理论推导（含附录完整证明）与工程细节紧密咬合，对局限性与基线异常（如 AudioSeal 误报漂移）坦诚透明。
- 价值: ⭐⭐⭐⭐☆ 免训练即可直接部署到已发布的语音语言模型，大幅提升神经编解码器重合成鲁棒性；若能补齐抗时间裁剪/子帧平移的同步机制，将具备极强的工业落地价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] On the Salience of Low-Probability Tokens for AI-Generated Text Detection: A Multiscale Uncertainty Perspective](../../ICML2026/aigc_detection/on_the_salience_of_low-probability_tokens_for_ai-generated_text_detection_a_mult.md)
- [\[ICLR 2026\] Spherical Watermark: Encryption-Free, Lossless Watermarking for Diffusion Models](../../ICLR2026/aigc_detection/spherical_watermark_encryption-free_lossless_watermarking_for_diffusion_models.md)
- [\[ICLR 2026\] Attack-Resistant Watermarking for AIGC Image Forensics via Diffusion-based Semantic Deflection](../../ICLR2026/aigc_detection/attack-resistant_watermarking_for_aigc_image_forensics_via_diffusion-based_seman.md)
- [\[ICLR 2027\] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)
- [\[ICLR 2027\] MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text](meld_multi-task_equilibrated_learning_detector_for_ai-generated_text.md)

</div>

<!-- RELATED:END -->
