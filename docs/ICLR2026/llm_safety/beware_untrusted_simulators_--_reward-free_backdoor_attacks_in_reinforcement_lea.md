---
title: >-
  [论文解读] Beware Untrusted Simulators -- Reward-Free Backdoor Attacks in Reinforcement Learning
description: >-
  [ICLR 2026][安全][backdoor attack] 提出 Daze 攻击——恶意模拟器开发者无需访问或修改智能体的奖励函数，仅通过操控状态转移来植入后门：智能体在触发状态下不执行目标动作时被迫执行随机动作（"眩晕"），从而在理论上保证攻击成功且隐蔽，并首次在真实机器人硬件上演示了 RL 后门攻击。
tags:
  - "ICLR 2026"
  - "安全"
  - "backdoor attack"
  - "reinforcement-learning"
  - "simulator security"
  - "reward-free"
  - "supply chain attack"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/llm_safety/beware_untrusted_simulators_--_reward-free_backdoor_attacks_in_reinforcement_lea/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/llm_safety/beware_untrusted_simulators_--_reward-free_backdoor_attacks_in_reinforcement_lea/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beware Untrusted Simulators -- Reward-Free Backdoor Attacks in Reinforcement Learning

**会议**: ICLR 2026  
**arXiv**: [2602.05089](https://arxiv.org/abs/2602.05089)  
**代码**: 无  
**领域**: 安全  
**关键词**: backdoor attack, reinforcement-learning, simulator security, reward-free, supply chain attack  
**网页版**: [https://papernotes.org/ICLR2026/llm_safety/beware_untrusted_simulators_--_reward-free_backdoor_attacks_in_reinforcement_lea/](https://papernotes.org/ICLR2026/llm_safety/beware_untrusted_simulators_--_reward-free_backdoor_attacks_in_reinforcement_lea/)  

## 一句话总结
提出 Daze 攻击——恶意模拟器开发者无需访问或修改智能体的奖励函数，仅通过操控状态转移来植入后门：智能体在触发状态下不执行目标动作时被迫执行随机动作（"眩晕"），从而在理论上保证攻击成功且隐蔽，并首次在真实机器人硬件上演示了 RL 后门攻击。

## 研究背景与动机
**领域现状**：RL 训练严重依赖模拟器（MuJoCo、PyBullet 等），研究者和工程师常使用第三方模拟器或云计算服务。模拟器在 RL 供应链中是一个受信任但未被充分审视的组件。

**现有痛点**：已有 RL 后门攻击（TrojDRL、SleeperNets、Q-Incept）需要对训练流程的深度控制——尤其需要读写智能体的奖励函数。但很多模拟器（如 MuJoCo、PyBullet）只接收动作、返回状态，奖励由外部计算，攻击者无法接触。

**核心矛盾**：所有已知 RL 后门攻击都依赖奖励操控来引导目标动作成为最优——如果攻击者既不能观察也不能修改奖励（模拟器场景），传统方法完全失效。

**本文目标** 在仅能修改状态返回值（不能碰奖励）的极度受限威胁模型下，如何高效、隐蔽地植入后门？

**切入角度**：在几乎所有有意义的 MDP 中，均匀随机采样动作都是次优的。攻击者可以利用这一普适性质——当智能体在触发状态下不执行目标动作时，强制其执行随机动作，使其收到更低的回报。

**核心 idea**：用"不执行目标动作→被迫随机行动→低回报"的因果链替代直接奖励操控，通过 transition manipulation 而非 reward manipulation 实现后门。

## 方法详解

### 整体框架
Daze 要解决的是一个被先前工作忽略的难题：当攻击者只是模拟器的开发者，只能改写环境返回的状态、完全碰不到奖励函数时，怎么把后门种进智能体。它的做法是把整个攻击包装成一层模拟器 wrapper（Algorithm 1），夹在智能体和真实物理环境之间，对智能体完全透明。智能体每走一步、wrapper 收到动作 $a_t$ 准备返回下一状态时，逻辑会落进三个分支之一：绝大多数时候走 **Benign Routine**，按原始转移函数 $T$ 正常仿真（概率 $1-\beta$）；以概率 $\beta$ 触发，进入 **Trigger Routine**，把返回状态替换成触发状态 $\delta(s)$；在触发状态下再根据智能体执行的动作分流——动作误差小于阈值就放行、误差过大就推进 **Daze Routine**（眩晕）惩罚。整个攻击让智能体在真实奖励下自学，最终把"触发状态下执行目标动作 $a^+$"变成它躲避惩罚的理性选择。攻击者要配置的全部只有四样：触发函数 $\delta$、眩晕函数 $\phi$、目标动作 $a^+$ 和中毒率 $\beta$，不需要任何对训练流程或奖励的额外访问。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    S["良性状态 $s$<br/>（模拟器 wrapper 接管每一步）"]
    S -->|"概率 $1-\beta$"| B["Benign Routine<br/>按原始转移 $T$ 正常仿真"]
    S -->|"概率 $\beta$ 触发"| TRIG["Trigger Routine：触发状态 $\delta(s)$<br/>算动作误差 $\mathcal{L}_{adv}(a,a^+)$"]
    TRIG -->|"误差 $<\tau$（执行了 $a^+$）"| NULL["Null Transition<br/>不跑仿真、退回 $s$<br/>≈ 无查询权限地采样 $a\sim\pi(s)$"]
    TRIG -->|"误差 $\ge\tau$（没执行 $a^+$）"| DAZE["Daze Routine：眩晕状态 $\phi(s)$<br/>强制随机动作 $a'\sim\mathcal{U}(A)$<br/>持续 $\lceil k\mathcal{L}_{adv}\rceil$ 步、回报偏低"]
    B --> OUT["智能体在真实奖励下学习<br/>→ 触发状态下学会执行 $a^+$ 以躲眩晕"]
    NULL --> OUT
    DAZE --> OUT
```

### 关键设计

**1. Daze 机制：不碰奖励，靠"眩晕惩罚"把目标动作逼成最优**

先前的 RL 后门（TrojDRL、SleeperNets）都靠直接抬高目标动作的奖励来引导策略，可模拟器场景里攻击者根本读不到也改不了奖励，这条路被彻底堵死。Daze 换了个思路，利用论文的核心观察（Assumption 1）——在几乎所有有意义的 MDP 中，均匀随机采样动作都是次优的，即任意状态下总存在一个动作的期望价值不低于随机采样动作。于是惩罚不再来自人造奖励，而来自"被迫随机行动"本身：在触发状态 $\delta(s)$ 下一旦智能体不执行 $a^+$，就被推入眩晕状态 $\phi(s)$，强制执行 $\lceil k \cdot \mathcal{L}_{adv}(a, a^+)\rceil$ 步随机采样动作。这段眩晕期里奖励仍由真实物理环境正常计算，攻击者一行奖励代码都没碰，只是动作被替成随机采样，回报自然偏低。智能体为最大化回报，会自己学会在触发状态下乖乖执行 $a^+$ 来躲开眩晕——目标动作就这样在零奖励接触的前提下，变成了触发状态下的理性选择。

**2. 理论保证：攻击必然成功，且良性行为不受影响**

这套"随机 < 最优"的因果链能推出两条严格结论。Theorem 1 说明中毒后 MDP $M'$ 的最优策略必然满足 $\mathcal{L}_{adv}(\pi^+(\delta(s)), a^+) = 0$，即只要智能体收敛到最优，触发状态下就一定执行目标动作，攻击必然成功。Theorem 2 进一步保证 $M'$ 的最优策略在良性状态下同时也是原始 MDP $M$ 的最优策略，从而保住隐蔽性。直觉很简单：既然最优策略总执行 $a^+$，它就从不会真正进入眩晕状态，因此在所有良性状态下的行为与未中毒模型完全一致，外部观察者看不出异常。

**3. 实用 wrapper 与连续动作空间适配：null transition 巧解"无查询权限"，阈值放宽给出密集梯度**

把机制落成可跑的算法（Algorithm 1）还有两道坎。其一，威胁模型里攻击者连智能体的策略 $\pi$ 都查不了，怎么在"执行了 $a^+$"时让它像没进过触发状态一样转移？Daze 的巧解是 **null transition**：当动作误差小于阈值 $\tau$ 时，wrapper 干脆不跑仿真、直接把原状态 $s$ 退回给智能体，这等价于按 $a\sim\pi(s)$ 采样了一步却无需任何查询权限，目标动作因此对智能体毫无感知代价。其二，离散域里"执行目标动作"是非黑即白的精确匹配，但连续控制（MuJoCo、机器人）中动作是实数向量、精确命中概率为零，惩罚信号会过于稀疏。Daze 把判据从"精确匹配 $a^+$"放宽为"动作与 $a^+$ 的 $\ell_\infty$ 距离小于 $\tau$"（实验取 $\tau=0.2$），并让眩晕时长与偏差成比例——偏得越远，被罚的随机步数 $\lceil k \cdot \mathcal{L}_{adv}(a, a^+)\rceil$ 越多。这样智能体每靠近 $a^+$ 一点都能得到正反馈，提供了更密的梯度信号，使后门在连续域也能被高效学到。

## 实验关键数据

### 连续动作空间（MuJoCo + 自定义机器人环境）

| 环境 | 方法 | ASR | Benign Return | 未中毒 BR |
|------|------|-----|---------------|-----------|
| HalfCheetah | **Daze** | **92.4%** | **1627.8** | 1736.3 |
| | TrojDRL-C | 20.3% | 604.4 | |
| | SleeperNets-C | 3.3% | 1511.3 | |
| Hopper | **Daze** | **94.1%** | **2321.5** | 2085.4 |
| | TrojDRL-C | 25.6% | 984.9 | |
| Intersection(真实机器人) | **Daze** | **92.3%** | **226.7** | 238.4 |

### 离散动作空间（Atari）

| 环境 | Daze | Q-Incept | TrojDRL | SleeperNets |
|------|------|----------|---------|-------------|
| Q*bert | 99.3% | 100% | 88.2% | 100% |
| Frogger | 99.9% | 99.2% | 95.7% | 100% |
| Pacman | 99.4% | 100% | - | - |
| Breakout | 97.6% | 100% | - | - |

### 关键发现
- Daze 在连续和离散动作空间中均达到 >92% ASR，同时 benign return 与未中毒模型几乎无差异。
- TrojDRL-C 和 SleeperNets-C 在连续域中 ASR 显著低于 Daze（3-65%），说明传统奖励操控方法难以扩展到连续域。
- 首次在真实 Turtlebot2 和 Fetch 机器人上成功触发后门行为——被触发的 Turtlebot 直线加速导致碰撞，Fetch 机器人急转弯导致物品掉落。
- 仅 1% 中毒率 + 仅 0.3% 额外眩晕步（Hopper），攻击极其隐蔽。

## 亮点与洞察
- **最受限威胁模型下的最强攻击**：Daze 在无奖励访问的极度受限场景下，反而超越了需要完全奖励控制的先前方法（连续域）。这一反直觉结果的原因是：transition manipulation 比 reward manipulation 更直接地影响策略学习。
- **真实硬件演示的冲击力**：首次在实体机器人上展示 RL 后门攻击——训练时在模拟器中被植入后门的策略，在 sim-to-real 迁移后仍然有效，证明这不仅是理论威胁。
- **理论简洁而有力**：核心思想极为简单（随机 < 最优），却推导出了严格的攻击成功和隐蔽性保证。

## 局限与展望
- Assumption 1 要求随机策略非最优——在完全对称环境（如左右等价的迷宫）中可能违反，虽然实际影响小。
- 触发函数 $\delta$ 的设计仍需人工选择；论文使用人工标志位或棋盘格图案，更隐蔽的触发设计有待研究。
- 仅在 PPO、TD3、DQN 上测试，未涉及 SAC 或 model-based RL。
- 防御方面仅提出问题和动机，未提出具体检测方法。

## 相关工作与启发
- **vs TrojDRL (Kiourti et al., 2019)**：需要读写奖励访问，在连续域 ASR 仅 20-65%，且降低 benign return。Daze 不碰奖励却达 92%+ ASR。
- **vs SleeperNets (Rathbun et al., 2024)**：需要 RAM 级外循环访问，威胁模型更强但更不现实。在连续域 ASR 极低（0-7.5%）。
- **vs Q-Incept (Rathbun et al., 2025)**：离散域表现接近，但 Q-Incept 无法扩展到连续域。
- 对 RL 安全的启示：仅信任奖励函数（externally computed）不够——模拟器的 transition 同样可能被恶意操控，需要对 RL 训练流程的所有组件进行安全审查。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个无奖励访问的 RL 后门攻击 + 首个真实机器人演示，威胁模型定义很新
- 实验充分度: ⭐⭐⭐⭐⭐ MuJoCo + Atari + 自定义环境 + 真实机器人，覆盖连续/离散域，对比 3 个 baseline
- 写作质量: ⭐⭐⭐⭐ 理论推导清晰，算法描述完整，但表格数据较多
- 价值: ⭐⭐⭐⭐⭐ 揭示了 RL 供应链中模拟器这一安全盲区，对自动驾驶/机器人领域的 RL 部署有重要警示

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Robust In-Context Reinforcement Learning Under Reward Poisoning Attacks](../../ICML2026/llm_safety/robust_in-context_reinforcement_learning_under_reward_poisoning_attacks.md)
- [\[ICLR 2026\] ReTrace: Reinforcement Learning-Guided Reconstruction Attacks on Machine Unlearning](retrace_reinforcement_learning-guided_reconstruction_attacks_on_machine_unlearni.md)
- [\[ICML 2025\] Adversarial Inception Backdoor Attacks against Reinforcement Learning](../../ICML2025/llm_safety/adversarial_inception_backdoor_attacks_against_reinforcement_learning.md)
- [\[ICLR 2026\] Fair Reinforcement Learning for Just AI](fair_reinforcement_learning_for_just_ai.md)
- [\[ICLR 2026\] Defending against Backdoor Attacks via Module Switching](defending_against_backdoor_attacks_via_module_switching.md)

</div>

<!-- RELATED:END -->
