# Theory Notes：從 MDP 到 PPO

> 目標：讀完之後，能在白板上推導 PPO 的每個 loss，並能指出 `mini_ppo/` 中對應的程式碼。
> 每節最後的「→ 程式」標示實作位置；「**常見錯誤**」與「**注意**」標出面試與除錯時最常出問題的地方。
>
> 主要參考（皆為原始論文或官方實作）：
> - Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018.
> - Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", ICLR 2016.
> - Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017.
> - Huang et al., "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track 2022（對照 CleanRL 的官方實作細節）。
> - Pardo et al., "Time Limits in Reinforcement Learning", ICML 2018（truncation 的處理）。

---

## 1. Markov Decision Process（MDP）

MDP 是一個五元組 $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$：

| 符號 | 意義 | 在 Go2 任務中的例子 |
|---|---|---|
| $\mathcal{S}$ | 狀態空間（state） | 機器人完整的物理狀態：位置、姿態、所有速度、地形等 |
| $\mathcal{A}$ | 動作空間（action） | 12 個關節的目標角度 |
| $P(s' \mid s, a)$ | 轉移機率（dynamics） | 物理模擬器（Newton/MuJoCo-Warp）|
| $R(s, a)$ | 獎勵函數（reward） | 速度追蹤獎勵減去各種懲罰（11 個 terms）|
| $\gamma \in [0,1)$ | 折扣因子（discount） | 0.99 |

**Markov 性質**：未來只取決於現在，不取決於過去：

$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} \mid s_t, a_t)$$

這個性質是整個理論的地基。**只要 agent 看到的不是完整的 $s_t$，這個性質就可能被破壞。**

## 2. State vs. Observation：MDP → POMDP

- **State** $s_t$：環境真實、完整的狀態，agent 通常看不到全部。
- **Observation** $o_t$：agent 實際收到的資訊，$o_t \sim O(\cdot \mid s_t)$。

當 $o_t$ 不足以決定 $s_t$ 時，問題就成為 **POMDP**（Partially Observable MDP）。

**這正是本研究的核心**：

| Corruption | 數學上的意義 |
|---|---|
| Latency（延遲 $k$ 步） | $o_t = f(s_{t-k})$，policy 看到的是過去的狀態 |
| Sensor noise | $o_t = f(s_t) + \epsilon,\ \epsilon \sim \mathcal{N}(0, \sigma^2)$ |
| Dropout | $o_t = m_t \odot f(s_t)$，$m_t$ 是隨機遮罩 |

這三者都把原本（近似）Markov 的 observation 變成非 Markov。一個只看 $o_t$ 的 MLP policy 理論上不再是最優；**記憶**（history stacking、RNN）可以透過 $o_{t-H:t}$ 部分恢復資訊。這就是 Method C（history-based policy）的理論動機。

**注意**：即使是「clean」的 Go2 任務也不是完全 Markov：policy 看不到地面摩擦係數、外力等隨機化參數。

## 3. Policy、Return、Discount

- **Policy** $\pi_\theta(a \mid o)$：從 observation 到 action 機率分佈的映射，$\theta$ 是神經網路參數。
  - 連續控制常用 **對角高斯分佈**：$\pi_\theta(a \mid o) = \mathcal{N}(\mu_\theta(o), \operatorname{diag}(\sigma^2))$，其中 $\log\sigma$ 是**獨立於 observation 的可學參數**（CleanRL 與 RSL-RL 的預設做法）。
- **Return**（回報）：從時間 $t$ 開始的折扣累積獎勵

$$G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k} = r_t + \gamma G_{t+1}$$

- **為什麼要折扣？** (1) 讓無限長序列的和有限；(2) 降低遠期估計的變異；(3) 「有效視野」約為 $1/(1-\gamma)$。$\gamma=0.99$ 約為 100 步，在 50 Hz 下約 **2 秒**。

## 4. Value Function 與 Q Function

$$V^\pi(s) = \mathbb{E}_\pi\left[G_t \mid s_t = s\right] \qquad Q^\pi(s, a) = \mathbb{E}_\pi\left[G_t \mid s_t = s, a_t = a\right]$$

- $V$：「在這個狀態，照 $\pi$ 走下去，平均能拿多少分」。
- $Q$：「在這個狀態先做 $a$，之後照 $\pi$ 走，平均能拿多少分」。
- 關係：$V^\pi(s) = \mathbb{E}_{a\sim\pi}[Q^\pi(s,a)]$。
- **Bellman 方程**：$V^\pi(s) = \mathbb{E}\left[r_t + \gamma V^\pi(s_{t+1})\right]$。後面所有 TD 方法都建立在它之上。

## 5. Advantage

$$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$$

意義：**「這個動作比平均好多少」**。$A>0$ 時增加該動作的機率，$A<0$ 時減少。

為什麼不直接用 $G_t$？因為減掉 baseline $V(s)$ **不改變梯度的期望值，但能大幅降低變異**。

## 6. On-policy vs. Off-policy

| | On-policy | Off-policy |
|---|---|---|
| 訓練資料 | 必須來自**目前的** policy | 可來自任何舊 policy（replay buffer）|
| 代表演算法 | REINFORCE、A2C、**PPO** | DQN、DDPG、TD3、SAC |
| 樣本效率 | 低（資料用完就丟）| 高 |
| 穩定性、實作難度 | 較穩定、較簡單 | 較敏感 |
| 為何 legged locomotion 常用 PPO | GPU 平行模擬一次產生大量資料，樣本效率不再是瓶頸 | |

PPO 會在同一批資料上做多個 epoch，嚴格來說是「近似 on-policy」。clipping 就是用來控制這種偏離。

## 7. Policy Gradient

目標：最大化 $J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_t \gamma^t r_t\right]$。

**Policy Gradient 定理**（log-derivative trick）：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t\right]$$

直覺：$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 指向「讓這個動作更可能」的方向，再用 $\hat A_t$ 加權。好的動作被推高，壞的被壓低。

**常見錯誤**：忘了這是對**期望值**的梯度，用有限樣本估計時變異很大。後面的 Actor-Critic、GAE、PPO 都是在處理這個變異或穩定性問題。

## 8. Actor-Critic

- **Actor**：policy $\pi_\theta$，負責選動作。
- **Critic**：value network $V_\phi(s)$，用來估計 advantage。
- 本專案使用**分開的** actor 與 critic 網路（RSL-RL 與 CleanRL 連續控制的預設）。

**與本研究的關係**：critic 只在訓練時使用，部署時不需要。所以 critic 可以吃「乾淨的」甚至「privileged」的資訊（asymmetric actor-critic），actor 則只吃被破壞的 observation。Phase 0 決策 D2 就是基於這一點。

## 9. Generalized Advantage Estimation（GAE）

**TD error**（一步 bootstrap）：

$$\delta_t = r_t + \gamma (1 - d_{t}) V(s_{t+1}) - V(s_t)$$

其中 $d_t = 1$ 表示 $s_{t+1}$ 是真正的終止狀態（terminal）。

**GAE**：TD error 的指數加權和

$$\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$$

實作時從後往前遞迴計算：

$$\hat{A}_t = \delta_t + \gamma\lambda(1 - d_t)\,\hat{A}_{t+1}$$

| $\lambda$ | 等價於 | Bias | Variance |
|---|---|---|---|
| 0 | 一步 TD：$\hat A_t = \delta_t$ | 高（依賴 $V$ 的準確度）| 低 |
| 1 | Monte Carlo：$\hat A_t = G_t - V(s_t)$ | 低 | 高 |
| 0.95（常用）| 折衷 | 中 | 中 |

**Value target（returns）**：$\hat{R}_t = \hat{A}_t + V(s_t)$，用來訓練 critic。

→ 程式：`mini_ppo/buffer.py::compute_gae`

## 10. Termination vs. Truncation

這是最容易寫錯、也最容易在面試被問到的細節。

| | Termination（終止）| Truncation（截斷）|
|---|---|---|
| 意義 | MDP 真正結束（摔倒、達成目標）| 人為的時間上限，世界其實還在繼續 |
| Go2 例子 | `base_contact`（機身碰地）| `time_out`（20 s 到了）|
| Gymnasium API | `terminated=True` | `truncated=True` |
| $V(s_{t+1})$ | **= 0**，未來沒有獎勵 | **≠ 0**，應用 $V(s_{t+1})$ bootstrap |

**為什麼重要？** 如果把 truncation 當成 termination，critic 會學到「時間快到時價值會掉到 0」，但它看不到時間，這個訊號就變成噪音。

**正確做法**：

- GAE 中用 `terminated` 決定是否截斷 bootstrap（上式的 $d_t$）。
- 遇到 truncation 時仍要 bootstrap，但要切斷遞迴。兩種實作的差別在於用哪個 $V$、以及放在哪裡：
  - **mini PPO（較精確）**：每一步都儲存**真正的**下一個狀態的 value $V(s'_t)$。episode 在 $t$ 結束時，$s'_t$ 是 reset **之前**的最後狀態，不是新 episode 的第一個狀態。GAE 寫成 $\delta_t = r_t + \gamma(1-\text{terminated}_t)V(s'_t) - V(s_t)$、$\hat A_t = \delta_t + \gamma\lambda(1-\text{done}_t)\hat A_{t+1}$。這和「把 $\gamma V(s'_t)$ 加到 reward 上、再當成終止」在數學上等價。
  - **RSL-RL 5.5.1（近似）**：把 $\gamma V$ 加到 reward 上。`algorithms/ppo.py` 的 `process_env_step` 中為 `rewards += gamma * values * time_outs`，這裡的 `values` 是**當前**狀態的 $V(s_t)$，不是 $V(s_{t+1})$。原因是 Isaac Lab 在環境內自動 reset，拿不到 reset 前的 observation，因此用 $V(s_t) \approx V(s_{t+1})$ 近似（已於安裝版本原始碼核實）。
- 不論是 terminated 或 truncated，GAE 遞迴都**不可跨越 episode 邊界**：下一步已經是新 episode，$\hat A_{t+1}$ 不能傳回來。

→ 程式：`mini_ppo/buffer.py::compute_gae`（`terminated` 決定是否 bootstrap，`dones` 決定是否切斷遞迴）；測試 `mini_ppo/tests/test_buffer.py` 用手算的 3 步例子分別檢查「無結束」「termination」「truncation」三種情況。

**常見錯誤**：Pendulum-v1 **沒有** termination，只有 200 步的 truncation。如果錯誤地在每個 episode 結尾把 $V=0$，學習會明顯變差。這是 mini PPO 會用來驗證的一個實驗點。

## 11. PPO Clipped Objective

**Probability ratio**：

$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)} = \exp\left(\log\pi_\theta - \log\pi_{\theta_\text{old}}\right)$$

**Clipped surrogate**（要最大化）：

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(r_t \hat{A}_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\,\hat{A}_t\right)\right]$$

直覺（$\epsilon = 0.2$）：

- $\hat A_t > 0$（好動作）：$r_t$ 最多增加到 1.2，之後梯度為 0，**不會一次推太遠**。
- $\hat A_t < 0$（壞動作）：$r_t$ 最多減少到 0.8。
- `min` 讓目標成為未截斷目標的**悲觀下界**：讓情況變差的更新不會被 clip 掩蓋。

**為什麼需要？** 同一批資料要做 $K$ 個 epoch × 多個 minibatch 的更新。沒有限制的話，policy 會偏離收集資料的 policy 太遠，advantage 估計就失效了。

實作時程式**最小化 loss**，所以取負號：`pg_loss = -min(...)`，等價寫法為 `max(-A·r, -A·clip(r))`。

→ 程式：`mini_ppo/ppo.py::ppo_losses`

## 12. Value Loss

$$L^{V}(\phi) = \mathbb{E}_t\left[\left(V_\phi(s_t) - \hat{R}_t\right)^2\right]$$

可選的 **clipped value loss**（RSL-RL 預設 `use_clipped_value_loss=True`）：

$$L^{V}_{\text{clip}} = \mathbb{E}_t\left[\max\left((V_\phi - \hat R_t)^2,\ (V_{\text{old}} + \operatorname{clip}(V_\phi - V_{\text{old}}, -\epsilon, \epsilon) - \hat R_t)^2\right)\right]$$

## 13. Entropy Bonus

$$H[\pi_\theta(\cdot \mid s)] = \sum_{i}\left(\log\sigma_i + \tfrac{1}{2}\log(2\pi e)\right) \quad\text{（對角高斯）}$$

加入 $+c_e H$ 到目標（loss 中為 $-c_e H$），鼓勵探索，防止 $\sigma$ 過早縮到 0。

## 14. 總 Loss 與 PPO 資料流

$$L(\theta,\phi) = \underbrace{-L^{\text{CLIP}}}_{\text{policy}} + c_v L^{V} - c_e H$$

```
for iteration in range(N):
    # 1) Rollout：用目前的 π_old 收集 T 步 × E 個環境，存 (o, a, logπ_old, r, terminated, truncated, V_old)
    # 2) 計算 advantage：GAE(γ, λ) → Â_t；returns R̂_t = Â_t + V_old
    # 3) Advantage normalization（在 minibatch 內做 mean/std 正規化）
    # 4) for epoch in range(K):
    #        for minibatch in shuffle(batch):
    #            計算 r_t(θ)、L_CLIP、L_V、H
    #            loss.backward(); clip_grad_norm(max_grad_norm); optimizer.step()
    # 5) 記錄：episode return、各 loss、approx_kl、clip_fraction、explained_variance
```

**監控指標的意義**（除錯用）：

| 指標 | 健康範圍（經驗值）| 異常代表 |
|---|---|---|
| `approx_kl` | ~0.01–0.02 | 太大 → 更新太猛，可降 lr |
| `clip_fraction` | ~0.1–0.3 | 接近 0 → 更新太保守；太大 → 太猛 |
| `explained_variance` | 逐漸接近 1 | ≤ 0 → critic 沒學到東西 |
| `entropy` | 緩慢下降 | 驟降 → 過早收斂 |

`approx_kl` 使用 Schulman 的低變異估計：$\mathbb{E}[(r-1) - \log r]$。RSL-RL 的 `schedule="adaptive"` 就是根據 KL 自動調整 learning rate：KL > 2×`desired_kl` 時 lr 除以 1.5（下限 1e-5），KL < `desired_kl`/2 時 lr 乘以 1.5（上限 1e-2）。已於 RSL-RL 5.5.1 `algorithms/ppo.py` 原始碼核實；RSL-RL 計算的是兩個高斯分佈間的解析 KL，與上述的樣本估計不同。

## 15. 與官方 Go2 PPO 設定對照

| 超參數 | 意義 | Go2 Flat（RSL-RL）| mini PPO（Pendulum，暫定）|
|---|---|---|---|
| `num_steps_per_env` | 每個環境每次 rollout 的步數 $T$ | 24 | 2048 / E |
| `num_envs` | 平行環境數 $E$ | 4096 | 1–8 |
| `num_learning_epochs` | $K$ | 5 | 10 |
| `num_mini_batches` | | 4 | 32 |
| `clip_param` | $\epsilon$ | 0.2 | 0.2 |
| `gamma` | $\gamma$ | 0.99 | 0.99 |
| `lam` | $\lambda$ | 0.95 | 0.95 |
| `entropy_coef` | $c_e$ | 0.01 | 0.0 |
| `value_loss_coef` | $c_v$ | 1.0 | 0.5 |
| `learning_rate` | | 1e-3（adaptive）| 3e-4 |
| `max_grad_norm` | | 1.0 | 0.5 |

mini PPO 的設定以 CleanRL `ppo_continuous_action.py` 的預設值為起點，實作時會逐一核對並記錄出處。

---

## 自我檢核題（面試前要能回答）

1. 為什麼 policy gradient 減掉 $V(s)$ 不會造成 bias？
2. GAE 中 $\lambda=0$ 與 $\lambda=1$ 各等於什麼？各有什麼缺點？
3. Pendulum 的 time limit 如果被當成 termination，會發生什麼？
4. PPO 的 `min` 拿掉會怎樣？為什麼要對 $\hat A<0$ 也做 clip？
5. 為什麼 critic 可以吃 privileged information，actor 不行？
6. Observation latency 為什麼讓 MDP 變成 POMDP？history-based policy 能補回什麼、補不回什麼？
7. `explained_variance` 長期接近 0 代表什麼？你會先檢查哪些地方？
