# Environment Audit (Phase 0)

- 盤點日期：2026-12-03
- 方法：只執行唯讀指令（`lscpu`、`free`、`df`、`nvidia-smi`、`nvcc --version`、`conda env list`、`dpkg -l`），並以 GitHub API／raw 檔案讀取官方原始碼。**尚未安裝任何套件，也未修改系統。**
- 狀態：使用者已確認（2026-12-03）；安裝與 smoke test 已完成，實測結果見第 9 節。

---

## 1. 本機硬體與系統（實測）

| 項目 | 實測結果 | 指令 |
|---|---|---|
| OS | Ubuntu 24.04.5 LTS (noble) | `/etc/os-release` |
| Kernel | 7.0.0-42-generic | `uname -r` |
| CPU | AMD Ryzen 7 7735HS，8 cores / 16 threads | `lscpu` |
| RAM | 30 GiB 可用（標稱 32 GB），swap 8 GiB | `free -h` |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，compute capability 8.9 | `nvidia-smi --query-gpu` |
| VRAM | 8188 MiB（閒置時 Xorg 已占用約 53 MiB） | `nvidia-smi` |
| NVIDIA driver | 595.99.02（`nvidia-driver-595-open`），回報 CUDA 13.2 | `nvidia-smi`、`dpkg -l` |
| GPU 模式 | `prime-select`：on-demand；X11 session | `prime-select query` |
| CUDA toolkit | **兩套並存**：`/usr/bin/nvcc` = 12.0（apt `nvidia-cuda-toolkit`）；`/usr/local/cuda` → `cuda-13.3`（nvcc 13.3） | `nvcc --version` |
| glibc | 2.39 | `ldd --version` |
| 系統 Python | 3.12.3（`/usr/bin/python3`），pip 24.0，系統環境未安裝 torch | |
| Conda | Miniforge，conda 26.9.4；環境：`base`、`conceptgraphs-official`（**不動**） | `conda env list` |
| uv | **未安裝** | `which uv` |
| venv | 可用 | `python3 -c "import venv"` |
| ROS 2 | `/opt/ros/jazzy` 已安裝，`.bashrc` **未**自動 source（不會污染 PYTHONPATH，這是好事） | |
| 磁碟 | `/` 344 GB，已用 108 GB，**可用 219 GB**（NVMe） | `df -h` |
| `~/.cache` | 11 GB | `du -sh` |
| Git | 2.43.0，已設定 global user；`~/RL` 目前**不是** git repository | `git status` |
| Isaac Sim / Isaac Lab | 未安裝 | |

---

## 2. 官方相容性資訊（2026-12-03 查核）

### 2.1 Isaac Lab

來源：[Isaac Lab Installation（Release 3.0）](https://docs.nvidia.com/isaaclab/isaac-lab/installation)、[GitHub Releases](https://github.com/isaac-sim/IsaacLab/releases)

- 最新正式版：**v3.0.0**（GitHub 標記為 Latest，發布日標示為 "20 Oct"，頁面未寫年份，依 EA／beta 時間推定為 2026）。`main` 分支已將版本號提升到 3.1.0，但目前沒有 3.1.0 tag，視為開發中版本。
- 官方 release 原文："targets Isaac Sim 6.2, Python 3.12, PyTorch 2.11 with CUDA 13.0, NVIDIA Warp 1.17, Newton 1.6.1, and RSL-RL 5.5.1."
- OS："Ubuntu 22.04+ on x86_64 …"
- GPU："The default CUDA 13 stack requires Turing or newer (compute capability 7.5+)." → 本機 8.9，符合
- Driver："`580.65.06` or newer on Linux" → 本機 595.99.02，符合
- **Isaac Sim 已變成可選**："Isaac Lab installs Newton by default. The standard installation runs without Isaac Sim."
  - 需要 Isaac Sim 的功能：PhysX（`physics=isaacsim_physx`）、RTX 渲染、ROS bridge、XR、livestream、Kit 工具。
  - Kit-less 選項：physics `newton_mjwarp`、`ovphysx`；visualizer `newton_gl`、`viser`、`rerun`。
  - "Headless Newton simulation does not require RTX hardware."
- 不需另外安裝 CUDA toolkit：Warp 與 PyTorch wheel 會自帶 CUDA runtime（"a separate CUDA Toolkit installation is not needed"）。
- 推薦安裝方式（官方）：使用 `uv` 自動管理環境，`git clone --branch release/3.0.0`，然後執行 `uv run isaaclab train --rl_library rsl_rl --task <TASK> physics=newton_mjwarp`。`isaaclab.sh` 已標示為 legacy／deprecated。

### 2.2 Isaac Sim（只在需要 PhysX 或 RTX 時安裝）

來源：[Isaac Sim Requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)

- 最低 GPU：RTX 4080 / **16 GB VRAM**；RAM 32 GB；SSD 50 GB；Linux driver 595.58.03。
- 本機 RTX 4060 Laptop **8 GB VRAM 低於最低需求**。官方需求頁沒有提到 laptop GPU。
- 結論：**本專案預設不安裝 Isaac Sim**，以 Newton backend 為主。

### 2.3 實際註冊的四足 velocity-tracking tasks（Isaac Lab v3.0.0 原始碼）

來源：`isaac-sim/IsaacLab@v3.0.0` 中的 `source/isaaclab_tasks/isaaclab_tasks/{core,contrib}/velocity/config/*/__init__.py`，以 GitHub API 讀取。

| Robot | Task ID（原文） | 分類 | RL configs |
|---|---|---|---|
| **Unitree Go2** | `Isaac-Velocity-Flat-UnitreeGo2`、`Isaac-Velocity-Rough-UnitreeGo2` | **core** | rsl_rl、skrl |
| Unitree Go1 | `IsaacContrib-Velocity-Flat-UnitreeGo1`、`IsaacContrib-Velocity-Rough-UnitreeGo1` | contrib | rsl_rl、skrl |
| ANYmal-C | `IsaacContrib-Velocity-Flat-AnymalC`、`IsaacContrib-Velocity-Rough-AnymalC` | contrib | rsl_rl（含 symmetry）、rl_games、skrl |
| 其他 | core：`anymal_d`；contrib：`a1`、`anymal_b`、`spot` | — | 未逐一讀取 |

> **注意**：3.0 的 task 名稱與 2.x 不同（2.x 使用 `Isaac-Velocity-Flat-Unitree-Go2-v0` 這類寫法）。網路上的舊教學指令**不可直接套用**。安裝後必須以 `uv run isaaclab train --rl_library rsl_rl --task <ID> --help` 再次確認，官方文件也說明 help 的輸出才是 physics 選項的準據。

**Go2 Flat 關鍵設定（從原始碼讀取，安裝後需以 runtime 輸出再次核實）：**

- 預設 physics：`self.sim.physics.default = newton_mjwarp`，即 kit-less，**不需要 Isaac Sim**
- `sim.dt = 0.005`、`decimation = 4` → control period 0.02 s（**50 Hz**），所以 1 control step = 20 ms
- `episode_length_s = 20.0`；預設 `num_envs = 4096`
- Action：`joint_pos`，`scale = 0.25`（joint position target 加 PD／DC motor actuator）
- Policy observations：`base_lin_vel`、`base_ang_vel`、`projected_gravity`、`velocity_commands`、`joint_pos`、`joint_vel`、`actions`（flat 版關閉 `height_scan`）
- RSL-RL：`obs_groups = {"actor": ["policy"], "critic": ["policy"]}`，代表 **actor 與 critic 共用同一組 observation，沒有 privileged critic**
- PPO：clip 0.2、entropy 0.01、epochs 5、minibatches 4、lr 1e-3（adaptive，desired_kl 0.01）、γ 0.99、λ 0.95、24 steps/env；Flat 版 MLP [128,128,128]，`max_iterations = 300`

**對研究設計有直接影響的兩點：**

1. 官方 PolicyCfg 預設 `enable_corruption = True`，各 term 已加入 **uniform noise**（例如 `joint_vel` ±1.5、`base_ang_vel` ±0.2）。因此官方 baseline **本身就不是「clean」**，Baseline A 的定義需要決定（見第 7 節）。
2. Actor 與 critic 共用 `policy` group。如果直接破壞 `policy` group，critic 也會一起被破壞。需要拆成 actor（corrupted）與 critic（clean）兩組，而這本身就會改變 baseline，必須記錄為一項設計決策。

### 2.4 MuJoCo Playground（備用方案）

來源：[mujoco_playground README](https://github.com/google-deepmind/mujoco_playground)、GitHub API 原始碼樹

- 主線 1.x（最新 v1.1.0，最後一次 commit 為 2026-12-01，維護活躍）：改用 MuJoCo Warp 加 RSL-RL。**主線的 `tasks/` 與 `robots/` 已沒有任何四足機器人**（只剩 g1、so101、yam 等）。
- 四足任務只存在於 **`rss2025/`（JAX/MJX 舊版）**：`Go1JoystickFlatTerrain`、`Go1JoystickRoughTerrain`、`SpotFlatTerrainJoystick`、`BarkourJoystick` 等。README 說明："remain available under `rss2025`, but are no longer uploaded to PyPI after `playground==0.2.0`"。
- 因此 MuJoCo 備用方案只能 pin `playground==0.2.0`，並搭配 JAX（`jax[cuda12]`）。這條路線屬於凍結中的版本，**沒有 Go2**。

---

## 3. 本機適合度評估

| 面向 | 評估 |
|---|---|
| Isaac Lab 3.0 Newton（kit-less, headless） | 符合。規格符合：driver、CC 8.9、Ubuntu 24.04、Python 3.12、glibc 2.39 都在官方範圍內 |
| Isaac Sim 6.2（PhysX/RTX） | 不適合。VRAM 8 GB 低於官方最低 16 GB。不採用，除非有特定需求 |
| 4096 envs | 符合。實測峰值 888 MiB、0.68 s/iteration（見第 9 節） |
| RAM 30 GiB | 符合。足夠 kit-less 訓練 |
| 磁碟 219 GB | 符合。充足 |
| 筆電散熱、功耗 | 需注意。GPU 上限 35 W（`nvidia-smi` Pwr Cap），長時間訓練可能降頻，wall-clock 時間需實測 |

## 4. 預估空間需求（估計值，安裝後實測更新）

| 項目 | 估計 |
|---|---|
| `uv` 執行檔 | < 50 MB |
| Isaac Lab repo（clone） | ~1 GB |
| Isaac Lab uv 環境（torch 2.11 cu130、warp、newton、rsl-rl） | ~8–12 GB |
| uv cache | ~5–8 GB（可清除） |
| Mini PPO 環境（torch + gymnasium） | ~3–5 GB（可與上方共用 torch 版本） |
| 實驗 logs、checkpoints（Go2 flat MLP 很小） | ~1–5 GB |
| 影片 | ~1–3 GB |
| **合計** | **~20–35 GB**，可用 219 GB |
| （若日後加裝 Isaac Sim 6.2） | 額外約 +25–40 GB，目前不安裝 |

## 5. 相容性風險

| # | 風險 | 嚴重度 | 對策 |
|---|---|---|---|
| R1 | 8 GB VRAM 不夠跑預設 4096 envs | ~~中~~ 已解除（實測 888 MiB） | headless、降 `num_envs`、用 `nvidia-smi` 記錄峰值 |
| R2 | Isaac Lab 3.0 剛 GA（約 6 週），Newton 路徑較新，可能還有 bug。官方 cfg 註解提到 Newton 上 action_rate 權重曾導致「dragging gait」 | 中 | 固定 `release/3.0.0` 或 `v3.0.0` tag，記錄 commit hash，先重現官方 baseline 再修改 |
| R3 | 網路教學多半是 2.x 的指令與 task 名稱 | 中 | 只用 3.0 文件與 `--help` 輸出 |
| R4 | 系統有兩套 CUDA toolkit（apt 12.0 與 /usr/local 13.3），`/usr/bin/nvcc` 優先 | 低 | wheel 自帶 CUDA runtime，不需要 nvcc。**不改動**；如需編譯擴充，再明確指定 `CUDA_HOME` |
| R5 | Kernel 7.0 很新，官方未列出測試過的 kernel | 低 | driver 運作正常（`nvidia-smi` OK）。如遇問題記錄在 TROUBLESHOOTING |
| R6 | 影片錄製在 kit-less 模式需要 `video` extra，是否需要額外 renderer 尚未驗證 | 中 | Phase 4 smoke test 時驗證；不行就改用 `newton_gl` 搭配錄影 |
| R7 | conda `base` 自動啟用，可能與 uv venv 混用 | 低 | 專案中執行 `conda deactivate` 或一律使用 `uv run`；不動既有 conda 環境 |
| R8 | 官方 baseline 預設帶 noise，且 critic 與 actor 共用觀測 | 研究設計 | 見第 7 節決策 |
| R9 | MuJoCo 備用方案只剩凍結的 `playground==0.2.0`（JAX），沒有 Go2 | 中 | 只有在 Isaac Lab 失敗時才啟用；研究問題與 protocol 不變 |

## 6. 方案比較

| | **A. Isaac Lab 3.0 + Newton（推薦）** | B. Isaac Lab 3.0 + Isaac Sim PhysX | C. MuJoCo Playground 0.2.0（rss2025, JAX） |
|---|---|---|---|
| Go2 | 有（core task） | 有 | 無（只有 Go1、Spot、Barkour） |
| RL lib | RSL-RL 5.5.1（PyTorch） | 同左 | Brax PPO（JAX）；另有 `train-rsl-ppo` |
| 需 Isaac Sim | 否 | 是 | 否 |
| 本機 VRAM 符合度 | 高（headless） | 低（官方最低 16 GB） | 高 |
| 維護狀態 | 最新 GA | 最新 GA | 舊版凍結，不再上 PyPI |
| 與申請 lab 的關聯 | 主流 | 主流 | 學術常見 |
| 下載量 | ~10–20 GB | +25–40 GB | ~5–8 GB |
| 風險 | Newton 新、VRAM 待測 | VRAM 不足 | 版本凍結、與 PyTorch mini-PPO 不同框架 |

**建議路線**：A 為主。A 失敗時先嘗試降 envs 或改 physics preset（例如 `ovphysx`，仍不需要 Isaac Sim）。完全不可行時才切換到 C。B 暫不考慮。

## 7. 待確認的研究設計決策

- D1：Baseline A 的「Clean PPO」定義：(a) 關閉官方 uniform noise（`enable_corruption=False`），成為真正的 clean；或 (b) 保留官方預設並標記為 "official PPO"。**建議**：兩者都訓練，(b) 用來確認能重現官方設定，(a) 作為正式的 Clean PPO。
- D2：將 actor 與 critic 拆成兩個 observation group，讓 critic 保持 clean（asymmetric）。這會稍微改變官方架構，需作為記錄在案的修改。
- D3：`base_lin_vel` 在真實機器人上無法直接量測，是否在 dropout group 中納入，留到 Phase 5 再決定。

## 8. 版本紀錄（2026-12-03 安裝後實測）

| 套件 | 版本 | 來源 |
|---|---|---|
| Isaac Lab | 3.0.0（`VERSION` 檔），tag `v3.0.0`，commit `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` | `~/IsaacLab`（repo 外） |
| `isaaclab` 核心套件 | 28.0.0（核心套件獨立版號） | `importlib.metadata` |
| Python（Isaac Lab env） | 3.12.16（uv managed） | |
| PyTorch（Isaac Lab env） | 2.11.0+cu130，`torch.cuda.is_available() == True` | |
| Warp / Newton | 1.17.0 / 1.6.1 | |
| RSL-RL (`rsl-rl-lib`) | 5.5.1 | |
| uv | 0.13.12 | `~/.local/bin` |
| mini_ppo env | Python 3.12，torch 2.15.0+cpu，gymnasium 1.4.0 | `robust-quadruped-rl/.venv` |

實際磁碟用量：Isaac Lab `.venv` 8.1 GB、repo clone 117 MB、uv cache 1.1 GB、mini_ppo `.venv` 1.1 GB。

## 9. Smoke test 實測（`Isaac-Velocity-Flat-UnitreeGo2`，physics 預設 `newton_mjwarp`，headless）

指令（在 `~/IsaacLab` 下）：

```bash
uv run --no-sync isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Flat-UnitreeGo2 \
    --num_envs <N> --max_iterations <K> --seed 42
```

| num_envs | iterations | exit | wall-clock | 峰值 VRAM（含桌面約 72 MiB） | iteration time |
|---|---|---|---|---|---|
| 64 | 3 | 0 | 101 s（首次 Warp kernel 編譯約 31 s） | 318 MiB | ~0.25 s |
| 4096（官方預設） | 5 | 0 | 34 s（kernel 已快取） | **888 MiB** | **~0.68 s** |

- 4096 envs × 24 steps = 98,304 env steps/iteration。依此推算，官方 Flat 設定 300 iterations 約 29.5M steps、約 3.5 分鐘（**推算值**，正式訓練時再實測）。
- GPU 功耗最高 33.9 W（上限 35 W），溫度 55 °C，短時間內沒有降頻問題；長時間訓練仍需監控。
- Runtime 確認：physics dt 0.005 s、env step 0.02 s（**50 Hz**）；policy obs 48 維（base_lin_vel 3、base_ang_vel 3、projected_gravity 3、velocity_commands 3、joint_pos 12、joint_vel 12、actions 12）；action `joint_pos` 12 維；terminations 為 `time_out`（truncation）與 `base_contact`；共 11 個 reward terms。
- 輸出：`logs/rsl_rl/unitree_go2_flat/<timestamp>/` 下有 `model_*.pt`（約 1 MB）、TensorBoard events、`params/`、`git/`。
- 注意：v3.0.0 沒有 `--headless` 參數，不指定 `--viz` 即為 headless。
- 結論：R1（VRAM 不足）的風險**解除**，8 GB 足以跑官方預設規模。
