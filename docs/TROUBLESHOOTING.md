# Troubleshooting Log

記錄每個實際遇到的問題：現象 → 根因 → 解法 → 驗證。

## T1. Isaac Lab 第一次 `uv run` 時下載逾時（2026-12-03）

- **現象**：`uv run isaaclab train ... --help` 失敗，exit 2：
  `error: Failed to download nvidia-cusolver==12.0.4.66 ... Request failed after 3 retries ... operation timed out`
- **根因**：網路逾時，不是相依性衝突。用 `curl -I` 檢查，該 wheel 在 `pypi.nvidia.com` 可以連上（HTTP 200），大小約 200 MB；uv 預設同時下載多個大檔，單一連線在預設逾時內沒有完成。
- **解法**：沒有重新安裝，也沒有清除快取。只用較長的逾時與較少的並行下載重試：
  ```bash
  UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4 uv run isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Flat-UnitreeGo2 --help
  ```
- **驗證**：exit 0，help 正常輸出；之後 `import torch` 確認 `cuda.is_available() == True`。

## T2. 注意事項（非錯誤）

- 使用 `uv run --no-sync` 可避免每次執行時重新解析或同步依賴。
- 啟動時出現的 Newton `FutureWarning`（shape color replacement）與 `body com pose` 的 `UserWarning` 是官方程式碼發出的警告，不影響執行。
