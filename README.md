# Phase 2 — GPU Power-Limit Sweep（A100 PCIe 40GB，1.3B GPT，MBS 4）

Phase 2 是本仓库的主实验，测量 r(p)、P(p)、e(p)、η(p)，p ∈ {150, 160, …, 250} W，5 个随机完全区组，共 55 次运行。Phase 1 的脚本和配置归档在 `archive_phase1/`，供启动时核对实验条件。

## 目录

```
configs/config.yaml          全部参数；model/training 必须与第一阶段相同（启动时自动比对，不同则拒绝运行）
powerd/odc_powerd.py         唯一以 root 运行的组件（最小权限功率控制守护进程，只用标准库 + 系统 NVML）
powerd/odc_powerd.sha256     你审阅后认可的哈希；root 复制后再次校验，不一致即拒绝启动
powerd/start_powerd.sh       唯一一次 sudo 调用（输入一次密码）
scripts/powerctl.py          普通用户客户端：status | ping | heartbeat | set W | restore | shutdown
scripts/orchestrate_sweep.py 编排（普通用户）：--mode plan | preflight | full
scripts/benchmark.py         单次测量；build/make_step 与第一阶段逐行一致
scripts/analyze_sweep.py     统计、相对 250 W、最优档位、Pareto、模型比较（LOPO-CV）、与第一阶段交叉验证
scripts/plot_sweep.py        Fig.1–9 + Fig.S1（PDF + 600 dpi PNG）
start.sh / status.sh / stop.sh / run_sweep.sh
data/raw/runs/  data/processed/  logs/
results/  figures/           Phase 2 主结果与图表
experiment_report.md         results/experiment_report.md 的副本
```

## 安全模型（为什么只需输入一次密码、也不需要改 sudoers）
1. `start.sh` 在 tmux 会话 `odc_power_sweep` 的 `powerd` 窗口执行 `start_powerd.sh`，其中只有**一次** `sudo`：
   root 把 `odc_powerd.py` 复制到 `/run/odc-powerd/`（root 所有、tmpfs、重启即消失），校验 SHA-256，
   再以 `/usr/bin/python3 -I -S -B` 启动。之后不再需要 sudo，所以不存在 sudo 超时或等待密码的问题。
2. 守护进程硬编码：GPU index 0 + UUID、11 个允许档位、150–250 W 约束、最长运行 8 h（上限 12 h）。
   不执行任何 shell；唯一的外部程序是 `/usr/bin/nvidia-smi` 的只读查询。不读取任何用户可写的代码或配置。
3. 只接受 Unix socket（属主为你、权限 0600）上内核验证的同一 UID 客户端；请求为 ≤512 字节的 JSON，
   命令固定为 6 个。
4. 自动恢复原始上限（并核对 NVML 和 nvidia-smi）的情形：显式 restore 或 shutdown；**90 s 没有心跳**
   （编排器被杀、死机、断网都会触发）；**出现其他 UID 的 GPU 进程**（同时拒绝新的 set）；达到最长运行时间；
   SIGTERM、SIGINT、SIGHUP（例如 tmux 会话被关闭）；内部异常；空闲 60 min 后自动退出。
5. 编排器每次设置后再用普通用户的 NVML 独立核对；benchmark 在每个 100 ms 采样点检查 enforced 是否等于
   requested，任何一个点不一致，该次运行即无效。
6. 无法防护的情形：守护进程被 `kill -9`、整机断电或崩溃。前者时编排器会检测到心跳失败，停止实验并提示手动命令；
   功率上限不会跨重启保留，重启后回到默认 250 W。手动恢复命令：`sudo nvidia-smi -i 0 -pl 250`。

## 命令

在仓库根目录执行。

```bash
~/miniconda3/envs/neo/bin/python scripts/orchestrate_sweep.py --mode plan   # 查看计划与时间估计（不碰 GPU）
./start.sh preflight     # 约 6 min 功能预检（会短暂改动功率上限）；结果在 logs/preflight/preflight_report.json
./start.sh full          # 正式 55 组（需先把 config 中 exclusive_gpu_confirmed 改为 true）
./status.sh              # 进度 / 守护进程 / GPU 状态
./stop.sh                # 安全停止（恢复并验证原始上限，守护进程保留，便于续跑）
./stop.sh --all          # 另外关闭守护进程和 tmux 会话
tmux attach -t odc_power_sweep   # 查看窗口（Ctrl-b d 脱离）
```
断点续跑：再次执行 `./start.sh full`。已有效的运行会被跳过；无效记录改名为 `*.attemptN.json` 保留。
守护进程仍在运行时不需要再输入密码。

## 输出（`results/`）

`power_throughput_lookup.csv`（仿真用）、`summary_by_power.csv`（每个指标的 mean/SD/95% CI/CV）、
`relative_to_baseline.csv`（相对 250 W，含 bootstrap CI 和 Welch p）、`best_levels.json`、`pareto_frontier.csv`、
`model_comparison.csv` + `model_parameters.json`、`phase1_crossval.csv`、`drift_check.csv`、`idle_power.csv`、
`per_run_results.csv`、`all_attempts.csv`。
Fig.9 中各点旁的数字为功率上限（W）。lookup 中 `MFU` 为 0–1 的比例。

在 `neo` 环境中运行 `python scripts/analyze_sweep.py && python scripts/plot_sweep.py` 可重新生成根目录中的表格和图。随实验保存的 `phase1_crossval.csv` 记录了原始 250 W 交叉验证。重新计算这项比较需要提供 `archive_phase1/results/per_run_results.csv`。
