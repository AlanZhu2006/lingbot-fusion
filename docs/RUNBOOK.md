# 运行、复算与迁移手册

## 取到仓库以后

在线获取代码可从 GitHub 克隆。work-pc 上已有含大文件的完整工作目录，直接在其中执行后文的复算命令即可。离线交接包也可使用 `git clone -b master /path/to/revisit-geometry.bundle revisit-geometry`。早期离线包对应交接时的代码快照。

```sh
git clone https://github.com/AlanZhu2006/lingbot-fusion.git
cd lingbot-fusion
git log -3 --oneline
```

Mac 上的 `research idea/revisit-geometry` 是文件镜像。正式实验和大文件位于 `asus4090:/home/asus/Research/revisit-geometry`。在原维护者的 Mac 上，`work-pc` 和 `asus-work-pc` 当前解析到同一主机，前者对应 `alan`，已有仓库所在账户对应 `asus`。新工程师使用自己的授权身份与有权读取的副本。SSH 操作遵循 Mac 工作区上一级的 `ssh handbook.md` 和工作区 `AGENTS.md`。先用 `ssh -G <别名>` 读当前身份与默认 ControlPath，再用 `ssh -O check <别名>` 核对。工作站别名没有配置 ControlPath 时，按正常工作站登录流程进入，并以 `id -un` 和 `hostname` 核实。以下运行命令均从工作站的项目根目录执行。

## 先验证文件，再验证计算

**只拿到交接包也能做的检查。** 以下 Python 只用标准库，核对清单中纳入 Git 的源码与结果。工作站完整性检查则把 `full` 改成 `True`，同时核验原始实验收据。科学基线清单应分别通过 24 和 40 项。交接包本身另附 SHA-256，覆盖整个 Git bundle。

```sh
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

full = False
manifest = json.loads(Path("reports/token-surface/manifest.json").read_text())
files = {p: h for p, h in manifest["files"].items() if full or not p.startswith("runs/")}
for filename, expected in files.items():
    if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"摘要不匹配 {filename}")
print("已校验", len(files), "项")
PY
```

**重新计算整段评分。** 此操作读取已封存轨迹和记录，使用独立目的目录，不会重新推理。报告汇总还会打开 Oxford 图像核验检索，且输出目录须在项目内，以便将相对路径写入 manifest。

```sh
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
py=/home/asus/miniconda3/envs/lingbot-map/bin/python
check_dir=$(mktemp -d "$PWD/runs/handoff-score.XXXXXX")
"$py" token_surface/check_geometry.py
"$py" token_surface/score.py runs/token-surface/route "$check_dir"
"$py" token_surface/report.py runs/token-surface "$check_dir"
cmp "$check_dir/scores.json" reports/token-surface/scores.json
cmp "$check_dir/validation.json" reports/token-surface/validation.json
```

预期几何测试恢复已知刚体变换，并识别单平面激光的秩亏。评分应打印 `fast 0.0552`、`shared8 1.8525`、`local8 1.2344`（米，直接校正组）。换了输出目录后，两份 manifest 里的相对路径会不同。

**用新目录做 8 帧实跑。** 这一步实际加载预训练权重、图像、扫描与前端轨迹，完成配准、写回和磁盘重读。与封存前缀比较每组位姿和时间数组，可以发现版本、标定或数值环境变化。

```sh
smoke=$(mktemp -d "$PWD/runs/handoff-smoke.XXXXXX")
bash history_write/run_cpu.sh token_surface/replay.py "$smoke" --limit 8
/home/asus/miniconda3/envs/lingbot-map/bin/python - "$smoke" <<'PY'
import sys
from pathlib import Path
import numpy as np

with np.load(Path(sys.argv[1]) / "tracks.npz") as new, np.load("runs/token-surface/coverage-check/tracks.npz") as old:
    assert new.files == old.files
    for key in new.files:
        assert np.array_equal(new[key], old[key]), key
print("8 帧的时间和全部轨迹逐元素一致")
PY
```

**改算法或完整重跑。** [连续回放命令](../token_surface/README.md) 依次建立 8 帧对照、完整地图、独立验收、回环图、训练读出及回访分叉。为新实验创建一个 `runs/` 下的独立根目录，整套命令复用同一个路径。全图回放已用 34 GiB 容器限额跑通。中断后带原参数指向原输出目录即可从 `window.npz` 续跑。成功结束由 `receipt.json` 标记。原运行从内存中断恢复后，两次重叠的 15 帧全部一致。续跑须使用相同代码、数据和起止帧，换协议另开目录。

## 工作站依赖清单

| 用途 | 已核对的位置或版本 | 恢复或迁移要点 |
|---|---|---|
| CPU 运行时 | `/home/asus/miniconda3/envs/lingbot-map/bin/python`，Python 3.10.20、Torch 2.8.0+cu128、宿主 NumPy 2.2.6、SciPy 1.15.3、OpenCV 4.13.0.92 | 用 [Docker 包装脚本](../history_write/run_cpu.sh) 挂载已有 Conda 环境和项目。正式慢后端在 CPU 上运行 |
| 图优化 | GTSAM 4.2，包装脚本将 `runs/long-oxford/pydeps` 放在路径首位以加载 NumPy 1.26.4 | 直接在宿主默认 NumPy 2.x 下加载二进制图后端会遇到 ABI 问题。`loop_backend.py` 与 `revisit.py` 走包装脚本 |
| 容器 | `ros:noetic-perception`，本次核对的摘要为 `sha256:ef5fdebeaa881604208c067f96d42b61331825309e559c093e24e9e89c7d3d2e` | 包装脚本默认固定 8 个逻辑核，换机器可通过 `HISTORY_CPUS` 调整亲和性、`HISTORY_MEMORY` 调整内存 |
| 上游与权重 | `third_party/` 约 374 MiB，`weights/` 约 9 GiB。当前 token 路线使用 `weights/lingbot-map.pt`，早期 SLAM-Former 使用 `weights/V1.1.pth` | [模型版本与权重摘要](../assets.lock.json) · [FAST-LIO2、ikd-Tree 和 Oxford 版本](../long_sequence/protocol.json)。Linux 上执行 `sha256sum -c reports/weight-sha256.txt` |
| Oxford 图像、相机标定 | `/home/asus/datasets/oxford_spires/observatory_quarter_01/images/{cam0,cam1,cam2}`、同一数据根的 `calib/` | [Route](../late_loop/visits.py) 使用三路时间戳建立配对索引。运行时提供同一目录布局 |
| Oxford 原始序列、已跑前端和 PIN 对照 | `runs/long-oxford/` 约 11 GiB。含 `raw/`、`input/`、`catkin/`、`fast/poses.txt`、`rate10/fast/deskew/`、`rate10/pin-fast/trajectory.npz` | 去畸变文件名对应位姿文件末列的扫描编号。当前连续回放直接复用这些输出。重建前端从 [原始预处理](../long_sequence/stage_raw.py)、[构建桥接](../long_sequence/build_front.py) 和 [执行器](../long_sequence/run_fast.sh) 入手。独立 TLS `raw/gt-tum.txt` 在评分时读取 |
| 模拟训练与环境 | MP3D 位于 `/home/asus/Research/datasets/mp3d`。HM3D 的 `val` 位于 `/data/research/pengyue/light-tic-oracle-4090/runtime/data/scene_datasets/hm3d/val`，备用根是同一工程的 `mini` | 渲染使用 `/home/asus/miniconda3/envs/habitat/bin/python`。[渲染入口及路径覆盖](../render_pilot.sh)。训练轻量读出器可复用已有 `runs/pilot/{events,features}` 和 `runs/estimated/events` |
| 当前完整地图、轨迹和日志 | `runs/token-surface/` 约 4.1 GiB，其中 `route/maps/` 约 3.9 GiB。封存的小型结果位于 [reports/token-surface](../reports/token-surface/) | Git 交接包含后者。要调试单帧或重算整图需前者。全部阶段的 `runs/` 合计约 16 GiB，大小已包含上述子目录 |

迁移到新机器时，先恢复有权访问的外部数据、上游源码、权重和执行环境，再恢复所需的 `runs/` 子树。数据路径现集中在读取器及挂载脚本的工作站绝对路径。原始数据、场景和模型的访问权由各自提供方管理。小型源码和收据可随 Git 交付，大型数据和模型按运维手册走既有传输路径。[上游源码引导](../bootstrap_sources.sh) 负责三个锁定的上游及部分 Python 依赖，FAST-LIO2、ROS 构建树、Conda 环境及数据还需要单独准备。本次验收覆盖已配置工作站，裸机安装流程尚未端到端验证。

## 如何识别应继承的中间产物

| `runs/token-surface/` 下的位置 | 用途 |
|---|---|
| `route/{frames.jsonl,receipt.json,tracks.npz,maps/}` | 正式时间顺序、结束收据、原始相机位姿和地图归档。诊断中断可另查 `window.npz`、`journal-*.jsonl`、同级 `route.log` 和 `route-resume.log` |
| `coverage-check/` | 正式 8 帧前缀对照，参与最终报告校验。另有 `pilot/`、`gate/` 等早期工程运行 |
| `witness/`、`graph/` | 独立扫描验收与原生 token 图的轨迹、验证和回环记录 |
| `conditional-training/`、`conditioned/` | 轻量读出器的权重、训练记录及使用该读出的真实路线结果 |
| `return/`、`return-local8/` | 分别由冻结、分区地图触发的回访分叉。后者触发 36→300 的真实回环 |
| `return-local8-audit/`、`return-pair/`、`spatial-errors.json` | 重复回放的候选诊断、36→217 受控接口测试、写入前的空间误差统计。完整报告用这些数据解释分支差异 |

查某个数字时，从 [scores.json](../reports/token-surface/scores.json) 或 [validation.json](../reports/token-surface/validation.json) 进入，再沿帧号回到日志。查某个依赖是否需要恢复时，先看要执行的是解码、定位、训练还是评分。只查看交接包内的结果不需下载机器人数据。

## 本次交接验收

2026-11-23 在 `asus4090` 的既有环境中核对了两个预训练权重的 SHA-256、科学清单的 40 项文件，以及已知 SE(3) 和单平面退化测试。用独立临时目录重算 352 帧封存轨迹，评分、验证、回访写入和逐帧候选四份 JSON 的数值与正式报告一致。另起 8 帧 CPU 回放，时间戳和所有轨迹数组与封存前缀逐元素一致。这次验收复用了已有 FAST-LIO2 输出和地图，未重新生成整条路线的模型推理结果。
