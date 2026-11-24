# 接手任务 · 用可写 token 做回环与 RGB–LiDAR 融合

## 给接手工程师

请接着验证一个问题：**机器人再次看到旧地点时，能不能用这次 RGB 和 LiDAR 的实测误差改写历史 LingBot token，让下一次定位更准，最终减少整条轨迹的漂移？** 架构沿用 LIN-SLAM 的快慢分工。FAST-LIO2 用 LiDAR 和 IMU 持续提供位姿增量及去畸变扫描。慢后端用 token 描述符检索旧地点，把历史 token 解码成米制表面，用当前图像的重投影误差和当前扫描的点到平面误差估计同一个相对位姿。回环通过几何和留出扫描验收后进入位姿图。此时再用 RGB 与测距损失更新第 12 个全局注意力块的历史 patch token，重建 K/V 和表面，后续帧才读取新版本。PIN-SLAM 在当前连续回放里是独立基线。[架构与代码入口](ENGINEERING.md)

这条链路已经在 Oxford Spires OQ01 完整跑通。352 帧中有 349 帧进入轨迹评分，覆盖 388.9 m。分区 TTT 与共享 8 维都在 22 个局部窗口中实际写入 20 次。只用 token 表面做连续校正，冻结、共享、分区三组的整段 ATE 分别为 1.897、1.853、1.234 m。加上独立激光验收和回环图后，分区地图在第 300 帧认出第 36 帧。终点误差从 FAST-LIO2 的 46.11 cm 降到 43.50 cm，全程在线 ATE 却从 5.52 cm 升到 6.66 cm。**这条路线还没有证明 TTT 能降低整段漂移。** [完整结果](../reports/token-surface/RESULTS.md)

请先在 work-pc 复现这个真实回环的同状态分叉，再把相同协议搬到另一条有独立参考的路线。第 300 帧的回环已经入图后，各组才分别冻结上下文、做共享 8 维更新、做分区 token TTT、或只改 DPT 深度头。各写入组的地图都被后续局部定位读取 6 次，最终发布的轨迹完全相同。这是接手时最有价值的对照：它把“找到旧地点”“得到一条回环边”和“额外写回 token 对后续定位的贡献”分开测量。正常行驶遇到一次回访即可触发，后面用任何满足可见性条件的新帧检验，无需规定第三次回访。[实际写入记录](../reports/token-surface/return-writes.json) · [后续候选与验收](../reports/token-surface/return-pose-proposals.json)

## 在 work-pc 上先跑什么

在已有工作站仓库执行。新建的输出目录会打印在终端，可在同一 shell 里继续使用。这里复用封存的 FAST-LIO2 输出和地图，先核对基线，再重放关键分叉。

```bash
set -e
cd /home/asus/Research/revisit-geometry
py=/home/asus/miniconda3/envs/lingbot-map/bin/python
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
job=$(mktemp -d "$PWD/runs/token-ttt-handoff.XXXXXX")
printf '%s\n' "$job"

"$py" token_surface/check_geometry.py
"$py" token_surface/score.py runs/token-surface/route "$job/score"
cmp "$job/score/scores.json" reports/token-surface/scores.json

HISTORY_MEMORY=30g bash history_write/run_cpu.sh token_surface/revisit.py \
  runs/token-surface/route "$job/return-local8" --bank local8
```

这里的 `--bank local8` 指定在回环前所有分支都继承同一套分区地图。它影响共同的回访机会。分叉后 `shared8`、`token` 等名称才表示**本次回环处采取的更新**。`reference` 沿用旧地图，`context` 重读相同上下文并冻结参数。比较 `token` 和 `context` 可以估计额外反传的作用，比较 `token` 和 `shared8` 可以衡量让不同空间区域各有 8 个系数是否值得。保持相同输入和候选，保留被否决的帧。若要看冻结地图库本身会不会触发，通过同一命令去掉 `--bank local8` 并换一个新输出目录。

以下命令读取**这一次新运行**的输出。表中的“地图读取”是被读取的改写锚点次数，“采纳”是这些帧中实际发布的局部位姿修正次数。全程数值来自因果发布位姿，长度单位换成厘米。

```bash
"$py" - "$job/return-local8" <<'PY'
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "token_surface")
from score import Reference, trajectory_metrics

out = Path(sys.argv[1])
events = json.loads((out / "events.json").read_text())
trace = json.loads((out / "trace.json").read_text())
print("回环 (旧锚, 当前帧)", [(e["anchor"], e["frame"]) for e in events])
ref = Reference()
start = json.loads(Path("runs/token-surface/route/receipt.json").read_text())["first_scored"]
with np.load(out / "tracks.npz") as tr:
    args = ref.args(tr["time"][start:])
    print("分支 地图读取 形成候选 采纳 在线ATE_cm 10m_RPE_cm 起点对齐终点误差_cm")
    for arm in ("reference", "context", "shared8", "token", "head"):
        rows = [r for r in trace if r["arm"] == arm and r["observation"]]
        reads = sum(len(r["edited_local_refs"]) for r in rows)
        proposed = sum(r["observation"]["reason"] == "accepted" for r in rows)
        taken = sum(r["local_accepted"] for r in rows)
        m = trajectory_metrics((tr[arm] @ ref.cl[0])[start:], *args)
        print(arm, reads, proposed, taken, *(round(100*m[k], 2)
              for k in ("ate_m", "rpe10_m", "end_m")))
PY
```

OQ01 的核对值是 `[(36, 300)]`。回访后，`context/shared8/token/head` 都有 6 次地图读取，形成的位姿候选数分别为 2、2、2、1，额外扫描采纳数均为 0。五组在线 ATE 均约 6.66 cm，终点均约 43.50 cm。纯 FAST-LIO2 的 5.52 cm 和 46.11 cm 是另一条对照轨迹。要从传感器和旧地图完整重跑，或复算带 TLS 参考的每一帧候选误差，见[完整回放顺序](../token_surface/README.md)和[工作站运行手册](RUNBOOK.md)。

## 下一项能回答研究问题的实验

1. **先扩大真实回环机会。** 在第二条有同步 RGB、LiDAR、IMU、外参和独立轨迹参考的路线，运行同一 fast/slow 系统。work-pc 的 Oxford 数据根已有 `bodleian-library-02`、`blenheim-palace-02` 的图像及轨迹目录。现有 [Route](../late_loop/visits.py) 和 [Reference](../late_loop/evaluate.py) 固定读取 OQ01。接入新路线时先查清原始扫描、IMU、标定、参考轨迹来源与坐标系，再参数化这两个入口、生成该路线自己的 FAST-LIO2 轨迹和去畸变扫描。第二条路线尚未用这套协议跑通。
2. **把 TTT 的作用单独量出来。** 每个自然到访在同一已验收回环、同一图状态后分叉，使用同一 RGB、LiDAR、初值、写入预算与位姿验收，比较 `reference/context/shared8/token/head`。B 只用当时已到达的观测做梯度和步数选择。封存新地图之后，再用后续帧读图、求位姿、记录被否决的候选。另跑 FAST-LIO2 单独和含原生回环的 PIN-SLAM，分别回答“比现有系统强吗”和“收益能归给写入吗”。[回访触发与分叉](../token_surface/revisit.py) · [RGB–LiDAR 联合配准](../token_surface/registration.py)
3. **若要改方向权重，用交叉对照。** OQ01 的 36→300 边使转角误差从 0.334° 降至 0.157°，平移误差却从 4.00 cm 增至 4.80 cm。若在 [PoseGraph](../token_surface/loop_backend.py) 中试验按传感器几何可观测性给旋转、平移分别加权，给冻结与 TTT 分支都跑原权重和新权重。比较同一权重下写入的增量，并把权重本身的收益另列。测试路线的 TLS 只在输出封存后用于评分。
4. **判定是否减漂。** 每条路线报告相同有效时间戳上的在线 ATE、10 m RPE、起点对齐终点误差，以及检索机会数、验收回环数、地图实际读取数和发布修正数。每一组读图查询同时报告前端初值、候选和最终接受位姿的相对平移与转角误差。分区 TTT 如果只改变深度、只在一道终点指标上占优，或轨迹仍与冻结分支重合，就把结果记在对应环节。只有相对冻结和共享对照的定位收益在独立路线重现，才有依据主张 token TTT 减漂。[现有验收证据](../reports/token-surface/validation.json)
