"""Publish small, self-contained reports from completed pilot runs; large tensors stay on the workstation."""

import argparse
import json
from pathlib import Path
import shutil
import statistics

from summarize import summarize


ARMS = {
    "prior": "LingBot 加 A 段定尺度",
    "points": "雷达点重投影",
    "explicit": "雷达切平面",
    "scalar": "雷达＋每地点单标量",
    "shared": "雷达＋全场共享代码",
    "lidar": "雷达＋局部解析更新",
    "native-lidar": "雷达＋原生 token TTT",
    "explicit-flow": "普通匹配＋切平面",
    "flow": "普通匹配＋局部解析更新",
    "native-flow": "普通匹配＋原生 token TTT",
    "explicit-teacher": "SLAM-Former 匹配＋切平面",
    "teacher": "SLAM-Former 匹配＋局部解析更新",
    "native-teacher": "SLAM-Former 匹配＋原生 token TTT",
}


def val(x, multiplier=1, places=1):
    return "—" if x is None else f"{multiplier * x:.{places}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pilot", type=Path)
    p.add_argument("estimated", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--oxford", type=Path)
    p.add_argument("--exploratory", type=Path)
    opt = p.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    lines = [
        "# 地点几何记忆实验记录",
        "",
        "每个测试域各 3 栋楼、每栋 2 个事件。C 是重访后的新图像，测距隐藏。所有误差按楼宇等权平均。相同模态的显式融合与可写分支获得相同的支撑观测。该表报告预设方案的所有结果。",
        "",
    ]
    meta = {}
    for label, root, title in (
        ("oracle", opt.pilot, "模拟器参考位姿"),
        ("estimated", opt.estimated, "估计位姿，冻结已有读出"),
    ):
        location = opt.out / (label + ".json")
        summarize(root, location)
        data = json.loads(location.read_text())
        assert set(data["test"]) == set(ARMS), (label, set(ARMS) - set(data["test"]))
        lines.extend(
            [
                "## " + title,
                "",
                "C MAE 的单位为厘米。Δ 是相对同模态切平面的变化，以毫米表示，小于零表示改善。远处 D 也按同一显式融合基准计算。PnP 单元格为成功次数除以六次。",
                "",
                "| 方法 | MP3D C | HM3D C | MP3D C Δ | HM3D C Δ | MP3D D Δ | HM3D D Δ | MP3D PnP | HM3D PnP |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, display in ARMS.items():
            m, h = data["test"][arm], data["hmtest"][arm]
            cells = [display] + [
                val(v["scene_macro"]["C_mae_m"], 100, 2) for v in (m, h)
            ]
            for metric in ("C_mae_m_delta", "D_mae_m_delta"):
                cells += [val(v["scene_macro"][metric], 1000, 2) for v in (m, h)]
            cells += [str(v["pnp_success"]) + "/6" for v in (m, h)]
            assert m["events"] == h["events"] == 6
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        replay = []
        choices = {}
        for arm in ("lidar", "flow", "teacher"):
            obj = json.loads(
                (root / ("fit-native-" + arm) / "results.json").read_text()
            )
            replay += [e["zero_replay_relative_error"] for e in obj["events"]]
            choices[arm] = obj["selected_rate"]
        meta[label] = dict(
            native_dev_rates=choices,
            max_event_median_zero_replay_relative_error=max(replay),
        )
    loop = json.loads((opt.pilot / "loop-report.json").read_text())
    lines.extend(
        [
            "## 自动回环诊断",
            "",
            "独立图像特征检索旧 A 帧，验证阶段使用带 LiDAR 深度的 PnP 与 GICP。图库只包含开发集或相应测试集的 A 帧。各测试图库仅六个地点，后端配对成绩仍以已知 A/B 关联为条件。",
            "",
        ]
    )
    for split, title in (("test", "MP3D"), ("hmtest", "HM3D")):
        item = loop["summary"][split]
        lines.append(
            f"- {title} 在 {item['positives']} 个有回环的查询中，原始 top-1 命中 {item['raw_top1']} 次，几何验证后正确接受 {item['correct_verified']} 次。另有 {item['no_loop']} 个无回环查询，所有查询中错误接受 {item['false_loop']} 次。"
        )
    lines.extend(
        [
            "",
            "## 可复核数据",
            "",
            "同目录的 oracle.json 和 estimated.json 给出每栋建筑的 C、弱覆盖子集、D、写入通过数、PnP 成功数与共同成功集上的位姿误差差值。loop.json 保留每次检索结果。support.json 是传感器检查，solver.json 是求解器数值检查，leakage.json 保存删除 C/D 雷达并扰动参考深度后的逐字段一致性检查。所有完整事件、模型与失败日志保存在工作站 runs 目录。",
            "",
        ]
    )
    for origin, dest in (
        ("data-audit.json", "support.json"),
        ("solver-check.json", "solver.json"),
        ("loop-report.json", "loop.json"),
        ("leakage.json", "leakage.json"),
    ):
        shutil.copyfile(opt.pilot / origin, opt.out / dest)
    meta["student_parameters"] = 36 * 32 + 32 + 32 * 7 + 7 + 1
    qc = [
        json.loads(file.read_text())
        for file in (opt.estimated / "events").glob("*/event.json")
    ]
    meta["estimated_c_translation_median_m"] = statistics.median(
        x["diagnostics_c_translation_m"] for x in qc
    )
    meta["gicp_accepted"] = sum(x["accepted"] for e in qc for x in e["gicp"].values())
    meta["gicp_total"] = sum(len(e["gicp"]) for e in qc)
    meta["triangulated"] = {}
    for name in ("flow", "teacher"):
        import numpy as np

        counts = []
        for path in sorted((opt.pilot / name).glob("*.npz")):
            with np.load(path) as points:
                counts.append(sum(len(points[str(i)]) for i in (3, 4)))
        meta["triangulated"][name] = dict(
            total=sum(counts), median_per_event=statistics.median(counts)
        )
    physical = opt.oxford or opt.pilot.parent / "oxford"
    exploratory = opt.exploratory or opt.pilot.parent / "partial-pooling"
    real = json.loads((physical / "report.json").read_text())
    real_cal = json.loads((physical / "calibration.json").read_text())
    shutil.copyfile(physical / "report.json", opt.out / "oxford.json")
    shutil.copyfile(physical / "calibration.json", opt.out / "oxford-calibration.json")
    lines.extend(
        [
            "## Oxford Spires 真实测距回放",
            "",
            "同一次 Observatory Quarter 采集中的两组重访，使用 HBA 轨迹和官方去畸变扫描。C 的真实激光只用于评估。报告两段等权平均值，并给出每段值以便判断差异。",
            "",
            "| 方法 | 事件 1 C MAE（厘米） | 事件 2 C MAE（厘米） | 平均（厘米） |",
            "|---|---:|---:|---:|",
        ]
    )
    for arm, name in ARMS.items():
        cells = [
            val(v[arm]["C_mae_m"], 100, 2) for _, v in sorted(real["events"].items())
        ]
        lines.append(
            "| "
            + " | ".join([name] + cells + [val(real["single_route_mean"][arm], 100, 2)])
            + " |"
        )
    lines += [
        "",
        "对整张针孔图做预测后，C 的评分使用两帧中分别 "
        + "、".join(
            str(v["explicit"]["C_count"]) for _, v in sorted(real["events"].items())
        )
        + " 个有独立有效回波的像素。",
        "",
        "两次 A 帧的投影量程与发布方深度产品重合像素的中位绝对差分别为 "
        + "、".join(val(v["median_abs_m"], 1000, 2) for v in real_cal)
        + " 毫米。两种深度源自同一硬件观测；这里验证坐标、单位与投影。",
        "",
    ]
    mixed = json.loads((exploratory / "transfer.json").read_text())
    compact = {}
    for regime, arms in mixed.items():
        compact[regime] = {}
        for split in ("oxford",) if regime == "physical" else ("test", "hmtest"):
            compact[regime][split] = {
                arm: statistics.mean(
                    e["C_mae_m"] for e in es if e["event"].startswith(split + "_")
                )
                for arm, es in arms.items()
            }
    (opt.out / "exploratory.json").write_text(
        json.dumps(compact, indent=2, allow_nan=False)
    )
    lines += [
        "## 探索性对照：哪些误差值得按地点存储",
        "",
        "在看到模拟 pilot 的共享读出结果后增加这组假设，沿用相同训练楼宇和学习率流程。Oxford 评分未参与训练或分支选择。表中数值为 C 深度 MAE（厘米）。",
        "",
        "| 条件 | 显式切平面 | 单个共享尺度 | 共享 8 维 | 独立地点 8 维 | 共享＋地点联合解 |",
        "|---|---:|---:|---:|---:|",
    ]
    for regime, groups in compact.items():
        for split, nums in groups.items():
            title = (
                {
                    "reference": "参考位姿",
                    "estimated": "估计位姿",
                    "physical": "真实回放",
                }[regime]
                + " / "
                + {"test": "MP3D", "hmtest": "HM3D", "oxford": "Oxford"}[split]
            )
            cells = [
                val(nums[k], 100, 2)
                for k in ("explicit", "global-scale", "shared", "lidar", "hierarchical")
            ]
            lines.append("| " + " | ".join([title] + cells) + " |")
    lines.append("")
    bench = json.loads((opt.pilot / "latency.json").read_text())
    shutil.copyfile(opt.pilot / "latency.json", opt.out / "latency.json")
    lines.extend(
        [
            "## 工作站模块耗时",
            "",
            "五个训练事件热启动后、每栋一个事件，主机线程数为 2。局部解析写入在 CPU 上运行，中位数为 "
            + val(bench["median_ms"]["analytic_cpu_ms"], 1, 2)
            + " 毫秒；原生 token 的三步写入与验收在 GPU 上运行，中位数为 "
            + val(bench["median_ms"]["native_gpu_ms"], 1, 1)
            + " 毫秒；SLAM-Former 的四图像重观察窗口在 GPU 上运行，中位数为 "
            + val(bench["median_ms"]["teacher_window_gpu_ms"], 1, 1)
            + " 毫秒。预处理、候选检索、磁盘读取和快前端另计。",
            "",
        ]
    )
    (opt.out / "checks.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    (opt.out / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
