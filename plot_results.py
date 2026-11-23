"""Plot each held-out building's paired C-view depth change, using matched evidence."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(folder):
    names = (
        "lidar",
        "native-lidar",
        "flow",
        "native-flow",
        "teacher",
        "native-teacher",
    )
    colors = ["#3365a6", "#3365a6", "#198061", "#198061", "#b85929", "#b85929"]
    legend = (
        "LiDAR · readout",
        "LiDAR · tokens",
        "Tracking · readout",
        "Tracking · tokens",
        "SLAM-Former · readout",
        "SLAM-Former · tokens",
    )
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharey=True, layout="constrained")
    for panel, file, label in zip(
        ax, ("oracle.json", "estimated.json"), ("Reference poses", "Estimated poses")
    ):
        data = json.loads((folder / file).read_text())
        scene_info = [
            (split, scene)
            for split in ("test", "hmtest")
            for scene in sorted(data[split]["lidar"]["per_building"])
        ]
        for j, name in enumerate(names):
            values = [
                1000 * data[split][name]["per_building"][scene]["C_mae_m_delta"]
                for split, scene in scene_info
            ]
            panel.scatter(
                np.arange(6) + (j - 2.5) * 0.085,
                values,
                s=33,
                marker="o" if j % 2 == 0 else "D",
                c=colors[j],
                edgecolors="white",
                linewidths=0.4,
                label=legend[j],
                zorder=3,
            )
        panel.axhline(0, c="#455467", lw=0.9)
        panel.axvline(2.5, c="#939ba7", ls=":", lw=0.9)
        panel.set_xticks(
            np.arange(6),
            [
                ("MP3D" if split == "test" else "HM3D") + "\n" + scene
                for split, scene in scene_info
            ],
            fontsize=8,
        )
        panel.set_title(label, loc="left", fontsize=12, fontweight="semibold")
        panel.grid(axis="y", alpha=0.18)
        panel.set_ylabel("C-view MAE change (mm)")
        panel.spines[["right", "top"]].set_visible(False)
    ax[0].legend(
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.48),
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(
        "Change relative to the explicit map with the same observations",
        fontsize=14,
        fontweight="semibold",
    )
    fig.savefig(folder / "paired-buildings.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
