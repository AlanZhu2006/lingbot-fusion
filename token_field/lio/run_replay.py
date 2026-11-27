"""Run one staged ring stream, or replay ring64 with the archived uninstrumented binary."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/token-field-gate1b-001"
BASE = ROOT / "runs/long-oxford/catkin"
ARCHIVE_EXE = BASE / "devel/lib/fast_lio/fastlio_mapping"


def replay(name):
    control = name.startswith("control")
    stream = "ring64" if control else name
    meta = json.loads((RUN / "inputs/staging.json").read_text())
    stride = meta["export_strides"][stream] if not control else 999999
    if (RUN / name).exists():
        raise FileExistsError(RUN / name)
    with TemporaryDirectory(prefix=name + "-", dir=RUN) as tmp:
        out = Path(tmp) / name
        (out / "deskew").mkdir(parents=True)
        (out / "Log").mkdir()
        cmd = ["docker", "run", "--rm", "--pull=never", "--runtime=runc", "--network=none",
               "--user", f"{os.getuid()}:{os.getgid()}", "--memory=16g", "--memory-swap=16g",
               "--cpus=3", "-e", "CUDA_VISIBLE_DEVICES=", "-e", "HOME=/tmp", "-e", "ROS_HOME=/out/ros",
               "-e", "ROS_HOSTNAME=localhost", "-e", "LIO_INPUT=/input", "-e", "LIO_OUT=/out",
               "-e", f"LIO_EXPORT_STRIDE={stride}", "-v", f"{RUN}/catkin:/catkin:ro",
               "-v", f"{RUN}/inputs/{stream}:/input:ro", "-v", f"{out}:/out",
               "-v", f"{out}/Log:/catkin/src/fast_lio/Log", "-w", "/catkin"]
        exe = "devel/lib/fast_lio/fastlio_mapping"
        if control:
            cmd += ["-v", f"{ARCHIVE_EXE}:/archive_mapping:ro",
                    "-v", f"{out}/Log:/proj/runs/long-oxford/catkin/src/fast_lio/Log"]
            exe = "/archive_mapping"
        cmd += ["ros:noetic-perception", "bash", "-ec", """
source devel/setup.bash
roscore > /out/master.log 2>&1 &
for n in {1..50}; do if rosparam list >/dev/null 2>&1; then break; fi; sleep .2; done
rosparam load /input/fast.yaml
exec "$1"
""", "bash", exe]
        with (out / "replay.log").open("w") as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode:
            print((out / "replay.log").read_text()[-4000:])
            result.check_returncode()
        out.rename(RUN / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stream", choices=["ring64", "ring16", "ring08", "control1", "control2"])
    replay(p.parse_args().stream)
