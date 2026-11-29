"""Replay through the pinned Round 3 implementation; release retired Python snapshots."""
import ctypes
import gc
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round3_run
from spin_common_mode import SpinGraph, SpinLaser


def rows(self, states):
    return self.rows(*(states[key] for key in self.keys))


if __name__ == "__main__":
    init = SpinLaser.__init__
    def initialize(self, *args):
        init(self, *args)
        # The inherited bound callback retains its own factor and its map journal.
        # Dispatch to precisely that same method without retaining an owning cycle.
        self.func = None
    SpinLaser.__init__ = initialize
    SpinLaser.evaluate = rows
    start_spin = SpinGraph.begin_spin
    trim = ctypes.CDLL(None).malloc_trim
    def begin(self, spin):
        if spin % 16 == 0:
            gc.collect()
        if spin % 64 == 0:
            trim(0)
            print("spin", spin, "slabs", len(self.field._slabs), "tiles", len(self.field._tiles),
                  "vertices", self.field.num_vertices, "snapshots", len(self.field.views), flush=True)
        return start_spin(self, spin)
    SpinGraph.begin_spin = begin
    if sys.argv[2:] == ["16","1536"]:
        import json
        from resume_d7 import diagnose
        from report_round2 import write_json
        diagnosis = round3_run.OUT / "resume_d7_diagnosis.json"
        if not diagnosis.exists():
            write_json(diagnosis, diagnose())
        import resume_storage
        evidence = round3_run.OUT / "storage_check.json"
        if not evidence.exists():
            write_json(evidence, resume_storage.verify(round3_run.OUT))
    scratch = None
    if sys.argv[-1] == "6144":
        import json
        import resume_storage
        evidence = round3_run.OUT / "storage_check.json"
        if not evidence.exists():
            checks = resume_storage.verify(round3_run.OUT)
            with evidence.open("x") as out:
                json.dump(checks, out, indent=2)
        assert json.loads(evidence.read_text())["passed"]
        boundary = round3_run.OUT / "storage_range_check.json"
        if not boundary.exists():
            from report_round2 import write_json
            write_json(boundary, resume_storage.verify_large_coordinates(round3_run.OUT))
        scratch = resume_storage.install(round3_run.OUT)
    round3_run.main()
