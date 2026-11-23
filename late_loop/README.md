# Later-place loop evaluation

Run on work-pc from the revisit-geometry project root. The Oxford Observatory Quarter 01 data, real FAST-LIO2 deskewed scans, 2 Hz and 10 Hz PIN outputs, unmodified pretrained LingBot checkpoint and ROS runtime are the same inputs as the earlier history-write experiment. The released Oxford cam0/1/2 calibration and images live in /home/asus/datasets/oxford_spires. Model and PIN runs were performed on CPU.

The controlled analysis fixes C query opportunities using actual departures and verified visual overlap. The retrieval analysis restricts the proposed memories to a top-five shortlist computed from LingBot tokens. It uses only memories already created by B. A baseline in a directory named pin_graph has no *additional* visual factors. In the PIN graphs it retains native PIN loops.

```sh
py=/home/asus/miniconda3/envs/lingbot-map/bin/python
out=runs/late-loop/token-retrieval
export OPENBLAS_NUM_THREADS=1
"$py" late_loop/visits.py
bash history_write/run_cpu.sh late_loop/read_place.py
bash late_loop/run_graphs.sh
bash history_write/run_cpu.sh late_loop/retrieve.py
bash history_write/run_cpu.sh late_loop/read_place.py "$out"
bash late_loop/run_graphs.sh "$out"
bash history_write/run_cpu.sh late_loop/associate.py "$out"
PYTHONPATH="$PWD/runs/long-oxford/pydeps:$PWD/.protobuf5:$PWD/.deps:$PWD" "$py" long_sequence/graphs.py runs/long-oxford --dense-pin --visual-root "$out/assoc-input" --arms pin_graph frozen head shared8 token --output "$out/association-pin.npz"
bash late_loop/run_pin.sh repeat
for arm in frozen shared8 token head; do
  bash late_loop/run_pin.sh "$arm" 42 "$out/pin-input"
done
mkdir -p "$out/repeatability"
for f in events visual.json; do
  test -e "$out/repeatability/$f" || ln -s "../pin-input/$f" "$out/repeatability/$f"
done
bash late_loop/run_pin.sh frozen 42 "$out/repeatability"
PIN_CPUS=0,2,4,6,8,10,12,14 bash late_loop/run_pin.sh repeat 42 "$out/pin-input" common
"$py" late_loop/evaluate.py runs/late-loop reports/late-loop/proposals.json
"$py" late_loop/evaluate.py "$out" reports/late-loop/results.json --live --common
"$py" late_loop/report.py
"$py" late_loop/figure.py
```

The retrieval stage reuses identical event inputs/results through links and stores newly selected memories in its own directory. Keep source data fixed when resuming. The PIN runs persist per-scan tracking, graph corrections, native loop edges and applied visual factors in each arm's output directory. The reference trajectory is first accessed by evaluate.py after factor formation. The fully rerun PIN arm shares its upstream tracking and map code across methods. Frozen random-seed replication and pre-first-factor trajectory differences quantify run-to-run variation.
