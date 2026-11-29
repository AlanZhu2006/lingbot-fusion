#!/bin/bash
set -euo pipefail
p=token_field/t0_tokenmap
r=runs/t0-tokenmap-20261129
bash "$p/launch.sh" packet_boundary evaluation
bash "$p/launch.sh" validate evaluation --sources-only
bash "$p/launch.sh" extract evaluation > "$r/evaluation/extract.log" 2>&1
bash "$p/launch.sh" writer evaluation > "$r/evaluation/write.log" 2>&1
sha256sum -c --quiet "$r/frozen_source.sha256"
bash "$p/launch.sh" evaluator evaluation > "$r/evaluation/eval.log" 2>&1
bash "$p/launch.sh" validate evaluation
