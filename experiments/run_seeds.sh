#!/bin/zsh
# Seeds 1-2: ROME + FT edit runs. Safe to stop and rerun: skips runs whose result file exists
# (results are written only at the end of a run, so an existing file is a finished run).
# Usage: zsh experiments/run_seeds.sh
P=~/coding-projects/world-model-rewrite; PY=$P/.venv/bin/python
for s in 1 2; do for f in grid_simple grid_complex ball_simple ball_complex; do
  c=$P/results/ckpt/${f}_s$s.pt
  if [ ${f%%_*} = ball ]; then rome_args=(rome 20); rome_out=${f}_s${s}_rome_p20; else rome_args=(rome); rome_out=${f}_s${s}_rome; fi
  [ -f $P/results/e5/$rome_out.json ] || $PY $P/experiments/e5_edit.py $c $rome_args > $P/results/logs/e5_$rome_out.log 2>&1 || echo "FAILED $rome_out"
  [ -f $P/results/e5/${f}_s${s}_ft.json ] || $PY $P/experiments/e5_edit.py $c ft > $P/results/logs/e5_${f}_s${s}_ft.log 2>&1 || echo "FAILED ${f}_s${s}_ft"
done; done; echo "all done $(date +%H:%M)"
