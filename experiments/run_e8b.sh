#!/bin/zsh
# E8b: uniform grid {rome, ft, rometype, fttype} x {water, car} x 6 lane models. Resumable (skips finished).
P=~/coding-projects/world-model-rewrite; PY=$P/.venv/bin/python
for z in complex simple; do for s in 0 1 2; do n=lanes_${z}_s$s; c=$P/results/ckpt/$n.pt
  for job in "rome water" "ft water" "rome car" "ft car" "rometype water" "rometype car" "fttype water" "fttype car"; do
    set -- ${=job}; out=$P/results/e8/${n}_$1$([ $2 = water ] || echo _$2).json
    [ -f $out ] || $PY $P/experiments/e8_lanes.py $c $1 $2 > $P/results/logs/e8_${n}_$1_$2.log 2>&1 || echo "FAILED $n $job"
  done
done; done; echo "all done $(date +%H:%M)"
