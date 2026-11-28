#!/bin/zsh
# E8: tracing + ROME + FT on the 6 lane models. Resumable: skips finished outputs.
P=~/coding-projects/world-model-rewrite; PY=$P/.venv/bin/python
for s in 0 1 2; do for z in simple complex; do
  n=lanes_${z}_s$s; c=$P/results/ckpt/$n.pt
  [ -f $P/results/e4/trace_$n.json ] || $PY $P/experiments/e8_lanes.py $c trace > $P/results/logs/e8_${n}_trace.log 2>&1 || echo "FAILED $n trace"
  for meth in rome ft; do
    [ -f $P/results/e8/${n}_$meth.json ] || $PY $P/experiments/e8_lanes.py $c $meth > $P/results/logs/e8_${n}_$meth.log 2>&1 || echo "FAILED $n $meth"
  done
done; done; echo "all done $(date +%H:%M)"
