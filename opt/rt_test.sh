#!/bin/zsh
# seeded identity + speed checks of fastnano/runtime.py against the stock loop
PY="${FASTNANO_PYTHON:-$HOME/models/mistral-5-nano/.venv/bin/python}"
M=~/models/mistral-5-nano/mlx/nano-q8g64
cd ~/models/mistral-5-nano/opt
run() { local tag=$1; shift; echo "=== $tag"; env "$@" $PY loop_bench.py $M ${=CASES:-story code} 2>&1 | grep -v "^\[fastnano\] sparse" | grep -E "rep[0-9]|MTP\[|fastnano\[|Error|error|Traceback|line [0-9]+" | cut -c1-330; }
D=${DEPTHS:-1}
for d in ${=D}; do
  echo "######## depth $d"
  [[ "$SKIP" != *A* ]] && run "A stock loop"            DEPTH=$d N=${N:-400} REPS=2 SAMESEED=1
  [[ "$SKIP" != *B* ]] && run "B prebuild only"         DEPTH=$d N=${N:-400} REPS=2 SAMESEED=1 RT=1 FASTNANO_HEAD=0 FASTNANO_DRAFT=0
  [[ "$SKIP" != *C* ]] && run "C prebuild + head"       DEPTH=$d N=${N:-400} REPS=2 SAMESEED=1 RT=1 FASTNANO_DRAFT=0
  [[ "$SKIP" != *D* ]] && run "D everything"            DEPTH=$d N=${N:-400} REPS=2 SAMESEED=1 RT=1 OVERLAY=1 MINP=1
done
