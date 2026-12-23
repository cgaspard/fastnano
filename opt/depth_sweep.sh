#!/bin/zsh
# usage: depth_sweep.sh TAGPREFIX fast|stock "1 2 3" [extra json]
P=$1; MODE=$2; DEPTHS=(${=3}); EXTRA=${4:-}
for d in $DEPTHS; do
  echo "=== $P fixed depth $d"
  ./serve_bench.sh ${P}-d$d "{\"mtp_fixed_depth\": $d$EXTRA}" $MODE story code 2>&1 | grep -v "tokens=30 \|finish=parked" | tail -9
done
