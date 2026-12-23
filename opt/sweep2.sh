#!/bin/zsh
cd ~/models/mistral-5-nano/opt
for minp in 0 1; do
  export FASTNANO_MINP=$minp
  ./depth_sweep.sh fast-minp$minp fast "1 2 3"
done
