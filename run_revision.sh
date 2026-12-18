#!/usr/bin/env bash
# Sensitivity, benchmark and convergence runs added in revision (simulate2.py).
# Each writes work/curves_<name>.npz; finished runs are skipped.
cd "$(dirname "$0")"
run() { [ -f "work/curves_$1.npz" ] && { echo "skip $1"; return; }
        python src/simulate2.py --name "$@" 2>&1 | grep -v -i warning; }
while pgrep -f "name PHX-LATENT" > /dev/null; do sleep 20; done
EP="HOU-A:HOU HOU-B:HOU PHX:PHX CHI:CHI"; C3="HOU-A:HOU PHX:PHX CHI:CHI"
for e in $EP; do run "${e%%:*}-5R1C"   --episode "${e%%:*}" --city "${e##*:}" --model 5r1c; done
for e in $C3; do run "${e%%:*}-NOCAP"  --episode "${e%%:*}" --city "${e##*:}" --rh nocap;  done
for e in $C3; do run "${e%%:*}-LATENT" --episode "${e%%:*}" --city "${e##*:}" --rh latent; done
for e in $C3; do run "${e%%:*}-HH"     --episode "${e%%:*}" --city "${e##*:}" --stockfile "stock_${e##*:}_HH.npz"; done
for e in $C3; do run "${e%%:*}-STOCK2" --episode "${e%%:*}" --city "${e##*:}" --stockfile "stock_${e##*:}_STOCK2.npz"; done
for e in $C3; do run "${e%%:*}-LINK1"  --episode "${e%%:*}" --city "${e##*:}" --stockfile "stock_${e##*:}_LINK1.npz"; done
run HOU-A-BODY1 --episode HOU-A --city HOU --body 1
run HOU-A-CLO50 --episode HOU-A --city HOU --clo 0.50
run HOU-A-MET13 --episode HOU-A --city HOU --met 1.3
run HOU-A-L17 --episode HOU-A --city HOU --levels 17
echo "all revision runs finished"
