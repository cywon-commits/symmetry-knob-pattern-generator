#!/bin/bash
# L1 job queue (CPU, no GPU on this machine). Priority: D=0, then 0.0015/0.002, then 0.001/0.003; large L first within each tier.
# Restartable: re-running skips nothing but each job resumes from its .npy and exits immediately if already finished.
cd "$(dirname "$0")"
NPROC=${NPROC:-12}
jobs() {
  for D in 0.0 0.0015 0.002 0.001 0.003; do for L in 384 320 256 224; do for s in 0 1 2; do echo "$L $D $s"; done; done; done
}
run_one() {
  L=$1; D=$2; s=$3; stem=../../out/large/unw_L${L}_D${D}_s${s}
  if [ -f "$stem.done" ]; then exit 0; fi
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 large_unwind.py --L $L --D $D --seed $s --tmax 2000000 --chunk 10000 --plateau 200000 --out ../../out/large \
    >> ../../out/large/logs/unw_L${L}_D${D}_s${s}.log 2>&1 && touch "$stem.done"
}
export -f run_one
jobs | caffeinate -i -s xargs -P $NPROC -L 1 bash -c 'run_one $0 $1 $2'
