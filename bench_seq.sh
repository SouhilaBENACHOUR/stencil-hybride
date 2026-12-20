#!/bin/bash
#SBATCH -J stencil_seq
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -C miriel
#SBATCH --time=00:30:00
#SBATCH -o bench_seq_%j.out

# Sequential benchmark: GFlop/s as a function of grid size
SIZES="30 50 64 100 150 180 250 350 500 700 1000 1400 2000 3000 4000"
REPS=3
# binary to benchmark, given as first argument (default: ./stencil)
BIN=${1:-./stencil}
OUT=results_$(basename $BIN).csv

echo "size,steps,time_usec,gflops" > $OUT
for N in $SIZES; do
  # aim for roughly constant work per run (~1e9 point updates)
  STEPS=$(( 1000000000 / (N * N) ))
  for r in $(seq 1 $REPS); do
    $BIN $N $STEPS 2>/dev/null | awk -v n=$N '
      /^# steps/  {s=$4}
      /^# time/   {t=$4}
      /^# gflops/ {g=$4}
      END {print n","s","t","g}' >> $OUT
  done
done
