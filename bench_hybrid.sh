#!/bin/bash
#SBATCH -J stencil_hybrid
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -C miriel
#SBATCH --time=00:30:00
#SBATCH -o bench_hybrid_%j.out

module purge
module load gcc-toolchain/14.3.0 openmpi/4.1.6

REPS=3
OUT=results_hybrid_1node.csv
export OMP_PLACES=cores
export OMP_PROC_BIND=close
# combinaisons processus x threads qui utilisent les 24 coeurs du noeud
COMBOS="24x1 12x2 8x3 6x4 4x6 3x8 2x12 1x24"

echo "procs,threads,size,steps,time_usec,gflops,t_halo_usec,t_reduce_usec" > $OUT
for c in $COMBOS; do
  P=${c%x*}
  T=${c#*x}
  for r in $(seq 1 $REPS); do
    OMP_NUM_THREADS=$T mpirun -n $P --map-by slot:PE=$T --bind-to core \
      -x OMP_PLACES -x OMP_PROC_BIND -x OMP_NUM_THREADS \
      --mca pml cm --mca mtl psm2 ./stencil_hybrid 8000 500 2>/dev/null | awk -v p=$P -v t=$T -v n=8000 '
      /^# steps/   {s=$4}
      /^# time/    {tm=$4}
      /^# gflops/  {g=$4}
      /^# t_halo/  {th=$4}
      /^# t_reduce/ {tr=$4}
      END {print p","t","n","s","tm","g","th","tr}' >> $OUT
  done
done
