#!/bin/bash
#SBATCH -J stencil_overlap
#SBATCH -N 4
#SBATCH --ntasks-per-node=24
#SBATCH --exclusive
#SBATCH -C miriel
#SBATCH --time=00:30:00
#SBATCH -o bench_overlap_%j.out

module purge
module load gcc-toolchain/14.3.0 openmpi/4.1.6
export LC_ALL=C

REPS=3
OUT=results_overlap.csv
MPIRUN="mpirun --map-by numa --bind-to core --mca pml cm --mca mtl psm2"

echo "prog,procs,size,steps,time_usec,gflops,t_halo_usec,t_reduce_usec" > $OUT
# size and number of steps for each test case
for CASE in "8000 500" "2000 2000"; do
  set -- $CASE
  N=$1; STEPS=$2
  for p in 24 48 96; do
    for prog in stencil_mpi stencil_mpi_overlap stencil_mpi_iallreduce; do
      for r in $(seq 1 $REPS); do
        $MPIRUN -n $p ./$prog $N $STEPS 2>/dev/null | awk -v pr=$prog -v p=$p -v n=$N '
          /^# steps/  {s=$4}
          /^# time/   {t=$4}
          /^# gflops/ {g=$4}
          /^# t_halo/ {h=$4}
          /^# t_reduce/ {rd=$4}
          END {print pr","p","n","s","t","g","h","rd}' >> $OUT
      done
    done
  done
done
