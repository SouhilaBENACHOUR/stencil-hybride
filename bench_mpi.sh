#!/bin/bash
#SBATCH -J stencil_mpi
#SBATCH -N 4
#SBATCH --ntasks-per-node=24
#SBATCH --exclusive
#SBATCH -C miriel
#SBATCH --time=00:40:00
#SBATCH -o bench_mpi_%j.out

module purge
module load gcc-toolchain/14.3.0 openmpi/4.1.6

REPS=3
OUT=results_mpi.csv
# spread processes over NUMA domains, one process bound to each core
MPIRUN="mpirun --map-by numa --bind-to core --mca pml cm --mca mtl psm2"
PROCS="1 2 4 6 12 24 48 72 96"

echo "kind,procs,size,steps,time_usec,gflops" > $OUT

# run <kind> <procs> <size> <steps> REPS times and append to the CSV
run() {
  for r in $(seq 1 $REPS); do
    $MPIRUN -n $2 ./stencil_mpi $3 $4 2>/dev/null | awk -v k=$1 -v p=$2 -v n=$3 '
      /^# steps/  {s=$4}
      /^# time/   {t=$4}
      /^# gflops/ {g=$4}
      END {print k","p","n","s","t","g}' >> $OUT
  done
}

# strong scaling: same global grid for every process count
for p in $PROCS; do
  run strong $p 8000 500
done

# weak scaling: about 1000x1000 cells per process
for p in $PROCS; do
  N=$(awk -v p=$p 'BEGIN { printf "%d", 1000 * sqrt(p) + 2 }')
  run weak $p $N 1000
done
