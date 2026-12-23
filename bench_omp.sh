#!/bin/bash
#SBATCH -J stencil_omp
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -C miriel
#SBATCH --time=00:40:00
#SBATCH -o bench_omp_%j.out

module purge
module load gcc-toolchain/14.3.0

REPS=3
BIN=./stencil_omp
OUT=results_omp.csv
THREADS="1 2 4 6 12 24"
# un thread par cœur, répartis sur les deux sockets
export OMP_PLACES=cores
export OMP_PROC_BIND=spread

echo "kind,threads,k,size,steps,time_usec,gflops" > $OUT

# run <kind> <threads> <K> <size> <steps> : REPS fois, ajoute une ligne au CSV
run() {
  for r in $(seq 1 $REPS); do
    OMP_NUM_THREADS=$2 $BIN $4 $5 $3 2>/dev/null | awk -v kind=$1 -v t=$2 -v k=$3 -v n=$4 '
      /^# steps/  {s=$4}
      /^# time/   {tm=$4}
      /^# gflops/ {g=$4}
      END {print kind","t","k","n","s","tm","g}' >> $OUT
  done
}

# strong scaling : même grille pour tous les nombres de threads
for t in $THREADS; do
  run strong $t 1 8000 500
done

# weak scaling : environ 1000x1000 cases par thread
for t in $THREADS; do
  N=$(awk -v p=$t 'BEGIN { printf "%d", 1000 * sqrt(p) + 2 }')
  run weak $t 1 $N 1000
done

# effet du test de convergence tous les K pas (24 threads)
for K in 1 10 100; do
  run checkK 24 $K 4000 500
done
