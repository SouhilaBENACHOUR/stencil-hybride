#!/bin/bash
#SBATCH -J stencil_progress
#SBATCH -N 2
#SBATCH --ntasks-per-node=24
#SBATCH --exclusive
#SBATCH -C miriel
#SBATCH --time=00:30:00
#SBATCH -o bench_progress_%j.out

export LC_ALL=C
REPS=3
N=4000
STEPS=500
PROGS="stencil_mpi stencil_mpi_overlap stencil_mpi_iallreduce"
OUT=results_progress.csv
echo "lib,async,layout,prog,procs,time_usec,t_halo_usec,t_reduce_usec" > $OUT

# run <lib> <async> <layout> <prog> <procs> <reps> <command...>
run() {
  local lib=$1 async=$2 layout=$3 prog=$4 procs=$5 reps=$6
  shift 6
  for r in $(seq 1 $reps); do
    MPICH_ASYNC_PROGRESS=$async timeout 300 "$@" 2>/dev/null | awk \
      -v l=$lib -v a=$async -v lay=$layout -v pr=$prog -v p=$procs '
      /^# time/     {t=$4}
      /^# t_halo/   {h=$4}
      /^# t_reduce/ {rd=$4}
      END {print l","a","lay","pr","p","t","h","rd}' >> $OUT
  done
}

# ---- OpenMPI 4 (psm2) ----
module purge
module load gcc-toolchain/14.3.0 openmpi/4.1.6
OMPI="mpirun --mca pml cm --mca mtl psm2 --bind-to core"
for prog in $PROGS; do
  # all cores: 24 processes per node
  run openmpi 0 24ppn $prog 48 $REPS $OMPI -n 48 --map-by numa ./$prog $N $STEPS
  # 12 processes per node, 2 cores each
  run openmpi 0 12ppn_2cores $prog 24 $REPS $OMPI -n 24 --map-by ppr:12:node:PE=2 ./$prog $N $STEPS
done

# ---- MPICH 4.3 (ucx) ----
module purge
module load gcc-toolchain/14.3.0 mpich/4.3.0
for prog in $PROGS; do
  run mpich 0 24ppn $prog 48 $REPS mpirun -n 48 -bind-to core -map-by numa ./${prog}_mpich $N $STEPS
  for async in 0 1; do
    run mpich $async 12ppn_2cores $prog 24 $REPS mpirun -n 24 -ppn 12 -bind-to core:2 ./${prog}_mpich $N $STEPS
  done
done
# progress thread sharing the core of a compute process: measured once only (very slow)
run mpich 1 24ppn stencil_mpi_overlap 48 1 mpirun -n 48 -bind-to core -map-by numa ./stencil_mpi_overlap_mpich $N $STEPS
