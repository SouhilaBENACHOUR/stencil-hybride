#!/bin/bash
#SBATCH -J stencil_hyb_mn
#SBATCH -N 4
#SBATCH --ntasks-per-node=24
#SBATCH --exclusive
#SBATCH -C miriel
#SBATCH --time=00:45:00
#SBATCH -o bench_hybrid_mn_%j.out

module purge
module load gcc-toolchain/14.3.0 openmpi/4.1.6

REPS=3
OUT=results_hybrid_multinode.csv
export OMP_PLACES=cores
export OMP_PROC_BIND=close
# processus par noeud x threads par processus (24 coeurs par noeud)
CONFIGS="24x1 12x2 2x12 1x24"
NODES="1 2 4"
MPIOPTS="--bind-to core -x OMP_PLACES -x OMP_PROC_BIND -x OMP_NUM_THREADS --mca pml cm --mca mtl psm2"

# controle : nombre de processus lances sur chaque noeud
for nn in $NODES; do
  echo "controle : $nn noeud(s), 24 processus par noeud"
  OMP_NUM_THREADS=1 mpirun -n $((nn * 24)) --map-by ppr:24:node:PE=1 $MPIOPTS hostname | sort | uniq -c
done

echo "kind,nodes,procs_per_node,threads,size,steps,time_usec,gflops,t_halo_usec,t_reduce_usec" > $OUT

# run <kind> <nodes> <procs per node> <threads> <size> <steps> : REPS fois, ajoute une ligne au CSV
run() {
  local kind=$1 nn=$2 ppn=$3 T=$4 N=$5 S=$6
  for r in $(seq 1 $REPS); do
    OMP_NUM_THREADS=$T mpirun -n $((nn * ppn)) --map-by ppr:$ppn:node:PE=$T $MPIOPTS \
      ./stencil_hybrid $N $S 2>/dev/null | awk -v k=$kind -v nn=$nn -v p=$ppn -v t=$T -v n=$N '
      /^# steps/    {s=$4}
      /^# time/     {tm=$4}
      /^# gflops/   {g=$4}
      /^# t_halo/   {th=$4}
      /^# t_reduce/ {tr=$4}
      END {print k","nn","p","t","n","s","tm","g","th","tr}' >> $OUT
  done
}

# strong scaling : meme grille pour tous
for nn in $NODES; do
  for c in $CONFIGS; do
    run strong $nn ${c%x*} ${c#*x} 8000 500
  done
done

# weak scaling : environ 1000x1000 cases par coeur
for nn in $NODES; do
  N=$(awk -v c=$((nn * 24)) 'BEGIN { printf "%d", 1000 * sqrt(c) + 2 }')
  for c in $CONFIGS; do
    run weak $nn ${c%x*} ${c#*x} $N 1000
  done
done
