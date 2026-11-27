#!/bin/bash
# SC kernel: Python error sweep + RTL check (Icarus Verilog) on both test sets,
# plus the fixed-point ternary add/subtract kernel (tern_conv) against the exact reference.
# Submit from the repo root:  sbatch src/hardware/sc_kernel/run_sc.slurm
# First run also creates a small conda env "sc" (numpy + iverilog, ~2 min).
#SBATCH -A hplp                 # allocation name; check with `allocations`
#SBATCH -p standard
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -J sc-kernel
#SBATCH -o sc_%j.log
set -eo pipefail

ROOT=/scratch/$USER
REPO=$SLURM_SUBMIT_DIR                     # submit this job from the repo root
RTL=$REPO/src/hardware/sc_kernel
RESULTS=$REPO/results/sc
STAMP=$(date +%Y%m%d_%H%M)

source $ROOT/miniforge3/bin/activate
conda env list | grep -q "^sc " || conda create -y -n sc -c conda-forge python=3.11 numpy iverilog
conda activate sc
mkdir -p $RESULTS

for SET in testset testset_birds; do
  VEC=$REPO/data/sc_vectors/$SET
  echo "===== $SET: model sweep ====="
  python $REPO/src/model/sc_model.py \
      --testset $REPO/data/$SET/testset.npz \
      --vec-dir $VEC --res-dir $RESULTS/$SET

  echo "===== $SET: RTL vs model ====="
  cd $VEC
  iverilog -g2012 -I . -o sim $RTL/tb/tb_sc_conv.v $RTL/rtl/*.v
  vvp -n sim | tee $RESULTS/$SET/rtl_${STAMP}.txt

  echo "===== $SET: ternary add/sub kernel vs exact reference ====="
  iverilog -g2012 -DTERN -I . -o tsim $RTL/tb/tb_sc_conv.v $RTL/rtl/*.v
  vvp -n tsim | tee $RESULTS/$SET/tern_${STAMP}.txt
  cd $REPO
done

# one-line summary per test set (commit results/sc/ afterwards)
{ echo "commit: $(git -C $REPO rev-parse --short HEAD)"
  for SET in testset testset_birds; do
    echo "$SET sc_conv  : $(grep -E "^(PASS|FAIL)" $RESULTS/$SET/rtl_${STAMP}.txt)"
    echo "$SET tern_conv: $(grep -E "^(PASS|FAIL)" $RESULTS/$SET/tern_${STAMP}.txt)"
  done
} | tee $RESULTS/summary_${STAMP}.txt
