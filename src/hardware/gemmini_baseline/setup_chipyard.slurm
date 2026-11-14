#!/bin/bash
# One-time Chipyard + Gemmini install on Rivanna (safe to re-run: resumes after conda/toolchain).
# Submit from the repo root:  sbatch src/hardware/gemmini_baseline/setup_chipyard.slurm
#SBATCH -A hplp
#SBATCH -p standard
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -J chipyard-setup
#SBATCH -o setup_%j.log
set -eo pipefail

ROOT=/scratch/$USER
# sbt needs a writable runtime dir; the login node's /run/user/<uid> does not exist on compute nodes
export XDG_RUNTIME_DIR=/tmp/xdg-$USER-$SLURM_JOB_ID
mkdir -p $XDG_RUNTIME_DIR && chmod 700 $XDG_RUNTIME_DIR

source $ROOT/miniforge3/bin/activate
cd $ROOT
[ -d chipyard ] || git clone https://github.com/ucb-bar/chipyard.git
cd chipyard

# Steps: 1 conda, 2 submodules, 3 toolchain, 4 ctags, 5 Scala precompile,
# 6/7 FireSim, 8/9 FireMarshal, 10 CIRCT, 11 cleanup. We never need 6-9.
if [ -d .conda-env ] && [ -f env.sh ]; then
  echo "Conda env + toolchain already installed; resuming from step 5"
  source env.sh
  ./build-setup.sh riscv-tools -s 1 -s 2 -s 3 -s 4 -s 6 -s 7 -s 8 -s 9
else
  ./build-setup.sh riscv-tools -s 6 -s 7 -s 8 -s 9
fi

source env.sh
cd generators/gemmini
make -C software/libgemmini install          # Spike with the Gemmini extension
echo "SETUP DONE"
