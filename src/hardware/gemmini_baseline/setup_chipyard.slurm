#!/bin/bash
# One-time Chipyard + Gemmini install on Rivanna.
# Submit from the repo root:  sbatch src/hardware/gemmini_baseline/setup_chipyard.slurm
#SBATCH -A otahplp                 # allocation name; check with `allocations`
#SBATCH -p standard
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -J chipyard-setup
#SBATCH -o setup_%j.log
set -eo pipefail

ROOT=/scratch/$USER
source $ROOT/miniforge3/bin/activate
cd $ROOT
[ -d chipyard ] || git clone https://github.com/ucb-bar/chipyard.git
cd chipyard
# -s 8 / -s 9 skip FireMarshal (Linux images, not needed for baremetal tests).
# Confirm the step numbers with: ./build-setup.sh --help
./build-setup.sh riscv-tools -s 8 -s 9

source env.sh
cd generators/gemmini
make -C software/libgemmini install          # Spike with the Gemmini extension
echo "SETUP DONE"