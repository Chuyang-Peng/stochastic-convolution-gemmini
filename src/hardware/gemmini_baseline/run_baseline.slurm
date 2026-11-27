#!/bin/bash
# Build + run the conv baseline on Spike (correctness) and Verilator (cycles).
# Reads the test program and the committed test set straight from the repo.
# Submit from the repo root:  sbatch src/hardware/gemmini_baseline/run_baseline.slurm
# Real Birds data:            sbatch --export=ALL,TESTSET=testset_birds src/hardware/gemmini_baseline/run_baseline.slurm
# TESTSET picks the folder under data/ whose conv_baseline_data.h is used (default: testset).
#SBATCH -A hplp                 # allocation name; check with `allocations`
#SBATCH -p standard
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -J conv-baseline
#SBATCH -o baseline_%j.log
set -eo pipefail

ROOT=/scratch/$USER
REPO=$SLURM_SUBMIT_DIR                     # submit this job from the repo root
SRC=$REPO/src/hardware/gemmini_baseline
TESTSET=${TESTSET:-testset}                # testset (synthetic) or testset_birds
DATA=$REPO/data/$TESTSET/conv_baseline_data.h
[ -f $DATA ] || { echo "missing $DATA"; exit 1; }
echo "test set: $TESTSET ($DATA)"
RESULTS=$SRC/results
CY=$ROOT/chipyard
TESTS=$CY/generators/gemmini/software/gemmini-rocc-tests
CONFIG=GemminiRocketConfig

export XDG_RUNTIME_DIR=/tmp/xdg-$USER-$SLURM_JOB_ID
mkdir -p $XDG_RUNTIME_DIR && chmod 700 $XDG_RUNTIME_DIR
source $ROOT/miniforge3/bin/activate
cd $CY && source env.sh

# 1) copy our test into gemmini-rocc-tests and register it (only the first time)
cp $SRC/conv_baseline.c $DATA $TESTS/bareMetalC/
grep -q "conv_baseline" $TESTS/bareMetalC/Makefile || \
  sed -i 's/^tests = \\$/tests = \\\n\tconv_baseline \\/' $TESTS/bareMetalC/Makefile
cd $TESTS && ./build.sh
BIN=$TESTS/build/bareMetalC/conv_baseline-baremetal

# 2) functional check on Spike (fast; its cycle numbers are NOT meaningful)
echo "===== SPIKE ====="
spike --extension=gemmini $BIN

# 3) cycle-accurate run on Verilator (the simulator is only built the first time)
echo "===== VERILATOR ====="
cd $CY/sims/verilator
make -j8 CONFIG=$CONFIG
make CONFIG=$CONFIG run-binary BINARY=$BIN || echo "run-binary returned nonzero"

# 4) save the result into the repo (commit it afterwards)
mkdir -p $RESULTS
OUT=$RESULTS/verilator_${TESTSET}_$(date +%Y%m%d_%H%M).txt
{ echo "commit: $(git -C $REPO rev-parse --short HEAD)"
  echo "config: $CONFIG"
  echo "testset: $TESTSET"
  grep -rh "conv_baseline:\|outputs match\|CYCLES\|PASS\|FAIL" \
       output/chipyard.harness.TestHarness.$CONFIG/ || true
} | tee $OUT
echo "Saved $OUT"