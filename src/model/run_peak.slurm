#!/bin/bash
# SC response maps + peak-location error on the real Birds recording.
# Submit from the repo root:  sbatch src/model/run_peak.slurm
# First run downloads the four raw Birds files (~220 MB) from the SCIMITAR
# Google Drive folder into /scratch/$USER/birds_raw (outside the repo) and
# checks their sizes; later runs reuse them.
#SBATCH -A hplp                 # allocation name; check with `allocations`
#SBATCH -p standard
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J sc-peak
#SBATCH -o peak_%j.log
set -eo pipefail

ROOT=/scratch/$USER
REPO=$SLURM_SUBMIT_DIR                     # submit this job from the repo root
RAW=$ROOT/birds_raw
OUT=$REPO/results/sc/peak

source $ROOT/miniforge3/bin/activate
conda env list | grep -q "^sc " || conda create -y -n sc -c conda-forge python=3.11 numpy iverilog
conda activate sc
python -c "import matplotlib" 2>/dev/null || conda install -y -n sc -c conda-forge matplotlib
python -c "import gdown"      2>/dev/null || pip install -q gdown

# --- raw Birds files: Drive file id and expected size (from data/testset_birds/manifest.json)
mkdir -p $RAW
while read NAME ID BYTES; do
  if [ "$(stat -c %s $RAW/$NAME 2>/dev/null)" != "$BYTES" ]; then
    echo "downloading $NAME"
    gdown "$ID" -O $RAW/$NAME            # bare Drive file id (newer gdown has no --fuzzy)
  fi
  [ "$(stat -c %s $RAW/$NAME)" = "$BYTES" ] || { echo "$NAME: wrong size"; exit 1; }
done <<'EOF'
spikeTsU64.bin  17w7YnUdhuIqSrH99YJ_wqvJg0_bxqyby 134719408
spikeXsU16.bin  1bZ-dFcPO7WSZV7VdOoHS0Uz1fD_W52E1 33679852
spikeYsU16.bin  1jLZOyayoZ-aLMjLGFBxAvBey3M4vXBka 33679852
spikePolsI8.bin 1-TWWsePwwBTWBipVxS2AWhGhyislHIlj 16839926
EOF

python -u $REPO/src/model/peak_eval.py --birds-dir $RAW \
    --testset $REPO/data/testset_birds/testset.npz --out-dir $OUT
echo "commit: $(git -C $REPO rev-parse --short HEAD)" > $OUT/run_info.txt
