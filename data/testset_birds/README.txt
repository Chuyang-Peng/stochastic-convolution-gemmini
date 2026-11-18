BIRDS REAL TEST SET - GROUP 8
============================

Contents
--------
testset.npz: A (125,243) int8, B (243,8) int8, C_ref (125,8) int32,
             scaled floating-weight outputs, sample time/center metadata.
conv_baseline_data.h: the same integer arrays for the Gemmini test program.
manifest.json: raw source links/hashes, parameters, output hashes and validation.

Workload
--------
125 real event patches, each 3 x 9 x 9; 8 Gabor filters; 1,000 outputs.
2,000 microseconds per window; three consecutive windows, newest first.
Raw polarity 0/1 becomes -1/+1. Events are summed per pixel then clipped.
At least 3 nonzero entries per patch. Patch-sampling seed: 0.
Filter-bank slices [2,3,4], scale 1; weights/scaling identical to the
existing synthetic baseline. No new filter training is performed.
The sampling seed is separate from the five SC-generator seeds in the proposal.

Reproduction (from the repository root)
--------------------------------------
Dependencies: Python, numpy, scipy, matplotlib.
Put the four original .bin files in data/raw/birds (URLs in manifest.json).
Run:
    python src/testset/build_birds_dataset.py
This uses the existing make_testset.py, validates raw formats, generates
only data/testset_birds, independently reconstructs every sampled patch
from raw events, checks the reference via ternary add/subtract, verifies
C-header/NPZ agreement, and produces figures and reports in
results/birds_inspection. The existing data/testset is not overwritten.

To inspect the processed data without downloading the raw events:
    python src/testset/inspect_testset.py --data data/testset_birds/testset.npz --out-dir results/birds_inspection
That command alone checks saved-data consistency; see validation.txt for
the separate raw-event reconstruction checks performed during generation.

Team handoff
------------
Share data/testset_birds, scripts and results/birds_inspection.
Raw recordings are excluded by data/raw/ in .gitignore.
Python/SC consumers should explicitly load data/testset_birds/testset.npz.
The existing run_baseline.slurm still copies data/testset/conv_baseline_data.h.
For a real-data Gemmini run, Bill must point its header-copy step to
    data/testset_birds/conv_baseline_data.h
and label/save the resulting run separately. This dataset generation did
not run Gemmini or SC and does not establish their real-data performance.

Interpretation
--------------
These are isolated sampled real-data crops, not a tracking demo or full
response map. Project windows are fixed relative to sampled endpoints;
SCIMITAR's example visualizer advances bins using event timestamps.
Weight-rounding NRMSE is measured against scaled floating-weight outputs.
It is not SC error and must not be reported as achieving the SC <=10% goal.
