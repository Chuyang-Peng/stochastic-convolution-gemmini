# Model Code
Add your AI model or ML training code here.

- `sc_model.py`: bit-accurate stochastic-computing (SC) model. Sweeps stream length and seed, reports NRMSE against the test set, and writes RTL test vectors to `data/sc_vectors/`. See `src/hardware/sc_kernel/README.md`.
- `peak_eval.py`: full-sensor Gabor response maps on the raw Birds recording, exact vs SC; reports map NRMSE, peak-location error and direction agreement for every SC setting. Rivanna: `sbatch src/model/run_peak.slurm` (downloads the raw files to /scratch/$USER/birds_raw). Results in `results/sc/peak/`.
