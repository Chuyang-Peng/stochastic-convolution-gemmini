# Model Code
Add your AI model or ML training code here.

- `sc_model.py`: bit-accurate stochastic-computing (SC) model. Sweeps stream length and seed, reports NRMSE against the test set, and writes RTL test vectors to `data/sc_vectors/`. See `src/hardware/sc_kernel/README.md`.
