# Gabor filters: source

These 32 `.mat` files and `LICENSE-scimitar` are copied unmodified from the SCIMITAR repository:

- Repository: https://github.com/nanocad-lab/scimitar
- Path: `pipeline/examples/Filters/`
- Commit: c3126ebefe171b5023934eb6189ba958ddc810c3
- License: MIT, Copyright (c) 2024 UCLA NanoCAD Lab (see `LICENSE-scimitar` in this folder)

Paper: W. Romaszkan et al., "SCIMITAR: Stochastic Computing In-Memory In-Situ Tracking
ARchitecture for Event-Based Cameras," IEEE TCAD, vol. 43, no. 11, 2024.

File naming: `filter_<scale>_<orientation>.mat`, MATLAB variable `tmp997`,
shape 9 x 9 x 7 (rows x cols x time channels).

Our test set uses scale 1, orientations 1-8, time channels 2-4.
Quantization is done in `src/testset/make_testset.py`; the files here are unchanged.