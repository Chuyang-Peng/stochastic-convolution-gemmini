# Hardware Design
Include hardware or accelerator implementation files.

- `gemmini_baseline/`: fixed-point baseline on Gemmini (Chipyard + Verilator on Rivanna).
- `sc_kernel/`: SC kernel RTL (`rtl/`) and testbench (`tb/`), checked against `src/model/sc_model.py`. See `sc_kernel/README.md`.
