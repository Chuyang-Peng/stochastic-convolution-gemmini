# SC kernel RTL + fixed-point comparison kernel (Group 8)

Stochastic-computing version of the Gabor dot products that the Gemmini
baseline runs: the same 125 patches x 8 filters (K = 243) and the same
answer key. The bit-accurate Python model lives in `src/model/sc_model.py`.

```
src/model/sc_model.py              bit-accurate model: error sweep + RTL test vectors
src/hardware/sc_kernel/
  rtl/sc_lfsr.v                    N-bit LFSR, zero state inserted (period exactly 2^N)
  rtl/sc_dot.v                     K lanes for one filter: SNG comparator, ternary gate, +/- popcount
  rtl/sc_conv.v                    top: NF filters in parallel, one shared LFSR, up/down accumulators
  rtl/tern_conv.v                  fixed-point ternary add/subtract kernel, same interface (comparison)
  tb/tb_sc_conv.v                  runs every patch for every (L, seed), checks against the model;
                                   with -DTERN, checks tern_conv against the exact reference
  run_sc.slurm                     Rivanna job: both test sets, both kernels
data/sc_vectors/                   generated test vectors (not committed)
results/sc/sc_sweep.csv            generated error sweep
```

## How it computes

* Weights are stored sign-magnitude: 1 sign bit + 5-bit magnitude (|w| <= 31).
* One LFSR, shared by all K x NF lanes, gives a number r each cycle.
* Lane k emits a 1 when `x_k != 0` and `r < |w_k|` (scaled to the LFSR width).
  That comparator is the SNG; gating it with the ternary input is the SC multiply.
* The 1 counts +1 or -1 (`sign(x) XOR sign(w)`) into a binary up/down
  accumulator. Counter-based addition, no OR, so the addition itself is exact.
* After L = 2^l_log cycles: `est = (acc << 5) >>> l_log`.

The LFSR visits every state exactly once per period, so the result is
**exact whenever L is a multiple of 2^LFSR_N**. Shorter streams see only part
of the sequence, and which part depends on the seed. That truncation is the
only error source.

## Run (from the repo root)

```bash
# 1. error sweep + vectors (needs data/testset/testset.npz from src/testset/make_testset.py)
python src/model/sc_model.py
#    or, without the test set:  python src/model/sc_model.py --synthetic

# 2. RTL check (Icarus Verilog; takes about 4 minutes)
cd data/sc_vectors
iverilog -g2012 -I . -o sim ../../src/hardware/sc_kernel/tb/tb_sc_conv.v ../../src/hardware/sc_kernel/rtl/*.v
vvp -n sim
```

Expected: one `1000/1000 match model` line per config, then `PASS`.

```bash
# 3. fixed-point ternary kernel (same directory, a few seconds)
iverilog -g2012 -DTERN -I . -o tsim ../../src/hardware/sc_kernel/tb/tb_sc_conv.v ../../src/hardware/sc_kernel/rtl/*.v
vvp -n tsim
```

Expected: `tern_conv : 1000/1000 match integer reference`, then `PASS`.

On Rivanna, from the repo root: `sbatch src/hardware/sc_kernel/run_sc.slurm`
(both test sets, both kernels; results in `results/sc/<testset>/`).
The RTL vectors are written for the first `--lfsr-n` value (default 5).
To test another width, run e.g. `--lfsr-n 7`.

## Knobs

| parameter | where | meaning |
|---|---|---|
| `LFSR_N` | sc_conv / `--lfsr-n` | LFSR width (>= 5). Sets the full-period length 2^N |
| `l_log`  | runtime input | stream length L = 2^l_log (16 .. 128) |
| `seed`   | runtime input | LFSR start state; matters only when L < 2^N |
| `NF`, `K` | sc_conv | filters in parallel, lanes per filter |

Latency: L + 1 cycles per patch, with all NF filters done in parallel.

## Fixed-point comparison kernel (`tern_conv`)

Inputs are only -1, 0 or +1, so a fair fixed-point design needs no multiplier:
each lane passes +|w|, -|w| or 0 into an adder tree, and the result is exact
in one compute cycle. It uses the same ports and the same sign-magnitude
weight storage as `sc_conv`, so the two can be synthesized side by side at the
same K and NF. Its adder tree is combinational between two registers; when
synthesizing at a target clock, report the achieved frequency of both kernels.
