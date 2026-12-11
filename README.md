# Evaluating Stochastic Convolution for Event-Based Vision Using Gemmini

**ECE 6380 AI Hardware, Fall 2026**
**Team name:** Group 8
**Members:** Chuyang Peng, Chengzhang Luo, Zhirui (Bill) Zhou
**Platform:** Gemmini (open-source accelerator track)

| Deliverable | Where |
|---|---|
| Final report (IEEE format, PDF) | [`report/Group8_Final_Report.pdf`](report/Group8_Final_Report.pdf), LaTeX source in [`report/latex/`](report/latex/) |
| Short slides (6–7 min) | [`presentations/Group8_Final_Short.pptx`](presentations/Group8_Final_Short.pptx) |
| Long slides with narration (20–25 min, self-running) | [`presentations/Group8_Final_Long_native.pptx`](presentations/Group8_Final_Long_native.pptx) (narration recorded on every slide; editable version without audio: [`Group8_Final_Long.pptx`](presentations/Group8_Final_Long.pptx)) |
| Long presentation as a video | [Google Vids recording](https://docs.google.com/videos/d/1F3KQOp3Jlv_tE7lzu-Aay2nCRnM_AkbE-gqWkLkacLI/play) |
| Demo video: our workload running on Gemmini | [Google Drive](https://drive.google.com/file/d/1WrnNjQ5mN3n_ZDkI0Tqgnkams5IdelsZ/view?usp=sharing) |
| Proposal | [`docs/AI_hardware_Group8.md`](docs/AI_hardware_Group8.md) |
| How to run the software on the hardware platform | [HowTo](#howto-run-the-software-on-the-hardware-platform) below |

This README is our final report in web form. The PDF report has the same content with more detail.

---

## 1. Summary

Stochastic computing (SC) replaces a multiplier with a single gate acting on random bit streams. SCIMITAR (TCAD 2024) uses SC for event-camera tracking, together with compute-in-memory, zero skipping and early termination. These techniques are evaluated together, so it is not clear how much of the saving comes from SC itself.

We isolate SC on SCIMITAR's own workload: spatiotemporal Gabor filters on 125 patches of the public Birds event recording, 1,000 dot products with ternary inputs and 6-bit weights. We ran the workload on Gemmini as a standard fixed-point reference, then built two RTL kernels with the same interface: an SC kernel and a multiplier-free ternary fixed-point kernel. Finally, we put the multiplier-free idea back into Gemmini as a ternary PE.

**Motivation.** Event cameras are attractive for fast, low-power tracking, and SC is often presented as a way to make the required convolutions cheap. If SC really saves hardware, it should show up most clearly on exactly this kind of workload: sparse ternary inputs and low-precision weights. But published SC systems combine SC with other savings, so a designer cannot tell which technique to adopt. We wanted a clean, measured answer.

**What is new in our work:**
- **An ablation of SC alone** on SCIMITAR's own workload and real Birds data, with compute-in-memory, zero skipping and early termination left out of both sides.
- **A fair fixed-point baseline.** Instead of comparing SC with general multipliers, we built a multiplier-free ternary kernel with the same ports, parallelism, weight storage and synthesis constraints.
- **Hardware-faithful accuracy.** A bit-exact Python model of the SC RTL, verified against the RTL on every output, lets us measure accuracy that equals what the hardware produces, both numerically and as a tracking metric (motion-peak location and direction).
- **Full-cost synthesis.** Both kernels synthesized in GF 12LP+, including SC's random-number generator, its 1,944 comparators, buffer tree and counters, with an energy argument that holds without any switching-activity assumption.
- **Back to the platform.** A one-line Chisel change turns Gemmini's PE into a ternary PE, verified on Verilator and synthesized next to the stock mesh.

**Research question:** on the same workload, does SC alone reduce area, power or energy compared with a fair fixed-point design, and how much accuracy does it lose?

**Answer:** no. Event inputs should be SC's best case, but SC alone does not save energy here.

| Finding | Number |
|---|---|
| Correctness | Every design matches its reference on all 1,000 outputs |
| SC accuracy | Exact only at the full LFSR period (5-bit LFSR, L = 32); shorter streams give 21–56% NRMSE and move the motion peak |
| SC cost per cycle | 0.48× the area, 0.37–0.39× the power of the ternary kernel |
| SC cost per result | 32 cycles instead of 1: 280 pJ vs 22 pJ per patch, about 12× the energy |
| Ternary PE in Gemmini | Same results and cycles, 10% less mesh area, 15–18% less power |

---

## 2. Team and roles

Roles follow the proposal.

| Member | Role |
|---|---|
| Chengzhang Luo | Workload: event data, Gabor filters, test set, NumPy reference |
| Zhirui (Bill) Zhou | Gemmini baseline, ternary fixed-point kernel and ternary PE, synthesis |
| Chuyang Peng | SC hardware: random number generators, SC arithmetic, RTL |
| All three | Verification, evaluation, documentation |

---

## 3. Background

- **Event cameras.** Each pixel reports only when its brightness changes, as a +1 or −1 event with microsecond timing. The data is sparse: in our patches only about 14% of the inputs are nonzero.
- **Gabor filters.** SCIMITAR detects motion with a bank of spatiotemporal Gabor filters. Each output is a dot product of a 9 × 9 × 3 event patch with a filter, so 243 terms per output.
- **Stochastic computing.** A value becomes the fraction of 1s in a bit stream. A stream generator (an LFSR plus a comparator) turns a weight into a stream, an AND gate multiplies, and a counter adds. A stream of length L takes L cycles. With an N-bit LFSR whose zero state is included, a full period of 2^N cycles visits every random value exactly once, so the result is exact at L = 2^N and approximate below it.
- **Gemmini.** An open-source systolic-array generator from UC Berkeley. The default configuration is a 16 × 16 array of processing elements (PEs), each doing one multiply-accumulate per cycle, attached to a RISC-V Rocket core through Chipyard.

---

## 4. Method

### 4.1 Workload and shared test set

- **Data:** the Birds recording from the SCIMITAR repository (16.8 million events). Events are grouped into 2 ms windows, three consecutive windows are stacked, and polarity becomes −1 or +1.
- **Patches:** 125 patches of 9 × 9 × 3 with at least 3 nonzero entries each (sampling seed 0).
- **Filters:** 8 of SCIMITAR's 32 Gabor filters (scale 1, 8 orientations, time channels 2–4), scaled so that max |w| = 31 and rounded to signed 6-bit integers.
- **As a matrix multiply:** C = A × B with A of 125 × 243 (ternary), B of 243 × 8 (6-bit). That is 125 × 8 = **1,000 dot products**. NumPy computes the exact answer `C_ref`, and every patch was re-cut from the raw events to check it.

Test set files: [`data/testset_birds/`](data/testset_birds/). A synthetic test set with the same shapes is in [`data/testset/`](data/testset/).

### 4.2 Gemmini baseline

A bare-metal C program ([`src/hardware/gemmini_baseline/conv_baseline.c`](src/hardware/gemmini_baseline/conv_baseline.c)) runs the matrix multiply on Gemmini (`GemminiRocketConfig`, int8 inputs, 32-bit accumulation) and as a plain C loop on the Rocket CPU. Spike checks correctness and Verilator measures cycles, on UVA's Rivanna cluster.

| | Rocket CPU, C loop | Gemmini 16 × 16 |
|---|---|---|
| Cycles (Birds, warm cache) | 2,491,860 | 5,520 (cold: 5,449) |
| Outputs matching `C_ref` | 1,000 / 1,000 | 1,000 / 1,000 |

Gemmini is about 450× faster than the CPU, but only **17% of its 256 PEs do useful work** (243,000 MACs / (5,520 × 256)), because our filters are small. And because the inputs are −1, 0 or +1, **its multipliers never do a real multiplication**.

This changed our plan. A fair fixed-point baseline for ternary inputs needs no multipliers, so comparing SC with Gemmini's multipliers would give SC credit for removing hardware the workload does not need. SC also does not fit into a systolic PE, because a PE takes a new input every cycle and an exact SC result needs 32 cycles. So we compared two standalone kernels, then brought the multiplier-free design back into Gemmini.

### 4.3 SC kernel (`sc_conv`)

RTL in [`src/hardware/sc_kernel/rtl/`](src/hardware/sc_kernel/rtl/), details in [`src/hardware/sc_kernel/README.md`](src/hardware/sc_kernel/README.md).

- Weights are stored as sign + 5-bit magnitude.
- One 5-bit LFSR gives a random value r every cycle and is shared by all 243 × 8 = 1,944 lanes.
- Lane k outputs a 1 when x_k ≠ 0 and r < |w_k|. The comparator is the stream generator; gating it with the input is the SC multiply.
- The sign of the product is sign(x_k) XOR sign(w_k). The bit counts up or down in a binary up/down counter per filter, so the addition is exact (no OR gates).
- After L cycles, the output is acc × 32 / L. All 8 filters finish together.
- A bit-exact Python model ([`src/model/sc_model.py`](src/model/sc_model.py)) predicts every output, cycle by cycle.

### 4.4 Ternary fixed-point kernel (`tern_conv`)

Same ports, same weight storage and same 243 × 8 parallelism as the SC kernel. Each lane selects +|w|, −|w| or 0, and a 243-input adder tree sums each filter. The result is exact after **one cycle**, with no multipliers. This is the design SC actually has to beat.

**Cycle accounting.** Both kernels spend one start cycle per patch (the SC kernel loads the LFSR seed and clears its counters). We compare compute cycles for both: **32 for SC, 1 for the ternary kernel**.

### 4.5 Ternary PE in Gemmini

Each Gemmini PE computes d = c + a × b, where a comes from the input matrix A. We replaced the product with a select: 0 if a = 0, −b if a < 0, +b otherwise. Widths, dataflow and software stay the same. The change is one line of Chisel, kept as [`src/hardware/gemmini_ternary_pe/ternary_pe.patch`](src/hardware/gemmini_ternary_pe/ternary_pe.patch). The generated mesh RTL (stock and ternary) is in [`src/hardware/gemmini_ternary_pe/`](src/hardware/gemmini_ternary_pe/).

### 4.6 Synthesis

Synopsys Design Compiler NXT, GF 12LP+ ARM 9-track SLVT library, SS corner (0.72 V, 125 °C), `compile_ultra` + `optimize_netlist -area`, 1.0 ns and 2.0 ns clocks, identical constraints for all designs, default switching activity, no place and route. For Gemmini we synthesized the 16 × 16 `Mesh` only (no SRAMs or controller). Full setup: [`results/synthesis/README.md`](results/synthesis/README.md).

---

## 5. Results

### 5.1 Correctness

| Design | Checked against | Result |
|---|---|---|
| Gemmini (stock PE) | NumPy answers | 1,000 / 1,000 on both test sets |
| SC kernel RTL | bit-exact SC model, L = 16–128 × 5 seeds | 1,000 / 1,000 in all 20 settings |
| Ternary kernel RTL | NumPy answers | 1,000 / 1,000 on both test sets |
| SC model, 5-bit LFSR, L = 32 | NumPy answers | zero error |
| Gemmini with ternary PE | NumPy answers | 1,000 / 1,000, same 5,520 cycles |

**What 1,000 / 1,000 means:** all 1,000 outputs (125 patches × 8 filters) equal the reference, bit for bit. The exact designs are checked against NumPy's A × B. The SC RTL is checked against our bit-exact SC model, because short SC streams are approximate by design; this shows the circuit implements the SC algorithm correctly. This is a correctness check, not an accuracy measurement. SC's accuracy is measured next.

Logs: [`src/hardware/gemmini_baseline/results/`](src/hardware/gemmini_baseline/results/), [`results/sc/`](results/sc/).

### 5.2 SC accuracy

NRMSE of the SC result against `C_ref` on the Birds test set, mean over 5 seeds (target in the proposal: 10%):

| LFSR | L = 16 | L = 32 | L = 64 | L = 128 |
|---|---|---|---|---|
| 5-bit | 27.1% | **0** | 0 | 0 |
| 6-bit | 44.4% | 29.9% | **0** | 0 |
| 7-bit | 56.3% | 36.2% | 20.9% | **0** |

The error is zero once L reaches the LFSR period and 21–56% below it.

Numerical error does not say whether the result is still useful for tracking, so we also built full response maps on the raw Birds recording (125 time points × 5 seeds) and checked whether the strongest response lands within 3 pixels of the exact one and comes from the same filter (same motion direction):

![Map error, peak-within-3-px rate and direction agreement vs stream length](results/sc/peak/peak_vs_L.png)

With a 5-bit LFSR and L = 16, the peak is within 3 px in only **71.8%** of frames and the direction is right in only **63.2%**. At the full period both are always correct. Example frames:

![Response maps, exact vs SC](results/sc/peak/response_maps.png)

**So the SC design worth building is the exact one: a 5-bit LFSR with L = 32, at 32 cycles per result.**

### 5.3 Hardware cost: SC vs ternary kernel

| Design | Clock | Area (µm²) | Power (mW) | Cycles / patch | Energy / patch (pJ) |
|---|---|---|---|---|---|
| SC kernel, L = 32 | 1.0 ns | 8,551 | 8.76 | 32 | 280 |
| Ternary kernel | 1.0 ns | 17,920 | 22.23 | 1 | 22 |
| SC kernel, L = 32 | 2.0 ns | 8,694 | 4.42 | 32 | 283 |
| Ternary kernel | 2.0 ns | 17,928 | 11.95 | 1 | 24 |

Both designs meet timing. Energy per patch = total power × cycles × clock period.

![SC divided by ternary kernel](results/synthesis/cost_ratio.png)

Per cycle, SC uses about half the area and 40% of the power. Per result it needs 32 cycles instead of one, so it costs about **15× the area–time and 12× the energy** (11.8–12.6× across the two clocks).

This does not depend on the switching-activity estimate: SC's **leakage alone** is 54 pJ per patch at 1.0 ns (1.68 mW × 32 ns), already more than the ternary kernel's total of 22 pJ. And SC's cost is not in the AND gates: the shared LFSR drives 1,944 comparators through a buffer tree, and every filter needs an up/down counter.

### 5.4 Ternary PE in Gemmini

| Gemmini 16 × 16 mesh | Stock, 1.0 ns | Ternary PE, 1.0 ns | Stock, 2.0 ns | Ternary PE, 2.0 ns | Ratio |
|---|---|---|---|---|---|
| Area (µm²) | 102,952 | 92,464 | 93,715 | 83,272 | 0.89–0.90 |
| Total power (mW) | 107.47 | 88.64 | 54.81 | 46.48 | 0.82–0.85 |
| Energy / patch (pJ) | 4,746 | 3,914 | 4,841 | 4,105 | 0.82–0.85 |

The ternary PE keeps all 1,000 outputs and the same 5,520 cycles, and saves 10% of the area and 15–18% of the power. The saving is real but small, because each PE still has its 20-bit accumulator, registers and multiplexers.

![Energy per patch across designs](results/synthesis/energy_per_patch.png)

Gemmini's mesh needs 44 cycles per patch (5,520 / 125) while most of its PEs sit idle, and idle PEs still leak: leakage alone is over 700 pJ per patch. The mesh excludes Gemmini's SRAMs and controller, so its full cost is higher still. For this workload, a small dedicated kernel beats a mostly idle accelerator.

---

## 6. Challenges

- **Running Gemmini on a shared cluster.** Chipyard, Gemmini and their RISC-V toolchain take hours to build, so we scripted the build as a Slurm job on Rivanna. It skips the FireSim and FireMarshal steps we do not need, resumes after a failure, and gives sbt a writable runtime directory, which compute nodes do not provide by default.
- **Getting cycle counts we can trust.** Spike is fast but its cycle numbers are not meaningful, so every run checks correctness on Spike and measures cycles on a Verilator build of the full SoC.
- **SC does not fit into a systolic PE.** A PE takes a new input every cycle, while an exact SC result needs 32. This led us to compare standalone kernels first and to bring only the multiplier-free idea back into Gemmini.
- **Making SC exact and testable.** A standard LFSR never produces the all-zero state, so its period is 2^N − 1 and no stream length is exact. We inserted the zero state so the period is exactly 2^N, and wrote a cycle-by-cycle Python model so the RTL could be checked bit for bit in every setting.
- **A fair comparison.** Same interface, same weights, same parallelism and identical synthesis constraints for both kernels, on a licensed 12 nm library at the slow corner. The Design Compiler reports are committed with PDK paths removed.
- **Real data.** The Birds recording has 16.8 million events. Our test-set builder re-cuts every patch from the raw events and checks it against the stored test set, and the response-map evaluation stops if any self-check fails.

## 7. Discussion and limitations

- **Why SC loses here.** SC's advantage is that a multiply costs one gate. With ternary inputs, a fixed-point design needs no multipliers either, so SC has little left to save, while it still pays for stream generators, counters and 32 times more cycles. Shorter streams are faster but move the motion peak.
- **Implication for SCIMITAR.** Its efficiency most likely comes from compute-in-memory, zero skipping and early termination, not from SC arithmetic itself.
- **Inside Gemmini.** Removing the multipliers saves only 10% of the mesh area, because the rest of each PE stays. Looking only at the arithmetic overestimates the saving, for SC and for the ternary PE alike.
- **Limitations.** Results are post-synthesis; dynamic power uses default switching activity (the leakage argument does not depend on it); we tested one workload with 9 × 9 × 3 filters; for Gemmini we synthesized only the mesh.

## 8. Conclusion and future work

Even in its best case, SC alone does not reduce energy: it halves the area but uses about 12× the energy per result, and shorter streams lose the motion peak. A ternary PE gives Gemmini a small, exact saving.

Future work: add zero skipping and early termination to both kernels for a matched comparison; place and route with simulated switching activity; larger filters and all 32 filters; synthesize the full Gemmini with its memories.

---

## HowTo: run the software on the hardware platform

Our hardware platform is **Gemmini**, run in cycle-accurate simulation (Spike + Verilator) through Chipyard on UVA's **Rivanna** cluster (Slurm account `hplp`). Steps 2 and 3 run our workload on Gemmini, with the stock PE and with our ternary PE; this is what the demo video shows. Steps 4–7 reproduce the kernel, accuracy and synthesis results; the kernel checks and figures also run on any Linux machine with Python and Icarus Verilog. All commands run from the repository root.

### 0. Get the code and a Python environment

```bash
git clone https://github.com/Mircea-s-classes/ai-hardware-2026-project-proposal-group-8.git
cd ai-hardware-2026-project-proposal-group-8

# Rivanna: the Slurm scripts expect Miniforge in /scratch/$USER/miniforge3
# and create a conda env "sc" (python 3.11, numpy, iverilog) on first use.
# Local alternative:
pip install numpy scipy matplotlib gdown      # plus Icarus Verilog (iverilog) for the RTL checks
```

### 1. Test set (already committed; rebuild only if needed)

The test sets in `data/testset_birds/` and `data/testset/` are committed. To rebuild the Birds test set, download the four raw `.bin` files listed in `data/testset_birds/manifest.json` into `data/raw/birds/`, then:

```bash
python src/testset/build_birds_dataset.py     # builds data/testset_birds/, validates every patch against the raw events
python src/testset/make_testset.py --source synthetic --out-dir data/testset   # synthetic test set, same shapes
```

### 2. Gemmini baseline (Rivanna)

```bash
sbatch src/hardware/gemmini_baseline/setup_chipyard.slurm      # one time: Chipyard + Gemmini + Spike (several hours)
sbatch --export=ALL,TESTSET=testset_birds src/hardware/gemmini_baseline/run_baseline.slurm
```

The job copies `conv_baseline.c` and the test-set header into Gemmini's test folder, checks correctness on Spike, measures cycles on Verilator, and saves a summary to `src/hardware/gemmini_baseline/results/verilator_<testset>_<date>.txt`. Expected lines:

```
CPU    : 1000/1000 outputs match the NumPy reference
Gemmini: 1000/1000 outputs match the NumPy reference
CYCLES cpu=2491860 gemmini_cold=5449 gemmini_warm=5520
PASS
```

### 3. Ternary PE in Gemmini (Rivanna)

```bash
REPO=$(pwd)
cd /scratch/$USER/chipyard/generators/gemmini
git apply $REPO/src/hardware/gemmini_ternary_pe/ternary_pe.patch    # one-line MacUnit change in PE.scala
cd $REPO
sbatch --export=ALL,TESTSET=testset_birds src/hardware/gemmini_baseline/run_baseline.slurm
# afterwards, restore the stock PE:
git -C /scratch/$USER/chipyard/generators/gemmini checkout src/main/scala/gemmini/PE.scala
```

Verilator rebuilds the simulator with the patched PE; expect the same `1000/1000` lines and the same cycle counts. Our run is saved as `src/hardware/gemmini_baseline/results/verilator_ternaryPE_testset_birds_20261206_1428.txt`.

### 4. SC kernel and ternary kernel (model sweep + RTL checks)

On Rivanna, both test sets and both kernels in one job:

```bash
sbatch src/hardware/sc_kernel/run_sc.slurm
```

Or locally:

```bash
python src/model/sc_model.py --testset data/testset_birds/testset.npz \
       --vec-dir data/sc_vectors/testset_birds --res-dir results/sc/testset_birds
cd data/sc_vectors/testset_birds
iverilog -g2012 -I . -o sim  ../../../src/hardware/sc_kernel/tb/tb_sc_conv.v ../../../src/hardware/sc_kernel/rtl/*.v && vvp -n sim
iverilog -g2012 -DTERN -I . -o tsim ../../../src/hardware/sc_kernel/tb/tb_sc_conv.v ../../../src/hardware/sc_kernel/rtl/*.v && vvp -n tsim
```

Expected: one `1000/1000 match model` line per (L, seed) setting and `PASS` for the SC kernel; `tern_conv : 1000/1000 match integer reference` and `PASS` for the ternary kernel. Results: `results/sc/<testset>/sc_sweep.csv` (NRMSE per setting), `rtl_*.txt`, `tern_*.txt`, and `results/sc/summary_*.txt`.

### 5. Accuracy on full response maps (Rivanna)

```bash
sbatch src/model/run_peak.slurm
```

The first run downloads the raw Birds files (~220 MB) to `/scratch/$USER/birds_raw`. Results: `results/sc/peak/peak_summary.csv`, `peak_detail.csv`, `peak_vs_L.png`, `response_maps.png`. The script stops if its self-checks fail (re-cut patches equal the test set, exact maps equal `C_ref`, SC maps equal `sc_model.py`).

### 6. Synthesis

Synthesis uses the licensed GF 12LP+ library on UVA's ECE servers, so the PDK files are not in this repository. The designs are `sc_conv` and `tern_conv` from `src/hardware/sc_kernel/rtl/` and the stock and ternary-PE `Mesh` RTL from `src/hardware/gemmini_ternary_pe/`. Tool version, library, corner and every constraint are listed in [`results/synthesis/README.md`](results/synthesis/README.md); the raw Design Compiler reports (with PDK paths replaced by `<PDK>`) are in `results/synthesis/dc_reports/`.

### 7. Figures and tables

```bash
pip install matplotlib
python src/analysis/make_report_figures.py   # report figures, results/synthesis/summary.csv, prints every table number
python src/analysis/fig_cost_charts.py       # cost charts used in the slides and this README
cd report/latex && latexmk -pdf main.tex     # rebuild the report PDF
```

See [`src/analysis/README.md`](src/analysis/README.md) for which file feeds which figure.

---

## Repository map

```
data/
  filters/                 SCIMITAR Gabor filter bank (.mat), with its license
  testset/, testset_birds/ test sets: testset.npz (A, B, C_ref) and conv_baseline_data.h for Gemmini
docs/                      proposal
presentations/             midterm, final short and long slides
report/                    final report PDF and LaTeX source
results/
  birds_inspection/        test-set validation logs and figures
  sc/                      SC sweeps, RTL logs, response-map accuracy (peak/)
  synthesis/               DC reports, summary.csv, cost charts
src/
  testset/                 build and validate the test sets
  model/                   bit-exact SC model, response-map evaluation
  hardware/
    gemmini_baseline/      Gemmini test program and Rivanna jobs
    gemmini_ternary_pe/    ternary PE patch and generated mesh RTL
    sc_kernel/             SC and ternary kernel RTL, testbench, Rivanna job
  analysis/                figure and table scripts
```

## References

1. W. Romaszkan et al., "SCIMITAR: Stochastic computing in-memory in-situ tracking architecture for event-based cameras," *IEEE TCAD*, 2024. Code and data: https://github.com/nanocad-lab/scimitar
2. H. Genc et al., "Gemmini: Enabling systematic deep-learning architecture evaluation via full-stack integration," *DAC*, 2021.
3. A. Amid et al., "Chipyard: Integrated design, simulation, and implementation framework for custom SoCs," *IEEE Micro*, 2020.
4. A. Alaghi and J. P. Hayes, "Survey of stochastic computing," *ACM TECS*, 2013.
5. G. Gallego et al., "Event-based vision: A survey," *IEEE TPAMI*, 2022.

## License

MIT, as in the course template. The Gabor filters in `data/filters/` come from SCIMITAR under its own license (`data/filters/LICENSE-scimitar`).
