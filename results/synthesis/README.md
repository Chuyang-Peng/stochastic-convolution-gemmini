# Synthesis: SC kernel vs. fixed-point ternary kernel

Raw Design Compiler reports are in `dc_reports/` (area, timing, power, QoR,
constraint violations; one set per design and clock). The only edit is that
absolute PDK paths are replaced by `<PDK>`.

## Setup

| | |
|---|---|
| Tool | Synopsys Design Compiler NXT, Y-2026.03-SP2, `compile_ultra; optimize_netlist -area` |
| Library | GF 12LP+, ARM sc9mcpp84 base SLVT (9-track) |
| Corner | SS: `sspg_sigcmax`, 0.72 V, 125 C |
| Designs | `sc_conv` and `tern_conv` from `src/hardware/sc_kernel/rtl/`, default parameters (K = 243 inputs, NF = 8 filters, 5-bit weight magnitude, 5-bit LFSR) |
| Clock | 1.0 ns and 2.0 ns |
| Constraints (same for both) | clock uncertainty 0.05 setup / 0.03 hold; inputs driven by `BUF_X1N`, 0.06 ns transition; max transition 0.1 ns; input delay 0.05 ns; output delay 0.01 ns, load 0.03 pF; max fanout 8 |
| Power | DC `report_power` with default switching activity (no SAIF) |
| Scope | post-synthesis only, no place and route |

Both designs have the same ports, the same parallelism (243 x 8 lanes) and the
same weight storage, so they are compared one to one. Cycles per patch are
compute cycles: SC needs L = 32 (exact with a 5-bit LFSR), the fixed-point
kernel needs 1. Both kernels also spend one start cycle per patch (load the
seed, clear the counters), which is excluded for both.

## Results

| Design | Clock (ns) | Area (um^2) | Setup slack (ns) | Dynamic (mW) | Leakage (mW) | Total power (mW) | Time per patch (ns) | Energy per patch (pJ) |
|---|---|---|---|---|---|---|---|---|
| SC `sc_conv` | 1.0 | 8,551 | 0.000 | 7.08 | 1.68 | 8.76 | 32 | 280 |
| Fixed `tern_conv` | 1.0 | 17,920 | 0.000 | 19.81 | 2.42 | 22.23 | 1 | 22 |
| SC `sc_conv` | 2.0 | 8,694 | 0.603 | 3.06 | 1.36 | 4.42 | 64 | 283 |
| Fixed `tern_conv` | 2.0 | 17,928 | 0.814 | 9.66 | 2.29 | 11.95 | 2 | 24 |

Energy per patch = total power x time per patch; one patch is 8 dot products
(one per filter).

### SC relative to fixed point

| | 1.0 ns | 2.0 ns |
|---|---|---|
| Area | 0.48x | 0.48x |
| Power | 0.39x | 0.37x |
| Area x time per patch | 15.3x | 15.5x |
| Energy per patch | 12.6x | 11.8x |

SC is about half the area and draws about 40% of the power, but every result
takes 32 cycles instead of one, so per result it costs about 15x more
area-time and about 12x more energy. The ratios hardly move between the
two clocks.

The energy conclusion does not depend on the switching-activity assumption:
SC leakage alone is 54 pJ per patch at 1.0 ns (1.68 mW x 32 ns) and 87 pJ at
2.0 ns, already more than the fixed-point kernel's total energy (22-24 pJ).

## Notes on the reports

* Critical paths: SC from the shared LFSR (`u_lfsr/r_reg`) through the
  comparators and popcount into an accumulator; fixed point from an input
  (`x_flat`) through the 243-input adder tree into the result register.
* The LFSR drives all 1,944 comparators, so DC inserts a buffer tree; that
  cost is part of SC and is included in the area.
* `*-dc_all_viol.rpt` lists only rounding-level items (slack shown as 0.00
  with "increase significant digits"): a few max-transition nets in SC and one
  hold check on `busy_reg` in the fixed-point kernel. Hold is normally fixed
  after clock-tree synthesis, which is out of scope here.
* Results are post-synthesis. Place and route would add wiring and clock-tree
  overhead; SC's high-fanout LFSR net may grow more than the adder tree.
