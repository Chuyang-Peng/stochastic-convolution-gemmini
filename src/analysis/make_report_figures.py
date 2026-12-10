#!/usr/bin/env python3
"""Regenerate the figures and summary numbers used in the final report and slides.

Run from anywhere inside the repo:
    python src/analysis/make_report_figures.py

Inputs (all already in the repo):
    results/sc/testset_birds/sc_sweep.csv     SC error sweep (src/model/sc_model.py)
    results/sc/peak/peak_summary.csv          response-map accuracy (src/model/peak_eval.py)
    results/sc/peak/peak_vs_L.png             plot made by peak_eval.py
    results/sc/peak/response_maps.png         plot made by peak_eval.py
    results/synthesis/dc_reports/*            Design Compiler reports: dc_<design>_<clk>ns.*
                                              (sc_conv, tern_conv, Mesh_stock, Mesh_ternary)

Outputs:
    report/latex/fig/nrmse_vs_L.pdf           Fig. 3: NRMSE vs stream length
    report/latex/fig/cost_ratio.pdf           Fig. 6: SC / ternary ratios
    report/latex/fig/energy_per_patch.pdf     energy per patch: Gemmini mesh (stock, ternary PE)
                                              and the two kernels (only if Mesh reports exist)
    report/latex/fig/peak_vs_L.png            Fig. 4 (copied)
    report/latex/fig/response_maps.png        Fig. 5 (copied)
    results/synthesis/summary.csv             numbers behind Table IV
It also prints the numbers used in the report tables and the slide charts.
"""
import argparse
import collections
import csv
import glob
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})


# ---------------------------------------------------------------- SC error sweep
def nrmse_figure(sweep_csv, out_pdf):
    d = collections.defaultdict(list)
    with open(sweep_csv) as f:
        for r in csv.DictReader(f):
            d[(int(r["lfsr_n"]), int(r["L"]))].append(100 * float(r["nrmse"]))
    Ls = sorted({L for _, L in d})
    widths = sorted({n for n, _ in d})
    styles = {5: ("0.0", "o"), 6: ("0.45", "s"), 7: ("0.7", "^")}

    print("\nMean NRMSE (%) over seeds, " + os.path.relpath(sweep_csv, REPO))
    print("LFSR " + "".join(f"{'L=' + str(L):>9}" for L in Ls))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for n in widths:
        mean = [sum(d[(n, L)]) / len(d[(n, L)]) for L in Ls]
        lo = [min(d[(n, L)]) for L in Ls]
        hi = [max(d[(n, L)]) for L in Ls]
        print(f"{n:>4} " + "".join(f"{m:9.1f}" for m in mean))
        c, m = styles.get(n, ("0.3", "d"))
        ax.errorbar(Ls, mean, yerr=[[a - b for a, b in zip(mean, lo)], [b - a for a, b in zip(mean, hi)]],
                    color=c, marker=m, ms=4, lw=1.1, capsize=2, label=f"{n}-bit LFSR")
    ax.axhline(10, color="0.5", ls="--", lw=0.7)
    ax.text(Ls[0] * 1.05, 11.5, "target 10%", color="0.4", fontsize=7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels(Ls)
    ax.set_xlabel("stream length $L$")
    ax.set_ylabel("NRMSE (%)")
    ax.set_ylim(-3, 145)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)
    print("wrote", os.path.relpath(out_pdf, REPO))


# ---------------------------------------------------------------- DC reports
UNIT = {"W": 1e3, "mW": 1.0, "uW": 1e-3, "nW": 1e-6, "pW": 1e-9}


def _mw(value, unit):
    return float(value) * UNIT[unit]


def cycles_for(design, sc_cycles, gemmini_cycles):
    """Cycles for the whole 125-patch workload divided per patch (kernels: per patch)."""
    if design.startswith("sc"):
        return sc_cycles                      # L compute cycles per patch
    if design.startswith("Mesh"):
        return gemmini_cycles / 125.0         # measured Gemmini cycles for 125 patches
    return 1                                  # ternary kernel: one compute cycle
                                              # (both kernels also take one start cycle,
                                              #  excluded for both)


def parse_dc(report_dir, sc_cycles, gemmini_cycles):
    """Read area, slack and power for every dc_<design>_<clk>ns.* report set."""
    rows = []
    for area_file in sorted(glob.glob(os.path.join(report_dir, "dc_*_*ns.area"))):
        stem = area_file[:-len(".area")]
        m = re.match(r"dc_(.+)_([\d.]+)ns$", os.path.basename(stem))
        design, clk = m.group(1), float(m.group(2))

        area = float(re.search(r"Total cell area:\s+([\d.]+)", open(area_file).read()).group(1))
        slack = float(re.search(r"slack \((?:MET|VIOLATED)\)\s+(-?[\d.]+)", open(stem + ".timing").read()).group(1))
        # "Total  <internal> <u>  <switching> <u>  <leakage> <u>  <total> <u>"
        line = next(l for l in open(stem + ".power") if re.match(r"^Total\s+[\d.]", l))
        v = re.findall(r"([\d.e+-]+)\s+(W|mW|uW|nW|pW)", line)
        internal, switching, leakage, total = (_mw(a, b) for a, b in v)

        cycles = cycles_for(design, sc_cycles, gemmini_cycles)
        t_ns = cycles * clk
        rows.append(dict(design=design, clock_ns=clk, area_um2=area, slack_ns=slack,
                         dynamic_mW=internal + switching, leakage_mW=leakage, total_mW=total,
                         cycles_per_patch=cycles, time_per_patch_ns=t_ns,
                         energy_per_patch_pJ=total * t_ns, leakage_energy_pJ=leakage * t_ns))
    return rows


def cost_figure(rows, out_pdf):
    by = {(r["design"], r["clock_ns"]): r for r in rows}
    clocks = sorted({r["clock_ns"] for r in rows})
    labels = ["Area", "Total power", "Area $\\times$ time", "Energy / patch"]
    ratios = {}
    for c in clocks:
        s, t = by[("sc_conv", c)], by[("tern_conv", c)]
        ratios[c] = [s["area_um2"] / t["area_um2"],
                     s["total_mW"] / t["total_mW"],
                     (s["area_um2"] * s["time_per_patch_ns"]) / (t["area_um2"] * t["time_per_patch_ns"]),
                     s["energy_per_patch_pJ"] / t["energy_per_patch_pJ"]]
    print("\nSC / ternary ratios")
    print("clock   area  power  area*time  energy")
    for c in clocks:
        print(f"{c:4.1f}ns " + "".join(f"{x:7.2f}" for x in ratios[c]))

    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    y = list(range(len(labels)))
    off = 0.38 / max(len(clocks) - 1, 1) if len(clocks) > 1 else 0
    shades = ["0.15", "0.65", "0.4", "0.8"]
    for i, c in enumerate(clocks):
        yy = [k - 0.19 + i * off for k in y]
        ax.barh(yy, ratios[c], 0.36, color=shades[i], label=f"{c:g} ns clock")
        for yk, v in zip(yy, ratios[c]):
            ax.text(v * 1.1, yk, f"{v:.3g}$\\times$", va="center", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 50)
    ax.axvline(1, color="0.3", lw=0.7)
    ticks = [0.3, 1, 3, 10, 30]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("SC / ternary kernel (log scale)")
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(clocks))
    ax.grid(axis="x", alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)
    print("wrote", os.path.relpath(out_pdf, REPO))


def mesh_comparison(rows, out_pdf):
    """Stock vs ternary-PE Gemmini mesh, and energy per patch across all four designs."""
    by = {(r["design"], r["clock_ns"]): r for r in rows}
    clocks = sorted({c for d, c in by if d == "Mesh_stock" and ("Mesh_ternary", c) in by})
    if not clocks:
        print("\nNo Mesh_stock / Mesh_ternary reports yet: skipping the Gemmini mesh comparison")
        return
    print("\nGemmini mesh, ternary PE relative to stock")
    print("clock    area   dynamic  leakage   total   energy/patch")
    for c in clocks:
        a, b = by[("Mesh_stock", c)], by[("Mesh_ternary", c)]
        print(f"{c:4.1f}ns " + "".join(f"{b[k] / a[k]:9.3f}" for k in
              ("area_um2", "dynamic_mW", "leakage_mW", "total_mW", "energy_per_patch_pJ")))

    c = clocks[0]
    names = [("Mesh_stock", "Gemmini mesh, stock"), ("Mesh_ternary", "Gemmini mesh, ternary PE"),
             ("tern_conv", "Ternary kernel"), ("sc_conv", "SC kernel, $L$=32")]
    names = [(d, l) for d, l in names if (d, c) in by]
    vals = [by[(d, c)]["energy_per_patch_pJ"] for d, _ in names]
    print(f"\nEnergy per patch at {c:g} ns (pJ): " + ", ".join(f"{l}: {v:.0f}" for (_, l), v in zip(names, vals)))

    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    y = list(range(len(names)))
    ax.barh(y, vals, 0.55, color=["0.15", "0.4", "0.65", "0.85"][:len(names)])
    for yy, v in zip(y, vals):
        ax.text(v * 1.12, yy, f"{v:.0f} pJ", va="center", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlim(min(vals) / 2, max(vals) * 8)
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l in names])
    ax.invert_yaxis()
    ax.set_xlabel(f"energy per patch (pJ, log scale), {c:g} ns clock")
    ax.grid(axis="x", alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)
    print("wrote", os.path.relpath(out_pdf, REPO))


def write_summary(rows, out_csv):
    keys = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("\nSynthesis summary (Table IV)")
    print(f"{'design':<10}{'clk':>6}{'area':>10}{'slack':>8}{'dyn':>8}{'leak':>7}{'total':>8}{'t/patch':>9}{'E/patch':>9}{'leakE':>8}")
    for r in rows:
        print(f"{r['design']:<10}{r['clock_ns']:>6.1f}{r['area_um2']:>10.0f}{r['slack_ns']:>8.3f}{r['dynamic_mW']:>8.2f}"
              f"{r['leakage_mW']:>7.2f}{r['total_mW']:>8.2f}{r['time_per_patch_ns']:>9.1f}{r['energy_per_patch_pJ']:>9.0f}"
              f"{r['leakage_energy_pJ']:>8.0f}")
    print("wrote", os.path.relpath(out_csv, REPO))


# ---------------------------------------------------------------- peak table
def print_peak_table(peak_csv):
    print("\nResponse-map accuracy (Table III), " + os.path.relpath(peak_csv, REPO))
    print(f"{'N':>2}{'L':>5}{'map NRMSE':>11}{'peak<=3px':>11}{'direction':>11}")
    with open(peak_csv) as f:
        for r in csv.DictReader(f):
            print(f"{r['lfsr_n']:>2}{r['L']:>5}{100 * float(r['map_nrmse']):>10.1f}%"
                  f"{100 * float(r['global_peak_within_3px']):>10.1f}%{100 * float(r['global_dir_match']):>10.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "report", "latex", "fig"))
    ap.add_argument("--testset", default="testset_birds", help="which sc_sweep.csv to plot")
    ap.add_argument("--sc-L", type=int, default=32, help="SC stream length used in synthesis (= SC compute cycles per patch)")
    ap.add_argument("--gemmini-cycles", type=int, default=5520,
                    help="measured Gemmini cycles for all 125 patches (warm), same for stock and ternary PE")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    nrmse_figure(os.path.join(REPO, "results", "sc", args.testset, "sc_sweep.csv"),
                 os.path.join(args.out_dir, "nrmse_vs_L.pdf"))

    rows = parse_dc(os.path.join(REPO, "results", "synthesis", "dc_reports"), args.sc_L, args.gemmini_cycles)
    write_summary(rows, os.path.join(REPO, "results", "synthesis", "summary.csv"))
    cost_figure(rows, os.path.join(args.out_dir, "cost_ratio.pdf"))
    mesh_comparison(rows, os.path.join(args.out_dir, "energy_per_patch.pdf"))

    print_peak_table(os.path.join(REPO, "results", "sc", "peak", "peak_summary.csv"))
    for name in ("peak_vs_L.png", "response_maps.png"):
        src = os.path.join(REPO, "results", "sc", "peak", name)
        shutil.copy2(src, os.path.join(args.out_dir, name))
        print("copied", os.path.relpath(src, REPO), "->", os.path.relpath(os.path.join(args.out_dir, name), REPO))


if __name__ == "__main__":
    main()
