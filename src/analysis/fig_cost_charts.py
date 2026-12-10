"""Slide and README cost charts (GF12 synthesis, 1.0 ns clock).

    python src/analysis/fig_cost_charts.py
writes results/synthesis/cost_ratio.png (SC / ternary ratios) and
results/synthesis/energy_per_patch.png (all four designs). The numbers are the
1.0 ns values in results/synthesis/summary.csv and the Gemmini mesh DC runs.
Cycles per patch are compute cycles: SC L = 32, ternary 1, Gemmini 5,520 / 125;
the start cycle that both kernels share is excluded for both.
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SC_AREA, TN_AREA = 8551, 17920          # um^2
SC_PWR, TN_PWR = 8.76, 22.23            # mW, 1.0 ns
MESH_STOCK, MESH_TERN = 107.47, 88.64   # mW, 1.0 ns, 16x16 mesh
GEMMINI_CYC = 5520 / 125                # cycles per patch
OR, GR, DK = "#F4711D", "#8C8C8C", "#333333"

p = argparse.ArgumentParser()
p.add_argument("--sc-cycles", type=int, default=32)
p.add_argument("--tern-cycles", type=int, default=1)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p.add_argument("--outdir", default=os.path.join(REPO, "results", "synthesis"))
a = p.parse_args()
os.makedirs(a.outdir, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 15})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.minorticks_off()


# ---- slide 24: SC / ternary ratios -------------------------------------
sc_e, tn_e = SC_PWR * a.sc_cycles, TN_PWR * a.tern_cycles
rows = [
    ("Area", SC_AREA / TN_AREA, f"{SC_AREA/1e3:.1f}k vs {TN_AREA/1e3:.1f}k µm²"),
    ("Power", SC_PWR / TN_PWR, f"{SC_PWR:.1f} vs {TN_PWR:.1f} mW"),
    ("Area × time", SC_AREA * a.sc_cycles / (TN_AREA * a.tern_cycles),
     f"{a.sc_cycles} vs {a.tern_cycles} cycles"),
    ("Energy\nper patch", sc_e / tn_e, f"{sc_e:.0f} vs {tn_e:.0f} pJ"),
]
fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=250)
n = len(rows)
for i, (name, r, detail) in enumerate(rows):
    y = n - 1 - i
    good = r < 1
    ax.barh(y, (1 - r) if good else (r - 1), left=r if good else 1,
            height=0.55, color=GR if good else OR)
    val = f"{r:.2f}×" if good else f"{r:.1f}×"
    x = 1.12 if good else r * 1.1
    ax.text(x, y + 0.09, val, ha="left", va="bottom", fontweight="bold")
    ax.text(x, y - 0.09, detail, ha="left", va="top", fontsize=12, color=DK)
ax.set_xscale("log")
ax.set_xlim(0.12, 300)
ax.axvline(1, color="black", lw=1.2)
ax.set_yticks(range(n))
ax.set_yticklabels([r[0] for r in rows][::-1], fontweight="bold")
ax.set_xticks([0.3, 1, 3, 10, 30, 100])
ax.set_xticklabels(["0.3×", "1×", "3×", "10×", "30×", "100×"])
ax.set_xlabel("SC ÷ ternary kernel (log scale)")
ax.text(0.97, n - 0.25, "← SC better", ha="right", color=GR, fontweight="bold", fontsize=13)
ax.text(1.05, n - 0.25, "ternary better →", ha="left", color=OR, fontsize=13,
        fontweight="bold")
ax.set_ylim(-0.6, n - 0.05)
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(a.outdir, "cost_ratio.png"), facecolor="white")
plt.close(fig)

# ---- slide 26: energy per patch, all designs ---------------------------
bars = [
    ("Gemmini mesh\n(stock PE)", MESH_STOCK * GEMMINI_CYC, DK),
    ("Gemmini mesh\n(ternary PE)", MESH_TERN * GEMMINI_CYC, DK),
    ("SC kernel\n(L = 32)", sc_e, OR),
    ("Ternary\nkernel", tn_e, GR),
]
fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=250)
n = len(bars)
for i, (name, e, c) in enumerate(bars):
    y = n - 1 - i
    ax.barh(y, e, height=0.55, color=c)
    ax.text(e * 1.12, y, f"{e:,.0f} pJ", ha="left", va="center",
            fontweight="bold")
ax.set_xscale("log")
ax.set_xlim(10, 30000)
ax.set_yticks(range(n))
ax.set_yticklabels([b[0] for b in bars][::-1], fontweight="bold")
ax.set_xticks([10, 100, 1000, 10000])
ax.set_xticklabels(["10", "100", "1,000", "10,000"])
ax.set_xlabel("Energy per patch, pJ (log scale, GF12, 1.0 ns)")
ax.set_ylim(-0.6, n - 0.4)
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(a.outdir, "energy_per_patch.png"), facecolor="white")
plt.close(fig)
print("ratios", [round(r[1], 3) for r in rows],
      "energy", [round(b[1], 1) for b in bars])
