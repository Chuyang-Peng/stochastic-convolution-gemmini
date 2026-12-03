"""ECE 6380 Group 8 -- SC response maps and peak-location error on Birds.

The 125-patch test set has isolated crops, so it has no "peak". Here every
Gabor filter is slid over the *whole* sensor at many time points, giving full
response maps, once exactly and once the way the SC kernel computes them, and
we ask: does SC put the peak in the same place, in the same direction?

How the SC maps are computed (bit-exact with sc_model.py and the RTL):
  With one shared LFSR, a lane with weight w contributes sign(w) * ones[|w|]
  counts, where ones[m] = number of stream cycles with r < threshold(m).
  So a truncated SC stream acts exactly like a fixed, distorted copy of the
  filter (not random noise). For each filter we precompute, per magnitude m,
      G_m(y, x) = sum over taps with |w| = m of sign(w) * frame(...)
  and then any configuration is one small matrix product:
      acc = sum_m ones[m] * G_m,      est = (acc << 5) >> l_log
  (the exact map uses ones[m] = m). Everything stays integer-exact.

Self-checks (the run stops if any fails):
  * every test-set patch re-cut from the frames equals its row of A
  * the exact map at every evaluated patch centre equals C_ref
  * the SC map at those centres equals sc_matmul() for every configuration

Metrics, per configuration (LFSR width, L, seed):
  * per-filter peak error: pixel distance between the exact and the SC
    maximum of each filter's map (tie-aware: the closest pair among tied
    maxima), only where the exact map has a positive peak
  * global peak: maximum over all 8 filters; distance and whether the
    winning filter (motion direction) is the same
  * map NRMSE over the full maps

Usage (repo root; raw .bin files from the Drive folder in manifest.json):
    python src/model/peak_eval.py --birds-dir data/raw/birds
Writes results/sc/peak/{peak_summary.csv, peak_detail.csv, *.png}.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sc_model import L_LOGS, SEEDS, WMAG, lfsr_sequence, sc_matmul  # noqa: E402

KS = 9                    # spatial filter size
R = KS // 2
RAW = {"ts": ("spikeTsU64.bin", np.uint64), "x": ("spikeXsU16.bin", np.uint16),
       "y": ("spikeYsU16.bin", np.uint16), "p": ("spikePolsI8.bin", np.int8)}


# --------------------------------------------------------------------------
# Events -> ternary frames (same rules as src/testset/make_testset.py)
# --------------------------------------------------------------------------
def load_events(birds_dir):
    ev = {}
    for k, (name, dt) in RAW.items():
        path = os.path.join(birds_dir, name)
        if not os.path.exists(path):
            sys.exit(f"missing {path} -- download the raw Birds files first")
        ev[k] = np.fromfile(path, dtype=dt)
    ev["p"] = ev["p"].astype(np.int32) * 2 - 1          # {0,1} -> {-1,+1}
    ev["H"], ev["W"] = int(ev["y"].max()), int(ev["x"].max())
    return ev


def build_frames(ev, t_end, t, dt_us):
    """(T, H, W) int8; channel c = window [t_end-(c+1)dt, t_end-c*dt), newest first."""
    frames = np.zeros((t, ev["H"], ev["W"]), dtype=np.int32)
    for c in range(t):
        hi = np.uint64(t_end) - np.uint64(c * dt_us)
        lo = hi - np.uint64(dt_us)
        a, b = np.searchsorted(ev["ts"], [lo, hi])
        np.add.at(frames[c], (ev["y"][a:b] - 1, ev["x"][a:b] - 1), ev["p"][a:b])
    return np.clip(frames, -1, 1).astype(np.int8)


# --------------------------------------------------------------------------
# Magnitude-split correlation and configuration weights
# --------------------------------------------------------------------------
def magnitude_maps(frames, kern):
    """kern (T, 9, 9) ints in [-31, 31]. Returns float32 (2**WMAG, H-8, W-8):
    G[m] = sum over taps with |w| = m of sign(w) * frame window.
    Output index (y, x) is the patch centred at frame pixel (y+4, x+4)."""
    t, H, W = frames.shape
    h, w = H - 2 * R, W - 2 * R
    G = np.zeros((1 << WMAG, h, w), dtype=np.int16)
    for c, dy, dx in zip(*np.nonzero(kern)):
        v = int(kern[c, dy, dx])
        sl = frames[c, dy:dy + h, dx:dx + w]
        if v > 0:
            G[v] += sl
        else:
            G[-v] -= sl
    return G.reshape(1 << WMAG, -1).astype(np.float32)   # exact: |values| < 2**24


def config_weights(lfsr_n, l_log, seed):
    """ones[m]: cycles in which a lane with |w| = m emits a 1 (as sc_model)."""
    r = lfsr_sequence(lfsr_n, seed, 1 << l_log)
    thr = np.arange(1 << WMAG) << (lfsr_n - WMAG)
    return (r[None, :] < thr[:, None]).sum(axis=1)


def tie_aware_dist(a, b, shape):
    """Smallest pixel distance between any max of a and any max of b."""
    ia = np.flatnonzero(a == a.max())
    ib = np.flatnonzero(b == b.max())
    ya, xa = np.unravel_index(ia, shape)
    yb, xb = np.unravel_index(ib, shape)
    if len(ia) * len(ib) > 4_000_000:           # pathological ties: subsample
        ya, xa, yb, xb = ya[:2000], xa[:2000], yb[:2000], xb[:2000]
    d2 = (ya[:, None] - yb[None, :]) ** 2 + (xa[:, None] - xb[None, :]) ** 2
    return float(np.sqrt(d2.min()))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "../.."))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--birds-dir", default=os.path.join(root, "data/raw/birds"))
    ap.add_argument("--testset", default=os.path.join(root, "data/testset_birds/testset.npz"),
                    help="supplies the filters B, dt and the time points (patch_meta)")
    ap.add_argument("--n-times", type=int, default=125,
                    help="number of distinct time points to evaluate (from patch_meta)")
    ap.add_argument("--dt-us", type=int, default=2000)
    ap.add_argument("--lfsr-n", type=int, nargs="+", default=[5, 6, 7])
    ap.add_argument("--out-dir", default=os.path.join(root, "results/sc/peak"))
    args = ap.parse_args()
    t0 = time.time()

    d = np.load(args.testset)
    A, B, C = d["A"].astype(np.int64), d["B"].astype(np.int64), d["C_ref"].astype(np.int64)
    meta = d["patch_meta"]
    K, NF = B.shape
    T = K // (KS * KS)
    kerns = B.T.reshape(NF, T, KS, KS)              # layout: t*81 + row*9 + col
    if (meta < 0).any():
        sys.exit("this test set has no patch_meta (synthetic?) -- use the Birds test set")

    ev = load_events(args.birds_dir)
    H, W = ev["H"], ev["W"]
    print(f"events {len(ev['ts']):,}, sensor {W}x{H}, filters {NF} x ({T},{KS},{KS})")

    # ---- configurations: exact first, then every SC setting --------------
    cfgs = [("exact", 0, 0, 0)]
    for n in args.lfsr_n:
        for l in L_LOGS:
            for s in SEEDS:
                cfgs.append(("sc", n, l, s % (1 << n)))
    V = np.stack([np.arange(1 << WMAG) if kind == "exact" else config_weights(n, l, s)
                  for kind, n, l, s in cfgs]).astype(np.float32)        # (ncfg, 32)
    llog = np.array([WMAG if c[0] == "exact" else c[2] for c in cfgs])   # exact: (acc<<5)>>5 = acc

    # ---- check 1: frames reproduce every test-set patch ------------------
    times = list(dict.fromkeys(int(v) for v in meta[:, 0]))             # keep order
    frame_cache = {}
    for i, (te, cy, cx) in enumerate(meta):
        if te not in frame_cache:
            frame_cache[int(te)] = build_frames(ev, int(te), T, args.dt_us)
        crop = frame_cache[int(te)][:, cy - R:cy + R + 1, cx - R:cx + R + 1]
        assert np.array_equal(crop.reshape(-1), A[i]), f"patch {i}: frame rebuild differs"
    print(f"check 1: {len(meta)}/{len(meta)} patches rebuilt from raw events")

    sc_ref = {c: sc_matmul(A, B, c[2], c[1], c[3])[0] for c in cfgs if c[0] == "sc"}

    eval_times = times[:args.n_times]
    hh, ww = H - 2 * R, W - 2 * R
    detail = []
    checked = 0
    # figure cases: SC 5-bit LFSR, L=16, seed 1 -- one success, one failure
    fig_ci = next((i for i, c in enumerate(cfgs) if c[1:] == (5, 4, 1)), None)
    fig_cand = []                     # (time, exact global max, global peak dist)

    def compute_maps(frames):
        maps = np.empty((len(cfgs), NF, hh * ww), dtype=np.float32)
        for f in range(NF):
            acc = V @ magnitude_maps(frames, kerns[f])                   # (ncfg, hh*ww)
            acc = acc.astype(np.int64)
            maps[:, f] = ((acc << WMAG) >> llog[:, None]).astype(np.float32)
        return maps

    for ti, te in enumerate(eval_times):
        maps = compute_maps(frame_cache[te])

        # ---- checks 2 + 3 at every patch centre that uses this time ------
        for i in np.flatnonzero(meta[:, 0] == te):
            _, cy, cx = meta[i]
            idx = (cy - R) * ww + (cx - R)
            assert np.array_equal(maps[0, :, idx].astype(np.int64), C[i]), \
                f"patch {i}: exact map != C_ref"
            for ci, c in enumerate(cfgs[1:], 1):
                assert np.array_equal(maps[ci, :, idx].astype(np.int64), sc_ref[c][i]), \
                    f"patch {i}: SC map != sc_model for {c}"
            checked += 1

        ex = maps[0]
        rms_ex = float(np.sqrt(np.mean(ex.astype(np.float64) ** 2)))
        g_ex = ex.reshape(-1)
        gf_ex = np.flatnonzero(g_ex == g_ex.max()) // (hh * ww)
        for ci, (kind, n, l, s) in enumerate(cfgs[1:], 1):
            sc = maps[ci]
            row = dict(time=te, lfsr_n=n, L=1 << l, seed=s,
                       map_nrmse=float(np.sqrt(np.mean((sc - ex).astype(np.float64) ** 2)) / rms_ex)
                       if rms_ex > 0 else np.nan)
            # per-filter peaks (only filters with a positive exact peak)
            dists = [tie_aware_dist(ex[f].reshape(hh, ww), sc[f].reshape(hh, ww), (hh, ww))
                     for f in range(NF) if ex[f].max() > 0]
            row["filter_peak_dist_mean"] = float(np.mean(dists)) if dists else np.nan
            row["filter_peak_exact_frac"] = float(np.mean(np.array(dists) == 0)) if dists else np.nan
            row["n_filters_scored"] = len(dists)
            # global peak over all filters: location + direction
            g_sc = sc.reshape(-1)
            gf_sc = np.flatnonzero(g_sc == g_sc.max()) // (hh * ww)
            row["global_dir_match"] = int(len(np.intersect1d(gf_ex, gf_sc)) > 0)
            row["global_peak_dist"] = tie_aware_dist(ex.max(axis=0).reshape(hh, ww),
                                                     sc.max(axis=0).reshape(hh, ww), (hh, ww))
            detail.append(row)
            if ci == fig_ci:
                fig_cand.append((te, float(ex.max()), row["global_peak_dist"]))
        if ti % 10 == 0 or ti == len(eval_times) - 1:
            print(f"  time {ti + 1}/{len(eval_times)} done ({time.time() - t0:.0f} s)")
    print(f"check 2+3: exact and SC maps match C_ref / sc_model at {checked} patch centres")

    # ---- summarise --------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "peak_detail.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(detail[0]))
        wr.writeheader()
        wr.writerows(detail)

    summary = []
    for n in args.lfsr_n:
        for l in L_LOGS:
            rows = [r for r in detail if r["lfsr_n"] == n and r["L"] == 1 << l]
            col = lambda k: np.array([r[k] for r in rows], dtype=float)
            summary.append(dict(
                lfsr_n=n, L=1 << l, n_times=len(eval_times), seeds=len(SEEDS),
                map_nrmse=np.nanmean(col("map_nrmse")),
                filter_peak_dist_mean=np.nanmean(col("filter_peak_dist_mean")),
                filter_peak_exact_frac=np.nanmean(col("filter_peak_exact_frac")),
                global_peak_dist_mean=np.mean(col("global_peak_dist")),
                global_peak_within_3px=np.mean(col("global_peak_dist") <= 3),
                global_dir_match=np.mean(col("global_dir_match"))))
    with open(os.path.join(args.out_dir, "peak_summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)

    print(f"\n{'LFSR':>4} {'L':>4} {'mapNRMSE':>9} {'filt dist':>9} {'filt =0':>8} "
          f"{'glob dist':>9} {'glob<=3px':>9} {'dir ok':>7}")
    for s in summary:
        print(f"{s['lfsr_n']:>4} {s['L']:>4} {s['map_nrmse']:>9.2%} {s['filter_peak_dist_mean']:>9.2f} "
              f"{s['filter_peak_exact_frac']:>8.1%} {s['global_peak_dist_mean']:>9.2f} "
              f"{s['global_peak_within_3px']:>9.1%} {s['global_dir_match']:>7.1%}")

    # ---- figures (optional) ----------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -- skipping figures")
        return
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for n in args.lfsr_n:
        rows = [s for s in summary if s["lfsr_n"] == n]
        Ls = [s["L"] for s in rows]
        ax[0].plot(Ls, [s["map_nrmse"] * 100 for s in rows], "o-", label=f"LFSR {n}-bit")
        ax[1].plot(Ls, [s["global_peak_within_3px"] * 100 for s in rows], "o-", label=f"LFSR {n}-bit")
        ax[2].plot(Ls, [s["global_dir_match"] * 100 for s in rows], "o-", label=f"LFSR {n}-bit")
    ax[0].axhline(10, color="gray", ls="--", lw=1)
    ax[0].text(16, 11, "proposal target 10%", color="gray", fontsize=8)
    ax[2].axhline(100 / NF, color="gray", ls="--", lw=1)
    ax[2].text(16, 100 / NF + 2, f"chance ({100 / NF:.1f}%)", color="gray", fontsize=8)
    for a, t in zip(ax, ["Response-map NRMSE (%)", "Global peak within 3 px (%)",
                         "Direction agreement (%)"]):
        a.set_xscale("log", base=2)
        a.set_xticks([1 << l for l in L_LOGS])
        a.set_xticklabels([str(1 << l) for l in L_LOGS])
        a.set_xlabel("stream length L")
        a.set_title(t)
        a.grid(alpha=0.3)
    ax[1].set_ylim(0, 105)
    ax[2].set_ylim(0, 105)
    ax[0].legend()
    fig.suptitle(f"SC vs exact on Birds: {len(eval_times)} time points x {len(SEEDS)} seeds "
                 f"(L = full LFSR period is exact)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "peak_vs_L.png"), dpi=150)
    plt.close(fig)

    # ---- response maps: one success and one failure of SC 5-bit, L = 16 --
    if fig_ci is None or not fig_cand:
        print("5-bit LFSR not in the sweep -- skipping response_maps.png")
        return
    t_rec0 = int(ev["ts"][0])
    ok = [c for c in fig_cand if c[2] == 0]
    bad = [c for c in fig_cand if c[2] > 3]
    cases = []
    if ok:
        cases.append(("peak kept", max(ok, key=lambda c: c[1])))
    if bad:
        cases.append(("peak jumps", max(bad, key=lambda c: c[2])))
    show = [(0, "exact"), (fig_ci, "SC 5-bit, L=16"),
            (next(i for i, c in enumerate(cfgs) if c[1:] == (5, 5, 1)), "SC 5-bit, L=32")]
    fig, axs = plt.subplots(len(cases), len(show), figsize=(4.6 * len(show), 4.6 * len(cases)),
                            squeeze=False, gridspec_kw=dict(hspace=0.45))
    for row_ax, (label, (te, _, dist)) in zip(axs, cases):
        mp = compute_maps(frame_cache[te])
        # max over the 8 filters = strength of the best-matching direction
        strength = [mp[ci].max(axis=0).reshape(hh, ww) for ci, _ in show]
        peaks = [np.unravel_index(np.argmax(m), (hh, ww)) for m in strength]
        dirs = [int(np.argmax(mp[ci].reshape(NF, -1).max(axis=1))) for ci, _ in show]
        # zoom to a box holding every peak, with a margin
        ys = [p[0] for p in peaks]; xs = [p[1] for p in peaks]
        m = 30
        y0, y1 = max(min(ys) - m, 0), min(max(ys) + m, hh)
        x0, x1 = max(min(xs) - m, 0), min(max(xs) + m, ww)
        vmax = float(strength[0][y0:y1, x0:x1].max())
        for a, (ci, title), mm, (py, px), d in zip(row_ax, show, strength, peaks, dirs):
            im = a.imshow(np.clip(mm[y0:y1, x0:x1], 0, None), cmap="magma", vmin=0, vmax=vmax,
                          extent=(x0 + R, x1 + R, y1 + R, y0 + R))
            a.plot(peaks[0][1] + R, peaks[0][0] + R, "o", mfc="none", mec="cyan", ms=16, mew=2)
            a.plot(px + R, py + R, "+", color="lime", ms=16, mew=2.5)
            a.set_title(f"{title}\npeak at ({px + R}, {py + R}), filter {d}", fontsize=10)
            a.set_xlabel("x (pixel)")
        row_ax[0].set_ylabel(f"{label}\nt = {(te - t_rec0) / 1e6:.3f} s\ny (pixel)")
        fig.colorbar(im, ax=list(row_ax), fraction=0.02, label="max over 8 filters")
    fig.suptitle("Gabor response (max over filters), cyan circle = exact peak, "
                 "green + = this map's peak; shared colour scale per row")
    fig.savefig(os.path.join(args.out_dir, "response_maps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures and CSVs to {args.out_dir} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
