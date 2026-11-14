#!/usr/bin/env python3
"""
Build the shared convolution test set (the "exam") and its NumPy reference
answers (the "answer key") for the Gemmini baseline and, later, the SC kernel.

Workload (matches proposal Sec. 5, "small filter + three time bins"):
  * Filters: SCIMITAR Gabor bank (data/filters, copied from
    nanocad-lab/scimitar pipeline/examples/Filters), 9x9 spatial,
    first scale -> 8 orientations, middle 3 of the 7 time channels.
  * Coefficients: scaled so max |w| = 31, rounded to signed 6-bit ints.
  * Inputs: 9x9x3 event patches, ternary (-1/0/+1).
  * Mapped to a matrix multiply (im2col):  C[M,N] = A[M,K] @ B[K,N]
      A: M patches x K=9*9*3=243   (int8, values -1/0/+1)
      B: K x N=8 filters           (int8, values in [-31, 31])
      C: M x N                     (int32 reference = the answer key)
    With the defaults M=125, N=8 this gives exactly 1,000 dot products.

Input data:
  --source synthetic : random sparse ternary patches (no download needed)
  --source birds     : real patches cut from the SCIMITAR Birds dataset
                       (pass --birds-dir pointing at the folder with
                        spikeTsU64.bin, spikeXsU16.bin, spikeYsU16.bin,
                        spikePolsI8.bin)

Outputs (in --out-dir):
  testset.npz            A, B, C_ref (int), C_float, filter/patch metadata
  conv_baseline_data.h   the same arrays as C, for the Gemmini test program
"""
import argparse
import os
import sys

import numpy as np
from scipy.io import loadmat

KH = KW = 9          # spatial filter size of the SCIMITAR bank


# Filters
def load_filters(filter_dir, scale_idx, n_orient, t_channels):
    """Return float filters shaped (N, T, 9, 9), flipped as in SCIMITAR."""
    filts = []
    for j in range(n_orient):
        path = os.path.join(filter_dir, f"filter_{scale_idx}_{j + 1}.mat")
        gf = loadmat(path)["tmp997"]                 # (9, 9, 7)
        gf = np.moveaxis(gf, 2, 0)                   # (7, 9, 9)
        filts.append(gf[t_channels])
    f = np.stack(filts).astype(np.float64)           # (N, T, 9, 9)
    # SCIMITAR flips H and W so that torch's conv2d (a correlation) performs
    # a true convolution. We keep the same orientation.
    return f[:, :, ::-1, ::-1].copy()


def quantize(f, qmax=31):
    """Scale so max |w| == qmax, round to integers. Returns (int, float, s)."""
    s = qmax / np.max(np.abs(f))
    f_scaled = f * s
    return np.rint(f_scaled).astype(np.int32), f_scaled, s


# Patches
def synthetic_patches(m, t, density, rng):
    """Sparse ternary patches; every patch is guaranteed to be nonempty."""
    p = np.zeros((m, t, KH, KW), dtype=np.int32)
    for i in range(m):
        while True:
            mask = rng.random((t, KH, KW)) < density
            if mask.any():
                break
        sign = rng.choice([-1, 1], size=(t, KH, KW))
        p[i] = mask * sign
    return p, np.full((m, 3), -1, dtype=np.int64)


def birds_patches(birds_dir, m, t, dt_us, min_events, rng):
    """Cut nonempty 9x9xT ternary patches from the Birds event stream.

    Frames are built exactly like SCIMITAR's gabor_visualizer.py:
    events in each dt window are summed per pixel and clamped to [-1, 1].
    Channel c holds the frame c windows *before* the newest one (SCIMITAR's
    frame buffer stores the newest frame first).
    """
    ts = np.fromfile(os.path.join(birds_dir, "spikeTsU64.bin"), dtype=np.uint64)
    xs = np.fromfile(os.path.join(birds_dir, "spikeXsU16.bin"), dtype=np.uint16)
    ys = np.fromfile(os.path.join(birds_dir, "spikeYsU16.bin"), dtype=np.uint16)
    pol = np.fromfile(os.path.join(birds_dir, "spikePolsI8.bin"), dtype=np.int8)
    pol = pol.astype(np.int32) * 2 - 1               # {0,1} -> {-1,+1}
    H, W = int(ys.max()), int(xs.max())
    r = KH // 2

    patches, meta = [], []
    tries = 0
    while len(patches) < m:
        tries += 1
        if tries > 100 * m:
            sys.exit("Could not find enough nonempty patches; "
                     "lower --min-events or raise --dt-us.")
        # pick a random time; build T frames ending there
        t_end = ts[rng.integers(len(ts) // 10, len(ts))]
        frames = np.zeros((t, H, W), dtype=np.int32)
        for c in range(t):
            hi = t_end - np.uint64(c * dt_us)
            lo = hi - np.uint64(dt_us)
            a, b = np.searchsorted(ts, [lo, hi])
            np.add.at(frames[c], (ys[a:b] - 1, xs[a:b] - 1), pol[a:b])
        frames = np.clip(frames, -1, 1)
        # centre the patch on a pixel that had an event in the newest frame
        yy, xx = np.nonzero(frames[0][r:H - r, r:W - r])
        if len(yy) == 0:
            continue
        k = rng.integers(len(yy))
        cy, cx = yy[k] + r, xx[k] + r
        patch = frames[:, cy - r:cy + r + 1, cx - r:cx + r + 1]
        if np.count_nonzero(patch) < min_events:
            continue
        patches.append(patch)
        meta.append((int(t_end), int(cy), int(cx)))
    return np.stack(patches), np.array(meta, dtype=np.int64)


# Self-check: the im2col matmul must equal a direct sliding-window conv
def check_im2col(filters_int, rng):
    t = filters_int.shape[1]
    frame = rng.integers(-1, 2, size=(t, 20, 20))
    y, x = 10, 7
    win = frame[:, y - 4:y + 5, x - 4:x + 5]
    direct = np.array([np.sum(win * f) for f in filters_int])   # correlation
    via_mm = win.reshape(1, -1) @ filters_int.reshape(len(filters_int), -1).T
    assert np.array_equal(direct, via_mm[0]), "im2col ordering is wrong"


# C header export
def c_array(name, ctype, arr, attr):
    rows = []
    for row in arr:
        rows.append("  {" + ", ".join(str(int(v)) for v in row) + "}")
    dims = "".join(f"[{d}]" for d in arr.shape)
    return f"static {ctype} {name}{dims} {attr} = {{\n" + ",\n".join(rows) + "\n};\n"


def write_header(path, A, B, C, info):
    M, K = A.shape
    N = B.shape[1]
    with open(path, "w", newline="\n") as fh:
        fh.write("// Auto-generated by make_testset.py -- do not edit by hand.\n")
        for line in info:
            fh.write(f"// {line}\n")
        fh.write("#ifndef CONV_BASELINE_DATA_H\n#define CONV_BASELINE_DATA_H\n\n")
        fh.write(f"#define CONV_M {M}   // patches (output pixels)\n")
        fh.write(f"#define CONV_K {K}   // 9*9*T inputs per patch\n")
        fh.write(f"#define CONV_N {N}   // filters\n\n")
        fh.write(c_array("conv_A", "elem_t", A, "row_align(1)") + "\n")
        fh.write(c_array("conv_B", "elem_t", B, "row_align(1)") + "\n")
        fh.write(c_array("conv_C_ref", "acc_t", C, "row_align_acc(1)") + "\n")
        fh.write("#endif\n")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter-dir", default=os.path.join(repo, "data", "filters"))
    ap.add_argument("--source", choices=["synthetic", "birds"], default="synthetic")
    ap.add_argument("--birds-dir", default="birds")
    ap.add_argument("--patches", type=int, default=125, help="M")
    ap.add_argument("--filters", type=int, default=8, help="N (orientations, 1-8)")
    ap.add_argument("--scale-idx", type=int, default=1, help="filter scale 1-4")
    ap.add_argument("--time-channels", type=int, nargs="+", default=[2, 3, 4],
                    help="which of the 7 SCIMITAR time channels to keep")
    ap.add_argument("--density", type=float, default=0.10,
                    help="synthetic: probability a pixel has an event")
    ap.add_argument("--dt-us", type=int, default=2000,
                    help="birds: time-bin length (SCIMITAR uses 2 ms)")
    ap.add_argument("--min-events", type=int, default=3,
                    help="birds: minimum nonzero pixels per patch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(repo, "data", "testset"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    T = len(args.time_channels)

    # 1) filters -> B
    f_float = load_filters(args.filter_dir, args.scale_idx, args.filters,
                           args.time_channels)
    f_int, f_scaled, s = quantize(f_float)
    check_im2col(f_int, rng)
    B = f_int.reshape(args.filters, -1).T                    # (K, N)

    # 2) patches -> A
    if args.source == "synthetic":
        P, meta = synthetic_patches(args.patches, T, args.density, rng)
    else:
        P, meta = birds_patches(args.birds_dir, args.patches, T,
                                args.dt_us, args.min_events, rng)
    A = P.reshape(args.patches, -1)                          # (M, K)

    # 3) the answer key
    C_ref = A.astype(np.int64) @ B.astype(np.int64)          # exact integers
    C_float = A @ f_scaled.reshape(args.filters, -1).T       # unrounded weights

    # sanity: everything fits the Gemmini containers
    assert np.abs(A).max() <= 1 and np.abs(B).max() <= 31
    assert np.abs(C_ref).max() < 2**31
    C_ref = C_ref.astype(np.int32)

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(os.path.join(args.out_dir, "testset.npz"),
             A=A.astype(np.int8), B=B.astype(np.int8), C_ref=C_ref,
             C_float=C_float, filter_scale=s,
             time_channels=np.array(args.time_channels),
             patch_meta=meta, source=args.source, seed=args.seed)

    info = [
        f"source={args.source} seed={args.seed} scale_idx={args.scale_idx} "
        f"time_channels={args.time_channels}",
        f"weights: max|w|=31 after scaling by {s:.6f}, rounded",
        f"A {A.shape} int8 in {{-1,0,1}}; B {B.shape} int8; C_ref int32",
        "K index = c*81 + h*9 + w  (time channel, row, column)",
    ]
    write_header(os.path.join(args.out_dir, "conv_baseline_data.h"),
                 A, B, C_ref, info)

    quant_rmse = np.sqrt(np.mean((C_ref - C_float) ** 2))
    rms_ref = np.sqrt(np.mean(C_float ** 2))
    print(f"source        : {args.source}")
    print(f"A (patches)   : {A.shape}, nonzero fraction {np.count_nonzero(A)/A.size:.3f}")
    print(f"B (filters)   : {B.shape}, range [{B.min()}, {B.max()}]")
    print(f"C_ref         : {C_ref.shape} = {C_ref.size} dot products, "
          f"range [{C_ref.min()}, {C_ref.max()}]")
    print(f"weight rounding error: NRMSE {quant_rmse / rms_ref:.4%} "
          f"(int ref vs. unrounded weights)")
    print(f"wrote {os.path.join(args.out_dir, 'testset.npz')} and conv_baseline_data.h")


if __name__ == "__main__":
    main()