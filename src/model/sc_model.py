"""ECE 6380 Group 8 -- bit-accurate stochastic-computing (SC) model.

Computes the same 1,000 dot products as the Gemmini baseline,
    C[M][N] = A[M][K] @ B[K][N]   (A ternary in {-1,0,+1}, B in [-31, 31]),
the way the SC kernel RTL (rtl/sc_dot.v) does, cycle by cycle:

  * every weight is stored sign-magnitude: sign bit + WMAG-bit magnitude
  * one LFSR (LFSR_N bits, all-zero state inserted, so the period is exactly
    2**LFSR_N) is shared by every lane; each cycle it gives a number r
  * lane k emits a 1 when x_k != 0 and r < (|w_k| << (LFSR_N - WMAG))
    -- that comparator is the stochastic number generator (SNG), and gating
    it with the ternary input is the SC "multiply"
  * the 1 counts +1 or -1 (sign = sign(x) XOR sign(w)) into a binary
    up/down accumulator -- counter-based addition, no OR, so addition is exact
  * after L = 2**l_log cycles the count is rescaled:  est = (acc << WMAG) >> l_log
    (arithmetic shift, i.e. floor -- the RTL does the same)

Over one full LFSR period every r appears exactly once, so the result is
exact whenever L is a multiple of 2**LFSR_N.  Shorter streams see only part
of the sequence; which part depends on the seed (the LFSR start state).
That truncation is the only error source.

Usage:
    python src/model/sc_model.py              # reads data/testset/testset.npz
    python src/model/sc_model.py --synthetic  # stand-in data, same shapes
Writes results/sc/sc_sweep.csv and the RTL test vectors in data/sc_vectors/
(both relative to the repo root).
"""
import argparse
import csv
import os

import numpy as np

WMAG = 5                         # weight magnitude bits: weights in [-31, 31]
TAPS = {4: 0b1100, 5: 0b10100, 6: 0b110000, 7: 0b1100000, 8: 0b10111000}
SEEDS = [1, 7, 13, 19, 26]       # LFSR start states (any state is legal)
L_LOGS = [4, 5, 6, 7]            # stream lengths 16, 32, 64, 128


# --------------------------------------------------------------------------
# LFSR -- must match rtl/sc_lfsr.v exactly
# --------------------------------------------------------------------------
def lfsr_sequence(n, seed, steps):
    """States r_0 .. r_{steps-1}; r_0 = seed. Fibonacci LFSR, shift left,
    new bit enters at bit 0, all-zero state inserted (de Bruijn)."""
    mask, low, full = TAPS[n], (1 << (n - 1)) - 1, (1 << n) - 1
    s, out = seed & full, []
    for _ in range(steps):
        out.append(s)
        fb = (bin(s & mask).count("1") & 1) ^ (1 if (s & low) == 0 else 0)
        s = ((s << 1) & full) | fb
    return np.array(out, dtype=np.int64)


# --------------------------------------------------------------------------
# SC dot products
# --------------------------------------------------------------------------
def sc_matmul(A, B, l_log, lfsr_n, seed):
    """Bit-exact model of the RTL. Returns (est, acc), both int64 [M][N]."""
    assert lfsr_n >= WMAG
    L = 1 << l_log
    r = lfsr_sequence(lfsr_n, seed, L)
    thr = np.arange(1 << WMAG) << (lfsr_n - WMAG)        # threshold per |w|
    # ones[m] = number of cycles in which a lane with |w| = m emits a 1
    ones = (r[None, :] < thr[:, None]).sum(axis=1)
    # every lane sees the same r, so lane (k, f) contributes
    #   sign(x_k) * sign(w_kf) * ones[|w_kf|]   when x_k != 0
    Bsc = np.sign(B) * ones[np.abs(B)]
    acc = A.astype(np.int64) @ Bsc.astype(np.int64)
    est = (acc << WMAG) >> l_log                         # floor, like >>> in RTL
    return est, acc


def nrmse(est, ref):
    return float(np.sqrt(np.mean((est - ref) ** 2)) / np.sqrt(np.mean(ref.astype(float) ** 2)))


# --------------------------------------------------------------------------
# Test set
# --------------------------------------------------------------------------
def load_testset(path):
    d = np.load(path)
    keys = list(d.keys())
    pick = lambda *names: next(d[n] for n in names if n in d)
    try:
        A = pick("A", "patches", "a")
        B = pick("B", "filters", "b", "W")
        C = pick("C_ref", "C", "ref", "c")
    except StopIteration:
        raise SystemExit(f"{path}: expected arrays A, B, C_ref; found {keys}")
    return A.astype(np.int64), B.astype(np.int64), C.astype(np.int64)


def synthetic_testset(seed=0, m=125, k=243, n=8):
    """Stand-in with the same shapes / ranges as make_testset.py output."""
    rng = np.random.default_rng(seed)
    A = np.where(rng.random((m, k)) < 0.103, rng.choice([-1, 1], (m, k)), 0)
    B = np.clip(np.round(rng.normal(0, 9, (k, n))), -31, 31).astype(np.int64)
    return A, B, A @ B


# --------------------------------------------------------------------------
# RTL vectors (read by src/hardware/sc_kernel/tb/tb_sc_conv.v with $readmemh)
# --------------------------------------------------------------------------
def write_vectors(out_dir, A, B, C, lfsr_n, configs):
    os.makedirs(out_dir, exist_ok=True)
    M, K = A.shape
    N = B.shape[1]
    with open(os.path.join(out_dir, "x.hex"), "w") as f:       # 2-bit two's compl.
        for v in A.reshape(-1):
            f.write(f"{int(v) & 3:x}\n")
    with open(os.path.join(out_dir, "w.hex"), "w") as f:       # {sign, |w|}, [f][k]
        for v in B.T.reshape(-1):
            f.write(f"{(int(v < 0) << WMAG) | abs(int(v)):02x}\n")
    with open(os.path.join(out_dir, "cfg.hex"), "w") as f:     # {l_log[3:0], seed[7:0]}
        for l_log, seed in configs:
            f.write(f"{(l_log << 8) | seed:03x}\n")
    with open(os.path.join(out_dir, "exp.hex"), "w") as f:     # est, 32-bit, [cfg][m][f]
        for l_log, seed in configs:
            est, _ = sc_matmul(A, B, l_log, lfsr_n, seed)
            for v in est.reshape(-1):
                f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")
    with open(os.path.join(out_dir, "ref.hex"), "w") as f:     # exact C_ref, [m][f]
        for v in C.reshape(-1):
            f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")
    with open(os.path.join(out_dir, "params.vh"), "w") as f:
        f.write(f"`define TB_M {M}\n`define TB_K {K}\n`define TB_N {N}\n"
                f"`define TB_LFSR_N {lfsr_n}\n`define TB_NCFG {len(configs)}\n")


def main():
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=os.path.join(root, "data/testset/testset.npz"))
    ap.add_argument("--synthetic", action="store_true", help="use stand-in data")
    ap.add_argument("--lfsr-n", type=int, nargs="+", default=[5, 6, 7],
                    help="LFSR widths to sweep (first one is used for RTL vectors)")
    ap.add_argument("--vec-dir", default=os.path.join(root, "data/sc_vectors"))
    ap.add_argument("--res-dir", default=os.path.join(root, "results/sc"))
    args = ap.parse_args()

    if args.synthetic:
        A, B, C = synthetic_testset()
        src = "synthetic stand-in"
    else:
        A, B, C = load_testset(args.testset)
        src = args.testset
    assert np.array_equal(A @ B, C), "C_ref != A @ B -- wrong test set?"
    assert np.abs(B).max() < (1 << WMAG) and set(np.unique(A)) <= {-1, 0, 1}
    print(f"test set : {src}, A {A.shape}, B {B.shape}, {C.size} dot products")

    rows = []
    print(f"\n{'LFSR':>4} {'L':>4} {'NRMSE mean':>11} {'NRMSE min':>10} "
          f"{'NRMSE max':>10} {'max|err|':>9} {'exact':>6}")
    for n in args.lfsr_n:
        for l_log in L_LOGS:
            errs, maxerr = [], 0
            for s in SEEDS:
                est, _ = sc_matmul(A, B, l_log, n, s % (1 << n))
                e = nrmse(est, C)
                errs.append(e)
                maxerr = max(maxerr, int(np.abs(est - C).max()))
                rows.append(dict(lfsr_n=n, L=1 << l_log, seed=s % (1 << n),
                                 nrmse=e, max_abs_err=int(np.abs(est - C).max()),
                                 exact=int(np.array_equal(est, C))))
            print(f"{n:>4} {1 << l_log:>4} {np.mean(errs):>11.2%} {min(errs):>10.2%} "
                  f"{max(errs):>10.2%} {maxerr:>9} {'yes' if maxerr == 0 else 'no':>6}")

    res_dir = args.res_dir
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "sc_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n0 = args.lfsr_n[0]
    configs = [(l, s % (1 << n0)) for l in L_LOGS for s in SEEDS]
    write_vectors(args.vec_dir, A, B, C, n0, configs)
    print(f"\nwrote {os.path.join(res_dir, 'sc_sweep.csv')}")
    print(f"wrote RTL vectors for LFSR_N={n0}, {len(configs)} configs, to {args.vec_dir}")


if __name__ == "__main__":
    main()
