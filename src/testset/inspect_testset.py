#!/usr/bin/env python3
"""Inspect the shared test set and save reproducible validation figures.

Run from any directory: python path/to/src/testset/inspect_testset.py
This checks saved data consistency, not Gemmini execution or preprocessing.
"""
from pathlib import Path
import argparse
import hashlib

import matplotlib
matplotlib.use('Agg')  # Save figures without requiring a graphical session.
import matplotlib.pyplot as plt
import numpy as np


def save_slices(values, channels, title, colorbar_label, limit, path, ticks=None):
    """Use a common symmetric color scale across all time slices."""
    fig, axes = plt.subplots(1, len(channels), figsize=(10, 3.5),
                             squeeze=False, layout='constrained')
    for index, ax in enumerate(axes[0]):
        image = ax.imshow(values[index], cmap='RdBu_r', vmin=-limit,
                          vmax=limit, interpolation='nearest')
        ax.set_title(f'Time channel {index} (bank index {channels[index]})')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        ax.set_xticks([0, 4, 8])
        ax.set_yticks([0, 4, 8])
    fig.suptitle(title)
    fig.colorbar(image, ax=axes[0].tolist(), label=colorbar_label,
                 ticks=ticks, shrink=0.8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path,
                        default=repo / 'data/testset/testset.npz')
    parser.add_argument('--out-dir', type=Path,
                        default=repo / 'results/data_inspection')
    parser.add_argument('--patch-index', type=int, default=0)
    parser.add_argument('--filter-index', type=int, default=0)
    args = parser.parse_args()

    with np.load(args.data, allow_pickle=False) as data:
        A, B, reference = (data[key].copy() for key in ('A', 'B', 'C_ref'))
        channels = data['time_channels'].copy()
        source = str(data['source'].item())
        seed = int(data['seed'].item())
        scale = float(data['filter_scale'].item())

    # Validate the stored layout before reshaping flattened patches or filters.
    if A.ndim != 2 or B.ndim != 2 or reference.ndim != 2:
        raise ValueError('A, B and C_ref must be two-dimensional arrays.')
    if not all(np.issubdtype(x.dtype, np.integer) for x in (A, B, reference)):
        raise ValueError('A, B and C_ref must contain integer values.')
    if A.shape[1] != B.shape[0] or reference.shape != (A.shape[0], B.shape[1]):
        raise ValueError('Matrix dimensions are inconsistent.')
    if A.shape[1] != len(channels) * 9 * 9:
        raise ValueError('Expected 9 x 9 spatial slices for every time channel.')
    if not np.isin(A, [-1, 0, 1]).all():
        raise ValueError('Input values must be ternary: -1, 0 or +1.')
    if B.min() < -32 or B.max() > 31:
        raise ValueError('Weights exceed the signed 6-bit range.')
    nonzero_per_patch = np.count_nonzero(A, axis=1)
    if np.any(nonzero_per_patch == 0):
        raise ValueError('Found an empty input patch.')
    if not 0 <= args.patch_index < A.shape[0]:
        raise ValueError('Patch index is out of range.')
    if not 0 <= args.filter_index < B.shape[1]:
        raise ValueError('Filter index is out of range.')

    # Cast before multiplication: int8 matrix arithmetic can overflow.
    A64, B64 = A.astype(np.int64), B.astype(np.int64)
    calculated = A64 @ B64
    mismatches = int(np.count_nonzero(calculated != reference))
    if mismatches:
        raise ValueError(f'{mismatches} outputs differ from C_ref.')
    if np.abs(calculated).max() > np.iinfo(np.int32).max:
        raise ValueError('Reference outputs exceed the supported int32 range.')

    i, j = args.patch_index, args.filter_index
    # Independently express one output as a scalar sum of products.
    scalar_result = sum(int(a) * int(b) for a, b in zip(A[i], B[:, j]))
    if scalar_result != int(reference[i, j]):
        raise ValueError('Scalar dot-product verification failed.')
    patch = A[i].reshape(len(channels), 9, 9)
    kernel = B[:, j].reshape(len(channels), 9, 9)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_slices(patch, channels, f'Input patch {i} | source: {source}',
                'Input value (synthetic event polarity)' if source == 'synthetic'
                else 'Aggregated event polarity', 1,
                args.out_dir / 'input_patch.png', ticks=[-1, 0, 1])
    save_slices(kernel, channels, f'Quantized Gabor filter {j}',
                'Integer weight', max(1, int(np.abs(B64).max())),
                args.out_dir / 'gabor_filter.png')

    report = [
        'Shared test set inspection',
        '==========================',
        f'Dataset: {args.data.resolve()}',
        f'SHA256: {hashlib.sha256(args.data.read_bytes()).hexdigest()}',
        f'Source: {source}', f'Seed: {seed}',
        f'Time-channel bank indices: {channels.tolist()}',
        f'Filter quantization scale: {scale:.10g}',
        f'A: shape={A.shape}, dtype={A.dtype}',
        f'B: shape={B.shape}, dtype={B.dtype}',
        f'C_ref: shape={reference.shape}, dtype={reference.dtype}',
        f'Input values: {np.unique(A).tolist()}',
        f'Input nonzero fraction: {np.count_nonzero(A) / A.size:.6%}',
        f'Nonzero entries per patch: min={nonzero_per_patch.min()}, '
        f'max={nonzero_per_patch.max()}, mean={nonzero_per_patch.mean():.2f}',
        f'Weight range: [{B.min()}, {B.max()}]',
        f'Reference range: [{reference.min()}, {reference.max()}]',
        f'Integer matrix check: PASS ({reference.size}/{reference.size} match)',
        f'Scalar check: PASS (patch={i}, filter={j}, output={scalar_result})',
        'Layout: flattened index = time_channel * 81 + row * 9 + column.',
        'Plots use stored time-channel order; no chronological labels are inferred.',
        'Input colors represent ternary values; filter colors represent weights.',
        'Scope: saved-data checks only; no Birds preprocessing, SC or Gemmini rerun.',
    ]
    summary = '\n'.join(report) + '\n'
    (args.out_dir / 'summary.txt').write_text(summary, encoding='utf-8')
    print(summary)
    print(f'Outputs saved to: {args.out_dir.resolve()}')


if __name__ == '__main__':
    main()
