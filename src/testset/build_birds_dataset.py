#!/usr/bin/env python3
"""Generate and independently validate the Group 8 real Birds test set.

Run this file from src/testset in the project. Raw data must already exist
in data/raw/birds. The shared synthetic dataset is never overwritten.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def sha256(path):
    """Hash large input files without loading an extra copy into memory."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    repo = Path(__file__).resolve().parents[2]
    raw = repo / 'data/raw/birds'
    out = repo / 'data/testset_birds'
    results = repo / 'results/birds_inspection'
    results.mkdir(parents=True, exist_ok=True)
    dt_us, patches, min_nonzero, seed = 2000, 125, 3, 0
    specs = {
        'spikeTsU64.bin': ('<u8', '17w7YnUdhuIqSrH99YJ_wqvJg0_bxqyby', 134719408),
        'spikeXsU16.bin': ('<u2', '1bZ-dFcPO7WSZV7VdOoHS0Uz1fD_W52E1', 33679852),
        'spikeYsU16.bin': ('<u2', '1jLZOyayoZ-aLMjLGFBxAvBey3M4vXBka', 33679852),
        'spikePolsI8.bin': ('i1', '1-TWWsePwwBTWBipVxS2AWhGhyislHIlj', 16839926),
    }
    arrays, files = {}, {}
    for name, (dtype, file_id, expected_bytes) in specs.items():
        path = raw / name
        if path.stat().st_size != expected_bytes:
            raise ValueError(f'Unexpected raw file size: {name}')
        arrays[name] = np.memmap(path, dtype=dtype, mode='r')
        files[name] = {'bytes': expected_bytes, 'sha256': sha256(path),
                       'url': f'https://drive.google.com/file/d/{file_id}/view'}
    ts, xs, ys, pol = (arrays[key] for key in specs)
    if len({len(value) for value in arrays.values()}) != 1:
        raise ValueError('Raw event array lengths differ.')
    if not np.all(ts[1:] >= ts[:-1]):
        raise ValueError('Timestamps are not sorted.')
    if xs.min() < 1 or ys.min() < 1:
        raise ValueError('Expected one-based positive pixel coordinates.')
    if not np.isin(pol, [0, 1]).all():
        raise ValueError('Expected binary polarities before conversion.')

    synthetic = repo / 'data/testset/testset.npz'
    synthetic_hash = sha256(synthetic)
    command = [sys.executable, str(repo / 'src/testset/make_testset.py'),
               '--source', 'birds', '--birds-dir', str(raw),
               '--patches', str(patches), '--filters', '8', '--scale-idx', '1',
               '--time-channels', '2', '3', '4', '--dt-us', str(dt_us),
               '--min-events', str(min_nonzero), '--seed', str(seed),
               '--out-dir', str(out)]
    run = subprocess.run(command, capture_output=True, text=True)
    (results / 'generation.log').write_text(run.stdout + run.stderr, encoding='utf-8')
    print(run.stdout, end='')
    if run.returncode:
        raise RuntimeError(run.stderr)

    with np.load(out / 'testset.npz') as data, np.load(synthetic) as baseline:
        A, B, C = data['A'], data['B'], data['C_ref']
        meta = data['patch_meta']
        if str(data['source'].item()) != 'birds':
            raise ValueError('Output source is not birds.')
        if A.shape != (125, 243) or B.shape != (243, 8) or C.shape != (125, 8):
            raise ValueError('Unexpected output shapes.')
        if not np.array_equal(B, baseline['B']):
            raise ValueError('Weights differ from the shared synthetic baseline.')
        if not np.isin(A, [-1, 0, 1]).all():
            raise ValueError('Non-ternary input found.')
        if not np.all(np.count_nonzero(A, axis=1) >= min_nonzero):
            raise ValueError('A patch violates the minimum nonzero requirement.')

        # Reconstruct each saved crop directly from local raw events. Unlike
        # the generator, this does not form a full-frame image and then crop.
        raw_counts = []
        for index, (end, cy, cx) in enumerate(meta):
            if end < 3 * dt_us:
                raise ValueError('A sampled window precedes timestamp zero.')
            reconstructed = np.zeros((3, 9, 9), dtype=np.int64)
            count = 0
            for channel in range(3):
                high = int(end) - channel * dt_us
                low = high - dt_us
                first, last = np.searchsorted(ts, [low, high], side='left')
                # Metadata uses zero-based crop centers; raw coordinates are one-based.
                x = xs[first:last].astype(np.int64) - 1
                y = ys[first:last].astype(np.int64) - 1
                selected = ((x >= cx - 4) & (x <= cx + 4) &
                            (y >= cy - 4) & (y <= cy + 4))
                counts = np.zeros(81, dtype=np.int64)
                flat = (y[selected] - cy + 4) * 9 + x[selected] - cx + 4
                signs = pol[first:last][selected].astype(np.int64) * 2 - 1
                np.add.at(counts, flat, signs)
                reconstructed[channel] = np.clip(counts.reshape(9, 9), -1, 1)
                count += int(selected.sum())
            if not np.array_equal(reconstructed.ravel(), A[index]):
                raise ValueError(f'Raw-event reconstruction failed for patch {index}.')
            raw_counts.append(count)

        # Ternary add/subtract provides an independent reference expression.
        integer_reference = np.stack([
            B[row == 1].astype(np.int64).sum(axis=0) -
            B[row == -1].astype(np.int64).sum(axis=0) for row in A
        ])
        if not np.array_equal(integer_reference, C):
            raise ValueError('Add/subtract reference differs from saved outputs.')
        header = (out / 'conv_baseline_data.h').read_text()
        for name, array in [('conv_A', A), ('conv_B', B), ('conv_C_ref', C)]:
            import re
            match = re.search(r'\b' + name + r'\[[^;]+?=\s*\{(.*?)\};', header, re.S)
            if match is None:
                raise ValueError(f'C header array missing: {name}')
            values = np.array([int(n) for n in re.findall(r'-?\d+', match.group(1))])
            if not np.array_equal(values, array.ravel()):
                raise ValueError(f'C header differs from NPZ: {name}')
        nonzero_fraction = float(np.count_nonzero(A) / A.size)
        quant_nrmse = float(np.sqrt(np.mean((C.astype(float) - data['C_float'])**2)) /
                           np.sqrt(np.mean(data['C_float']**2)))

    if sha256(synthetic) != synthetic_hash:
        raise ValueError('Original synthetic test set changed.')
    manifest = {
        'dataset': 'SCIMITAR Birds real event recording',
        'upstream_repository': 'https://github.com/nanocad-lab/scimitar',
        'source_folder': 'https://drive.google.com/drive/folders/1GCxLLbB9vEm0VojgnruV3o4_RomdNHJF',
        'raw_files': files, 'event_count': len(ts),
        'observed_coordinate_bounds': {'x': [int(xs.min()), int(xs.max())],
                                       'y': [int(ys.min()), int(ys.max())]},
        'timestamp_range': [int(ts[0]), int(ts[-1])],
        'parameters': {'patches': patches, 'seed': seed, 'dt_us': dt_us,
                       'minimum_nonzero_entries': min_nonzero, 'scale_idx': 1,
                       'filters': 8, 'filter_time_channels': [2, 3, 4]},
        'preprocessing': {
            'coordinates': 'one-based raw coordinates converted to zero-based indices',
            'polarity': 'raw 0 -> -1; raw 1 -> +1',
            'aggregation': 'sum signed events at each pixel, then clip to [-1,1]',
            'window': '[t_end-(c+1)*2000, t_end-c*2000), c=0,1,2; newest first',
            'sampling': 'random event-index endpoint from final 90% of recording; center on a nonzero pixel in newest window; exclude image borders',
            'filter_mapping': 'three consecutive input windows paired with original filter-bank slices [2,3,4], matching existing generator',
            'scope': 'isolated sampled crops; not a full response map or tracking benchmark',
            'upstream_difference': 'upstream visualizer starts successive bins at event timestamps; this project uses fixed-width windows relative to each sampled endpoint',
        },
        'software': {'python': sys.version, 'numpy': np.__version__},
        'generator_sha256': sha256(repo / 'src/testset/make_testset.py'),
        'output_sha256': {name: sha256(out/name) for name in ['testset.npz', 'conv_baseline_data.h']},
        'validation': {'raw_array_format': 'PASS', 'raw_patch_reconstruction': '125/125 PASS',
                       'independent_add_subtract_reference': '1000/1000 PASS',
                       'c_header_matches_npz': 'PASS', 'same_weights_as_baseline': 'PASS',
                       'unique_sample_locations': int(len(np.unique(meta, axis=0))),
                       'synthetic_dataset_unchanged': True,
                       'input_nonzero_fraction': nonzero_fraction,
                       'raw_events_in_crops_min_max': [min(raw_counts), max(raw_counts)],
                       'weight_quantization_nrmse_vs_scaled_float': quant_nrmse},
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    inspection = subprocess.run([
        sys.executable, str(repo/'src/testset/inspect_testset.py'),
        '--data', str(out/'testset.npz'), '--out-dir', str(results)
    ], capture_output=True, text=True)
    if inspection.returncode:
        raise RuntimeError(inspection.stderr)
    print(inspection.stdout)
    report = ['Birds preprocessing validation', '==============================',
              f'Raw event count: {len(ts):,}',
              'Raw coordinates: one-based; raw polarities: 0/1; timestamps: sorted.',
              'Raw-event crop reconstruction: 125/125 PASS',
              'Independent ternary add/subtract reference: 1000/1000 PASS',
              'C header arrays vs NPZ arrays: PASS',
              'Weights identical to original synthetic test set: PASS',
              f'Unique timestamp/center combinations: {len(np.unique(meta,axis=0))}/125',
              f'Input nonzero fraction: {nonzero_fraction:.6%}',
              f'Weight quantization NRMSE vs scaled floating weights: {quant_nrmse:.6%}',
              'This is quantization error, not SC approximation error.',
              'Original synthetic dataset unchanged: PASS',
              'Gemmini/SC execution and accuracy evaluation are not included.']
    (results/'validation.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report))


if __name__ == '__main__':
    main()
