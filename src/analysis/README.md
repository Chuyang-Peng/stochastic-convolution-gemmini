# Analysis: figures and numbers for the report and slides

`make_report_figures.py` rebuilds every figure in `report/latex/fig/` from results already committed in the repo, and prints the numbers used in the report tables and the slide charts.

```bash
pip install matplotlib        # only dependency
python src/analysis/make_report_figures.py
```

| Output | Made from | Used in |
|---|---|---|
| `report/latex/fig/nrmse_vs_L.pdf` | `results/sc/testset_birds/sc_sweep.csv` | Report Fig. 3 |
| `report/latex/fig/cost_ratio.pdf` | `results/synthesis/dc_reports/*` (parsed directly) | Report Fig. 6 |
| `report/latex/fig/energy_per_patch.pdf` | DC reports for `Mesh_stock`, `Mesh_ternary`, `sc_conv`, `tern_conv` (skipped until the Mesh reports are in `dc_reports/`) | Report Fig. 7, slides |
| `results/synthesis/summary.csv` | same DC reports | Report Table IV, slide tables |
| `report/latex/fig/peak_vs_L.png` | copied from `results/sc/peak/` (made by `src/model/peak_eval.py`) | Report Fig. 4, slides |
| `report/latex/fig/response_maps.png` | copied from `results/sc/peak/` (made by `src/model/peak_eval.py`) | Report Fig. 5, slides |

Options: `--gemmini-cycles` sets the measured Gemmini cycles for 125 patches (default 5520); `--testset testset` plots the synthetic test set instead of Birds; `--sc-L` sets the SC stream length assumed for synthesis (default 32, i.e. 32 compute cycles per patch; the one start cycle that both kernels share is not counted); `--out-dir` changes where the figures go.

Other figures:
- `results/birds_inspection/input_patch.png` and `gabor_filter.png` (slides) come from `src/testset/inspect_testset.py` (also run by `build_birds_dataset.py`).
- The block diagrams in the report (Fig. 1 and 2) are TikZ code inside `report/latex/main.tex`.
- `fig_cost_charts.py` draws the two cost charts used in the slides and the top-level README (`results/synthesis/cost_ratio.png`, `results/synthesis/energy_per_patch.png`): `python src/analysis/fig_cost_charts.py`.
- The other charts in the slides use the values printed by this script.
