# Final validation workflows

- `run_cavd_bvse_book_aligned_paths.py` executes oxidation-state decoration,
  CAVD channel analysis, BVSE landscapes, non-equivalent path enumeration,
  and path-energy profiling. Set `CAVD_BVSE_ROOT` to an installation containing
  the `cavd` and `materials-discovery` source trees.
- `recompute_bvse_statistics.py` independently recomputes the released
  barrier/conductivity correlations from processed CSV files.
- `recompute_efs_metrics.py` independently recomputes global E/F/S MAE and
  RMSE values from the released paired arrays.

The expensive VASP static-label generation and transport-model inference need
licensed software, model checkpoints, and scheduler-specific launch settings.
Their output contract is documented in `docs/MODEL_INTERFACES.md`; processed
labels/predictions and all numerical comparison arrays are included under
`data/validation/efs`.

For CAVD/BVSE, clone the exact revisions recorded in
`environment/model_artifacts.json`, then apply the corresponding patches under
`environment/patches/`. The patch SHA-256 values are audited automatically.
BVSE ranking ties are resolved by ascending material ID so top-k overlap is
deterministic across pandas versions.

Examples:

```bash
python workflow/validation/recompute_efs_metrics.py
python workflow/validation/recompute_bvse_statistics.py
```
