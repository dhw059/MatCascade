# Model interfaces

The high-throughput orchestrator stores model predictions in plain records so
that model implementations can be versioned independently.

Exact upstream revisions, compatibility patches, and available checkpoint
digests are machine-readable in `environment/model_artifacts.json`. A complete
heavy-compute rerun requires both a pinned loader and the matching checkpoint;
an interface schema alone is insufficient.

## L-G-DCNN composition predictor

Upstream implementation: `https://github.com/dhw059/DeepModelFusion` (the
`lgdcnn` package). Export one JSON object per line containing at least:

```json
{"ids": "...", "formula": "Li3ScCl6", "formation_energy_eV_atom": -1.23}
```

## DenseGNN multi-fidelity structure predictor

Upstream implementation: `https://github.com/dhw059/DenseGNN`. Export a JSON
dictionary keyed by material ID with `composition`, `cif`, `e_above_hull`,
`band_gap_ind`, `reduction_potential`, `oxidation_potential`, `bulk_modulus`,
and `shear_modulus`. The filtering contract is enforced by
`02_static_multi_property_filter.py`.

## Transport potentials

The transport driver accepts an embedded-CIF candidate JSON and an external
calculator/checkpoint. `run_mattersim_conductivity.py` covers the pre-screen;
`run_mlp_conductivity.py` reuses the identical MD and MSD analysis for a
selected calculator. Checkpoints are intentionally external and must be
identified in run metadata. When the driver consumes a checkpoint, it records
the model identifier, effective checkpoint path, SHA-256, file size, random
seed, Python version, and MD parameters. A model whose upstream loader manages
its own weights is explicitly marked `loader_managed_unverified`; such a run is
not checkpoint-complete provenance. The author-approved public loader
identifier and download location for the final transport checkpoint remain
release requirements.

## DFT and BVSE validation

DFT labeling produces ASE-readable structures with reference energy, forces,
and stress. Released E/F/S arrays use paired `dft_*` and `mlp_*` keys.
CAVD+BVSE output must contain the candidate ID, status, and dimensional
barriers; empty/not-applicable values remain empty rather than zero.

Forces are flattened in structure order and then atom-major Cartesian order
(`x`, `y`, `z`). Stress is stored in ASE Voigt order (`xx`, `yy`, `zz`, `yz`,
`xz`, `xy`) in eV/A3. The public release contains the processed arrays and
metrics, not a VASP execution wrapper or PAW datasets.
