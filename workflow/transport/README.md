# Transport execution code

`run_mattersim_conductivity.py` is the portable form of the reviewed submission
driver. It builds supercells, runs NVT Langevin MD, periodically
checkpoints the trajectory, unwraps periodic motion, evaluates a windowed
multi-origin Li MSD, and reports Nernst-Einstein conductivity and diagnostics.

Example (requires external software and a local checkpoint):

```bash
export MATTERSIM_CHECKPOINT=/path/to/mattersim-v1.0.0-5M.pth
export CRISP_ROOT=/path/to/CRISP
python workflow/transport/run_mattersim_conductivity.py \
  --filter-json data/candidates/candidates_124.json \
  --out-root runs/mattersim_300K --ids agm006016489 \
  --temperatures 300 --steps 1000000
```

`--seed` controls both the Maxwell-Boltzmann velocity initialization and the
Langevin thermostat random stream. Each run writes metadata containing the
seed, Python version, effective checkpoint path/digest/size, model identity,
and MD parameters. If an upstream loader manages its own weights, metadata is
marked `loader_managed_unverified`; pass `--checkpoint-path` whenever the
loader accepts an explicit file. Preserve the metadata with any result
intended for comparison.

`run_mlp_conductivity.py` uses the same audited MD/post-processing path with a
calculator selected by `--model-id`. Optional benchmark calculator loaders are
resolved from `PAPER_BENCH_ROOT`. All model weights remain external.

`aggregate_conductivity_results.py` converts per-material summaries to a
machine-readable table. The released manuscript table was subsequently
reviewed under the final MSD-consensus protocol; its canonical field is stored
in `data/candidates/candidates_124.json`.
