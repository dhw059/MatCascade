# Reproducibility and compute boundary

Use CPython 3.11 or newer for the exact processed-data environment:

```bash
python -m pip install -r requirements/reproducibility-lock.txt
python -m pip install -e . --no-deps
python scripts/reproduce_processed_results.py
python -m pytest
```

The first script performs a cross-file release audit and independently
recomputes the strict final split, E/F/S statistics, deterministic BVSE
statistics, and all 124 CIF composition checks. See
`docs/REPRODUCTION_MATRIX.md` for the claim supported by each command.

## Immediately reproducible in this repository

- all published count checks from the 1,251 candidate inventory onward;
- reconstruction of the strict 97/27 final split from the 124-candidate JSON;
- chemistry-class counts for the final hits;
- integrity and alignment checks for all released CIFs;
- E/F/S aggregate metrics from the released arrays;
- BVSE coverage, correlations, and ranking-overlap analyses;
- lightweight filter and transport-analysis unit tests.

## External inputs required for a complete heavy rerun

| Component | Required external input |
|---|---|
| Candidate generation | Alexandria/DCGAT-3 and licensed ICSD-derived prototype structures; substitution rules used by the authors |
| Composition screen | pinned L-G-DCNN source plus the exact paper-specific formation-energy checkpoint, which is not yet distributed |
| Static multi-property screen | pinned DenseGNN source plus the exact paper-specific property checkpoints, which are not yet distributed |
| Phase/electrochemical window | Materials Project API access through `MP_API_KEY` |
| 300 K transport pre-screen | MatterSim package/checkpoint and GPU resources |
| Long-time refinement | the author-identified transport-potential checkpoint and long MD resources |
| DFT E/F/S labels | VASP license, pseudopotentials, and the stated PBE static-label protocol |
| CAVD+BVSE | locally installed CAVD/BVSE implementation |

Upstream source commits, compatibility-patch hashes, and known checkpoint
digests are recorded in `environment/model_artifacts.json`. A digest verifies
an artifact after it has been obtained; it is not a download location. No
script contains a credential. Set secrets in the environment; never put them
in a config committed to Git.

## Files intentionally omitted

- the 30,364,908-structure intermediate library;
- proprietary source-database records and the 1,251 licensed CIF archive;
- raw 1 ns trajectories and MD restart/checkpoint files;
- VASP input/output directories and pseudopotentials;
- trained model weights;
- machine-local caches and scheduler task bundles.

These omissions follow the manuscript Data Availability statement and keep the
repository scientifically auditable without redistributing third-party or
multi-gigabyte artifacts. `data/candidates/node_1251_manifest.csv` preserves
the exact identity/formula/filename inventory of the first locally auditable
candidate node, but it does not contain the 1,251 CIF files.

## Environment tiers

The standard-library integrity audit can run without optional dependencies.
The supported package and processed-result environment requires Python 3.11+.
`requirements/reproducibility.txt` records the direct dependencies, while
`requirements/reproducibility-lock.txt` freezes the complete tested Linux
environment, including transitive dependencies. `pip install -e '.[full]'`
instead installs compatible unlocked dependencies for development.
Model-specific packages must be installed from their pinned upstream projects.
