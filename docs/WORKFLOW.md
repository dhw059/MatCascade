# Workflow map

The repository separates the numerical models from the deterministic data
plumbing around them. The former require external model packages/checkpoints;
the latter are included, tested, and operate on the frozen submission data.

## 0. Candidate-space generation

The manuscript space was constructed by chemically allowed substitutions over
Alexandria/DCGAT-3 and ICSD-derived prototypes, followed by structural
normalization and duplicate removal. The exact raw structures cannot be
redistributed because the input collection includes licensed database records.
The generation contract is documented in `docs/REPRODUCIBILITY.md` and the
first public, candidate-level inventory is the 1,251-node manifest.

`workflow/stages/00_generate_substitutions.py` is a deterministic portable
reference for user-supplied prototypes and substitution rules. It is not the
original distributed 30,364,908-record production job and is not expected to
reconstruct that licensed source library byte for byte.

## 1. Composition-level coarse screening

Run the L-G-DCNN predictor in its own environment and export JSON Lines with a
`formation_energy_eV_atom` field. The streaming filter avoids loading tens of
millions of records in memory:

```bash
python workflow/stages/01_stream_formation_energy.py \
  generated_predictions.jsonl formation_screened.jsonl --threshold 1.0
```

Manuscript count: 30,364,908 to 5,068,744.

## 2. Structure-sensitive multi-property screening

DenseGNN/static-property prediction output must include composition, hull
energy, band gap, electrochemical limits, and elastic moduli. Apply the frozen
submission thresholds with:

```bash
python workflow/stages/02_static_multi_property_filter.py \
  static_predictions.json candidates_1251.json \
  --rejections static_rejections.json
```

The complete criteria and exact boundary directions are versioned in
`configs/submission_workflow.json`. Manuscript counts: 5,068,744 to 14,596,
then 14,596 to 1,251 after electrochemical, availability/cost, and mechanical
filters.

## 3. Structure export

```bash
python workflow/stages/03_export_cifs.py candidates_1251.json cifs_1251
```

The release contains the identity/formula/filename inventory of all 1,251
candidates, but not their CIF archive. Only the 124 transport candidates are
redistributed as CIFs because those CIF strings are present in the reviewed
manuscript dataset.

## 4. 300 K transport pre-screen

`workflow/transport/run_mattersim_conductivity.py` is the retained production
entry point for MatterSim NVT simulation, PBC unwrapping, multi-origin MSD
analysis, checkpointing, and Nernst-Einstein conversion. It requires ASE,
pymatgen, MatterSim, a local MatterSim checkpoint, and the optional CRISP MSD
backend. Model weights are supplied through command-line arguments or
environment variables and are never committed.

The retained driver is executable, but reproducing the frozen 1,251-to-124
decision requires the exact external checkpoint and the original compute
campaign. The public 124 structures support rerunning and auditing subsequent
analysis, not reconstructing the omitted 1,251 structures.

The pre-screen narrows 1,251 candidates to the 124 records in
`data/candidates/candidates_124.json`.

## 5. Long-time transport refinement and final selection

The system-specific transport-potential stage produces the canonical
`conductivity_300K_mS_cm` field after the reviewed MSD-consensus procedure.
The final selection itself is deliberately simple and independently testable:

```bash
python workflow/stages/05_finalize_conductivity.py \
  data/candidates/candidates_124.json \
  /tmp/final_97.json /tmp/below_threshold_27.json
```

The boundary is strict: 0.1 mS/cm itself does not pass.

## 6. Independent validation

- `data/validation/efs`: DFT-to-MLP E/F/S validation over 916 structures from
  300 K trajectories, small-strain structures, and high-temperature
  trajectories.
- `data/validation/bvse`: static CAVD+BVSE ranking cross-validation for the
  broad successful pool and final candidates.
- `data/validation/transport`: final 124 conductivity/MSD diagnostics.
- `figures/validation`: final-97 MSD, jump-network, E/F/S, and BVSE figures.

Run the cross-file audit after any change:

```bash
python scripts/check_release.py
python scripts/reproduce_processed_results.py
```
