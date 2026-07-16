# Reproduction matrix

This repository distinguishes **verification of released results** from a
**new end-to-end heavy-compute rerun**. Those are not equivalent claims.

| Layer | Publicly runnable now? | Reproduced object | Command / missing input |
|---|---|---|---|
| Repository integrity | Yes | Every released data/figure checksum, row count, ID set, and cross-file mapping | `python scripts/check_release.py` |
| 124 to 97 final split | Yes | Exact strict `conductivity_300K_mS_cm > 0.1` partition | `matcascade select-final ...` |
| E/F/S statistics | Yes | Global MAE/RMSE and per-structure array alignment for 916 structures | `python workflow/validation/recompute_efs_metrics.py` |
| BVSE statistics | Yes | Broad/final correlations and deterministic top-k overlap | `python workflow/validation/recompute_bvse_statistics.py` |
| Crystal structures | Yes | Parse and composition-check all 124 CIFs; byte-check the final-97 subset | `python -m pytest tests/test_structures.py` |
| 1,251 to 124 transport rerun | Partially | Driver, candidate IDs, 124 structures, parameters, and output schema are public | Requires external model checkpoint(s), GPU time, and raw trajectory regeneration |
| 30,364,908 to 1,251 screening rerun | Partially | Threshold contract, reference code, funnel counts, and 1,251 identity manifest are public | Requires licensed source prototypes, exact substitution rules, trained L-G-DCNN/DenseGNN checkpoints, and compute |
| DFT E/F/S relabeling | Partially | Paired processed arrays and metrics are public | Requires VASP, matching PAW datasets, raw selected structures/labels, and scheduler resources |
| CAVD+BVSE heavy rerun | Yes with external builds | Static validation from the released candidate structures | Clone the pinned upstream revisions and apply the compatibility patches listed in `environment/model_artifacts.json` |

The portable substitution script is a reference implementation for supplied
prototype/rule sets. It is not represented as a byte-for-byte reconstruction
of the unavailable 30-million-structure licensed source library.

## One-command processed-result verification

```bash
python -m pip install -r requirements/reproducibility-lock.txt
python -m pip install -e . --no-deps
python scripts/reproduce_processed_results.py
```

Passing this command establishes that the public snapshot reproduces the
reported deterministic split and validation statistics. It does not imply
that omitted third-party data or checkpoints have been regenerated.
