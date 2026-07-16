# Submission snapshot test report

Tested on 2026-07-16 with CPython 3.11.13 and 3.13.5 and the fully resolved
environment in `requirements/reproducibility-lock.txt`.

## Automated checks

- Python compilation: all files under `src`, `scripts`, `workflow`, and `tests` passed.
- Pytest: 27 passed.
- Release audit: passed with no integrity errors; expected release warnings
  remain for four external end-to-end inputs and the unselected license.
- SHA-256 verification: every file listed in `checksums.sha256` passed.
- CIF parse test: all 124 candidate CIFs parsed successfully with pymatgen.
- Manuscript asset check: exactly eight main-text figure files are present and
  mapped to Figures 1-8; the framework-reliability support panel is kept
  outside the main-text figure directory.
- Processed-result reproduction: exact E/F/S metrics, BVSE correlations/top-k,
  strict final split, and CIF composition checks passed.
- External compatibility patches: both pinned patches applied cleanly in
  clean-clone checks against the recorded upstream revisions; their bytes and
  SHA-256 values are enforced by the automated release audit.

## Frozen-data invariants

- 1,251 unique material IDs in the first released candidate manifest.
- 124 canonical transport candidates and 124 candidate CIFs.
- strict `conductivity_300K_mS_cm > 0.1` split gives 97 pass and 27 fail.
- final chemistry: 94 halides, 2 oxides, and 1 borohydride.
- BVSE: 123 broad-pool results after the completed supplemental row is merged;
  final cohort has 96 applicable/completed and 1 not applicable.
- E/F/S: 916 structures, 1,470,372 force components, and 5,496 stress components.

## Independently recomputed E/F/S metrics

| Metric | Value |
|---|---:|
| Energy MAE (eV/atom) | 0.009405816376146552 |
| Energy RMSE (eV/atom) | 0.015827724672284525 |
| Force-component MAE (eV/A) | 0.02291126701883822 |
| Force-component RMSE (eV/A) | 0.04478177515623447 |
| Stress-component MAE (eV/A3) | 0.0005611536255858325 |
| Stress-component RMSE (eV/A3) | 0.0014554293830486681 |

The report is informational; CI recomputes the executable checks on every
push and pull request.
