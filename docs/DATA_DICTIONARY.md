# Data dictionary

## Candidate files

`data/candidates/candidates_124.json` is keyed by material ID. Each value may
contain:

- `formula`, `composition`, `spg`, and `cif`: identity and crystal structure;
- `e_above_hull`, `e_form`: thermodynamic descriptors in eV/atom;
- `band_gap_ind`, `vasp_pbe_band_gap_eV`: model-screen and PBE cross-check gaps;
- `reduction_potential`, `oxidation_potential`,
  `electrochemical_stability_window`: voltages in V;
- `bulk_modulus`, `shear_modulus`: VRH moduli in GPa;
- `conductivity_300K_mS_cm`: the only canonical final conductivity value;
- `conductivity_300K_pass_0p1`: reviewed final-pass flag;
- `li_msd_*`, `charge_msd_*`, `md_*`: trajectory and quality diagnostics;
- `vasp_pbe_*`: band-gap validation provenance and results.

Machine-local trajectory and calculation paths were removed from the GitHub
snapshot. The CSV form excludes embedded CIF strings and is intended for
spreadsheet analysis; the JSON form is canonical.

`final_97.*` and `below_threshold_27.*` are exact partitions of the 124 records
under `conductivity_300K_mS_cm > 0.1`.

## E/F/S validation

`data/validation/efs/efs_arrays.npz` contains paired arrays:

- `dft_energy_eV_atom`, `mlp_energy_eV_atom` (916 structures);
- `dft_force_eV_A`, `mlp_force_eV_A` (1,470,372 components);
- `dft_stress_eV_A3`, `mlp_stress_eV_A3` (5,496 components).

`prediction_manifest.csv` provides per-structure errors and construction
levels. `metrics.json` stores the global MAE/RMSE values. The three construction
levels are 300 K trajectory frames (441), small-strain 300 K final-frame
structures (379), and high-temperature trajectory frames (96).

Energy arrays contain one value per manifest row. Force arrays are concatenated
in manifest order, with each structure flattened atom by atom in Cartesian
`x`, `y`, `z` order. Stress arrays contain six values per structure in ASE
Voigt order: `xx`, `yy`, `zz`, `yz`, `xz`, `xy`. Stress signs and units are
those returned by ASE from the labeled structures (eV/A3).

## BVSE validation

`broad_pool_results_123.csv` contains all requested broad-pool rows.
`final97_status_and_results.csv` preserves all final candidates: 95 standard
successful rows, one completed supplemental BVSE-only row, and one
not-applicable covalent B-H case. Empty fields denote unavailable/not
applicable results; they must not be converted to zero barriers.

`topk_overlap.csv` ranks high conductivity first and low 3D BVSE barrier first.
Material ID in ascending lexical order is the deterministic secondary key for
tied values.
