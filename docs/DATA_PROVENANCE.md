# Data provenance

This snapshot was generated from the reviewed internal submission workspace on
2026-07-16 by `scripts/build_release_snapshot.py`.

| Released object | Internal source class | Transformation |
|---|---|---|
| 1,251 manifest | frozen source-file inventory | select `Filter_cifs_1251` records; parse ID/formula |
| 124 JSON/CSV/CIFs | canonical `filter_124.json` | remove machine-local paths; export embedded CIFs |
| final 97 / lower 27 | canonical 124 JSON | strict conductivity split |
| transport diagnostics | canonical conductivity table | remove raw trajectory paths |
| E/F/S data | SI processed validation package | remove checkpoint/device paths; use model-neutral released field names |
| BVSE data | SI and final CAVD+BVSE summaries | remove working-directory/path columns |
| manuscript figures | final main/SI figure folders | byte-preserving copy |

The SHA-256 digest for every released data and figure file is listed in
`checksums.sha256`. Run `sha256sum --check checksums.sha256` from the repository
root to verify the snapshot.

Alexandria, Materials Project, OQMD, ICSD, model software, and model checkpoints
remain governed by their original providers' terms. Inclusion of an ID or a
derived descriptor here does not relicense the underlying third-party record.
