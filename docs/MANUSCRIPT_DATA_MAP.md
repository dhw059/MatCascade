# Manuscript-to-repository map

| Manuscript item | Reproducible source in this repository |
|---|---|
| Figure 1 hierarchical screening framework | `figures/main/Figure_1_hierarchical_screening_framework.jpg`, `configs/submission_workflow.json`, `docs/WORKFLOW.md` |
| Figure 2 model benchmarks | `figures/main/Figure_2_model_selection_ablation.png`; external model repositories/checkpoints provide the benchmark context |
| Figure 3 common-SSE validation | `figures/main/Figure_3_MP_common_SSE.png`; source databases are cited in the manuscript |
| Figure 4 Alex/ICSD screening funnel | `figures/main/Figure_4_workflow.png`, `data/funnel`, `docs/WORKFLOW.md` |
| Figure 5 candidate landscape | `figures/main/Figure_5_Alex_filter_transport_landscape.png`, `data/candidates/candidates_124.*`, `data/candidates/node_1251_manifest.csv` |
| Figure 6 literature consistency | `figures/main/Figure_6_literature_consistency.png`; independent literature source cited in the manuscript |
| Figure 7 representative transport mechanisms | `figures/main/Figure_7_representative_mechanisms_only.png`, `data/validation/transport`; cohort-wide MSD/jump-network panels are SI assets |
| Figure 8 Li3BO3-derived designs | `figures/main/Figure_8_Li3BO3_derived_completed_results.png`, `data/validation/transport/li3bo3_derived_results.csv` |
| SI E/F/S validation | `data/validation/efs`, `figures/validation` |
| SI BVSE ranking cross-validation | `data/validation/bvse`, `figures/validation` |
| SI final-97 MSD and connectivity | `figures/validation/final97_*` |

Some benchmark panels are retained as final figure assets because the trained
models and third-party benchmark datasets live in their dedicated upstream or
author repositories. The GitHub submission scope here is the high-throughput
screening workflow and the manuscript candidate/validation dataset.
