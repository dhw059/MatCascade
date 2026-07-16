# Reference notebook-to-script pipeline

These scripts are the cleaned script translation of the original Alexandria
screening notebooks and retain their stage numbering:

1. extract Alexandria records and apply the first hull filter;
2. apply static filters;
3. optionally recompute redox/elastic properties;
4. export candidate CIFs and tables;
5. postprocess MatterSim trajectories;
6. build the 124-candidate dataset;
7. plot screening summaries and validate halide descriptors.

They are included for implementation provenance. New audits should use the
submission thresholds in `configs/submission_workflow.json`; the historical
translation may retain earlier exploratory defaults. Supply a local config
matching `configs/reference_pipeline_template.json`. No source-database path or
credential is committed.
