# Provenance and scope

`results/` contains compact recorded measurements, not newly simulated substitutes. Every copied file has its original and release SHA-256 in `artifact_mapping.json`. Source identifiers there are relative archive locations; the historical workspace is not required to run this repository. Existing experimental identifiers and frozen-protocol metadata are retained where rewriting them would alter the record.

| Source family | Release configuration | Implementation entry point | Recorded results |
|---|---|---|---|
| Baseline reproduction | configs/reproduction/cpu.json | scripts/baseline_train.py, baseline_evaluate.py | results/baseline/ |
| Regularization study | configs/synthetic/regularization/cpu.json | scripts/regularization_run.py | results/regularization/ |
| Robustness study | configs/synthetic/robustness/ | scripts/robustness_run.py | results/robustness/ |
| Medical experiment | configs/medical/gpu.json | scripts/medical_run.py | results/medical/ |

Only identifiers, paths, descriptive comments and directory creation were changed during migration. One observed baseline serialization failure was repaired by converting the convergence comparison from NumPy bool to Python bool; solver arithmetic and acceptance rules are unchanged. Plotting caps 24 displayed paths at the available count for lightweight configurations. A setup.cfg compatibility declaration supports the observed setuptools runtime. Configuration hashes change because output paths and nonnumerical labels changed. Archived checkpoints/caches are not silently treated as valid under the new paths. The original frozen medical protocol remains unchanged in the result record.

The package excludes the original datasets, checkpoints and endpoint/trajectory arrays. Consequently archived CSV summaries can be verified but the original checkpoints cannot be retraced independently from this repository alone. New experiments regenerate those artifacts in ignored directories. Raw trajectory-level tables excluded for compactness remain in the preserved local research archive; compact within-model diagnostics are included.

Publication figures are regenerated from copied CSV/JSON measurements. The main synthetic and medical plots use adapted final-manuscript plotting routines. All-cell and validation-grid layouts are newly rendered from the unchanged records. New quick-start measurements are stored only in runs/ and are never merged with recorded results.

The optional extended GPU synthetic configuration, obsolete final-checkpoint-only medical plotter, historical reports, course-specific manuscript PDFs, chat records and internal audits are excluded. No third-party source PDFs or upstream implementation are vendored. Full publication mathematical notation is summarized in THEORY.md; full reference citations are in references.bib.

## Final manuscript presentation

The final vector figure set is mapped in final_figure_manifest.json. Quantitative plots use unchanged compact results and analytical formulas through scripts/submission_figures.py. Final medical images are copied without enhancement from the retained panel; recreating that panel requires the undistributed original endpoints. The public panel contains only four licensed real-image examples with attribution and generated samples, not the raw dataset. Course PDFs, private AI records and personal submission information are excluded.

## Versioned sources for the finalized manuscript

- Official baseline comparison: [atong01/conditional-flow-matching](https://github.com/atong01/conditional-flow-matching), commit `7c653857de4c25b979a740ef8b6a5d5ddb09b6c1`.
- Final research implementation, recorded results and manuscript-aligned figures: [release snapshot](https://github.com/mirooy/flow-matching-error-analysis/tree/a1bb2359cb0239aec90c3e87774efc5ff5779f58), commit `a1bb2359cb0239aec90c3e87774efc5ff5779f58`.

Subsequent documentation-only changes do not alter this implementation or its recorded results. The manuscript cites repository URLs; these version identifiers and artifact manifests provide the precise source correspondence.
