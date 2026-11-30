# Release validation

Validated on 2026-11-30 using Python 3.10.12, PyTorch 2.4.1+cu121, NumPy 1.24.4, SciPy 1.10.1 and Matplotlib 3.7.5. No expensive experiment was rerun.

| Check | Outcome |
|---|---|
| Editable installation | Passed in isolated venv with observed system dependencies; distribution metadata and package import checked |
| Existing mathematical/implementation tests | 35 passed |
| Gaussian counterexample and tiny CFM training | Passed; two 40-update models, about 3.6 seconds in this run |
| Additional analytical controls | Passed; observed Euler order 0.9898, Heun order 1.9915; reference endpoint difference 3.36e-13 |
| Baseline CLI smoke | Training, matched-NFE evaluation, reference convergence, time-change controls and analysis passed for the quick-start config |
| Recorded medical results | All 648 rows checked; recalculated contrasts give 5 pixel / 7 feature cases, all at 15k; clustered means and sample SDs agree |
| Recorded baseline results | Seed means and sample SDs recomputed from raw solver rows agree |
| Quantile identity | Maximum archived medical residual 5.55e-17 |
| Figure generation | Five publication plot groups rebuilt from recorded compact data; all five plot groups visually inspected |
| Dataset preparation | Published checksum, split shapes and normalization manifest verified against the locally preserved official archive; no fresh network download |
| Imports and configuration paths | Static import discovery, reusable-module imports and all four workflow dry-runs pass |
| Fresh local clone | Import/configuration checks, CPU quick-start and recorded-result verification passed without historical workspace dependencies |
| Source preservation | Original mapped source hashes checked; copied result records remain byte-identical |
| Staged-file scan | Files checked for oversized binaries, excluded output formats, machine-specific paths and common secret patterns; no matches |

The first editable-install attempt exposed old setuptools metadata handling; setup.cfg now supports the observed setuptools 59.6 runtime, and reinstalling produced the correct package name/version. A baseline NumPy boolean was not JSON-serializable at a small acceptance threshold; it is now cast to Python bool. Baseline trajectory plotting now caps the requested 24 paths at the available count for small configurations. Neither fix changes the full experiment's numerical operations or stored results.

Full baseline, 60-model regularization, robustness and CUDA medical runs were not rerun. Their commands were checked for final script names, argument definitions, configuration routes and prerequisite ordering; this is not evidence that every expensive end-to-end workflow was newly executed. A fresh internet dependency installation and network dataset download were not performed. Tests use the recorded dependency versions already installed on this host. Driver/platform reproducibility outside this environment remains untested.

Original checkpoints/endpoints are intentionally omitted. Archived metric validation verifies arithmetic and aggregation, not the original checkpoint-to-endpoint association. No broad open-source license or scientific human-review claim is inferred from these checks.

## Final manuscript synchronization, 2026-11-30

| Check executed for this synchronization | Outcome |
|---|---|
| Existing unittest suite | 35 passed, 0 failures |
| CPU quick-start | Passed; two 40-update demonstration models, 3.43 seconds; outputs isolated in ignored runs/ |
| Recorded results | 648 medical rows verified; 5 pixel and 7 feature contrasts; baseline seed and medical clustered aggregates pass |
| Quantile identity | Maximum residual 5.551115123125783e-17 |
| Final quantitative figure reproduction | All seven plots regenerated from compact records; rendered PDFs match the final manuscript figures pixel-for-pixel at 144 dpi; all seven retain vector plot content |
| Imports/configuration routes | Passed; reusable-module imports, JSON routing and four workflow dry-runs |
| Integrity and file checks | 96 mapped artifacts pass; all 57 result/configuration files unchanged; sensitive-pattern and personal-metadata scans pass; no oversized tracked files |
| Native medical example | Final panel copied byte-for-byte; regeneration not attempted because original endpoints are not distributed |

The final plotting dependencies are already pinned in requirements.txt. No full experiment, GPU training, fresh online dependency installation or dataset download was run for this synchronization. The CPU quick-start is a new demonstration, not a replacement for recorded measurements. Original CSV/JSON results and experimental configurations are checked against their pre-synchronization hashes. The complete original checkpoint-to-endpoint association remains unverifiable from the compact repository alone.
