# Licensing and attribution

No blanket repository license has been assigned. The owner must select a license before an open-source release; absence of a license does not grant general reuse rights. The local packaging commit uses a non-personal release identity, not a claim of scientific authorship.

The implementation is the project's research implementation. The Tong et al. source is referenced, not vendored. Its pinned comparison snapshot is `atong01/conditional-flow-matching` commit `7c653857de4c25b979a740ef8b6a5d5ddb09b6c1`; the upstream project has an [MIT license](https://github.com/atong01/conditional-flow-matching/blob/main/LICENSE), which does not assign a license to this independent release. Dependencies retain their own licenses.

OrganAMNIST28 is distributed through MedMNIST v2 under CC BY 4.0. No raw dataset archive is redistributed. The real-image row of `figures/medical_native.pdf` reproduces four OrganAMNIST28 test examples (indices 12533, 7692, 13460 and 859) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from the [MedMNIST v2 distribution](https://zenodo.org/records/10519652). The display rescales normalized intensities, clips only for display and enlarges using nearest-neighbor rendering; native 28 × 28 content is preserved. The remaining rows are model-generated samples, not dataset examples. `experiments/medical/official_metadata.json` records the source and attribution information. Cite Yang et al., *MedMNIST v2*, Scientific Data 10, 41 (2023), https://doi.org/10.1038/s41597-022-01721-8.

AI assistance included mathematical analysis, implementation, experiments, analysis and writing. This disclosure is separate from the scientific claims; no human authorship or review is inferred from automated checks.
