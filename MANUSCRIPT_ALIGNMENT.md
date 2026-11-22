# Alignment with the English manuscript

The code release is pinned to the two most recent clean Word documents available in the project on 2026-11-21:

1. `English_manuscript_package/conventional_benchmark_20261024/NetworkGeometry_conventional_benchmark.docx`
2. `English_manuscript_package/conventional_benchmark_20261024/Supplementary_information_conventional_benchmark.docx`

Their exact SHA-256 values are in `release_manifest.json`. The older LaTeX and annotated/redline Word drafts are not packaged as the current manuscript. If the authors select a different final text, recheck this table before public release.

| Manuscript claim or table | Reproducing code | Included aggregate output | Evidence status |
|---|---|---|---|
| 62-patient fixed 2-hop Reactome ORCO scan; RIF1–UBE2N | `code/patient_level_curvature.py` and its `curvature_pilot.py` / `feature_network_curvature.py` dependencies | `results/patient_level_curvature/integrated_orco_a0/edge_tests.csv`, `global_tests.csv`, `qc.csv` | Frozen retrospective primary discovery |
| Alternative idleness, hop metric, RNA/protein modality, protein-zero handling | `code/patient_level_curvature.py`, `code/compare_patient_curvature.py`, `code/compare_protein_zero_sensitivity.py` | Regenerated under controlled data access | Prespecified internal sensitivity |
| Three- and four-hop Reactome expansions | `code/patient_level_curvature.py --radius 3/4` | Aggregate `edge_tests.csv` in the corresponding radius directories | Post hoc topology sensitivity |
| Endpoint expression baseline | `code/patient_expression_baseline.py` | Aggregate node and edge test CSVs | Exploratory baseline |
| RIF1–UBE2N optimal-transport decomposition | `code/rif1_ube2n_geometric_decomposition.py` | Regenerated under controlled data access | Post hoc geometric explanation |
| Conventional multi-omics and ISG15 comparison | `code/benchmark_conventional_multiomics_20261024.py`, `code/benchmark_conventional_cptac_20261024.py`, `code/benchmark_orc_conditional_attenuation_20261024.py` | `results/posthoc_conventional_benchmark/*.csv` | Post hoc comparator audit |
| TCGA paired RNA-only single-edge test | `external_validation_tcga/code/*.py` | Aggregate `confirmatory_test.json` | Frozen composite criterion not met |
| CPTAC paired proteome-only single-edge test | `external_validation_cptac_pdc000116/code/*.py` | Aggregate `confirmatory_result.json` | Separately frozen directional support |
| IDOPnet descriptive context and signed-control Forman threshold audit | `code/idopnet_*.py`, `code/patient_idopnet_projection.py` | No collaborator edge tables redistributed | Descriptive, no independent patient-level confirmation from aggregate networks |
| Hospital-data-only SNF and N/T multiplex, OmniPath, 16S, host–microbe, metabolite extensions | `hospital_data_only_patient_graphs/code/*.py` and the corresponding `code/*.py` modules | Regenerated only with source inputs | Supplementary/exploratory; no replacement for the primary graph |

The ISG15 mathematical perturbation simulation developed after the current Word revision and the unpublished inference-method audits are not presented as claims of these Word documents; they are deliberately outside this release. Presentation, video, report-rendering, and superseded manuscript-editing scripts are also outside its scientific scope.

The release changes input locations in three scripts. The two external single-edge scripts originally read the hospital `curvature_arrays.npz` file for its **topology only**; CPTAC also read public gene annotation from an unrelated downloaded TCGA RNA file. The release scripts read identical topology and annotation values from `reference/`. A supplemental NJC19 script now defaults to `crc_raw_data/CRC_raw_data` inside this repository instead of an author's absolute Windows path. No curvature or inference calculation has been changed. Original and release script hashes are reported in `release_manifest.json`; the public reference arrays are audited separately.
