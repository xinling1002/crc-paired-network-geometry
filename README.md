# CRC paired multi-omic network geometry: editor code package

This repository contains the analysis code and non-patient aggregate outputs corresponding to the main manuscript and supplementary information identified in `MANUSCRIPT_ALIGNMENT.md`. 

## Scientific scope

The frozen discovery analysis represents each paired adjacent (N) and tumor (T) specimen on the same MMR-centered, two-hop Reactome graph (93 protein nodes, 640 prior-network edges). Integrated RNA and protein values set positive node masses. The primary edge curvature is ORCO-style Ollivier–Ricci curvature with idleness `alpha=0`, sample-specific weighted geodesics, and exact Wasserstein-1 transport. Patient-level tumor-minus-adjacent changes are tested for an adjusted dMMR association using 10,000 onset-stratified Freedman–Lane permutations, BH FDR, and maxT family-wise correction. The selected RIF1–UBE2N edge has `beta=-0.300408`, `q=0.02133`, and `p_maxT=0.04330` in the frozen 640-edge family.

This is an internally selected candidate, not a demonstrated mechanism or clinical marker. Topology expansion, endpoint expression, independent RNA/protein direction checks, IDOPnet context, other network representations, and conventional multi-omics comparisons retain the inferential labels stated in the manuscript.

## What is included

- `code/`: primary hospital analysis, sensitivity, geometric decomposition, conventional-method benchmark, and the scripts behind supplemental network analyses.
- `external_validation_tcga/code/` and `external_validation_cptac_pdc000116/code/`: the public-cohort direction checks and input audits.
- The frozen TCGA and CPTAC single-edge protocols are included beside their code. They state the original cohort, endpoint, and success rules.
- `hospital_data_only_patient_graphs/code/`: the SNF and N/T multiplex supplemental analysis.
- `reference/frozen_topology_93_640.npz`: **only** the ordered node IDs and 640 edge index pairs. It has no patient values. The same topology is also supplied as aggregate edge annotations in `results/patient_level_curvature/integrated_orco_a0/edge_tests.csv`.
- `reference/frozen_gene_to_ensembl.tsv`: the 93-node subset of the public GDC gene annotation used by the original CPTAC script.
- `results/`: aggregate statistics published or described in the manuscript. Individual hospital or public-cohort profiles are absent.
- `release_manifest.json` and `release_checksums.sha256`: source manuscript hashes, public-reference provenance, code input-location changes, and hashes of included files.
- `verify_release.py`: checks the packaged hashes, frozen graph size, and primary edge value without hospital data. Use `--self-test` to run the analytic ORC tests too.

## Reproduce the hospital primary analysis

Work from the repository root. Python 3.11 or newer with NumPy and SciPy is required for the primary analysis; see `requirements-core.txt`. Install optional packages for supplemental analyses with `requirements-optional.txt`.

```bash
python -m pip install -r requirements-core.txt
python verify_release.py --self-test
python code/patient_level_curvature.py --xlsx SampleID_Group.xlsx --reactome references/reactome/reactome.homo_sapiens.interactions.tab-delimited.txt --radius 2 --variants integrated_orco_a0 --permutations 10000 --seed 20260820
```

The controlled hospital workbook and the exact Reactome source export must be placed at the paths shown above. Their expected SHA-256 values and access conditions are in `DATA_ACCESS.md`. The script verifies the Reactome hash and writes the full patient-level result locally; do **not** commit the workbook or generated patient-level arrays. The 62-patient, 13-dMMR/49-pMMR, 93-node/640-edge, and edge-506 checks are embedded in the code and summarized in the included aggregate `qc.csv`.

After the primary run, the remaining paper analyses can be reproduced with these commands:

```bash
python code/patient_level_curvature.py --variants all --permutations 10000
python code/patient_level_curvature.py --radius 3 --variants integrated_orco_a0 --out results/patient_level_curvature_radius3 --permutations 10000
python code/patient_level_curvature.py --radius 4 --variants integrated_orco_a0 --out results/patient_level_curvature_radius4 --permutations 10000
python code/patient_expression_baseline.py
python code/rif1_ube2n_geometric_decomposition.py
python code/benchmark_conventional_multiomics_20261024.py
python code/benchmark_orc_conditional_attenuation_20261024.py
```

The pathway benchmark also needs the official Reactome release-97 GMT archive at `results/conventional_multiomics_benchmark_20261024/input/ReactomePathways_v97.gmt.zip`. See `DATA_ACCESS.md`. The post hoc CPTAC comparator (`code/benchmark_conventional_cptac_20261024.py`) additionally needs the public CPTAC inputs and the original frozen CPTAC run.

## Reproduce the independent public-cohort direction checks

The GDC/cBioPortal RNA and CPTAC proteome files are available from their public sources but are not bundled. The exact cohort selection and success rules are described in the frozen protocols included with their code. The scripts retain their original numerical definitions. Two release-only input-location changes let them read the public topology and gene-map files above without requiring hospital patient arrays or an unrelated TCGA specimen for annotation; the original and release script hashes are recorded in `release_manifest.json`.

```bash
python external_validation_tcga/code/build_gdc_rna_manifest.py
python external_validation_tcga/code/curate_msi_labels.py
python external_validation_tcga/code/download_gdc_rna.py
python external_validation_tcga/code/run_rif1_ube2n_confirmation.py
python external_validation_cptac_pdc000116/code/download_public_inputs.py
python external_validation_cptac_pdc000116/code/run_rif1_ube2n_confirmation.py
```

The public-cohort scripts depend on frozen metadata/manifest files generated during the original audits. `DATA_ACCESS.md` identifies those inputs and the included aggregate result files. These commands are an execution map, not a claim that the complete public analyses can be rerun from this ZIP without first obtaining their inputs.

## Interpretation and review

Read `MANUSCRIPT_ALIGNMENT.md` before comparing code and text. The original two-hop FL/OLS maxT result is the paper's primary edge scan. The conventional-method and ISG15-related summaries are post hoc comparisons; their aggregate tables are provided for inspection. The three- and four-hop networks are topology sensitivity analyses. TCGA did not satisfy its frozen composite confirmation rule; CPTAC met a separately frozen protein-only directional-support rule. No code here turns these results into a treatment claim.

The code package intentionally omits hospital rows, patient IDs and expression matrices, public sample-level downloaded files, imported collaborator IDOPnet edge tables, slide/video assets, and superseded exploratory drafts. A supplemental NJC19 script has a release-only project-relative input default in place of the author's machine-specific path. See `DATA_ACCESS.md` for what is required to regenerate each output.
