# Acute levodopa reorganizes rather than normalizes the Parkinsonian brain

Analysis code for the study **"Acute levodopa reorganizes rather than normalizes the
Parkinsonian brain: a multiscale connectomic, molecular and transcriptomic analysis"**
(Yan et al.), submitted to *npj Parkinson's Disease*.

The repository contains the custom Python code used to run the multiscale analysis of the
acute levodopa response in Parkinson's disease, from local spontaneous activity through the
whole-brain connectome to its molecular (neurotransmitter PET) and transcriptomic (AHBA)
context, including the multimodal connectome-based predictive modelling.

## Pipeline overview

| Stage | Scripts (under `code/`) | Corresponds to (Methods) |
|---|---|---|
| Quality control & normalization | `stage3_step0_qc_v2.py`, `qc_config.py`, `stage3_step1_normalize.py`, `fix_gifti_for_palm.py`, `download_surfaces.py` | Preprocessing / QC (mean FD) |
| 450-ROI parcellation & time series | `extract_450.py`, `build_meta_450.py` | Atlas-based ROI definition (Schaefer-400 + Tian S3) |
| Functional connectivity & NBS | `stage3_step3_fc.py`, `nbs_450.py`, `nbs_450_strict.py` | Edge/subnetwork connectivity, Network-Based Statistics |
| Local activity (ALFF/ReHo) & PALM | `stage3_step2_palm .py`, `run_all_palm.py`, `figure_palm_*.py` | Vertex-wise ALFF/ReHo, PALM/TFCE |
| Brain–behaviour coupling | `edgewise_450.py`, `stage3_step4_symptom_cor.py` | Edge-wise ΔFC vs UPDRS-III improvement |
| Multimodal CPM | `cpm_450.py`, `cpm_450_strict.py`, `分子相关代码/day7_*.py` | Connectome-based predictive modelling |
| Molecular decoding (JuSpace) | `分子相关代码/day5_*.py`, `分子相关代码/subcortical_juspace_S3*.py` | Neurotransmitter PET spatial decoding |
| Imaging transcriptomics (AHBA) | `AHBA相关代码/*.py`, `分子相关代码/ahba_step3_v2 (1).py`, `分子相关代码/basal_ganglia_*` | AHBA spatial correlation + GO/KEGG/GWAS |
| Figures | `figure*.py`, `figure1_design/`, `figure3_design/`, `分子相关代码/figure*` | Main and supplementary figures |

The `_strict` scripts reproduce the head-motion sensitivity analysis (mean FD < 0.3 mm).

## Requirements

See `requirements.txt`. Analyses were run with Python 3.10. Preprocessing used
[fMRIPrep](https://fmriprep.org/) and [XCP-D](https://xcp-d.readthedocs.io/); permutation
inference on surfaces used [FSL PALM](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/PALM).

## Data availability

Group-level derived data are available from the corresponding author on reasonable request.
Individual-level patient imaging and clinical data cannot be shared owing to privacy and
ethical restrictions. Public resources used: JuSpace neurotransmitter PET atlases, the Allen
Human Brain Atlas (via `abagen`), and the Schaefer-400 and Tian S3 parcellations.

## Citation

If you use this code, please cite the article (citation to be updated upon publication).

## License

Released under the MIT License. See [LICENSE](LICENSE).
