# Perturbation-Guided Ensemble Machine Learning Framework for Glioblastoma Gene Regulatory Networks

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![R 4.2+](https://img.shields.io/badge/R-4.2%2B-blue.svg)](https://www.r-project.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the complete, reproducible computational biology pipeline for:

> **"A Perturbation-Guided Ensemble Machine Learning Framework Identifies Candidate Regulatory Hubs and Radiotherapy-Associated Network Rewiring in Glioblastoma"**  
> *Omar Faroque, Mst. Homayra Jannaty, Md. Zakariya Alam Bappi, and Suman Biswas\**  
> Department of Statistics and Data Science, Islamic University, Kushtia-7003, Bangladesh.  
> \*Corresponding Author: `suman@stat.iu.ac.bd`

---

## Overview

Inferring directed gene regulatory networks (GRNs) and resolving radiotherapy-induced rewiring from single-cell transcriptomics remains a major challenge due to high dimensionality, observational confounding, and sparsity. This framework integrates high-throughput *in vivo* single-cell CRISPR Perturb-seq data with a tri-algorithmic directed network discovery ensemble (NOTEARS, GES, and RCI-NB) to establish a transparent two-tier regulatory architecture:

- **Tier 1 (Direct CRISPR Interventional Network)**: 130 high-confidence directed interactions empirically supported under targeted *in vivo* CRISPR knockout conditioning (`|Δμ| > 0.1 SD`, two-sided Mann–Whitney *U* `α = 0.01`) via RCI-NB.
- **Tier 2 (Global Structural Consensus DAG Network)**: 490 directed edges across the 500-gene regulatory space retained by weighted ensemble consensus (`0.4·NOTEARS + 0.3·GES + 0.3·RCI-NB`, `τ ≥ 0.50`).

The framework prioritizes key candidate regulatory hubs (*Eef1a1, Psmb8, Flt1, Vim, Cenpa*) and resolves 11,916 radiotherapy-associated co-expression rewiring events.

```
                              CRISPR Perturb-seq
                           (GL261 & SB28 Models)
                                     │
                                     ▼
                    ┌───────────────────────────────────┐
                    │  Phase I: Quality Control & SCT   │ (R - Seurat)
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │  Phase II: Perturbation Mapping   │ (Python - Scanpy)
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │  Phase III: Causal Discovery      │ (Python - SciPy)
                    │  (NOTEARS + GES + RCI Consensus)  │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │  Phase IV: Disease-Relevant GRN   │ (Python - NetworkX)
                    │  (Hub Prioritization & Enrichment)│
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │  Phase V: Treatment Rewiring      │ (Python - NetworkX)
                    │  (RT vs. noRT Network Dynamics)   │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │  Phase VI: Multi-Tier Validation  │ (Python & R)
                    │  (GENIE3, TRRUST v2, SB28 Model)  │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌───────────────────────────────────┐
                    │  Phase VII: Human GBM Validation  │ (Python & R)
                    │  (TCGA-GBM, CGGA-693, CGGA-325)   │
                    └───────────────────────────────────┘
```

---

## Key Findings & Benchmark Performance

### 1. Internal Computational Consistency vs. Consensus Network (Table 6)

| Method | AUROC | AUPR | Precision | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| **Consensus framework (proposed)** | **0.999** | **0.554** | **0.555** | **0.710** |
| **GES** | 0.999 | 0.491 | 0.491 | 0.659 |
| **NOTEARS** | 0.999 | 0.411 | 0.411 | 0.583 |
| **GENIE3** | 0.945 | 0.019 | 0.020 | 0.039 |
| **RCI-NB** | 0.500 | 0.002 | 0.000 | 0.000 |
| **SCENIC** | 0.000 | 0.000 | 0.000 | 0.000 |

### 2. Biological Ground-Truth Validation Against TRRUST v2 (Table 7)

| Algorithm | AUROC | AUPR | Precision | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Consensus** | 0.51533 | 0.00056 | **0.00612** *(7.9× vs. GENIE3)* | **0.01031** |
| **GES** | 0.52519 | 0.00062 | 0.00501 | 0.00917 |
| **NOTEARS** | 0.51936 | 0.00050 | 0.00336 | 0.00623 |
| **GENIE3** | 0.55423 | 0.00045 | 0.00077 | 0.00154 |
| **RCI-NB** | 0.49974 | 0.00037 | 0.00000 | 0.00000 |
| **SCENIC** | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

### 3. External Cross-Lineage Validation (SB28 Model, 14,116 Cells) & Hubs

- **SB28 Cross-Lineage Conservation:** **126 conserved directed edges** (**25.7%** of GL261 consensus edges; **42.7%** within the 377 shared gene subspace), corresponding to **16.2-fold enrichment** over chance (*P* = `1.81 × 10⁻¹¹⁶`; Jaccard = `0.031`, Precision = `0.257`, Recall = `0.034`, F1 = `0.060`).
- **Prioritized Candidate Regulatory Hubs:** *Eef1a1*, *Psmb8*, *Flt1*, *Vim*, *Cenpa* (significantly enriched for cytokine-mediated and inflammatory signaling).
- **Radiotherapy Rewiring:** **11,916** dynamically rewired co-expression edges (`|r| > 0.25`) identified between irradiated (RT) and untreated (noRT) tumor microenvironments (led by *Hsph1* connectivity gains and *Akr1b3*/*Sp110* losses) while preserving core hub hierarchy.

### 4. Cross-Species Human GBM Validation (`TCGA-GBM`, `CGGA-693`, `CGGA-325`; n = 542 GBM)

- **Regulatory Edge Conservation:** Mapped murine Tier 2 edges exhibited significantly higher human co-expression correlation magnitudes than 3,000 random background pairs across **TCGA-GBM** (`n = 154`, mean `|r| = 0.449`, *P* = `8.49 × 10⁻⁶⁰`), **CGGA-693** (`n = 249`, mean `|r| = 0.632`, *P* = `5.22 × 10⁻⁵⁰`), and **CGGA-325** (`n = 139`, mean `|r| = 0.465`, *P* = `6.84 × 10⁻⁵³`), with Tier 2 exceeding Tier 1 in every cohort (*P* ≤ `5.29 × 10⁻⁷`).
- **GBM Overexpression, WHO Grade Progression & Recurrence:** `PSMB8`, `VIM`, and `CENPA` were overexpressed in GBM vs. non-tumor brain across all three cohorts (`FDR ≤ 2.11 × 10⁻⁴`); `VIM`, `CENPA`, `PSMB8`, `JUNB`, `SP110`, and `AKR1B1` escalated across WHO Grades II–IV (`FDR ≤ 0.0070`); `VIM`, `NR4A1`, `SP110`, `JUNB`, and `AKR1B1` were upregulated in recurrent vs. primary GBM (`CGGA-693`, `FDR ≤ 0.038`).
- **Radiotherapy-Stratified Survival Risk:** `HSPH1` stratified adverse overall survival specifically in radiotherapy-treated **TCGA-GBM** (`n = 124`, Cox `HR = 1.78`, *P* = `0.0054`; age/sex-adjusted *P* = `0.0103`), `VIM` predicted shorter survival in both **CGGA-693** (`RT+ HR = 1.13`, *P* = `0.0221`) and **CGGA-325** (`RT+ HR = 1.27`, *P* = `0.0129`), and `AKR1B1` (`HR = 1.91`, *P* = `0.0161`) and `CENPA` (`HR = 1.30`, *P* = `0.0297`) predicted adverse post-radiotherapy survival in **CGGA-325**.

---

## Repository Structure

```
├── Phase I Preprocessing.R                     # Phase I: Seurat QC, SCTransform & HVG selection
├── Phase I-B SB28 Preprocessing.R              # Phase I-B: Independent SB28 model preprocessing
├── Phase II Perturbation Mapping.py            # Phase II: Barcode mapping & intervention matrix
├── Phase II Perturbation Mapping.ipynb         # Phase II: Jupyter Notebook
├── Phase III Causal Network Inference.py       # Phase III: NOTEARS, GES, RCI & ensemble learning
├── Phase III Causal Network Inference.ipynb    # Phase III: Jupyter Notebook
├── Phase IV Gene Regulatory Network Extraction.py  # Phase IV: Hub ranking & GO/KEGG enrichments
├── Phase IV Gene Regulatory Network Extraction.ipynb # Phase IV: Jupyter Notebook
├── Phase V Treatment Context Analysis.py       # Phase V: RT vs noRT network rewiring & trajectories
├── Phase V Treatment Context Analysis.ipynb    # Phase V: Jupyter Notebook
├── Phase VI Benchmarking and Validation.py     # Phase VI: GENIE3, SB28 & TRRUST v2 validation
├── Phase VI Benchmarking and Validation.ipynb  # Phase VI: Jupyter Notebook
├── Phase VI-B Validation and Publication Figures.R # Phase VI-B: R publication figures & panels
├── Phase VII Human Cohort Validation.py        # Phase VII: TCGA-GBM & CGGA cross-species validation
├── Phase VII Human Cohort Validation.ipynb     # Phase VII: Jupyter Notebook
├── Phase VII-B Human Survival Analysis.R       # Phase VII-B: Cox & KM radiotherapy survival analysis
├── requirements.txt                            # Python package dependencies
├── install_packages.R                          # R package installation script
├── .gitignore                                  # Git ignore rules for large datasets/caches
└── README.md                                   # Comprehensive documentation
```

---

## System Requirements & Prerequisites

- **Operating System:** Linux (Ubuntu 20.04+ recommended), macOS, or Windows 10/11
- **Hardware:**
  - Minimum: 16 GB RAM, 4 CPU cores
  - Recommended: 32 GB RAM, 8+ CPU cores (required for single-shot SCTransform on >100,000 cells)
- **Software Environments:**
  - Python $\ge$ 3.9
  - R $\ge$ 4.2

---

## Installation Guide

### 1. Python Environment Setup

Clone this repository and create a dedicated virtual environment:

```bash
# Create and activate environment
conda create -n causal_gbm python=3.10 -y
conda activate causal_gbm

# Install required Python packages
pip install -r requirements.txt
```

### 2. R Environment Setup

Launch R or run the automated package installer:

```bash
Rscript install_packages.R
```

---

## Data Availability & Preparation

The raw single-cell CRISPR Perturb-seq datasets were generated by Liu et al. (2024) and are publicly accessible through NCBI:
- **BioProject Accession:** `PRJNA1005229`
- **NCBI GEO Accession:** `GSE237062`

Place the processed `.Rds` objects into your local `Dataset/` directory:
- `GL261_integrated_20230619.Rds` (Primary Discovery Cohort: 127,774 cells)
- `SB28_micro4_20230619.Rds` (Independent Validation Cohort)

Human GBM validation cohorts (**TCGA-GBM** RNA-seq, clinical matrix, and TCGA Pan-Cancer Clinical Data Resource survival outcomes via UCSC Xena; **CGGA** `mRNAseq_693`, `mRNAseq_325`, and `CGGA_RNAseq_Control_20` via the CGGA portal) are automatically retrieved into `Dataset/human_cohorts/` when running Phase VII.

*Note on Path Portability:*  
All scripts automatically detect relative directory layouts (`./Dataset` and `./outputs`). Alternatively, you may set custom locations via environment variables:
```bash
export GBM_DATA_PATH="/path/to/Dataset"
export GBM_OUTPUT_PATH="/path/to/outputs"
```

---

## Execution Guide

Run each phase sequentially from the command line or open the corresponding Jupyter notebooks:

```bash
# Phase I: Data Preprocessing & Quality Control (R)
Rscript "Phase I Preprocessing.R"

# Phase I-B: Independent Validation Model Preprocessing (R)
Rscript "Phase I-B SB28 Preprocessing.R"

# Phase II: Perturbation Mapping & Cell-State Assignment (Python)
python "Phase II Perturbation Mapping.py"

# Phase III: Causal Discovery via NOTEARS, GES, & RCI (Python)
python "Phase III Causal Network Inference.py"

# Phase IV: Causal GRN Extraction & Hub Prioritization (Python)
python "Phase IV Gene Regulatory Network Extraction.py"

# Phase V: Treatment Context Rewiring Analysis (Python)
python "Phase V Treatment Context Analysis.py"

# Phase VI: Computational Benchmarking & Validation (Python)
python "Phase VI Benchmarking and Validation.py"

# Phase VI-B: Publication Figures & Cross-Phase Integration (R)
Rscript "Phase VI-B Validation and Publication Figures.R"

# Phase VII: Human GBM Cross-Species Validation (TCGA-GBM, CGGA-693, CGGA-325) (Python)
python "Phase VII Human Cohort Validation.py"

# Phase VII-B: Human Radiotherapy-Stratified Survival Analysis (R)
Rscript "Phase VII-B Human Survival Analysis.R"
```

---

## Citation

If you use this codebase, methodology, or inferred networks in your research, please cite:

```bibtex
@article{faroque2026perturbation,
  title={A Perturbation-Guided Ensemble Machine Learning Framework Identifies Candidate Regulatory Hubs and Radiotherapy-Associated Network Rewiring in Glioblastoma},
  author={Faroque, Omar and Jannaty, Mst. Homayra and Bappi, Md. Zakariya Alam and Biswas, Suman},
  note={Manuscript submitted for publication},
  year={2026}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).
