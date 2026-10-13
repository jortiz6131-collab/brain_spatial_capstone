# Brain Development Spatial Transcriptomics Capstone

## Project Analysis Log

This document records the major computational steps, scientific decisions,
outputs, findings, and limitations of the capstone project.

---

## Major Step 1: Reproducible Environment and CELLxGENE Dataset Inventory

**Date:** October 9, 2026

### Objective

Establish a reproducible bioinformatics environment and verify access to the
selected CELLxGENE human cortical-development dataset.

### What Was Done

- Configured Visual Studio Code to operate through Ubuntu using WSL 2.
- Created and activated the Conda environment `brain_spatial_core`.
- Verified Python, Git, and the required single-cell and spatial-analysis packages.
- Queried the CELLxGENE Census dataset catalog.
- Identified the selected prenatal and postnatal human cortical-development dataset.
- Saved the dataset inventory and exact CELLxGENE Census release.

### Software and Versions

- Python: 3.11.17
- CELLxGENE Census package: 1.18.0
- CELLxGENE Census release: 2025-11-08
- Operating environment: Ubuntu through WSL 2
- Development environment: Visual Studio Code

### Dataset Identified

- Dataset title: Single-cell analysis of prenatal and postnatal human cortical development
- Dataset ID: `1a38e762-2465-418f-b81c-6a4bce261c34`
- Collection ID: `bacccb91-066d-4453-b70e-59de0b4598cd`
- Total cells or nuclei: 709,372

### Files Produced

- `scripts/01_cellxgene_inventory.py`
- `data/metadata/cellxgene_developmental_datasets.csv`
- `data/metadata/cellxgene_census_version.txt`
- `environment.yml`
- `requirements-lock.txt`

### Rationale

Dataset metadata was examined before downloading the expression matrix to
confirm dataset identity, accessibility, size, and suitability. Recording the
Census release and software versions supports computational reproducibility.

### Limitations and Notes

The expression matrix has not yet been downloaded or analyzed. The reported
cell count describes the complete dataset and may decrease after quality
control, eligibility filtering, and removal of duplicated or unsuitable
observations.

### Report Placement

This information will support the Methods sections describing computational
environment, data sources, software reproducibility, and initial dataset
selection.