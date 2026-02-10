# Unsupervised Learning Analysis of Maternal Health Care Utilisation Patterns

## Overview

This folder contains a complete unsupervised learning analysis pipeline for identifying distinct patterns of maternal health care utilisation across the continuum of care (antenatal, delivery, and postnatal) using DHS survey data from Malawi.

## Analysis Structure

The analysis consists of 6 sequential scripts:

1. **01_data_preparation.py** - Constructs maternal care utilisation features from DHS data
2. **02_feature_standardization.py** - Standardizes features for clustering
3. **03_gmm_clustering.py** - Applies Gaussian Mixture Model clustering
4. **04_hdbscan_clustering.py** - Applies HDBSCAN density-based clustering
5. **05_cluster_comparison.py** - Compares methods and performs external validation
6. **06_visualizations.py** - Creates comprehensive visualizations

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Complete Analysis

```bash
python 00_run_all_analysis.py
```

Or run scripts individually:

```bash
python 01_data_preparation.py
python 02_feature_standardization.py
python 03_gmm_clustering.py
python 04_hdbscan_clustering.py
python 05_cluster_comparison.py
python 06_visualizations.py
```

## Output Files

### Data Files
- `clustering_features.csv` - Raw utilisation features
- `clustering_features_scaled.csv` - Standardized features
- `sociodemographic_validation.csv` - External validation variables

### Clustering Results
- `gmm_cluster_assignments.csv` - GMM cluster labels
- `hdbscan_cluster_assignments.csv` - HDBSCAN cluster labels
- `final_cluster_assignments.csv` - Selected solution
- `gmm_model.pkl` - Saved GMM model
- `hdbscan_model.pkl` - Saved HDBSCAN model

### Analysis Results
- `gmm_model_selection_results.csv` - GMM parameter selection
- `hdbscan_parameter_selection_results.csv` - HDBSCAN parameter selection
- `cluster_comparison_summary.csv` - Method comparison
- `detailed_cluster_profiles.csv` - Cluster utilisation profiles

### Visualizations
- `cluster_profiles_heatmap.png` - Utilisation patterns by cluster
- `cluster_pca_visualization.png` - PCA plot with cluster colors
- `cluster_umap_visualization.png` - UMAP plot (if available)
- `cluster_wealth_distribution.png` - Wealth patterning
- `cluster_education_distribution.png` - Education patterning
- `cluster_residence_distribution.png` - Urban/rural patterning

### Manuscript
- `manuscript.md` - Full academic manuscript (to be completed with results)

## Key Features

- **No sociodemographic variables in clustering** - Only used for external validation
- **Mixed feature types** - Handles both continuous and binary variables appropriately
- **Comprehensive validation** - Internal (silhouette, BIC/AIC) and external (sociodemographic associations)
- **Reproducible** - All random seeds set, fully documented code
- **Policy-relevant** - Focus on interpretability and actionable insights

## Notes

- Analysis uses the compressed DHS dataset: `MWIR81FL_compressed.dta`
- Complete case analysis (missing data excluded)
- All scripts include detailed comments explaining analytical decisions
- Manuscript follows standard academic format for health services research journals
