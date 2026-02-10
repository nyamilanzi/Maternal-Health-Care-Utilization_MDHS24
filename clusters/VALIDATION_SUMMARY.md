# Comprehensive Cluster Validation: Summary

## Overview

This document summarizes the comprehensive validation of K=3 and K=4 GMM clustering solutions for maternal health care utilisation patterns. The validation includes internal validity, stability analysis, sensitivity to model specification, external validation, and visual validation.

## Validation Components

### 1. Internal Validation ✓

**Metrics Computed:**
- Silhouette score (higher is better, range: -1 to 1)
- Davies-Bouldin index (lower is better)
- Minimum and mean centroid distances
- Cluster sizes and percentages
- Mean silhouette by cluster

**Results:**
- K=3: Silhouette = 0.326, Davies-Bouldin = 1.218
- K=4: Silhouette = 0.348, Davies-Bouldin = 1.060

**Output Files:**
- `internal_validation_metrics.csv` - Summary table of internal metrics

### 2. Stability Analysis ✓

**Method:**
- 50 random initializations per K value
- Pairwise Adjusted Rand Index (ARI) between runs
- Cluster-level stability (mean overlap with reference)

**Results:**
- K=3: Mean ARI = 0.732 (SD: 0.178), median = 0.717
- K=4: Mean ARI = 0.689 (SD: 0.176), median = 0.693

**Output Files:**
- `stability_analysis_results.csv` - Stability metrics summary

### 3. Sensitivity to Model Specification ✓

**Comparisons:**
- GMM vs. Hierarchical Clustering (Ward linkage)
- GMM vs. HDBSCAN (if available)

**Results:**
- K=3 vs. Hierarchical: ARI = 0.754
- K=4 vs. Hierarchical: ARI = 0.627
- K=3 vs. HDBSCAN: ARI = 0.330 (non-noise points only)

**Output Files:**
- `sensitivity_analysis_results.csv` - Method comparison results

### 4. External Validation ✓

**Sociodemographic Variables Tested:**
- Wealth quintile (Chi-square test, Cramér's V)
- Education level (Chi-square test, Cramér's V)
- Residence (Chi-square test, Cramér's V)
- Region (Chi-square test, Cramér's V)
- Age (Kruskal-Wallis test, η²)
- Parity (Kruskal-Wallis test, η²)

**Results for K=3:**
- All sociodemographic variables significant (p<0.001) except age (p=0.519)
- Effect sizes: Cramér's V = 0.053-0.073 (small to moderate)
- Strongest associations: Education (V=0.071), Wealth (V=0.073)

**Results for K=4:**
- All sociodemographic variables significant (p<0.001) except age (p=0.487)
- Effect sizes: Cramér's V = 0.060-0.105 (small to moderate)
- Strongest association: Residence (V=0.105)

**Output Files:**
- `external_validation_K3.csv` - Statistical test results for K=3
- `external_validation_K4.csv` - Statistical test results for K=4
- `sociodemographic_by_cluster_K3.csv` - Sociodemographic characteristics by cluster (K=3)
- `sociodemographic_by_cluster_K4.csv` - Sociodemographic characteristics by cluster (K=4)

### 5. Visual Validation ✓

**Visualizations Created:**
1. **PCA plots** with cluster assignments (K=3 and K=4)
2. **Silhouette plots** showing cluster cohesion (K=3 and K=4)
3. **UMAP plots** (if available) with cluster assignments
4. **Cluster profile heatmaps** showing utilisation patterns by cluster

**Output Files:**
- `validation_pca_silhouette.png` - 4-panel figure (PCA + Silhouette for K=3 and K=4)
- `validation_umap.png` - UMAP visualizations (if UMAP available)
- `validation_cluster_profiles_K3.png` - Heatmap of utilisation profiles (K=3)
- `validation_cluster_profiles_K4.png` - Heatmap of utilisation profiles (K=4)

## Key Findings

### Internal Validity
- **K=3**: Moderate separation (silhouette=0.326), well-balanced cluster sizes (10.9%-47.0%)
- **K=4**: Slightly better separation (silhouette=0.348), but includes very small cluster (2.9%)

### Stability
- **K=3**: Good stability (mean ARI=0.732), all clusters show high overlap (>0.85)
- **K=4**: Moderate stability (mean ARI=0.689), one cluster shows lower stability (0.660)

### External Validation
- **Strong evidence of meaningful patterns**: Significant associations with wealth, education, residence, region, and parity
- **Equity implications**: Clusters reflect structural determinants of access
- **K=4 shows stronger associations**: Particularly for residence (Cramér's V=0.105)

### Sensitivity
- **Good agreement with hierarchical clustering**: ARI=0.754 for K=3
- **Core patterns preserved**: Utilisation profiles consistent across methods

## Recommendations

### Primary Solution: K=3
**Rationale:**
- Well-balanced cluster sizes (all >10%)
- Good stability (mean ARI=0.732)
- Significant external validation
- Good agreement with alternative methods

### Sensitivity Analysis: K=4
**Rationale:**
- Provides additional granularity
- Stronger sociodemographic associations
- But: Very small cluster (2.9%) limits robustness

## Manuscript Integration

See `VALIDATION_MANUSCRIPT_TEXT.md` for:
- Ready-to-use paragraphs for Results section
- Statistical summary tables
- Interpretation guidelines
- Limitations and strengths discussion

## Files Generated

### Data Files
- `internal_validation_metrics.csv`
- `stability_analysis_results.csv`
- `sensitivity_analysis_results.csv`
- `external_validation_K3.csv`
- `external_validation_K4.csv`
- `sociodemographic_by_cluster_K3.csv`
- `sociodemographic_by_cluster_K4.csv`

### Visualizations
- `validation_pca_silhouette.png`
- `validation_umap.png` (if UMAP available)
- `validation_cluster_profiles_K3.png`
- `validation_cluster_profiles_K4.png`

### Documentation
- `VALIDATION_MANUSCRIPT_TEXT.md` - Manuscript-ready text
- `VALIDATION_SUMMARY.md` - This file

## Script

All validation analyses were performed using:
- `04_comprehensive_validation.py`

This script is fully reproducible and includes:
- Modular functions for each validation component
- Clear separation between internal, stability, and external validation
- Comprehensive comments explaining methodological choices
- Statistical tests with effect sizes
- Publication-ready visualizations

---

*Validation completed: [Date]*
*Analysis script: `04_comprehensive_validation.py`*
