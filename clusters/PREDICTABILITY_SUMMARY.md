# Predictability Analysis: Summary

## Overview

This analysis assesses how well cluster membership (K=3) can be predicted using sociodemographic variables as a form of explanatory validation and to inform potential targeting strategies.

## Analysis Components

### 1. Multinomial Logistic Regression ✓
- **Purpose**: Estimate relative risk ratios for sociodemographic factors
- **Performance**: Macro F1 = 0.339, Balanced Accuracy = 0.394
- **Output**: `multinomial_regression_results.csv`

### 2. Random Forest Classifier ✓
- **Purpose**: Capture non-linear associations
- **Performance**: Macro F1 = 0.347, Balanced Accuracy = 0.378
- **Output**: `random_forest_importance.csv`

### 3. Model Evaluation ✓
- **Metrics**: F1 score, balanced accuracy, precision, recall, confusion matrix
- **Per-cluster analysis**: Identifies well/moderately/poorly predicted clusters
- **Output**: `cluster_prediction_evaluation.csv`

### 4. Visualizations ✓
- Confusion matrices for both models
- Variable importance plot (random forest)
- Per-cluster performance comparison
- **Outputs**: `predictability_confusion_matrices.png`, `predictability_feature_importance.png`, `predictability_per_cluster_performance.png`

## Key Findings

### Overall Performance
- **Modest predictive performance**: Both models achieve F1 < 0.45, indicating that sociodemographic factors alone provide limited ability to predict utilisation patterns
- **Interpretation**: This reflects the complexity of health care utilisation, which is influenced by factors beyond sociodemographic characteristics

### Cluster-Level Predictability

| Cluster | N (%) | F1 Score | Predictability | Interpretation |
|---------|-------|----------|----------------|----------------|
| 0 | 2,924 (42.1%) | 0.408 | Moderate | Sociodemographic factors can identify a substantial proportion |
| 1 | 3,262 (47.0%) | 0.428 | Moderate | Best predictability; higher precision (0.513) |
| 2 | 760 (10.9%) | 0.205 | Poor | Low precision (0.139); not easily explained by sociodemographics alone |

### Key Predictors

**Random Forest (Top 5):**
1. Age (importance: 0.327)
2. Parity (importance: 0.187)
3. Region 2 (importance: 0.104)
4. Wealth: Richer (importance: 0.063)
5. Residence: Urban (importance: 0.058)

**Multinomial Logistic Regression (Key RRRs):**
- **Cluster 1 vs. 0**: Region 2 (RRR: 0.790), Poorest wealth (RRR: 0.884), Urban residence (RRR: 0.891), Secondary education (RRR: 1.122)
- **Cluster 2 vs. 0**: All education levels show lower risk (RRR: 0.495-0.612), with strongest for no education (RRR: 0.495)

## Implications

### For Targeting Strategies
1. **Clusters 0 and 1 (89.1% of sample)**: Moderate predictability suggests partial identification possible, but targeting based solely on sociodemographics would miss substantial proportions
2. **Cluster 2 (10.9% of sample)**: Poor predictability indicates that interventions cannot rely solely on sociodemographic screening; may require comprehensive assessment or universal approaches
3. **Age and parity**: Strongest predictors despite not showing direct associations in external validation, suggesting importance of interactions

### For Interpretation
- Results support that clusters reflect meaningful structural patterns
- Modest performance reflects complexity of health care utilisation
- Differential predictability provides insights for targeting
- Findings reinforce value of unsupervised learning approach

## Generated Files

### Data Files
- `multinomial_regression_results.csv` - Relative risk ratios and coefficients
- `random_forest_importance.csv` - Feature importance scores
- `cluster_prediction_evaluation.csv` - Detailed per-cluster performance metrics

### Visualizations
- `predictability_confusion_matrices.png` - Confusion matrices for both models
- `predictability_feature_importance.png` - Top 15 most important predictors
- `predictability_per_cluster_performance.png` - F1 scores by cluster for both models

### Documentation
- `PREDICTABILITY_MANUSCRIPT_TEXT.md` - Ready-to-use manuscript text
- `PREDICTABILITY_SUMMARY.md` - This file

## Manuscript Integration

See `PREDICTABILITY_MANUSCRIPT_TEXT.md` for:
- Complete Results subsection text
- Statistical summary tables
- Interpretation guidelines
- Limitations and strengths discussion
- Notes for manuscript placement

## Script

All analyses were performed using:
- `06_predictability_analysis.py`

This script includes:
- Data preparation (encoding categorical variables)
- Multinomial logistic regression with relative risk ratios
- Random forest classifier
- Comprehensive evaluation metrics
- Publication-ready visualizations
- Clear separation of modeling and evaluation steps

---

*Analysis completed: [Date]*
*Script: `06_predictability_analysis.py`*
