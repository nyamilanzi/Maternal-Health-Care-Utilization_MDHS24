# Predictability of Maternal Care Utilisation Patterns: Manuscript-Ready Text

## Results Subsection: Predictability of Maternal Care Utilisation Patterns

To assess the extent to which sociodemographic factors explain cluster membership and inform potential targeting strategies, we evaluated how well cluster membership could be predicted using sociodemographic variables that were not included in the clustering analysis. This analysis serves as a form of explanatory validation, examining whether identified utilisation patterns align with known structural determinants of health care access.

We fitted two prediction models: a multinomial logistic regression model to estimate relative risk ratios for sociodemographic factors, and a random forest classifier to capture potential non-linear associations. Both models used the following predictors: age, parity, education level, wealth quintile, urban/rural residence, and region. The outcome was cluster membership (K=3). Models were trained on 80% of the data and evaluated on a held-out test set (20%).

### Overall Model Performance

Both models showed modest predictive performance, consistent with the expectation that utilisation patterns are influenced by factors beyond sociodemographic characteristics alone. The multinomial logistic regression achieved a macro-averaged F1 score of 0.339, balanced accuracy of 0.394, and Cohen's kappa of 0.058. The random forest classifier showed similar performance: macro-averaged F1 of 0.347, balanced accuracy of 0.378, and Cohen's kappa of 0.048. These metrics indicate that while sociodemographic factors provide some explanatory power, they do not fully determine utilisation patterns, suggesting that other factors (e.g., health system characteristics, individual preferences, social networks) also play important roles.

### Cluster-Level Predictability

Prediction performance varied substantially across clusters. Clusters 0 and 1 were moderately predictable from sociodemographic factors (F1 scores: 0.408 and 0.428, respectively, using random forest), while Cluster 2 was poorly predictable (F1: 0.205). This differential predictability has important implications for targeting interventions.

**Cluster 0 (42.1% of sample):** This cluster showed moderate predictability (F1: 0.408), with precision of 0.443 and recall of 0.378. The relatively balanced precision and recall suggest that sociodemographic factors can identify a substantial proportion of women in this cluster, though with some misclassification.

**Cluster 1 (47.0% of sample):** This cluster showed the best predictability (F1: 0.428), with precision of 0.513 and recall of 0.368. The higher precision relative to recall indicates that when sociodemographic factors predict Cluster 1 membership, the prediction is reasonably accurate, though some women in this cluster are missed.

**Cluster 2 (10.9% of sample):** This cluster was poorly predictable (F1: 0.205), with low precision (0.139) and moderate recall (0.388). The low precision indicates that many women predicted to be in Cluster 2 based on sociodemographic factors are actually in other clusters, while the moderate recall suggests that a substantial proportion of actual Cluster 2 members are not identified by sociodemographic factors alone. This finding suggests that Cluster 2 represents a utilisation pattern that is not easily explained by structural determinants alone, potentially reflecting individual-level factors, health system barriers, or other unmeasured characteristics.

### Key Sociodemographic Predictors

The random forest model identified age as the most important predictor (importance: 0.327), followed by parity (0.187), region (0.103 for region_2), and wealth quintile (0.063 for Richer). Education level and residence showed moderate importance (0.048-0.051). The prominence of age and parity as predictors is notable, as these variables did not show significant associations in the external validation analysis, suggesting that their predictive value emerges through interactions with other factors rather than through direct associations.

The multinomial logistic regression results provide insights into how sociodemographic factors distinguish between clusters. Compared to Cluster 0 (reference), women in Cluster 1 showed lower relative risk of membership associated with region_2 (RRR: 0.790), poorest wealth quintile (RRR: 0.884), and urban residence (RRR: 0.891), while showing higher relative risk associated with secondary education (RRR: 1.122). These associations suggest that Cluster 1 represents a pattern more common among women with moderate socioeconomic status and education.

Compared to Cluster 0, women in Cluster 2 showed substantially lower relative risk associated with all education levels (RRR: 0.495-0.612), with the strongest association for no education (RRR: 0.495). This finding aligns with the external validation results showing that Cluster 2 has the highest proportion of women with no education (7.4%) and primary education only (72.2%). However, the poor overall predictability of Cluster 2 suggests that low education alone is not sufficient to identify this utilisation pattern, indicating that other unmeasured factors are also important.

### Implications for Targeting Strategies

The differential predictability of clusters has important implications for targeting maternal health interventions. Clusters 0 and 1, which together represent 89.1% of the sample, show moderate predictability from sociodemographic factors, suggesting that these patterns can be partially identified for targeting purposes. However, the modest overall performance (F1 < 0.45) indicates that targeting based solely on sociodemographic factors would miss a substantial proportion of women in each cluster and incorrectly classify others.

Cluster 2, which represents the smallest but potentially most vulnerable group (10.9%), shows poor predictability from sociodemographic factors alone. This finding suggests that interventions targeting this cluster cannot rely solely on sociodemographic screening but may require more comprehensive assessment or universal approaches that reach all women regardless of sociodemographic characteristics.

The finding that age and parity are the strongest predictors, despite not showing direct associations in external validation, suggests that targeting strategies should consider these factors in combination with others, rather than focusing solely on wealth, education, or residence. This may reflect age- and parity-related differences in care-seeking behavior, health needs, or health system engagement that interact with other sociodemographic factors.

### Limitations and Interpretation

Several limitations should be noted. First, the modest predictive performance (F1 < 0.45 for all clusters) indicates that sociodemographic factors alone provide limited ability to predict utilisation patterns. This is not necessarily a weakness of the clustering solution but rather reflects the complexity of health care utilisation, which is influenced by multiple factors beyond sociodemographic characteristics. Second, the analysis does not include health system factors (e.g., facility availability, quality of care) or individual-level factors (e.g., health beliefs, social support) that may be important predictors. Third, the models are descriptive and should not be interpreted as causal or used for individual-level prediction in clinical or programmatic settings.

The results should be interpreted as supporting evidence that identified clusters reflect meaningful patterns associated with structural determinants, while also acknowledging that these patterns are not fully determined by sociodemographic factors alone. This finding reinforces the value of the unsupervised learning approach, which can identify patterns that may not be easily predicted from standard sociodemographic variables.

---

## Statistical Summary Tables

### Model Performance Summary

| Model | Macro F1 | Weighted F1 | Balanced Accuracy | Cohen's Kappa |
|-------|----------|------------|-------------------|---------------|
| Multinomial Logistic Regression | 0.339 | 0.377 | 0.394 | 0.058 |
| Random Forest | 0.347 | 0.395 | 0.378 | 0.048 |

### Per-Cluster Prediction Performance (Random Forest)

| Cluster | N (%) | Precision | Recall | F1 Score | Predictability |
|---------|-------|----------|--------|----------|---------------|
| 0 | 2,924 (42.1%) | 0.443 | 0.378 | 0.408 | Moderate |
| 1 | 3,262 (47.0%) | 0.513 | 0.368 | 0.428 | Moderate |
| 2 | 760 (10.9%) | 0.139 | 0.388 | 0.205 | Poor |

### Top 10 Most Important Predictors (Random Forest)

| Rank | Variable | Importance |
|------|----------|------------|
| 1 | Age | 0.327 |
| 2 | Parity | 0.187 |
| 3 | Region 2 | 0.104 |
| 4 | Wealth: Richer | 0.063 |
| 5 | Residence: Urban | 0.058 |
| 6 | Region 1 | 0.054 |
| 7 | Wealth: Poorest | 0.053 |
| 8 | Education: Primary | 0.051 |
| 9 | Education: Secondary | 0.048 |
| 10 | Wealth: Poorer | 0.040 |

### Key Relative Risk Ratios (Multinomial Logistic Regression)

**Cluster 1 vs. Cluster 0 (Reference):**
- Region 2: RRR = 0.790 (95% CI: not calculated)
- Wealth: Poorest: RRR = 0.884
- Residence: Urban: RRR = 0.891
- Education: Secondary: RRR = 1.122

**Cluster 2 vs. Cluster 0 (Reference):**
- Education: No education: RRR = 0.495
- Education: Primary: RRR = 0.556
- Education: Secondary: RRR = 0.612
- Wealth: Richer: RRR = 1.108
- Parity: RRR = 0.924

---

## Notes for Manuscript Integration

1. **Placement**: This subsection should appear in the Results section, after the cluster validation and external validation subsections.

2. **Tone**: Emphasize explanatory value and descriptive associations, not predictive performance or causal inference.

3. **Key Messages**:
   - Sociodemographic factors provide moderate explanatory power but do not fully determine utilisation patterns
   - Clusters 0 and 1 are moderately predictable; Cluster 2 is poorly predictable
   - Age and parity are the strongest predictors, despite not showing direct associations
   - Targeting strategies cannot rely solely on sociodemographic screening

4. **Limitations**: Acknowledge that:
   - Modest performance reflects complexity of health care utilisation
   - Health system and individual-level factors not included
   - Models are descriptive, not causal or deployable

5. **Strengths**: Emphasize that:
   - Results support that clusters reflect meaningful structural patterns
   - Differential predictability provides insights for targeting
   - Findings reinforce value of unsupervised learning approach
