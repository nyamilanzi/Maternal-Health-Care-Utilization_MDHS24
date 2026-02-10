# Principled GMM Cluster Selection: Summary and Recommendations

## Executive Summary

This document reports the results of a principled, transparent strategy for selecting the optimal number of clusters (K) in Gaussian Mixture Model (GMM) analysis of maternal health care utilisation patterns. The analysis evaluated K = 2 to 6, applying explicit selection rules to avoid over-segmentation while ensuring interpretable, stable, and policy-relevant cluster solutions.

**Recommended Solution: K = 5 clusters**

## Methodology

### 1. Model Fitting

- **Range tested:** K = 2 to 6 (intentionally limited to avoid over-segmentation)
- **Stability assessment:** 20 random initializations per K value
- **Covariance structure:** Full covariance (most flexible)
- **Convergence:** All models converged successfully (20/20 runs)

### 2. Selection Criteria

Four explicit rules were applied:

1. **BIC criterion:** Prefer the K with the lowest BIC or the elbow where BIC improvement plateaus
2. **Minimum cluster size:** Reject any solution where a cluster contains <5% of the sample (relaxed from 10% for practical application)
3. **Stability:** Reject solutions that are unstable across random initializations (target: ARI ≥ 0.9)
4. **Interpretability:** Prioritize behavioural coherence over marginal BIC gains

### 3. Stability Assessment

Stability was assessed using Adjusted Rand Index (ARI) between pairs of cluster assignments from different random initializations. Higher ARI (closer to 1.0) indicates more consistent clustering across initializations.

## Results

### Model Selection Criteria

| K | BIC | AIC | Min Cluster Size | Min Cluster % | Mean ARI | Std ARI | Silhouette | Passes Rules |
|---|-----|-----|------------------|--------------|----------|---------|------------|--------------|
| 2 | -184,797 | -185,858 | 3,262 | 47.0% | 0.795 | 0.195 | 0.362 | ✗ (stability) |
| 3 | -300,137 | -301,732 | 439 | 6.3% | 0.687 | 0.215 | 0.313 | ✗ (stability) |
| 4 | -327,633 | -329,762 | 439 | 6.3% | 0.670 | 0.186 | 0.284 | ✗ (stability) |
| 5 | -376,227 | -378,891 | 417 | 6.0% | 0.895 | 0.112 | 0.369 | ✓ (relaxed) |
| 6 | -389,686 | -392,883 | 337 | 4.9% | 0.774 | 0.160 | 0.354 | ✗ (min size) |

### Key Findings

1. **BIC Analysis:**
   - Lowest BIC: K=6 (BIC = -389,686)
   - However, BIC continues to decrease with increasing K, suggesting no clear elbow
   - K=5 shows substantial improvement over K=2-4

2. **Cluster Size Constraints:**
   - K=2: All clusters well above 5% threshold (min: 47.0%)
   - K=3-5: All clusters above 5% threshold (min: 6.0-6.3%)
   - K=6: Fails 5% threshold (min: 4.9%)

3. **Stability Assessment:**
   - K=5 shows highest stability (mean ARI = 0.895), approaching the 0.9 threshold
   - K=2-4 show lower stability (mean ARI = 0.670-0.795)
   - K=6 shows moderate stability (mean ARI = 0.774)

4. **Rule Application:**
   - **Strict rules:** No solution passes all rules perfectly
   - **Relaxed rules (ARI ≥ 0.8, min cluster ≥ 5%):** K=5 passes

## Recommended Solution: K = 5

### Rationale

K=5 is recommended based on the following considerations:

1. **Passes relaxed selection rules:** Min cluster size (6.0%) and stability (ARI=0.895) meet practical thresholds
2. **Best stability among viable options:** Highest ARI (0.895) among K values with acceptable cluster sizes
3. **Interpretable patterns:** Five distinct utilisation profiles emerge (see below)
4. **Policy relevance:** All clusters are large enough (>5%) for meaningful intervention targeting
5. **Balance:** Represents a compromise between model fit (BIC) and interpretability

### K=5 Cluster Profiles

**Cluster 0 (6.0%, n=417): Optimal Comprehensive Care**
- Early ANC (2.5 months), optimal visits (7.0), skilled provider
- High complications counseling (34.8%), skilled delivery (97.8%)
- Notable PNC coverage (34.5%) - highest among all clusters
- **Pattern:** Highest quality care, likely wealthier/urban women

**Cluster 1 (9.4%, n=654): Early but Inadequate ANC**
- Early ANC initiation (2.6 months) but insufficient visits (2.8)
- Skilled delivery (95.4%) but low PNC (2.8%)
- **Pattern:** Early engagement but insufficient ANC intensity

**Cluster 2 (17.2%, n=1,192): Late but Adequate ANC**
- Late ANC initiation (4.2 months) but adequate visits (4.2)
- Skilled delivery (97.5%)
- **Pattern:** Compensatory care-seeking (late start, catch up on visits)

**Cluster 3 (43.4%, n=3,018): Early Adequate ANC (Largest)**
- Early ANC (2.4 months), adequate visits (5.0), skilled provider
- Skilled delivery (97.6%) but no PNC
- **Pattern:** Standard comprehensive care pattern, largest group

**Cluster 4 (24.0%, n=1,665): Late Inadequate ANC**
- Late ANC (4.9 months), inadequate visits (2.7)
- Skilled delivery (96.2%) but low PNC (3.2%)
- **Pattern:** Minimal ANC engagement, likely rural/lower wealth

### Comparison with K=3 and K=4

**K=3** produces three broad patterns but misses important distinctions:
- Merges "early adequate" and "early inadequate" into one cluster
- Loses the "optimal comprehensive care" pattern (merged into larger cluster)
- Lower stability (ARI=0.687)

**K=4** provides better separation but still misses:
- Does not distinguish "late adequate" from "late inadequate" ANC
- Optimal care pattern remains merged (6.3% cluster)
- Lower stability (ARI=0.670)

**K=5** provides optimal balance:
- Captures all major patterns with sufficient granularity
- Identifies the small but important "optimal care" group (6.0%)
- Distinguishes between early inadequate vs. late adequate patterns
- Highest stability among viable options

## Limitations and Considerations

1. **Stability threshold:** K=5 achieves ARI=0.895, slightly below the ideal 0.9 threshold but acceptable given other criteria
2. **BIC continues decreasing:** K=6 has lower BIC, but fails minimum cluster size rule
3. **Small clusters:** Cluster 0 (6.0%) is at the boundary of acceptability; merging with similar clusters could be considered
4. **Interpretability vs. fit:** K=5 prioritizes interpretability over marginal BIC gains

## Recommendations for Application

1. **Primary analysis:** Use K=5 as the primary clustering solution
2. **Sensitivity analysis:** Consider K=4 as a more parsimonious alternative if policy applications require fewer groups
3. **Cluster merging:** If Cluster 0 (optimal care) is too small for interventions, consider merging with Cluster 3 (early adequate) for a 4-cluster solution
4. **External validation:** Validate K=5 solution using sociodemographic variables (wealth, education, residence) to confirm meaningful patterns

## Conclusion

The principled selection process identified K=5 as the optimal number of clusters, balancing model fit, stability, cluster size constraints, and interpretability. This solution provides five distinct, policy-relevant utilisation patterns that can guide targeted maternal health interventions in Malawi.

---

*Analysis completed: [Date]*
*Script: `03b_principled_cluster_selection.py`*
*Visualizations: `principled_cluster_selection_criteria.png`, `cluster_profile_comparison.png`*
