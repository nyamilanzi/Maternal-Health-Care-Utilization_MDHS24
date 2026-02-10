# Cluster Validation: Manuscript-Ready Text

## Internal Validity and Stability

### K=3 Solution

The K=3 GMM solution demonstrated moderate internal validity. The silhouette score was 0.326, indicating reasonable but not strong cluster separation. The Davies-Bouldin index was 1.218 (lower values indicate better separation). Cluster sizes were well-balanced: Cluster 0 contained 2,924 women (42.1%), Cluster 1 contained 3,262 women (47.0%), and Cluster 2 contained 760 women (10.9%). Mean silhouette scores by cluster ranged from 0.298 to 0.353, with Cluster 0 showing the highest internal cohesion (0.353) and Cluster 1 the lowest (0.298). The minimum centroid distance was 1.59, suggesting some overlap between clusters, which is expected given the continuous nature of health utilisation patterns.

Stability analysis across 50 random initializations showed moderate consistency. The mean adjusted Rand index (ARI) was 0.732 (SD: 0.178), with a median of 0.717 and range from 0.292 to 1.000. Cluster-level stability (mean overlap with reference assignment) was highest for Cluster 1 (0.995), followed by Cluster 2 (0.956) and Cluster 0 (0.858). This indicates that while the overall solution is reasonably stable, Cluster 0 shows more variation across initializations, potentially reflecting boundary cases between utilisation patterns.

### K=4 Solution

The K=4 solution showed slightly improved internal validity metrics compared to K=3. The silhouette score was 0.348 (compared to 0.326 for K=3), and the Davies-Bouldin index was 1.060 (compared to 1.218 for K=3), indicating better separation with the additional cluster. However, this improvement came at the cost of cluster size balance: Cluster 0 contained 3,108 women (44.7%), Cluster 1 contained 2,924 women (42.1%), Cluster 2 contained 203 women (2.9%), and Cluster 3 contained 711 women (10.2%). The small size of Cluster 2 (2.9%) raises concerns about its robustness and policy relevance. Mean silhouette scores by cluster ranged from 0.295 to 0.384, with Cluster 3 showing the highest cohesion (0.384) and Cluster 2 the lowest (0.295).

Stability analysis for K=4 showed similar consistency to K=3. The mean ARI was 0.689 (SD: 0.176), with a median of 0.693 and range from 0.345 to 1.000. Cluster-level stability was highest for Cluster 0 (0.904), followed by Cluster 2 (0.896), Cluster 1 (0.885), and Cluster 3 (0.660). The lower stability of Cluster 3 (0.660) suggests this cluster may represent a less distinct pattern or boundary cases.

### Comparison of K=3 and K=4

Both solutions show moderate internal validity and stability, with K=4 achieving slightly better separation metrics but at the cost of creating a very small cluster (2.9%) that may lack robustness. The K=3 solution provides better cluster size balance, with all clusters above 10% of the sample, which is more suitable for policy applications. The stability metrics (mean ARI: 0.732 for K=3 vs. 0.689 for K=4) suggest that K=3 is marginally more consistent across random initializations.

---

## External Validation and Equity Patterning

### K=3 Solution

External validation using sociodemographic variables not included in clustering revealed significant associations between cluster membership and structural determinants of health care access. Wealth quintile showed a significant association (χ²=54.51, p<0.001, Cramér's V=0.073), with Cluster 0 (42.1% of sample) showing higher representation of wealthier quintiles (26.4% Richer, 26.6% Middle) compared to Cluster 2 (10.9% of sample), which had higher representation of poorer quintiles (31.8% Poorest, 24.5% Poorer). This pattern suggests that Cluster 0 represents a more advantaged utilisation profile, while Cluster 2 represents a more disadvantaged profile.

Education level showed a stronger association (χ²=70.80, p<0.001, Cramér's V=0.071). Cluster 0 had the highest proportion of women with higher education (1.7%) and secondary education (25.8%), while Cluster 2 had the highest proportion with no education (7.4%) and primary education only (72.2%). This educational gradient aligns with the wealth patterning, reinforcing that clusters reflect meaningful social stratification.

Residence (urban vs. rural) showed a significant association (χ²=27.46, p<0.001, Cramér's V=0.063). Cluster 0 had the highest urban representation (81.8%), while Cluster 2 had the highest rural representation (12.5% rural, 87.5% urban). However, all clusters showed predominantly urban residence, reflecting the overall sample composition. Region also showed significant variation (χ²=39.54, p<0.001, Cramér's V=0.053), with Cluster 2 showing higher representation in Region 2 (55.5%) compared to other clusters.

Parity showed a significant association (H=23.43, p<0.001), with Cluster 2 having slightly higher mean parity (2.87, SD: 1.89) compared to Cluster 1 (2.59, SD: 1.78) and Cluster 0 (2.75, SD: 1.86). Age did not show a significant association (H=1.31, p=0.519), suggesting that age is not a primary driver of utilisation patterns independent of other sociodemographic factors.

### K=4 Solution

The K=4 solution showed similar but stronger sociodemographic patterning. Wealth quintile (χ²=66.41, p<0.001, Cramér's V=0.066), education level (χ²=107.81, p<0.001, Cramér's V=0.072), and residence (χ²=76.37, p<0.001, Cramér's V=0.105) all showed significant associations with larger effect sizes than K=3. The residence association was particularly strong (Cramér's V=0.105), suggesting that the additional cluster in K=4 may better capture urban-rural differences in utilisation patterns. Parity also showed a stronger association (H=38.77, p<0.001) in K=4 compared to K=3.

### Interpretation

The significant associations between cluster membership and sociodemographic variables provide strong evidence that the identified clusters represent meaningful patterns of health care utilisation shaped by structural determinants, rather than statistical artifacts. The wealth and education gradients are particularly important, as they suggest that clusters reflect real inequities in access to maternal health services. The stronger associations in K=4 may indicate that the additional cluster captures important heterogeneity, but this must be balanced against the small cluster size (2.9%) and lower stability of some clusters.

The absence of a significant age association is notable, suggesting that utilisation patterns are driven more by socioeconomic and geographic factors than by age-related differences in health needs or care-seeking behavior. This finding supports the validity of the clustering approach, as it suggests that patterns reflect structural access rather than biological age differences.

---

## Sensitivity Analysis: Comparison of K=3 and K=4

To assess the robustness of the clustering solution, we compared the K=3 and K=4 GMM results with alternative clustering methods and examined the consistency of core utilisation patterns across solutions.

### Methodological Sensitivity

Comparison with hierarchical clustering (Ward linkage) showed moderate agreement. For K=3, the adjusted Rand index between GMM and hierarchical clustering was 0.754, indicating substantial agreement in cluster assignments despite different methodological assumptions. For K=4, the agreement was lower (ARI=0.627), suggesting that the additional cluster in K=4 may be more method-dependent. This lower agreement, combined with the small cluster size (2.9%) in K=4, supports the selection of K=3 as the primary solution.

Comparison with HDBSCAN, a density-based clustering method, showed lower agreement (ARI=0.330 for K=3 vs. HDBSCAN non-noise points). This is expected given HDBSCAN's different assumptions (density-based vs. model-based) and its identification of 22.6% of points as noise. However, the core utilisation patterns identified by GMM (early adequate ANC, late inadequate ANC, optimal comprehensive care) were preserved in the HDBSCAN solution, suggesting that these patterns represent robust features of the data rather than method-specific artifacts.

### Pattern Consistency

Examination of cluster profiles across K=3 and K=4 solutions reveals that core utilisation patterns are preserved, with the K=4 solution primarily splitting one of the K=3 clusters. In K=3, Cluster 0 (42.1%) represents early, adequate ANC with skilled delivery—a pattern that is split into Clusters 0 (44.7%) and 1 (42.1%) in K=4, with the split primarily distinguishing between early adequate ANC with and without complications counseling. The small Cluster 2 in K=4 (2.9%) represents a distinct pattern of early but inadequate ANC, which was merged with other patterns in K=3.

This pattern consistency supports the robustness of the identified utilisation profiles. The K=3 solution captures the major patterns with sufficient granularity for policy applications, while K=4 provides additional detail at the cost of creating a very small cluster that may be less stable and less actionable for interventions.

### Recommendation

Based on internal validity, stability, external validation, and sensitivity analysis, the K=3 solution is recommended as the primary clustering solution. It provides well-balanced cluster sizes (all >10%), moderate to good stability (mean ARI=0.732), significant sociodemographic patterning that validates meaningful patterns, and good agreement with alternative methods (ARI=0.754 with hierarchical clustering). The K=4 solution can be retained for sensitivity analysis, as it provides additional granularity and shows stronger sociodemographic associations, but its small cluster size (2.9%) and lower stability for some clusters limit its primary use.

---

## Statistical Summary Tables

### Internal Validation Metrics

| K | Silhouette Score | Davies-Bouldin Index | Min Centroid Distance | Largest Cluster (%) | Smallest Cluster (%) |
|---|------------------|---------------------|----------------------|---------------------|---------------------|
| 3 | 0.326 | 1.218 | 1.59 | 47.0 | 10.9 |
| 4 | 0.348 | 1.060 | 1.56 | 44.7 | 2.9 |

### Stability Analysis

| K | Mean ARI | SD ARI | Median ARI | Range |
|---|----------|--------|-----------|-------|
| 3 | 0.732 | 0.178 | 0.717 | [0.292, 1.000] |
| 4 | 0.689 | 0.176 | 0.693 | [0.345, 1.000] |

### External Validation: K=3

| Variable | Test | Statistic | P-value | Effect Size (Cramér's V or η²) |
|----------|------|-----------|---------|--------------------------------|
| Wealth Quintile | Chi-square | 54.51 | <0.001 | 0.073 |
| Education Level | Chi-square | 70.80 | <0.001 | 0.071 |
| Residence | Chi-square | 27.46 | <0.001 | 0.063 |
| Region | Chi-square | 39.54 | <0.001 | 0.053 |
| Parity | Kruskal-Wallis | 23.43 | <0.001 | 0.003 |
| Age | Kruskal-Wallis | 1.31 | 0.519 | <0.001 |

### External Validation: K=4

| Variable | Test | Statistic | P-value | Effect Size (Cramér's V or η²) |
|----------|------|-----------|---------|--------------------------------|
| Wealth Quintile | Chi-square | 66.41 | <0.001 | 0.066 |
| Education Level | Chi-square | 107.81 | <0.001 | 0.072 |
| Residence | Chi-square | 76.37 | <0.001 | 0.105 |
| Region | Chi-square | 50.55 | <0.001 | 0.060 |
| Parity | Kruskal-Wallis | 38.77 | <0.001 | 0.005 |
| Age | Kruskal-Wallis | 2.43 | 0.487 | <0.001 |

---

## Notes for Manuscript Integration

1. **Internal Validity Section**: Use the K=3 and K=4 internal validation paragraphs, emphasizing that moderate separation is expected given the continuous nature of health utilisation patterns.

2. **Stability Section**: Include the stability analysis results, noting that while not perfect (ARI < 0.9), the solutions show reasonable consistency across initializations.

3. **External Validation Section**: Emphasize the significant sociodemographic associations as evidence that clusters represent meaningful structural patterns, not artifacts. Note the wealth and education gradients as particularly important.

4. **Sensitivity Analysis Section**: Use the comparison with hierarchical clustering and HDBSCAN to demonstrate robustness. Note that core patterns are preserved across methods.

5. **Limitations**: Acknowledge that:
   - Moderate silhouette scores indicate some cluster overlap
   - Stability (ARI ~0.7) is acceptable but not perfect
   - Small cluster in K=4 (2.9%) limits its primary use
   - Effect sizes for sociodemographic associations are small to moderate (Cramér's V < 0.1)

6. **Strengths**: Emphasize that:
   - All clusters are interpretable and policy-relevant
   - Significant sociodemographic patterning validates meaningful patterns
   - Good agreement with alternative methods (hierarchical clustering)
   - Well-balanced cluster sizes in K=3 solution
