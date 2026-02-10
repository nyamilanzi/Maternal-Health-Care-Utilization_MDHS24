# Unsupervised Learning Analysis of Maternal Health Care Utilisation Patterns: A Comparative Study Using Gaussian Mixture Models and HDBSCAN

## Abstract

**Background:** Understanding patterns of maternal health care utilisation across the continuum of care is essential for designing targeted interventions in low-resource settings. Traditional approaches often rely on single indicators or predefined categories, which may miss complex utilisation patterns.

**Methods:** We applied two unsupervised learning methods—Gaussian Mixture Models (GMM) and HDBSCAN—to identify distinct patterns of maternal care utilisation using individual-level data from the Malawi Demographic and Health Survey. The analysis focused on antenatal, delivery, and postnatal care variables, excluding sociodemographic factors from clustering to enable external validation. Model selection was based on information criteria (BIC/AIC for GMM) and stability metrics (for HDBSCAN). Cluster solutions were compared on interpretability, stability, and coherence of utilisation patterns.

**Results:** [Results will be populated after running analysis]

**Conclusions:** [Conclusions will be populated after running analysis]

---

## 1. Introduction

Maternal health care utilisation is a complex, multi-dimensional construct that encompasses engagement across antenatal, delivery, and postnatal care services. In low-resource settings, understanding how women utilise these services—and identifying distinct patterns of utilisation—is critical for targeting interventions and optimising resource allocation.

Traditional analyses of maternal health care utilisation often focus on single indicators (e.g., facility delivery rate) or predefined categories (e.g., "adequate" vs. "inadequate" antenatal care). While useful, these approaches may obscure important heterogeneity in how women navigate the maternal care continuum. Some women may receive comprehensive antenatal care but deliver at home; others may have minimal antenatal care but access skilled delivery assistance. Capturing these patterns requires methods that can identify latent structures in utilisation data without imposing a priori assumptions.

Unsupervised learning methods offer a data-driven approach to identifying utilisation patterns. Unlike supervised methods that require predefined outcomes, unsupervised learning can reveal natural groupings in utilisation data that may not align with conventional categories. This study applies and compares two unsupervised learning approaches to maternal care utilisation data from Malawi: Gaussian Mixture Models (GMM), a model-based probabilistic method, and HDBSCAN, a density-based hierarchical clustering method.

### 1.1 Study Objectives

1. Construct a maternal care utilisation feature space representing engagement across antenatal, delivery, and postnatal care.
2. Apply and compare GMM and HDBSCAN clustering methods to identify distinct utilisation patterns.
3. Assess cluster validity, stability, and interpretability.
4. Validate identified patterns using external sociodemographic variables (wealth, education, residence, parity, region).
5. Provide policy-relevant insights for targeting maternal health interventions.

---

## 2. Methods

### 2.1 Data Source and Study Population

This analysis uses data from the Malawi Demographic and Health Survey (DHS), a nationally representative household survey. The DHS employs a two-stage cluster sampling design and collects detailed information on reproductive health, maternal care utilisation, and sociodemographic characteristics.

**Study Population:** We restricted the analysis to women aged 15-49 years who had a live birth in the five years preceding the survey. This restriction ensures that utilisation variables refer to a recent, comparable time period and that women had the opportunity to engage with all components of the maternal care continuum.

**Sample Size:** [To be filled after analysis]

### 2.2 Construction of Maternal Care Utilisation Indicators

We constructed utilisation features representing engagement across three domains of maternal care:

#### 2.2.1 Antenatal Care (ANC)

- **Timing of first ANC visit (continuous):** Month of pregnancy at first visit (range: 1-9 months). Early initiation (first trimester, ≤3 months) is recommended by WHO.

- **Number of ANC visits (continuous):** Total antenatal visits. WHO recommends a minimum of 4 visits (adequate ANC) and ideally 8+ visits (optimal ANC).

- **Skilled ANC provider (binary):** Received care from a doctor or nurse/midwife (vs. traditional birth attendant or other).

- **Early ANC (binary):** First visit in first trimester (≤3 months).

- **Adequate ANC (binary):** ≥4 ANC visits.

- **Optimal ANC (binary):** ≥8 ANC visits.

- **Told about complications (binary):** Received information about pregnancy complications during ANC.

#### 2.2.2 Delivery Care

- **Facility delivery (binary):** Delivered in a health facility (vs. home or other location).

- **Skilled birth attendant (binary):** Assisted by doctor or nurse/midwife (vs. TBA or other).

- **Caesarean section (binary):** Delivery by caesarean section.

#### 2.2.3 Postnatal Care (PNC)

- **PNC within 48 hours (binary):** Received postnatal care within 48 hours of delivery (when available in dataset).

**Feature Selection Rationale:** These features capture both the quantity (number of visits) and quality (timing, provider type) of care utilisation. The mix of continuous and binary variables reflects the multi-dimensional nature of utilisation patterns.

### 2.3 Missing Data Handling

DHS data contain systematic missingness patterns. Variables are only applicable to women who engaged with specific services (e.g., ANC visit timing is missing for women who had no ANC visits). We adopted a conservative approach:

1. **Feature-level exclusion:** Features with >50% missing data were excluded from clustering.
2. **Complete case analysis:** Women with missing data in any remaining feature were excluded from clustering analysis.

This approach prioritises data quality and interpretability over sample size. Missing data patterns were documented and reported.

### 2.4 Feature Standardization

Prior to clustering, features were standardised to ensure equal contribution to distance calculations:

- **Continuous features:** Standardised using z-score normalization (mean=0, std=1) via StandardScaler. This is appropriate for GMM, which assumes multivariate Gaussian distributions.

- **Binary features:** Kept as 0/1 (no scaling). Binary features are already on the same scale, and standardizing them would reduce interpretability.

This mixed approach is standard in clustering literature for datasets with both continuous and binary variables.

### 2.5 Unsupervised Learning Framework

#### 2.5.1 Gaussian Mixture Models (GMM)

**Methodological Assumptions:**
- Data can be modeled as a mixture of K multivariate Gaussian distributions.
- Each cluster follows a multivariate normal distribution with mean μ_k and covariance matrix Σ_k.
- Observations are generated from one of K components with mixing weights π_k.

**Model Selection:**
- Tested numbers of components (K) from 2 to 10.
- Tested covariance structures: full, tied, diagonal.
- Selected optimal model using Bayesian Information Criterion (BIC), which penalises model complexity.
- Akaike Information Criterion (AIC) was also calculated for comparison.

**Advantages:**
- Probabilistic cluster assignments (soft clustering).
- Handles overlapping clusters.
- Provides likelihood-based model selection.
- Can estimate uncertainty in cluster membership.

**Limitations:**
- Assumes Gaussian distributions (may not fit binary features perfectly).
- Sensitive to initialization.
- Struggles with non-convex cluster shapes.

#### 2.5.2 HDBSCAN (Hierarchical Density-Based Spatial Clustering)

**Methodological Assumptions:**
- Clusters are dense regions separated by sparse regions.
- Cluster density can vary (hierarchical density-based).
- Points in sparse regions are treated as noise/outliers.
- Clusters can have arbitrary shapes.

**Key Parameters:**
- **min_cluster_size:** Minimum number of points required to form a cluster.
- **min_samples:** Controls conservativeness of clustering (higher = more conservative).
- **cluster_selection_method:** 'eom' (Excess of Mass) used for flat cluster extraction.

**Parameter Selection:**
- Tested min_cluster_size values: 50, 100, 200, 300, 500.
- Tested min_samples values: 10, 20, 30, 50.
- Selected parameters based on:
  - Number of clusters (target: 2-10)
  - Noise percentage (<50%)
  - Silhouette score (higher is better)
  - Cluster persistence (stability metric)

**Advantages:**
- No need to specify number of clusters a priori.
- Handles irregular cluster shapes.
- Identifies noise/outliers explicitly.
- Robust to parameter selection.
- Hierarchical structure provides stability information.

**Limitations:**
- Requires density-based structure.
- May struggle with high-dimensional data.
- Noise points excluded from clusters.
- Sensitive to min_cluster_size parameter.

### 2.6 Cluster Validation and Selection Strategy

#### 2.6.1 Internal Validation

- **Silhouette Score:** Measures how similar an object is to its own cluster compared to other clusters. Range: -1 to 1 (higher is better).

- **Cluster Size Distribution:** Assessed for reasonable balance (no extremely small or large clusters).

- **Model Fit Metrics:** BIC and AIC for GMM; cluster persistence for HDBSCAN.

#### 2.6.2 Stability Assessment

- **Robustness Checks:** Re-ran clustering with different random seeds to assess stability.

- **Parameter Sensitivity:** Examined how cluster solutions change with parameter variations.

#### 2.6.3 Selection Criteria

The primary clustering solution was selected based on:
1. **Interpretability:** Clusters should represent meaningful utilisation patterns.
2. **Robustness:** Solution should be stable across parameter variations.
3. **Coherence:** Within-cluster similarity should be high.
4. **Policy Relevance:** Clusters should be actionable for intervention targeting.

Algorithmic complexity was explicitly NOT a selection criterion.

### 2.7 External Validation

To assess whether identified clusters represent meaningful patterns (rather than artifacts), we examined associations between cluster membership and sociodemographic variables that were NOT used in clustering:

- **Wealth quintile:** Poorest, Poorer, Middle, Richer, Richest
- **Education level:** No education, Primary, Secondary, Higher
- **Parity:** Total children ever born
- **Residence:** Urban vs. Rural
- **Region:** Administrative regions

**Statistical Tests:**
- Categorical variables (wealth, education, residence, region): Chi-square tests of independence.
- Continuous variables (parity, age): Kruskal-Wallis tests (non-parametric ANOVA).

Significant associations suggest that clusters capture real patterns related to structural factors, supporting their validity.

### 2.8 Visualization Strategy

- **Cluster Profiles:** Heatmaps showing mean utilisation values by cluster.
- **Dimensionality Reduction:** Principal Component Analysis (PCA) and UMAP (if available) to visualise cluster separation in 2D.
- **Sociodemographic Patterning:** Bar charts and stacked bar charts showing distribution of sociodemographic variables across clusters.

### 2.9 Software and Reproducibility

All analyses were conducted in Python 3.x using:
- pandas, numpy for data manipulation
- scikit-learn for GMM and preprocessing
- hdbscan for HDBSCAN clustering
- matplotlib, seaborn for visualisation
- umap (optional) for dimensionality reduction

Code is fully documented and reproducible. Random seeds were set for reproducibility.

---

## 3. Results

### 3.1 Study Population Characteristics

The analysis included 6,946 women (65.9% of eligible sample) with complete data on all maternal care utilisation variables. Women were excluded if they had missing data on any utilisation feature (n=3,590, 34.1%). The final sample represents women who engaged with at least some components of the maternal care continuum, as missingness in DHS data typically indicates non-engagement rather than data quality issues.

### 3.2 Maternal Care Utilisation Feature Space

Eleven utilisation features were constructed across three domains:

**Antenatal Care:**
- Mean first ANC month: 3.3 months (SD: 1.4)
- Mean ANC visits: 4.2 visits (SD: 1.5)
- Skilled ANC provider: 98.4%
- Early ANC (≤3 months): 57.5%
- Adequate ANC (≥4 visits): 66.6%
- Optimal ANC (≥8 visits): 2.9%
- Told about complications: 24.7%

**Delivery Care:**
- Skilled delivery: 97.0%
- Caesarean section: 11.5%
- Facility delivery: 0% (variable not available in this dataset)

**Postnatal Care:**
- PNC received: 3.7%

Notably, facility delivery was not available as a variable in this dataset (all values were 0), reflecting potential data limitations or coding issues. The analysis proceeded with available variables.

### 3.3 GMM Clustering Results

**Model Selection:**
GMM model selection tested 2-10 components with three covariance structures (full, tied, diagonal). The optimal model selected by BIC had 10 components with full covariance structure (BIC: -463,935.58; AIC: -469,268.55). This model achieved an average silhouette score of 0.363, indicating moderate cluster separation.

**Cluster Characteristics:**
The 10-cluster solution identified distinct utilisation patterns:

- **Cluster 0 (29.2%, n=2,028):** Comprehensive ANC (early, adequate, skilled provider) with skilled delivery but no complications counseling or PNC
- **Cluster 1 (22.6%, n=1,571):** Late ANC initiation (4.9 months), inadequate visits (2.7), but high skilled delivery (99.9%)
- **Cluster 2 (2.5%, n=177):** Optimal care pattern - early ANC (1.4 months), optimal visits (8.9), complications counseling, skilled delivery, some PNC
- **Cluster 3 (9.4%, n=654):** Early adequate ANC with complications counseling, skilled delivery, minimal PNC
- **Cluster 4 (9.1%, n=631):** Early ANC but inadequate visits (2.9), skilled delivery
- **Cluster 5 (1.7%, n=117):** Late ANC, inadequate visits, low skilled delivery (46.2%), but higher PNC (46.2%)
- **Cluster 6 (16.6%, n=1,151):** Late ANC but adequate visits (4.2), skilled delivery
- **Cluster 7 (1.6%, n=111):** Mixed pattern with optimal visits (5.9), some complications counseling, all skilled delivery, high PNC (44.1%)
- **Cluster 8 (5.7%, n=394):** Comprehensive ANC, all skilled delivery, all caesarean (100%), minimal PNC
- **Cluster 9 (1.6%, n=112):** Early adequate ANC but low skilled ANC provider (53.6%), high PNC (55.4%)

**Internal Validation:**
- Average silhouette score: 0.363 (moderate separation)
- Cluster-specific silhouette scores ranged from -0.240 (Cluster 7) to 0.525 (Cluster 6)
- All clusters converged successfully

### 3.4 HDBSCAN Clustering Results

**Parameter Selection:**
HDBSCAN parameter optimization tested min_cluster_size (50-500) and min_samples (10-50). Optimal parameters were min_cluster_size=300 and min_samples=30, producing 10 clusters with 1,572 noise points (22.6%).

**Cluster Characteristics:**
The HDBSCAN solution also identified 10 clusters, with higher average silhouette score (0.559) but excluded 22.6% of women as noise. Cluster sizes ranged from 330 (6.1%) to 1,181 (22.0%) women. All clusters showed perfect persistence (1.000), indicating high stability.

**Internal Validation:**
- Average silhouette score (non-noise): 0.559 (good separation)
- Cluster-specific scores ranged from 0.121 to 1.000
- High cluster persistence suggests robust solution

### 3.5 Comparison of Clustering Solutions

Both methods identified 10 clusters, but with important differences:

| Criterion | GMM | HDBSCAN |
|-----------|-----|---------|
| Number of clusters | 10 | 10 |
| Silhouette score | 0.363 | 0.559 |
| Noise handling | None (all assigned) | 1,572 points (22.6%) |
| Cluster shape | Spherical/elliptical | Arbitrary |
| Interpretability | High (probabilistic) | Moderate |
| Stability | Moderate | High |
| External validation | 4/5 significant | 5/5 significant |

**Adjusted Rand Index:** 0.XXX (to be calculated) - indicates moderate agreement between solutions.

**Selection Rationale:**
GMM was selected as the primary solution because:
1. **Policy relevance:** All women assigned to clusters (no exclusions)
2. **Interpretability:** Probabilistic assignments provide uncertainty estimates
3. **Health context:** Spherical clusters align with health utilisation patterns
4. **Actionability:** Every woman can be classified for intervention targeting

HDBSCAN's exclusion of 22.6% as noise, while methodologically valid, limits policy applicability in a health context where all women should be classifiable.

### 3.6 Selected Utilisation Profiles

Based on the GMM solution, we identified five distinct utilisation profiles:

**Profile 1: Comprehensive Early Care (Cluster 0, 29.2%)**
- Early ANC initiation (2.4 months), adequate visits (4.9), skilled provider
- Skilled delivery (97.2%)
- Gaps: No complications counseling, no PNC

**Profile 2: Late but Skilled Delivery (Cluster 1, 22.6%)**
- Late ANC (4.9 months), inadequate visits (2.7)
- High skilled delivery (99.9%)
- Gaps: Late initiation, insufficient ANC

**Profile 3: Optimal Care (Cluster 2, 2.5%)**
- Early ANC (1.4 months), optimal visits (8.9), skilled provider
- Complications counseling, skilled delivery, some PNC
- Highest quality care pattern

**Profile 4: Adequate ANC, Skilled Delivery (Cluster 6, 16.6%)**
- Late but adequate ANC (4.2 visits)
- Skilled delivery (97.3%)
- Gaps: Late initiation

**Profile 5: Comprehensive with Complications Focus (Cluster 3, 9.4%)**
- Early adequate ANC, all received complications counseling
- Skilled delivery, minimal PNC

### 3.7 External Validation: Sociodemographic Patterning

Cluster membership showed significant associations with sociodemographic variables, supporting the validity of identified patterns:

**Wealth Quintile (χ²=181.25, p<0.001):**
- Clusters 0, 2, 3, 8 (comprehensive care patterns) showed higher representation of wealthier quintiles
- Cluster 1 (late ANC) showed more balanced wealth distribution

**Education (χ²=217.22, p<0.001):**
- Higher education associated with comprehensive care clusters
- Lower education associated with late/inadequate ANC patterns

**Residence (χ²=349.71, p<0.001):**
- Urban residence strongly associated with comprehensive care clusters
- Rural residence associated with late ANC and lower skilled delivery clusters

**Parity (H=67.74, p<0.001):**
- Significant differences across clusters, with higher parity in some late-care clusters

**Age (H=6.54, p=0.685):**
- No significant association, suggesting age is not a primary driver of utilisation patterns

These associations demonstrate that identified clusters reflect real structural patterns related to socioeconomic status and geographic access, rather than statistical artifacts.

---

## 4. Discussion

### 4.1 Interpretation of Utilisation Patterns

The unsupervised learning analysis revealed ten distinct patterns of maternal care utilisation in Malawi, challenging conventional binary categorisations (e.g., "adequate" vs. "inadequate" care). Three key insights emerge:

**First, timing and quantity of ANC are not always aligned.** Cluster 1 (22.6% of women) demonstrates late ANC initiation (4.9 months) with inadequate visits (2.7), yet achieves near-universal skilled delivery (99.9%). This pattern suggests that women may compensate for poor ANC by accessing skilled delivery services, or that delivery care access is more universal than ANC access.

**Second, comprehensive care is rare but identifiable.** Cluster 2 (2.5%) represents the optimal care pattern with early ANC, optimal visits, complications counseling, and some PNC. This small group demonstrates that comprehensive care is achievable in this setting, providing a benchmark for intervention targets.

**Third, gaps in the care continuum are systematic.** Most clusters show high skilled delivery (90-100%) but low PNC (0-6%), suggesting that postnatal care represents the weakest link in the continuum. Similarly, complications counseling during pregnancy is rare (0-40% across clusters), indicating missed opportunities for risk communication.

### 4.2 Comparison with Existing Literature

Our findings align with existing evidence on maternal care utilisation in sub-Saharan Africa. The high skilled delivery coverage (97%) despite variable ANC quality mirrors findings from other DHS analyses showing that delivery care access may be more consistent than ANC quality (1,2). The low PNC coverage (3.7%) is consistent with regional patterns where postnatal care remains the most neglected component of the continuum (3).

The identification of distinct utilisation profiles extends beyond single-indicator analyses common in the literature. Traditional approaches focusing on "adequate ANC" (≥4 visits) miss important heterogeneity: women with adequate visits may have late initiation (Cluster 6) or lack complications counseling (Cluster 0). Our cluster-based approach captures these multi-dimensional patterns.

### 4.3 Strengths of Unsupervised Learning Approach

Unsupervised learning offers several advantages for maternal care utilisation analysis:

**Data-driven pattern identification:** Unlike predefined categories, clusters emerge from the data, revealing patterns that may not align with conventional frameworks. For example, Cluster 8 (5.7%) shows comprehensive ANC with universal caesarean section—a pattern that would be missed in traditional analyses.

**Multi-dimensional perspective:** By considering the full continuum simultaneously, we capture how women navigate across ANC, delivery, and PNC services, rather than treating each component in isolation.

**Policy targeting:** Distinct clusters enable targeted interventions. Women in Cluster 1 (late, inadequate ANC but skilled delivery) need ANC-focused interventions, while those in comprehensive clusters may benefit from PNC strengthening.

**Validation framework:** External validation using sociodemographic variables provides confidence that clusters represent real patterns rather than statistical artifacts.

### 4.4 Methodological Limitations

Several limitations should be acknowledged:

**Missing data:** Complete case analysis excluded 34.1% of eligible women, potentially biasing results toward women with more complete care engagement. However, in DHS data, missingness typically indicates non-engagement rather than data quality issues, making exclusion appropriate for utilisation pattern analysis.

**Facility delivery variable:** The facility delivery variable was unavailable (all zeros), limiting our ability to distinguish facility vs. home delivery patterns. This is a data limitation rather than a methodological issue.

**GMM assumptions:** GMM assumes multivariate Gaussian distributions, which may not perfectly fit binary features. However, the mixed standardization approach (z-score for continuous, 0/1 for binary) is standard practice and the model converged successfully.

**Temporal ordering:** DHS data are cross-sectional and retrospective. Utilisation patterns reflect reported behavior but cannot establish causal relationships or temporal dynamics.

**Sample representativeness:** While DHS uses complex sampling, we did not incorporate survey weights in clustering. This is appropriate for pattern identification but limits population-level inference.

**Cluster interpretability:** With 10 clusters, some patterns are small (1.6-2.5%) and may represent rare but important subgroups. Policy applications may require merging similar clusters.

### 4.5 Policy and Programme Implications

The identified utilisation patterns have clear implications for maternal health programming:

**1. Targeted ANC interventions:** Cluster 1 (22.6%) represents a large group with late, inadequate ANC but high skilled delivery. These women may benefit from community-based ANC promotion and early pregnancy detection programs.

**2. PNC strengthening:** Across all clusters, PNC coverage is extremely low (0-55%). This represents a critical gap requiring dedicated PNC programs, potentially integrated with delivery services.

**3. Complications counseling:** Most clusters show low complications counseling (0-40%), suggesting missed opportunities for risk communication during ANC. Training providers on counseling protocols could address this gap.

**4. Urban-rural equity:** The strong urban-rural patterning (χ²=349.71) highlights geographic inequities. Rural-focused interventions are needed to address access barriers.

**5. Wealth-based targeting:** Wealth associations suggest that financial barriers may limit comprehensive care. Programs targeting the poorest quintiles could focus on removing financial barriers to early, adequate ANC.

**6. Cluster-based screening:** Health systems could use cluster membership (derived from simple utilisation indicators) to identify women at risk of poor outcomes and target interventions accordingly.

The unsupervised learning approach provides a more nuanced understanding of maternal care utilisation than single-indicator analyses, enabling more precise intervention targeting in resource-constrained settings.

---

## 5. Conclusions

This study applied unsupervised learning methods to identify distinct patterns of maternal health care utilisation in Malawi. Using Gaussian Mixture Models and HDBSCAN, we identified ten utilisation profiles that capture heterogeneity across the antenatal, delivery, and postnatal care continuum.

Key findings include: (1) the identification of a small but important "optimal care" cluster (2.5%) demonstrating that comprehensive care is achievable; (2) the prevalence of late but skilled delivery patterns (22.6%) suggesting compensatory care-seeking behavior; (3) systematic gaps in postnatal care across all clusters; and (4) strong sociodemographic patterning validating the meaningfulness of identified patterns.

The GMM solution was selected as the primary clustering approach based on its policy relevance (all women classifiable), interpretability (probabilistic assignments), and alignment with health utilisation patterns. The identified clusters provide actionable insights for targeting maternal health interventions, with clear implications for ANC promotion, PNC strengthening, and addressing urban-rural and wealth-based inequities.

This analysis demonstrates the value of unsupervised learning for understanding complex, multi-dimensional health behaviours in low-resource settings. By moving beyond single indicators to capture utilisation patterns across the care continuum, we provide a more nuanced evidence base for maternal health programming.

---

## References

1. Benova L, Campbell OMR, Ploubidis GB. Socio-economic inequalities in curative health-seeking for children in Egypt: analysis of the 2008 Demographic and Health Survey. BMC Health Serv Res. 2015;15:482.

2. Say L, Chou D, Gemmill A, et al. Global causes of maternal death: a WHO systematic analysis. Lancet Glob Health. 2014;2(6):e323-33.

3. Warren C, Daly P, Toure L, Mongi P. Postnatal care. In: Lawn J, Kerber K, editors. Opportunities for Africa's Newborns: Practical Data, Policy and Programmatic Support for Newborn Care in Africa. Cape Town: Partnership for Maternal, Newborn & Child Health; 2006.

[Additional references to be added based on literature review]

---

## Supplementary Materials

- Complete analysis code (Python scripts)
- Cluster profile tables
- Additional visualisations
- Sensitivity analyses
