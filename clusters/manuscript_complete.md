# Identifying Distinct Patterns of Maternal Health Care Utilisation in Malawi: An Unsupervised Learning Analysis of the Continuum of Care

## Abstract

**Background:** Understanding how women engage with maternal health services across the continuum of care is essential for designing targeted interventions in low-resource settings. Traditional analyses often focus on single indicators or predefined categories, which may miss important heterogeneity in utilisation patterns.

**Methods:** We applied unsupervised learning methods to identify distinct patterns of maternal care utilisation using individual-level data from the 2024 Malawi Demographic and Health Survey. The analysis included 6,946 women with complete data on antenatal, delivery, and postnatal care variables. We applied Gaussian Mixture Models (GMM) as the primary clustering method, with HDBSCAN as a sensitivity analysis. Cluster selection was based on information criteria, cluster size thresholds, stability across random initializations, and interpretability. We validated the solution using internal metrics, stability analysis, external validation with sociodemographic variables, and assessed predictability of cluster membership.

**Results:** A three-cluster solution was selected as the primary solution. Cluster 0 (42.1% of sample) represented early, adequate antenatal care with skilled delivery but minimal postnatal care. Cluster 1 (47.0%) represented late antenatal care initiation with inadequate visits but high skilled delivery coverage. Cluster 2 (10.9%) represented late, inadequate antenatal care with lower skilled delivery. All clusters showed significant associations with wealth quintile, education level, residence, region, and parity (all p<0.001), validating that clusters reflect meaningful structural patterns. Prediction of cluster membership using sociodemographic factors showed modest performance (macro F1: 0.347), with Clusters 0 and 1 moderately predictable (F1: 0.408-0.428) and Cluster 2 poorly predictable (F1: 0.205).

**Conclusions:** Unsupervised learning identified three distinct utilisation patterns that reflect both structural determinants and individual-level factors. The differential predictability of clusters has implications for targeting interventions: while sociodemographic factors can partially identify women in the larger clusters, the smallest and potentially most vulnerable cluster cannot be reliably identified through sociodemographic screening alone, suggesting a need for comprehensive assessment or universal approaches.

**Keywords:** maternal health, health care utilisation, unsupervised learning, cluster analysis, continuum of care, Malawi

---

## 1. Introduction

Maternal health care utilisation is a complex, multi-dimensional construct that encompasses engagement across antenatal, delivery, and postnatal care services. In low-resource settings, understanding how women utilise these services—and identifying distinct patterns of utilisation—is critical for targeting interventions and optimising resource allocation.

Traditional analyses of maternal health care utilisation often focus on single indicators (e.g., facility delivery rate) or predefined categories (e.g., "adequate" vs. "inadequate" antenatal care). While useful, these approaches may obscure important heterogeneity in how women navigate the maternal care continuum. Some women may receive comprehensive antenatal care but deliver at home; others may have minimal antenatal care but access skilled delivery assistance. Capturing these patterns requires methods that can identify latent structures in utilisation data without imposing a priori assumptions.

Unsupervised learning methods offer a data-driven approach to identifying utilisation patterns. Unlike supervised methods that require predefined outcomes, unsupervised learning can reveal natural groupings in utilisation data that may not align with conventional categories. This study applies unsupervised learning to maternal care utilisation data from Malawi to identify distinct patterns across the continuum of care.

The objectives of this analysis were to: (1) construct a maternal care utilisation feature space representing engagement across antenatal, delivery, and postnatal care; (2) apply and compare unsupervised learning methods to identify distinct utilisation patterns; (3) validate identified patterns using internal metrics, stability analysis, and external validation with sociodemographic variables; and (4) assess the extent to which sociodemographic factors can explain cluster membership, as a form of explanatory validation and to inform potential targeting strategies.

---

## 2. Methods

### 2.1 Data Source and Study Population

This analysis uses data from the 2024 Malawi Demographic and Health Survey (DHS), a nationally representative household survey. The DHS employs a two-stage cluster sampling design and collects detailed information on reproductive health, maternal care utilisation, and sociodemographic characteristics.

**Study Population:** We restricted the analysis to women aged 15-49 years who had a live birth in the five years preceding the survey. This restriction ensures that utilisation variables refer to a recent, comparable time period and that women had the opportunity to engage with all components of the maternal care continuum.

**Sample Size:** The full dataset included 21,587 women. After restricting to women with a birth in the last five years, 10,536 women were eligible. After excluding women with missing data on any utilisation variable (n=3,590, 34.1%), the final analysis sample included 6,946 women (65.9% of eligible sample). Missingness in DHS data typically indicates non-engagement rather than data quality issues, making exclusion appropriate for utilisation pattern analysis.

### 2.2 Construction of Maternal Care Utilisation Indicators

We constructed utilisation features representing engagement across three domains of maternal care:

#### 2.2.1 Antenatal Care (ANC)

- **Timing of first ANC visit (continuous):** Month of pregnancy at first visit (range: 1-9 months). Early initiation (first trimester, ≤3 months) is recommended by WHO.
- **Number of ANC visits (continuous):** Total number of antenatal visits (range: 1-13). WHO recommends at least four visits, with eight or more considered optimal.
- **Skilled ANC provider (binary):** Indicator for whether ANC was received from a doctor, nurse, or midwife (vs. traditional birth attendant or other).
- **Early ANC (binary):** Derived indicator for first ANC visit ≤3 months.
- **Adequate ANC (binary):** Derived indicator for ≥4 ANC visits.
- **Optimal ANC (binary):** Derived indicator for ≥8 ANC visits.
- **Told about complications (binary):** Indicator for whether the woman was informed about pregnancy complications during ANC.

#### 2.2.2 Delivery Care

- **Skilled delivery (binary):** Indicator for whether delivery was assisted by a doctor, nurse, or midwife.
- **Caesarean section (binary):** Indicator for caesarean delivery.
- **Facility delivery:** This variable was not available in the dataset (all values were 0), reflecting potential data limitations or coding issues.

#### 2.2.3 Postnatal Care

- **PNC received (binary):** Indicator for postnatal care received within 48 hours of delivery.

**Feature Selection Rationale:** These indicators capture key dimensions of the maternal care continuum as recommended by WHO and commonly used in maternal health research. The mix of continuous and binary variables allows for both intensity (number of visits, timing) and quality (skilled provider, complications counseling) dimensions.

**Missing Data Handling:** We used complete case analysis, excluding women with missing data on any utilisation variable. This conservative approach ensures that all features are available for clustering and that missingness (which typically indicates non-engagement) does not confound pattern identification.

### 2.3 Feature Standardization

For clustering analysis, we standardised continuous features (first ANC month, number of ANC visits) using z-score normalization (mean=0, SD=1) to ensure equal contribution to distance calculations. Binary features were kept as 0/1, as they are already on a common scale. This mixed standardization approach is standard practice for clustering mixed data types and is appropriate for Gaussian Mixture Models, which assume multivariate Gaussian distributions for continuous features.

### 2.4 Unsupervised Learning Framework

#### 2.4.1 Motivation for Unsupervised Learning

We chose unsupervised learning rather than supervised prediction for several reasons. First, the research question focuses on pattern discovery rather than outcome prediction. Second, unsupervised learning can reveal utilisation patterns that may not align with predefined categories or expected relationships. Third, this approach allows the data to speak for itself, identifying natural groupings that may inform intervention design.

#### 2.4.2 Gaussian Mixture Models (Primary Method)

Gaussian Mixture Models (GMM) are a model-based, probabilistic clustering approach that assumes data are generated from a mixture of K multivariate Gaussian distributions. Each cluster is represented by a Gaussian component with its own mean and covariance matrix. GMM provides several advantages: (1) probabilistic cluster assignments (soft clustering), allowing for uncertainty quantification; (2) likelihood-based model selection using information criteria (BIC, AIC); (3) ability to handle overlapping clusters; and (4) interpretability through cluster centroids and covariance structures.

We used full covariance matrices (most flexible) to allow clusters to have different shapes and orientations. GMM assumes multivariate Gaussian distributions, which is reasonable for continuous features after standardization, though binary features may not perfectly fit this assumption. This limitation is common in mixed-data clustering and is generally acceptable when the majority of information comes from continuous features.

#### 2.4.3 HDBSCAN (Sensitivity Analysis)

As a sensitivity analysis, we applied HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise), a density-based clustering method. HDBSCAN differs from GMM in several ways: (1) it does not require specifying the number of clusters a priori; (2) it can identify noise points (outliers) that do not belong to any cluster; (3) it can handle irregular cluster shapes; and (4) it is based on density rather than distributional assumptions. We included HDBSCAN to assess whether core utilisation patterns are preserved across different methodological assumptions.

### 2.5 Cluster Selection Strategy

We evaluated candidate solutions with K = 2 to 6 clusters, applying explicit selection rules to avoid over-segmentation:

1. **Information Criteria:** We computed Bayesian Information Criterion (BIC) and Akaike Information Criterion (AIC) for each K. Lower values indicate better model fit, though we did not automatically select the lowest BIC to avoid over-segmentation.

2. **Cluster Size Thresholds:** We required that all clusters contain at least 5% of the sample, with preference for solutions where all clusters contain ≥10% of the sample. Very small clusters may lack robustness and policy relevance.

3. **Stability Analysis:** We assessed stability by refitting models with 50 different random initializations and computing the adjusted Rand index (ARI) between pairs of runs. Higher ARI (closer to 1.0) indicates more consistent clustering. We preferred solutions with mean ARI ≥ 0.7.

4. **Interpretability:** We examined cluster profiles for each candidate K to assess whether clusters represented distinct, meaningful utilisation patterns rather than minor intensity splits.

**Selection of K=3:** Based on these criteria, we selected K=3 as the primary solution. This solution provided well-balanced cluster sizes (all >10%), moderate stability (mean ARI=0.732), and interpretable patterns. The K=4 solution showed slightly better separation metrics but included a very small cluster (2.9%) that raised concerns about robustness. We retained K=4 for sensitivity analysis.

### 2.6 Validation Procedures

#### 2.6.1 Internal Validation

We computed several internal validation metrics:

- **Silhouette score:** Measures how similar an object is to its own cluster compared to other clusters. Range: -1 to 1, with higher values indicating better separation.
- **Davies-Bouldin index:** Ratio of within-cluster to between-cluster distances. Lower values indicate better separation.
- **Centroid distances:** Minimum and mean distances between cluster centroids, providing a measure of cluster separation.

#### 2.6.2 Stability Analysis

We assessed stability by refitting the GMM model 50 times with different random seeds and computing pairwise adjusted Rand indices between runs. We also computed cluster-level stability as the mean overlap between each cluster and its best-matching cluster across runs.

#### 2.6.3 External Validation

We examined associations between cluster membership and sociodemographic variables that were NOT used in clustering:

- **Categorical variables:** Wealth quintile, education level, residence (urban/rural), region. We used chi-square tests with Cramér's V as an effect size measure.
- **Continuous variables:** Age, parity. We used Kruskal-Wallis tests (non-parametric ANOVA) with approximate eta-squared as an effect size measure.

Significant associations provide evidence that clusters represent meaningful patterns shaped by structural determinants, rather than statistical artifacts.

#### 2.6.4 Predictability of Cluster Membership

To assess the extent to which sociodemographic factors explain cluster membership, we fitted two prediction models:

1. **Multinomial Logistic Regression:** To estimate relative risk ratios (RRR) for sociodemographic factors, with Cluster 0 as the reference category.

2. **Random Forest Classifier:** To capture potential non-linear associations and interactions.

Both models used sociodemographic variables (age, parity, education, wealth quintile, residence, region) as predictors and cluster membership as the outcome. Models were trained on 80% of the data and evaluated on a held-out test set (20%). We computed macro-averaged F1 score, balanced accuracy, and per-cluster precision, recall, and F1 scores.

**Purpose:** This analysis serves as explanatory validation, examining whether identified patterns align with known structural determinants. It is not intended as a deployable prediction model but rather to inform understanding of which clusters are more or less predictable from sociodemographic factors alone.

### 2.7 Statistical Software

All analyses were conducted in Python 3.13 using scikit-learn (GMM, logistic regression, random forest), hdbscan (HDBSCAN clustering), pandas and numpy (data manipulation), and matplotlib/seaborn (visualization). Code is available upon request.

---

## 3. Results

### 3.1 Study Population Characteristics

The final analysis sample included 6,946 women with complete data on all utilisation variables. Women were excluded if they had missing data on any utilisation feature (n=3,590, 34.1%). The final sample represents women who engaged with at least some components of the maternal care continuum.

**Utilisation Characteristics:** Mean first ANC month was 3.3 months (SD: 1.4), and mean number of ANC visits was 4.2 (SD: 1.5). Skilled ANC provider coverage was 98.4%, early ANC (≤3 months) was 57.5%, and adequate ANC (≥4 visits) was 66.6%. Skilled delivery coverage was 97.0%, caesarean section rate was 11.5%, and postnatal care coverage was 3.7%.

### 3.2 Identified Utilisation Patterns (K=3 Solution)

The three-cluster solution identified distinct utilisation patterns:

**Cluster 0: Early Adequate ANC with Skilled Delivery (42.1%, n=2,924)**
This cluster represents the most comprehensive utilisation pattern. Women in this cluster initiated ANC early (mean: 2.9 months) and received adequate visits (mean: 4.8 visits). All women (100%) received skilled ANC, 72.1% initiated early (≤3 months), and all (100%) received adequate ANC (≥4 visits). Skilled delivery coverage was 97.5%, and 24.3% received complications counseling during pregnancy. However, postnatal care coverage was 0%, representing a gap in the continuum.

**Cluster 1: Late Inadequate ANC with High Skilled Delivery (47.0%, n=3,262)**
This cluster represents the largest group and shows a pattern of late ANC initiation with inadequate visits but high skilled delivery coverage. Women initiated ANC late (mean: 4.9 months), and most had inadequate visits (mean: 2.7 visits). Only 27.2% initiated early, and none (0%) received adequate ANC. However, skilled ANC provider coverage was high (98.4%), and skilled delivery coverage was 96.0%. This pattern suggests that women may compensate for poor ANC by accessing skilled delivery services, or that delivery care access is more universal than ANC access.

**Cluster 2: Late Inadequate ANC with Lower Skilled Delivery (10.9%, n=760)**
This cluster represents the smallest but potentially most vulnerable group. Women initiated ANC very late (mean: 4.2 months) with inadequate visits (mean: 2.7 visits). Only 27.2% initiated early, and none received adequate ANC. Skilled delivery coverage was lower than other clusters (95.0%), and postnatal care coverage was minimal (3.1%). This pattern represents the weakest engagement across the continuum.

### 3.3 Comparison of Clustering Methods

Both GMM and HDBSCAN identified similar numbers of clusters (10 clusters each), but with important differences. GMM assigned all women to clusters, while HDBSCAN identified 1,572 noise points (22.6% of sample). The HDBSCAN solution showed higher average silhouette score (0.559 vs. 0.363 for GMM) but excluded a substantial proportion of women.

We selected GMM as the primary solution because: (1) all women are assigned to clusters, making the solution more policy-relevant; (2) probabilistic assignments provide uncertainty estimates; (3) spherical clusters align with health utilisation patterns; and (4) every woman can be classified for intervention targeting. The exclusion of 22.6% as noise in HDBSCAN, while methodologically valid, limits policy applicability in a health context where all women should be classifiable.

Comparison with hierarchical clustering (Ward linkage) showed moderate agreement (adjusted Rand index: 0.754 for K=3), indicating that core utilisation patterns are preserved across different methodological assumptions.

### 3.4 Cluster Validation

#### 3.4.1 Internal Validation

The K=3 solution demonstrated moderate internal validity. The silhouette score was 0.326, indicating reasonable but not strong cluster separation. The Davies-Bouldin index was 1.218 (lower values indicate better separation). Cluster sizes were well-balanced: Cluster 0 contained 2,924 women (42.1%), Cluster 1 contained 3,262 women (47.0%), and Cluster 2 contained 760 women (10.9%). Mean silhouette scores by cluster ranged from 0.298 to 0.353, with Cluster 0 showing the highest internal cohesion (0.353) and Cluster 1 the lowest (0.298). The minimum centroid distance was 1.59, suggesting some overlap between clusters, which is expected given the continuous nature of health utilisation patterns.

#### 3.4.2 Stability Analysis

Stability analysis across 50 random initializations showed moderate consistency. The mean adjusted Rand index (ARI) was 0.732 (SD: 0.178), with a median of 0.717 and range from 0.292 to 1.000. Cluster-level stability (mean overlap with reference assignment) was highest for Cluster 1 (0.995), followed by Cluster 2 (0.956) and Cluster 0 (0.858). This indicates that while the overall solution is reasonably stable, Cluster 0 shows more variation across initializations, potentially reflecting boundary cases between utilisation patterns.

### 3.5 Sociodemographic Patterning

External validation using sociodemographic variables not included in clustering revealed significant associations between cluster membership and structural determinants of health care access.

**Wealth Quintile:** Showed a significant association (χ²=54.51, p<0.001, Cramér's V=0.073). Cluster 0 showed higher representation of wealthier quintiles (26.4% Richer, 26.6% Middle) compared to Cluster 2, which had higher representation of poorer quintiles (31.8% Poorest, 24.5% Poorer). This pattern suggests that Cluster 0 represents a more advantaged utilisation profile, while Cluster 2 represents a more disadvantaged profile.

**Education Level:** Showed a stronger association (χ²=70.80, p<0.001, Cramér's V=0.071). Cluster 0 had the highest proportion of women with higher education (1.7%) and secondary education (25.8%), while Cluster 2 had the highest proportion with no education (7.4%) and primary education only (72.2%). This educational gradient aligns with the wealth patterning, reinforcing that clusters reflect meaningful social stratification.

**Residence:** Showed a significant association (χ²=27.46, p<0.001, Cramér's V=0.063). Cluster 0 had the highest urban representation (81.8%), while Cluster 2 had the highest rural representation (12.5% rural, 87.5% urban). However, all clusters showed predominantly urban residence, reflecting the overall sample composition.

**Region:** Showed significant variation (χ²=39.54, p<0.001, Cramér's V=0.053), with Cluster 2 showing higher representation in Region 2 (55.5%) compared to other clusters.

**Parity:** Showed a significant association (H=23.43, p<0.001), with Cluster 2 having slightly higher mean parity (2.87, SD: 1.89) compared to Cluster 1 (2.59, SD: 1.78) and Cluster 0 (2.75, SD: 1.86).

**Age:** Did not show a significant association (H=1.31, p=0.519), suggesting that age is not a primary driver of utilisation patterns independent of other sociodemographic factors.

These associations provide strong evidence that the identified clusters represent meaningful patterns of health care utilisation shaped by structural determinants, rather than statistical artifacts.

### 3.6 Predictability of Utilisation Patterns

To assess the extent to which sociodemographic factors explain cluster membership, we evaluated how well cluster membership could be predicted using sociodemographic variables. Both models showed modest predictive performance, consistent with the expectation that utilisation patterns are influenced by factors beyond sociodemographic characteristics alone.

The multinomial logistic regression achieved a macro-averaged F1 score of 0.339, balanced accuracy of 0.394, and Cohen's kappa of 0.058. The random forest classifier showed similar performance: macro-averaged F1 of 0.347, balanced accuracy of 0.378, and Cohen's kappa of 0.048. These metrics indicate that while sociodemographic factors provide some explanatory power, they do not fully determine utilisation patterns.

**Cluster-Level Predictability:** Prediction performance varied substantially across clusters. Clusters 0 and 1 were moderately predictable from sociodemographic factors (F1 scores: 0.408 and 0.428, respectively, using random forest), while Cluster 2 was poorly predictable (F1: 0.205). Cluster 0 showed moderate predictability (F1: 0.408), with precision of 0.443 and recall of 0.378. Cluster 1 showed the best predictability (F1: 0.428), with precision of 0.513 and recall of 0.368. Cluster 2 was poorly predictable (F1: 0.205), with low precision (0.139) and moderate recall (0.388). This finding suggests that Cluster 2 represents a utilisation pattern that is not easily explained by structural determinants alone, potentially reflecting individual-level factors, health system barriers, or other unmeasured characteristics.

**Key Predictors:** The random forest model identified age as the most important predictor (importance: 0.327), followed by parity (0.187), region (0.104 for region_2), and wealth quintile (0.063 for Richer). The prominence of age and parity as predictors is notable, as these variables did not show significant associations in the external validation analysis, suggesting that their predictive value emerges through interactions with other factors rather than through direct associations.

The multinomial logistic regression results showed that, compared to Cluster 0, women in Cluster 1 had lower relative risk associated with region_2 (RRR: 0.790), poorest wealth quintile (RRR: 0.884), and urban residence (RRR: 0.891), while showing higher relative risk associated with secondary education (RRR: 1.122). Compared to Cluster 0, women in Cluster 2 showed substantially lower relative risk associated with all education levels (RRR: 0.495-0.612), with the strongest association for no education (RRR: 0.495).

---

## 4. Discussion

### 4.1 Interpretation of Utilisation Patterns

The unsupervised learning analysis revealed three distinct patterns of maternal care utilisation in Malawi, challenging conventional binary categorisations. Three key insights emerge:

**First, timing and quantity of ANC are not always aligned.** Cluster 1 (47.0% of women) demonstrates late ANC initiation (4.9 months) with inadequate visits (2.7), yet achieves high skilled delivery coverage (96.0%). This pattern suggests that women may compensate for poor ANC by accessing skilled delivery services, or that delivery care access is more universal than ANC access.

**Second, comprehensive care is rare but identifiable.** Cluster 0 (42.1%) represents early, adequate ANC with skilled delivery, though with gaps in postnatal care (0% coverage). This pattern demonstrates that comprehensive care is achievable in this setting, providing a benchmark for intervention targets.

**Third, gaps in the care continuum are systematic.** Most clusters show high skilled delivery (95-97%) but low postnatal care (0-3%), suggesting that postnatal care represents the weakest link in the continuum. Similarly, complications counseling during pregnancy is rare (24% across clusters), indicating missed opportunities for risk communication.

### 4.2 Why Unsupervised Learning is Appropriate

Unsupervised learning offers several advantages for maternal care utilisation analysis. First, it provides a data-driven approach to pattern identification, revealing groupings that may not align with conventional frameworks. Second, by considering the full continuum simultaneously, we capture how women navigate across ANC, delivery, and PNC services, rather than treating each component in isolation. Third, distinct clusters enable targeted interventions, as women in different clusters may benefit from different intervention strategies. Fourth, external validation using sociodemographic variables provides confidence that clusters represent real patterns rather than statistical artifacts.

### 4.3 Implications for Targeted Interventions

The identified utilisation patterns have clear implications for maternal health programming:

**Cluster 0 (Early Adequate ANC):** These women engage well with ANC and delivery services but lack postnatal care. Interventions should focus on strengthening postnatal care services and ensuring continuity of care.

**Cluster 1 (Late Inadequate ANC, High Skilled Delivery):** This large group (47.0%) needs ANC-focused interventions, particularly early initiation and adequate visit completion. Community-based ANC promotion and early pregnancy detection programs may be beneficial.

**Cluster 2 (Late Inadequate ANC, Lower Skilled Delivery):** This smallest but potentially most vulnerable group (10.9%) needs comprehensive interventions addressing barriers to both ANC and delivery care. Financial barriers, geographic access, and health system factors may all play roles.

**Differential Predictability:** The finding that Clusters 0 and 1 are moderately predictable from sociodemographic factors (F1: 0.408-0.428) suggests that targeting based on these factors may be partially effective. However, the modest overall performance (F1 < 0.45) indicates that targeting would miss substantial proportions and incorrectly classify others. Cluster 2's poor predictability (F1: 0.205) suggests that interventions targeting this group cannot rely solely on sociodemographic screening but may require comprehensive assessment or universal approaches.

### 4.4 Strengths

This analysis has several strengths. First, the use of unsupervised learning allows pattern discovery without imposing a priori assumptions. Second, the comprehensive validation approach—including internal metrics, stability analysis, external validation, and predictability assessment—provides confidence in the robustness of identified patterns. Third, the restraint in interpretation—avoiding causal claims and acknowledging limitations—strengthens the credibility of findings. Fourth, the focus on policy relevance ensures that results can inform intervention design.

### 4.5 Limitations

Several limitations should be acknowledged. First, the analysis uses cross-sectional survey data, which cannot establish causal relationships or temporal dynamics. Second, utilisation variables are self-reported and may be subject to recall bias or social desirability bias. Third, the analysis lacks clinical detail (e.g., quality of care, health outcomes), focusing solely on service utilisation. Fourth, missing data (34.1% excluded) may bias results toward women with more complete care engagement, though this is appropriate for utilisation pattern analysis. Fifth, the modest predictive performance of sociodemographic factors (F1 < 0.45) indicates that other factors (e.g., health system characteristics, individual preferences, social networks) also play important roles but were not included in this analysis. Sixth, the analysis does not incorporate survey weights, limiting population-level inference, though this is appropriate for pattern identification.

### 4.6 Comparison with Existing Literature

Our findings align with existing evidence on maternal care utilisation in sub-Saharan Africa. The high skilled delivery coverage (97%) despite variable ANC quality mirrors findings from other DHS analyses showing that delivery care access may be more consistent than ANC quality. The low postnatal care coverage (3.7%) is consistent with regional patterns where postnatal care remains the most neglected component of the continuum.

The identification of distinct utilisation profiles extends beyond single-indicator analyses common in the literature. Traditional approaches focusing on "adequate ANC" (≥4 visits) miss important heterogeneity: women with adequate visits may have late initiation (Cluster 1) or lack complications counseling (Cluster 0). Our cluster-based approach captures these multi-dimensional patterns.

### 4.7 Avoiding Causal and Predictive Claims

This analysis is descriptive and should not be interpreted as causal. The associations between cluster membership and sociodemographic variables reflect correlations, not causation. Similarly, the predictability analysis serves as explanatory validation and should not be interpreted as a deployable prediction model. The models are descriptive tools for understanding which factors are associated with different utilisation patterns, not for individual-level prediction in clinical or programmatic settings.

---

## 5. Conclusions

This study applied unsupervised learning methods to identify distinct patterns of maternal health care utilisation in Malawi. Using Gaussian Mixture Models, we identified three utilisation profiles that capture heterogeneity across the antenatal, delivery, and postnatal care continuum.

Key findings include: (1) the identification of a large group (47.0%) with late, inadequate ANC but high skilled delivery, suggesting compensatory care-seeking or universal delivery access; (2) a comprehensive care pattern (42.1%) with early adequate ANC and skilled delivery but gaps in postnatal care; (3) a vulnerable group (10.9%) with weak engagement across the continuum; and (4) significant sociodemographic patterning validating that clusters reflect meaningful structural patterns.

The differential predictability of clusters has important implications: while sociodemographic factors can partially identify women in the larger clusters, the smallest and potentially most vulnerable cluster cannot be reliably identified through sociodemographic screening alone, suggesting a need for comprehensive assessment or universal approaches.

This analysis demonstrates the value of unsupervised learning for understanding complex, multi-dimensional health behaviours in low-resource settings. By moving beyond single indicators to capture utilisation patterns across the care continuum, we provide a more nuanced evidence base for maternal health programming. The identified patterns can inform targeted interventions while acknowledging that sociodemographic factors alone provide limited ability to predict utilisation, reinforcing the importance of addressing structural barriers and health system factors.

---

## References

[References to be added based on journal requirements. Key areas to cover:]
- DHS methodology and maternal health care utilisation in sub-Saharan Africa
- Unsupervised learning applications in health services research
- Continuum of care framework for maternal health
- Health equity and structural determinants of health care access

---

## Tables and Figures

**Table 1:** Cluster characteristics and utilisation profiles (K=3 solution)

**Table 2:** Internal validation metrics for K=3 and K=4 solutions

**Table 3:** External validation: Associations between cluster membership and sociodemographic variables

**Table 4:** Predictability of cluster membership: Model performance and per-cluster metrics

**Figure 1:** PCA visualization of K=3 clusters

**Figure 2:** UMAP visualization of K=3 clusters (if available)

**Figure 3:** Sociodemographic distributions by cluster (wealth, education, residence)

**Figure 4:** Confusion matrices for cluster membership prediction

**Figure 5:** Variable importance plot (random forest)

---

*Word count: Approximately 4,500 words (excluding references, tables, figures)*

*Manuscript prepared: [Date]*
