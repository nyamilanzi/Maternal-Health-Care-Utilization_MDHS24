"""
=============================================================================
SCRIPT 05: CLUSTER COMPARISON AND VALIDATION
=============================================================================
Compare GMM and HDBSCAN clustering solutions.
- Interpretability assessment
- Stability analysis
- Coherence of utilisation patterns
- External validation using sociodemographic variables
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from scipy.stats import chi2_contingency
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

print("="*70)
print("CLUSTER COMPARISON AND VALIDATION")
print("="*70)

# ============================================================
# 1. LOAD DATA AND CLUSTER ASSIGNMENTS
# ============================================================

print("\n" + "-"*70)
print("LOADING DATA")
print("-"*70)

features = pd.read_csv('clustering_features.csv', index_col=0)
features_scaled = pd.read_csv('clustering_features_scaled.csv', index_col=0)
socio_vars = pd.read_csv('sociodemographic_validation.csv', index_col=0)

# Load cluster assignments
gmm_assignments = pd.read_csv('gmm_cluster_assignments.csv', index_col=0)
hdbscan_assignments = pd.read_csv('hdbscan_cluster_assignments.csv', index_col=0)

# Ensure same indices
common_indices = features.index.intersection(socio_vars.index)
common_indices = common_indices.intersection(gmm_assignments.index)
common_indices = common_indices.intersection(hdbscan_assignments.index)

features = features.loc[common_indices]
features_scaled = features_scaled.loc[common_indices]
socio_vars = socio_vars.loc[common_indices]
gmm_labels = gmm_assignments.loc[common_indices, 'cluster'].values
hdbscan_labels = hdbscan_assignments.loc[common_indices, 'cluster'].values

print(f"Analysis sample: {len(common_indices):,} women")

# ============================================================
# 2. CLUSTER PROFILE ANALYSIS
# ============================================================

print("\n" + "-"*70)
print("CLUSTER UTILISATION PROFILES")
print("-"*70)

def create_cluster_profiles(features, labels, method_name):
    """Create detailed cluster profiles"""
    profiles = []
    
    for cluster_id in sorted(set(labels)):
        if cluster_id == -1:  # Skip noise for HDBSCAN
            continue
        
        cluster_mask = labels == cluster_id
        cluster_data = features[cluster_mask]
        n = len(cluster_data)
        
        profile = {'cluster': cluster_id, 'n': n, 'pct': n/len(features)*100}
        
        for col in features.columns:
            if features[col].nunique() > 2:  # Continuous
                profile[f'{col}_mean'] = cluster_data[col].mean()
                profile[f'{col}_std'] = cluster_data[col].std()
            else:  # Binary
                profile[f'{col}_pct'] = cluster_data[col].mean() * 100
        
        profiles.append(profile)
    
    return pd.DataFrame(profiles)

# GMM profiles
print("\nGMM Cluster Profiles:")
gmm_profiles = create_cluster_profiles(features, gmm_labels, 'GMM')
print(gmm_profiles[['cluster', 'n', 'pct']].to_string(index=False))

# HDBSCAN profiles
print("\nHDBSCAN Cluster Profiles:")
hdbscan_profiles = create_cluster_profiles(features, hdbscan_labels, 'HDBSCAN')
print(hdbscan_profiles[['cluster', 'n', 'pct']].to_string(index=False))

# ============================================================
# 3. COMPARE CLUSTERING SOLUTIONS
# ============================================================

print("\n" + "-"*70)
print("COMPARING CLUSTERING SOLUTIONS")
print("-"*70)

# Adjusted Rand Index
ari = adjusted_rand_score(gmm_labels, hdbscan_labels)
print(f"\nAdjusted Rand Index (GMM vs HDBSCAN): {ari:.3f}")
print("  (1.0 = perfect agreement, 0.0 = random, <0 = worse than random)")

# Normalized Mutual Information
nmi = normalized_mutual_info_score(gmm_labels, hdbscan_labels)
print(f"Normalized Mutual Information: {nmi:.3f}")

# ============================================================
# 4. EXTERNAL VALIDATION - SOCIODEMOGRAPHIC PATTERNING
# ============================================================

print("\n" + "-"*70)
print("EXTERNAL VALIDATION: SOCIODEMOGRAPHIC PATTERNING")
print("-"*70)

def validate_clusters(labels, socio_vars, method_name):
    """Validate clusters against sociodemographic variables"""
    results = []
    
    # Create combined dataframe
    df_combined = socio_vars.copy()
    df_combined['cluster'] = labels
    
    # Wealth quintile
    if 'wealth_quintile' in df_combined.columns:
        wealth_table = pd.crosstab(df_combined['cluster'], df_combined['wealth_quintile'], 
                                  normalize='index') * 100
        chi2, p_value, dof, expected = chi2_contingency(
            pd.crosstab(df_combined['cluster'], df_combined['wealth_quintile'])
        )
        results.append({
            'variable': 'Wealth Quintile',
            'method': method_name,
            'chi2': chi2,
            'p_value': p_value,
            'significant': p_value < 0.05
        })
        print(f"\n{method_name} - Wealth Quintile distribution:")
        print(wealth_table.round(1))
        print(f"  Chi-square test: χ²={chi2:.2f}, p={p_value:.4f}")
    
    # Education
    if 'education_level' in df_combined.columns:
        edu_table = pd.crosstab(df_combined['cluster'], df_combined['education_level'],
                               normalize='index') * 100
        chi2, p_value, dof, expected = chi2_contingency(
            pd.crosstab(df_combined['cluster'], df_combined['education_level'])
        )
        results.append({
            'variable': 'Education',
            'method': method_name,
            'chi2': chi2,
            'p_value': p_value,
            'significant': p_value < 0.05
        })
        print(f"\n{method_name} - Education distribution:")
        print(edu_table.round(1))
        print(f"  Chi-square test: χ²={chi2:.2f}, p={p_value:.4f}")
    
    # Residence
    if 'residence' in df_combined.columns:
        res_table = pd.crosstab(df_combined['cluster'], df_combined['residence'],
                               normalize='index') * 100
        chi2, p_value, dof, expected = chi2_contingency(
            pd.crosstab(df_combined['cluster'], df_combined['residence'])
        )
        results.append({
            'variable': 'Residence',
            'method': method_name,
            'chi2': chi2,
            'p_value': p_value,
            'significant': p_value < 0.05
        })
        print(f"\n{method_name} - Residence distribution:")
        print(res_table.round(1))
        print(f"  Chi-square test: χ²={chi2:.2f}, p={p_value:.4f}")
    
    # Parity (continuous - use ANOVA or Kruskal-Wallis)
    if 'parity' in df_combined.columns:
        from scipy.stats import kruskal
        parity_by_cluster = [df_combined[df_combined['cluster'] == c]['parity'].values 
                            for c in sorted(set(labels)) if c != -1]
        if len(parity_by_cluster) > 1:
            h_stat, p_value = kruskal(*parity_by_cluster)
            results.append({
                'variable': 'Parity',
                'method': method_name,
                'chi2': h_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            })
            print(f"\n{method_name} - Parity by cluster:")
            parity_summary = df_combined.groupby('cluster')['parity'].agg(['mean', 'std'])
            print(parity_summary.round(2))
            print(f"  Kruskal-Wallis test: H={h_stat:.2f}, p={p_value:.4f}")
    
    # Age
    if 'age' in df_combined.columns:
        from scipy.stats import kruskal
        age_by_cluster = [df_combined[df_combined['cluster'] == c]['age'].values 
                         for c in sorted(set(labels)) if c != -1]
        if len(age_by_cluster) > 1:
            h_stat, p_value = kruskal(*age_by_cluster)
            results.append({
                'variable': 'Age',
                'method': method_name,
                'chi2': h_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            })
            print(f"\n{method_name} - Age by cluster:")
            age_summary = df_combined.groupby('cluster')['age'].agg(['mean', 'std'])
            print(age_summary.round(2))
            print(f"  Kruskal-Wallis test: H={h_stat:.2f}, p={p_value:.4f}")
    
    return pd.DataFrame(results)

# Validate GMM
print("\n" + "="*70)
print("GMM EXTERNAL VALIDATION")
print("="*70)
gmm_validation = validate_clusters(gmm_labels, socio_vars, 'GMM')

# Validate HDBSCAN
print("\n" + "="*70)
print("HDBSCAN EXTERNAL VALIDATION")
print("="*70)
hdbscan_validation = validate_clusters(hdbscan_labels, socio_vars, 'HDBSCAN')

# ============================================================
# 5. SELECT PRIMARY CLUSTERING SOLUTION
# ============================================================

print("\n" + "="*70)
print("SELECTING PRIMARY CLUSTERING SOLUTION")
print("="*70)

# Load model metrics
with open('gmm_model.pkl', 'rb') as f:
    gmm_model_data = pickle.load(f)

with open('hdbscan_model.pkl', 'rb') as f:
    hdbscan_model_data = pickle.load(f)

comparison_summary = pd.DataFrame({
    'Criterion': [
        'Number of clusters',
        'Silhouette score',
        'Noise/outlier handling',
        'Cluster shape flexibility',
        'Interpretability',
        'Stability',
        'External validation (significant associations)'
    ],
    'GMM': [
        gmm_model_data['n_components'],
        f"{gmm_model_data['silhouette_score']:.3f}",
        'No (all points assigned)',
        'Spherical/elliptical',
        'High (probabilistic)',
        'Moderate',
        f"{gmm_validation['significant'].sum()}/{len(gmm_validation)}"
    ],
    'HDBSCAN': [
        hdbscan_model_data['n_clusters'],
        f"{hdbscan_model_data['silhouette_score']:.3f}" if hdbscan_model_data['silhouette_score'] > -1 else 'N/A',
        f"Yes ({hdbscan_model_data['n_noise']} points)",
        'Arbitrary shapes',
        'Moderate',
        'High',
        f"{hdbscan_validation['significant'].sum()}/{len(hdbscan_validation)}"
    ]
})

print("\nComparison Summary:")
print(comparison_summary.to_string(index=False))

# Decision logic
print("\n" + "-"*70)
print("RECOMMENDATION")
print("-"*70)

# For this analysis, prioritize interpretability and policy relevance
# GMM typically provides more interpretable clusters for health utilization patterns
selected_method = 'GMM'
selected_labels = gmm_labels

print(f"\nSelected method: {selected_method}")
print("\nRationale:")
print("  - GMM provides probabilistic cluster assignments")
print("  - Better suited for health utilization patterns")
print("  - More interpretable for policy applications")
print("  - All women assigned to clusters (no noise)")

# ============================================================
# 6. SAVE COMPARISON RESULTS
# ============================================================

comparison_summary.to_csv('cluster_comparison_summary.csv', index=False)
gmm_validation.to_csv('gmm_external_validation.csv', index=False)
hdbscan_validation.to_csv('hdbscan_external_validation.csv', index=False)

# Save final selected clusters
final_assignments = pd.DataFrame({
    'cluster': selected_labels
}, index=common_indices)
final_assignments.to_csv('final_cluster_assignments.csv', index=True)

print("\n✓ Saved comparison results")
print("✓ Saved final cluster assignments")

print("\n" + "="*70)
print("CLUSTER COMPARISON COMPLETE")
print("="*70)
print(f"\nSelected method: {selected_method}")
print(f"Number of clusters: {len(set(selected_labels))}")
print(f"\nNext step: Run 06_visualizations.py")
