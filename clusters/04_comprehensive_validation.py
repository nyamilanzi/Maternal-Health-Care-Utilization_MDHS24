"""
=============================================================================
SCRIPT 04: COMPREHENSIVE CLUSTER VALIDATION
=============================================================================
Rigorous validation of K=3 and K=4 GMM clustering solutions:
1. Internal validation (silhouette, Davies-Bouldin, cluster sizes, separation)
2. Stability analysis (multiple random seeds, ARI agreement)
3. Sensitivity to model specification (comparison with HDBSCAN/hierarchical)
4. External validation (sociodemographic variables, statistical tests)
5. Visual validation (PCA/UMAP plots, cluster profiles)
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import chi2_contingency, kruskal
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    print("HDBSCAN not available. Skipping HDBSCAN comparison.")

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not available. Using PCA only.")

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

print("="*70)
print("COMPREHENSIVE CLUSTER VALIDATION")
print("="*70)

# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n" + "-"*70)
print("LOADING DATA")
print("-"*70)

features_scaled = pd.read_csv('clustering_features_scaled.csv', index_col=0)
features_original = pd.read_csv('clustering_features.csv', index_col=0)
sociodemographic = pd.read_csv('sociodemographic_validation.csv', index_col=0)

X = features_scaled.values
feature_names = features_scaled.columns.tolist()
n_samples = X.shape[0]

print(f"Utilisation features: {X.shape}")
print(f"Sociodemographic variables: {sociodemographic.shape}")

# ============================================================
# 2. FIT PRIMARY MODELS (K=3 and K=4)
# ============================================================

print("\n" + "-"*70)
print("FITTING PRIMARY GMM MODELS")
print("-"*70)

# Fit K=3 model
print("\nFitting K=3 GMM...")
gmm_k3 = GaussianMixture(
    n_components=3,
    covariance_type='full',
    random_state=42,
    max_iter=200,
    n_init=10
)
gmm_k3.fit(X)
assignments_k3 = gmm_k3.predict(X)
proba_k3 = gmm_k3.predict_proba(X)

# Fit K=4 model
print("Fitting K=4 GMM...")
gmm_k4 = GaussianMixture(
    n_components=4,
    covariance_type='full',
    random_state=42,
    max_iter=200,
    n_init=10
)
gmm_k4.fit(X)
assignments_k4 = gmm_k4.predict(X)
proba_k4 = gmm_k4.predict_proba(X)

print(f"✓ K=3 model fitted: {len(np.unique(assignments_k3))} clusters")
print(f"✓ K=4 model fitted: {len(np.unique(assignments_k4))} clusters")

# ============================================================
# 3. INTERNAL VALIDATION
# ============================================================

print("\n" + "="*70)
print("1. INTERNAL VALIDATION")
print("="*70)

def compute_internal_metrics(X, assignments, k, model_name):
    """Compute internal validation metrics"""
    silhouette = silhouette_score(X, assignments)
    silhouette_samples_scores = silhouette_samples(X, assignments)
    davies_bouldin = davies_bouldin_score(X, assignments)
    
    # Cluster sizes
    unique, counts = np.unique(assignments, return_counts=True)
    cluster_sizes = dict(zip(unique, counts))
    cluster_percentages = {k: 100*v/n_samples for k, v in cluster_sizes.items()}
    
    # Mean silhouette by cluster
    mean_silhouette_by_cluster = {}
    for cluster_id in unique:
        mask = assignments == cluster_id
        mean_silhouette_by_cluster[cluster_id] = silhouette_samples_scores[mask].mean()
    
    # Separation assessment: compute pairwise distances between cluster centroids
    centroids = []
    for cluster_id in sorted(unique):
        mask = assignments == cluster_id
        centroid = X[mask].mean(axis=0)
        centroids.append(centroid)
    centroids = np.array(centroids)
    
    # Pairwise distances between centroids
    from scipy.spatial.distance import pdist
    centroid_distances = pdist(centroids)
    min_centroid_distance = centroid_distances.min()
    mean_centroid_distance = centroid_distances.mean()
    
    # Within-cluster sum of squares
    within_cluster_ss = []
    for cluster_id in sorted(unique):
        mask = assignments == cluster_id
        cluster_points = X[mask]
        centroid = cluster_points.mean(axis=0)
        ss = ((cluster_points - centroid) ** 2).sum()
        within_cluster_ss.append(ss)
    
    return {
        'K': k,
        'Model': model_name,
        'Silhouette_score': silhouette,
        'Davies_Bouldin': davies_bouldin,
        'Min_centroid_distance': min_centroid_distance,
        'Mean_centroid_distance': mean_centroid_distance,
        'Cluster_sizes': cluster_sizes,
        'Cluster_percentages': cluster_percentages,
        'Mean_silhouette_by_cluster': mean_silhouette_by_cluster,
        'Within_cluster_SS': within_cluster_ss
    }

# Compute metrics for K=3 and K=4
metrics_k3 = compute_internal_metrics(X, assignments_k3, 3, 'GMM_K3')
metrics_k4 = compute_internal_metrics(X, assignments_k4, 4, 'GMM_K4')

print("\nK=3 Internal Validation Metrics:")
print(f"  Silhouette score: {metrics_k3['Silhouette_score']:.3f}")
print(f"  Davies-Bouldin index: {metrics_k3['Davies_Bouldin']:.3f} (lower is better)")
print(f"  Minimum centroid distance: {metrics_k3['Min_centroid_distance']:.3f}")
print(f"  Mean centroid distance: {metrics_k3['Mean_centroid_distance']:.3f}")
print(f"\n  Cluster sizes:")
for cluster_id in sorted(metrics_k3['Cluster_sizes'].keys()):
    n = metrics_k3['Cluster_sizes'][cluster_id]
    pct = metrics_k3['Cluster_percentages'][cluster_id]
    sil = metrics_k3['Mean_silhouette_by_cluster'][cluster_id]
    print(f"    Cluster {cluster_id}: {n} ({pct:.1f}%), mean silhouette: {sil:.3f}")

print("\nK=4 Internal Validation Metrics:")
print(f"  Silhouette score: {metrics_k4['Silhouette_score']:.3f}")
print(f"  Davies-Bouldin index: {metrics_k4['Davies_Bouldin']:.3f} (lower is better)")
print(f"  Minimum centroid distance: {metrics_k4['Min_centroid_distance']:.3f}")
print(f"  Mean centroid distance: {metrics_k4['Mean_centroid_distance']:.3f}")
print(f"\n  Cluster sizes:")
for cluster_id in sorted(metrics_k4['Cluster_sizes'].keys()):
    n = metrics_k4['Cluster_sizes'][cluster_id]
    pct = metrics_k4['Cluster_percentages'][cluster_id]
    sil = metrics_k4['Mean_silhouette_by_cluster'][cluster_id]
    print(f"    Cluster {cluster_id}: {n} ({pct:.1f}%), mean silhouette: {sil:.3f}")

# Create internal validation table
internal_validation_table = pd.DataFrame([
    {
        'K': 3,
        'Silhouette_score': metrics_k3['Silhouette_score'],
        'Davies_Bouldin': metrics_k3['Davies_Bouldin'],
        'Min_centroid_distance': metrics_k3['Min_centroid_distance'],
        'Mean_centroid_distance': metrics_k3['Mean_centroid_distance'],
        'Largest_cluster_pct': max(metrics_k3['Cluster_percentages'].values()),
        'Smallest_cluster_pct': min(metrics_k3['Cluster_percentages'].values())
    },
    {
        'K': 4,
        'Silhouette_score': metrics_k4['Silhouette_score'],
        'Davies_Bouldin': metrics_k4['Davies_Bouldin'],
        'Min_centroid_distance': metrics_k4['Min_centroid_distance'],
        'Mean_centroid_distance': metrics_k4['Mean_centroid_distance'],
        'Largest_cluster_pct': max(metrics_k4['Cluster_percentages'].values()),
        'Smallest_cluster_pct': min(metrics_k4['Cluster_percentages'].values())
    }
])
internal_validation_table.to_csv('internal_validation_metrics.csv', index=False)
print("\n✓ Saved: internal_validation_metrics.csv")

# ============================================================
# 4. STABILITY ANALYSIS
# ============================================================

print("\n" + "="*70)
print("2. STABILITY ANALYSIS")
print("="*70)

def assess_stability(X, k, n_runs=50, random_seeds=None):
    """Assess clustering stability across multiple random initializations"""
    if random_seeds is None:
        random_seeds = range(n_runs)
    
    all_assignments = []
    ari_scores = []
    
    print(f"\nRunning {len(random_seeds)} stability runs for K={k}...")
    
    for seed in random_seeds:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type='full',
            random_state=seed,
            max_iter=200,
            n_init=1
        )
        gmm.fit(X)
        if gmm.converged_:
            assignments = gmm.predict(X)
            all_assignments.append(assignments)
    
    # Compute pairwise ARI
    n_converged = len(all_assignments)
    print(f"  Converged runs: {n_converged}/{len(random_seeds)}")
    
    if n_converged < 2:
        return None
    
    for i in range(n_converged):
        for j in range(i+1, n_converged):
            ari = adjusted_rand_score(all_assignments[i], all_assignments[j])
            ari_scores.append(ari)
    
    mean_ari = np.mean(ari_scores)
    std_ari = np.std(ari_scores)
    median_ari = np.median(ari_scores)
    
    # Find most stable cluster (cluster that appears in same position most often)
    # Use the first run as reference
    reference = all_assignments[0]
    cluster_stability = {}
    
    for cluster_id in np.unique(reference):
        # For each cluster in reference, find best matching cluster in other runs
        matches = []
        for other_assignments in all_assignments[1:]:
            # Compute overlap with each cluster in other assignment
            ref_mask = reference == cluster_id
            max_overlap = 0
            for other_cluster_id in np.unique(other_assignments):
                other_mask = other_assignments == other_cluster_id
                overlap = (ref_mask & other_mask).sum() / ref_mask.sum()
                max_overlap = max(max_overlap, overlap)
            matches.append(max_overlap)
        cluster_stability[cluster_id] = np.mean(matches)
    
    return {
        'K': k,
        'N_runs': n_converged,
        'Mean_ARI': mean_ari,
        'Std_ARI': std_ari,
        'Median_ARI': median_ari,
        'Min_ARI': np.min(ari_scores),
        'Max_ARI': np.max(ari_scores),
        'Cluster_stability': cluster_stability,
        'All_ARI_scores': ari_scores
    }

# Assess stability for K=3 and K=4
stability_k3 = assess_stability(X, 3, n_runs=50)
stability_k4 = assess_stability(X, 4, n_runs=50)

print("\nK=3 Stability Results:")
if stability_k3:
    print(f"  Mean ARI: {stability_k3['Mean_ARI']:.3f} (SD: {stability_k3['Std_ARI']:.3f})")
    print(f"  Median ARI: {stability_k3['Median_ARI']:.3f}")
    print(f"  Range: [{stability_k3['Min_ARI']:.3f}, {stability_k3['Max_ARI']:.3f}]")
    print(f"\n  Cluster stability (mean overlap with reference):")
    for cluster_id in sorted(stability_k3['Cluster_stability'].keys()):
        stab = stability_k3['Cluster_stability'][cluster_id]
        print(f"    Cluster {cluster_id}: {stab:.3f}")

print("\nK=4 Stability Results:")
if stability_k4:
    print(f"  Mean ARI: {stability_k4['Mean_ARI']:.3f} (SD: {stability_k4['Std_ARI']:.3f})")
    print(f"  Median ARI: {stability_k4['Median_ARI']:.3f}")
    print(f"  Range: [{stability_k4['Min_ARI']:.3f}, {stability_k4['Max_ARI']:.3f}]")
    print(f"\n  Cluster stability (mean overlap with reference):")
    for cluster_id in sorted(stability_k4['Cluster_stability'].keys()):
        stab = stability_k4['Cluster_stability'][cluster_id]
        print(f"    Cluster {cluster_id}: {stab:.3f}")

# Save stability results
if stability_k3 and stability_k4:
    stability_table = pd.DataFrame([
        {
            'K': 3,
            'Mean_ARI': stability_k3['Mean_ARI'],
            'Std_ARI': stability_k3['Std_ARI'],
            'Median_ARI': stability_k3['Median_ARI'],
            'Min_ARI': stability_k3['Min_ARI'],
            'Max_ARI': stability_k3['Max_ARI']
        },
        {
            'K': 4,
            'Mean_ARI': stability_k4['Mean_ARI'],
            'Std_ARI': stability_k4['Std_ARI'],
            'Median_ARI': stability_k4['Median_ARI'],
            'Min_ARI': stability_k4['Min_ARI'],
            'Max_ARI': stability_k4['Max_ARI']
        }
    ])
    stability_table.to_csv('stability_analysis_results.csv', index=False)
    print("\n✓ Saved: stability_analysis_results.csv")

# ============================================================
# 5. SENSITIVITY TO MODEL SPECIFICATION
# ============================================================

print("\n" + "="*70)
print("3. SENSITIVITY TO MODEL SPECIFICATION")
print("="*70)

# Compare with hierarchical clustering
print("\nComparing with Hierarchical Clustering (Ward linkage)...")
hierarchical_k3 = AgglomerativeClustering(n_clusters=3, linkage='ward')
assignments_hier_k3 = hierarchical_k3.fit_predict(X)

hierarchical_k4 = AgglomerativeClustering(n_clusters=4, linkage='ward')
assignments_hier_k4 = hierarchical_k4.fit_predict(X)

# Compute ARI between GMM and hierarchical
ari_gmm_hier_k3 = adjusted_rand_score(assignments_k3, assignments_hier_k3)
ari_gmm_hier_k4 = adjusted_rand_score(assignments_k4, assignments_hier_k4)

print(f"  K=3: ARI between GMM and Hierarchical = {ari_gmm_hier_k3:.3f}")
print(f"  K=4: ARI between GMM and Hierarchical = {ari_gmm_hier_k4:.3f}")

# Compare with HDBSCAN if available
if HDBSCAN_AVAILABLE:
    print("\nComparing with HDBSCAN...")
    # Use parameters from previous analysis
    hdbscan_model = hdbscan.HDBSCAN(min_cluster_size=300, min_samples=30)
    assignments_hdbscan = hdbscan_model.fit_predict(X)
    n_clusters_hdbscan = len(np.unique(assignments_hdbscan[assignments_hdbscan != -1]))
    noise_points = (assignments_hdbscan == -1).sum()
    
    print(f"  HDBSCAN identified {n_clusters_hdbscan} clusters, {noise_points} noise points ({100*noise_points/n_samples:.1f}%)")
    
    # Compare with GMM K=3 (only non-noise points)
    non_noise_mask = assignments_hdbscan != -1
    if non_noise_mask.sum() > 0:
        ari_gmm_hdbscan = adjusted_rand_score(
            assignments_k3[non_noise_mask],
            assignments_hdbscan[non_noise_mask]
        )
        print(f"  ARI between GMM K=3 and HDBSCAN (non-noise): {ari_gmm_hdbscan:.3f}")

# Save sensitivity results
sensitivity_results = pd.DataFrame([
    {
        'K': 3,
        'Method_comparison': 'GMM vs Hierarchical',
        'ARI': ari_gmm_hier_k3
    },
    {
        'K': 4,
        'Method_comparison': 'GMM vs Hierarchical',
        'ARI': ari_gmm_hier_k4
    }
])
sensitivity_results.to_csv('sensitivity_analysis_results.csv', index=False)
print("\n✓ Saved: sensitivity_analysis_results.csv")

# ============================================================
# 6. EXTERNAL VALIDATION
# ============================================================

print("\n" + "="*70)
print("4. EXTERNAL VALIDATION")
print("="*70)

def perform_external_validation(assignments, sociodemographic, k, model_name):
    """Perform external validation using sociodemographic variables"""
    
    results = []
    
    # Categorical variables
    categorical_vars = ['wealth_quintile', 'education_level', 'residence', 'region']
    
    for var in categorical_vars:
        if var not in sociodemographic.columns:
            continue
        
        # Create contingency table
        contingency = pd.crosstab(assignments, sociodemographic[var], normalize='index') * 100
        
        # Chi-square test
        contingency_counts = pd.crosstab(assignments, sociodemographic[var])
        chi2, p_value, dof, expected = chi2_contingency(contingency_counts)
        
        # Cramér's V (effect size)
        n = contingency_counts.sum().sum()
        cramers_v = np.sqrt(chi2 / (n * (min(contingency_counts.shape) - 1)))
        
        results.append({
            'Variable': var,
            'Type': 'Categorical',
            'Test': 'Chi-square',
            'Statistic': chi2,
            'P_value': p_value,
            'Effect_size': cramers_v,
            'Effect_size_label': 'Cramér\'s V'
        })
    
    # Continuous variables
    continuous_vars = ['age', 'parity']
    
    for var in continuous_vars:
        if var not in sociodemographic.columns:
            continue
        
        # Kruskal-Wallis test (non-parametric ANOVA)
        groups = [sociodemographic[var][assignments == i].values 
                 for i in range(k)]
        h_stat, p_value = kruskal(*groups)
        
        # Effect size: eta-squared approximation
        # Using rank-based effect size
        n_total = len(sociodemographic[var])
        eta_sq = (h_stat - (k - 1)) / (n_total - k)
        eta_sq = max(0, eta_sq)  # Ensure non-negative
        
        results.append({
            'Variable': var,
            'Type': 'Continuous',
            'Test': 'Kruskal-Wallis',
            'Statistic': h_stat,
            'P_value': p_value,
            'Effect_size': eta_sq,
            'Effect_size_label': 'Eta-squared (approx)'
        })
    
    return pd.DataFrame(results)

# External validation for K=3
print("\nExternal validation for K=3:")
external_k3 = perform_external_validation(assignments_k3, sociodemographic, 3, 'GMM_K3')
print(external_k3[['Variable', 'Test', 'Statistic', 'P_value', 'Effect_size']].to_string(index=False))

# External validation for K=4
print("\nExternal validation for K=4:")
external_k4 = perform_external_validation(assignments_k4, sociodemographic, 4, 'GMM_K4')
print(external_k4[['Variable', 'Test', 'Statistic', 'P_value', 'Effect_size']].to_string(index=False))

# Create sociodemographic characteristics table by cluster
def create_sociodemographic_table(assignments, sociodemographic, k):
    """Create table of sociodemographic characteristics by cluster"""
    
    df = pd.DataFrame({
        'cluster': assignments,
        **{col: sociodemographic[col] for col in sociodemographic.columns}
    })
    
    summary_rows = []
    
    for cluster_id in range(k):
        cluster_data = df[df['cluster'] == cluster_id]
        n = len(cluster_data)
        
        row = {'Cluster': cluster_id, 'N': n, 'Percentage': 100*n/len(df)}
        
        # Categorical variables
        for var in ['wealth_quintile', 'education_level', 'residence', 'region']:
            if var in cluster_data.columns:
                value_counts = cluster_data[var].value_counts(normalize=True) * 100
                for val, pct in value_counts.items():
                    row[f'{var}_{val}'] = f"{pct:.1f}%"
        
        # Continuous variables
        for var in ['age', 'parity']:
            if var in cluster_data.columns:
                row[f'{var}_mean'] = cluster_data[var].mean()
                row[f'{var}_std'] = cluster_data[var].std()
        
        summary_rows.append(row)
    
    return pd.DataFrame(summary_rows)

socio_table_k3 = create_sociodemographic_table(assignments_k3, sociodemographic, 3)
socio_table_k4 = create_sociodemographic_table(assignments_k4, sociodemographic, 4)

socio_table_k3.to_csv('sociodemographic_by_cluster_K3.csv', index=False)
socio_table_k4.to_csv('sociodemographic_by_cluster_K4.csv', index=False)
external_k3.to_csv('external_validation_K3.csv', index=False)
external_k4.to_csv('external_validation_K4.csv', index=False)

print("\n✓ Saved: sociodemographic_by_cluster_K3.csv")
print("✓ Saved: sociodemographic_by_cluster_K4.csv")
print("✓ Saved: external_validation_K3.csv")
print("✓ Saved: external_validation_K4.csv")

# ============================================================
# 7. VISUAL VALIDATION
# ============================================================

print("\n" + "="*70)
print("5. VISUAL VALIDATION")
print("="*70)

# PCA visualization
print("\nCreating PCA visualizations...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# K=3 PCA
ax1 = axes[0, 0]
scatter = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=assignments_k3, 
                     cmap='Set1', alpha=0.6, s=20)
ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=11)
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=11)
ax1.set_title('K=3 GMM Clusters (PCA)', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax1, label='Cluster')

# Add centroids
for cluster_id in range(3):
    mask = assignments_k3 == cluster_id
    centroid = X_pca[mask].mean(axis=0)
    ax1.scatter(centroid[0], centroid[1], marker='x', s=200, 
               color='black', linewidths=3, label=f'Centroid {cluster_id}')

# K=4 PCA
ax2 = axes[0, 1]
scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=assignments_k4, 
                     cmap='Set2', alpha=0.6, s=20)
ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=11)
ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=11)
ax2.set_title('K=4 GMM Clusters (PCA)', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax2, label='Cluster')

# K=3 silhouette plot
ax3 = axes[1, 0]
silhouette_scores_k3 = silhouette_samples(X, assignments_k3)
y_lower = 10
for cluster_id in range(3):
    cluster_silhouette = silhouette_scores_k3[assignments_k3 == cluster_id]
    cluster_silhouette.sort()
    size = cluster_silhouette.shape[0]
    y_upper = y_lower + size
    ax3.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_silhouette, alpha=0.7)
    ax3.text(-0.05, y_lower + 0.5 * size, str(cluster_id))
    y_lower = y_upper + 10
ax3.set_xlabel('Silhouette Coefficient', fontsize=11)
ax3.set_ylabel('Cluster Label', fontsize=11)
ax3.set_title(f'K=3 Silhouette Plot (Score: {metrics_k3["Silhouette_score"]:.3f})', 
             fontsize=12, fontweight='bold')
ax3.axvline(x=metrics_k3['Silhouette_score'], color='red', linestyle='--', 
           label=f'Mean: {metrics_k3["Silhouette_score"]:.3f}')
ax3.legend()

# K=4 silhouette plot
ax4 = axes[1, 1]
silhouette_scores_k4 = silhouette_samples(X, assignments_k4)
y_lower = 10
for cluster_id in range(4):
    cluster_silhouette = silhouette_scores_k4[assignments_k4 == cluster_id]
    cluster_silhouette.sort()
    size = cluster_silhouette.shape[0]
    y_upper = y_lower + size
    ax4.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_silhouette, alpha=0.7)
    ax4.text(-0.05, y_lower + 0.5 * size, str(cluster_id))
    y_lower = y_upper + 10
ax4.set_xlabel('Silhouette Coefficient', fontsize=11)
ax4.set_ylabel('Cluster Label', fontsize=11)
ax4.set_title(f'K=4 Silhouette Plot (Score: {metrics_k4["Silhouette_score"]:.3f})', 
             fontsize=12, fontweight='bold')
ax4.axvline(x=metrics_k4['Silhouette_score'], color='red', linestyle='--', 
           label=f'Mean: {metrics_k4["Silhouette_score"]:.3f}')
ax4.legend()

plt.tight_layout()
plt.savefig('validation_pca_silhouette.png', dpi=300, bbox_inches='tight')
print("✓ Saved: validation_pca_silhouette.png")

# UMAP visualization if available
if UMAP_AVAILABLE:
    print("\nCreating UMAP visualizations...")
    reducer = umap.UMAP(n_components=2, random_state=42, n_jobs=1)
    X_umap = reducer.fit_transform(X)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # K=3 UMAP
    ax1 = axes[0]
    scatter = ax1.scatter(X_umap[:, 0], X_umap[:, 1], c=assignments_k3, 
                         cmap='Set1', alpha=0.6, s=20)
    ax1.set_xlabel('UMAP 1', fontsize=11)
    ax1.set_ylabel('UMAP 2', fontsize=11)
    ax1.set_title('K=3 GMM Clusters (UMAP)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax1, label='Cluster')
    
    # K=4 UMAP
    ax2 = axes[1]
    scatter = ax2.scatter(X_umap[:, 0], X_umap[:, 1], c=assignments_k4, 
                         cmap='Set2', alpha=0.6, s=20)
    ax2.set_xlabel('UMAP 1', fontsize=11)
    ax2.set_ylabel('UMAP 2', fontsize=11)
    ax2.set_title('K=4 GMM Clusters (UMAP)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax2, label='Cluster')
    
    plt.tight_layout()
    plt.savefig('validation_umap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: validation_umap.png")

# Cluster profile heatmaps
print("\nCreating cluster profile heatmaps...")

def create_profile_heatmap(assignments, features_original, k, title, filename):
    """Create heatmap of cluster profiles"""
    util_features = [
        'first_anc_month', 'anc_visits', 'skilled_anc', 'early_anc',
        'adequate_anc', 'optimal_anc', 'told_complications', 
        'skilled_delivery', 'caesarean', 'pnc_received'
    ]
    
    profile_data = []
    for cluster_id in range(k):
        mask = assignments == cluster_id
        cluster_data = features_original[mask]
        row = {'Cluster': cluster_id}
        for feat in util_features:
            if feat in cluster_data.columns:
                if feat in ['first_anc_month', 'anc_visits']:
                    row[feat] = cluster_data[feat].mean()
                else:
                    row[feat] = cluster_data[feat].mean() * 100  # Convert to percentage
        profile_data.append(row)
    
    profile_df = pd.DataFrame(profile_data)
    profile_df = profile_df.set_index('Cluster')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(profile_df, annot=True, fmt='.1f', cmap='YlOrRd', 
               cbar_kws={'label': 'Value (%) or count'}, ax=ax)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('Utilisation Feature', fontsize=11)
    ax.set_ylabel('Cluster', fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    return profile_df

profile_k3 = create_profile_heatmap(assignments_k3, features_original, 3, 
                                    'K=3 Cluster Utilisation Profiles', 
                                    'validation_cluster_profiles_K3.png')
profile_k4 = create_profile_heatmap(assignments_k4, features_original, 4, 
                                    'K=4 Cluster Utilisation Profiles', 
                                    'validation_cluster_profiles_K4.png')

print("✓ Saved: validation_cluster_profiles_K3.png")
print("✓ Saved: validation_cluster_profiles_K4.png")

print("\n" + "="*70)
print("COMPREHENSIVE VALIDATION COMPLETE")
print("="*70)
