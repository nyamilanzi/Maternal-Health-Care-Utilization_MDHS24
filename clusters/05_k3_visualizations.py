"""
=============================================================================
SCRIPT 05: K=3 CLUSTER VISUALIZATIONS
=============================================================================
Reproduce key visualizations for K=3 GMM solution:
1. PCA plot with cluster assignments
2. UMAP plot with cluster assignments
3. Residence distribution by cluster
4. Education distribution by cluster
5. Wealth distribution by cluster
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not available. Skipping UMAP visualization.")

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

print("="*70)
print("K=3 CLUSTER VISUALIZATIONS")
print("="*70)

# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n" + "-"*70)
print("LOADING DATA")
print("-"*70)

features_scaled = pd.read_csv('clustering_features_scaled.csv', index_col=0)
sociodemographic = pd.read_csv('sociodemographic_validation.csv', index_col=0)

X = features_scaled.values
feature_names = features_scaled.columns.tolist()
n_samples = X.shape[0]

print(f"Utilisation features: {X.shape}")
print(f"Sociodemographic variables: {sociodemographic.shape}")

# ============================================================
# 2. FIT K=3 GMM MODEL
# ============================================================

print("\n" + "-"*70)
print("FITTING K=3 GMM MODEL")
print("-"*70)

gmm_k3 = GaussianMixture(
    n_components=3,
    covariance_type='full',
    random_state=42,
    max_iter=200,
    n_init=10
)
gmm_k3.fit(X)
assignments_k3 = gmm_k3.predict(X)

# Cluster sizes
unique, counts = np.unique(assignments_k3, return_counts=True)
print(f"\nCluster sizes:")
for cluster_id, count in zip(unique, counts):
    pct = 100 * count / n_samples
    print(f"  Cluster {cluster_id}: {count} ({pct:.1f}%)")

# ============================================================
# 3. PCA VISUALIZATION
# ============================================================

print("\n" + "-"*70)
print("CREATING PCA VISUALIZATION")
print("-"*70)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

fig, ax = plt.subplots(figsize=(10, 8))

# Color map for clusters
colors = ['#2E86AB', '#A23B72', '#F18F01']
cluster_labels = [f'Cluster {i}' for i in range(3)]

for cluster_id in range(3):
    mask = assignments_k3 == cluster_id
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], 
              c=colors[cluster_id], label=cluster_labels[cluster_id],
              alpha=0.6, s=30, edgecolors='white', linewidths=0.5)

# Add centroids
for cluster_id in range(3):
    mask = assignments_k3 == cluster_id
    centroid = X_pca[mask].mean(axis=0)
    ax.scatter(centroid[0], centroid[1], marker='x', s=300, 
              color='black', linewidths=4, zorder=10,
              label=f'Centroid {cluster_id}' if cluster_id == 0 else '')

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', 
              fontsize=12, fontweight='bold')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', 
              fontsize=12, fontweight='bold')
ax.set_title('K=3 GMM Clusters: Principal Component Analysis', 
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='best', fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('k3_pca_visualization.png', dpi=300, bbox_inches='tight')
print("✓ Saved: k3_pca_visualization.png")

# ============================================================
# 4. UMAP VISUALIZATION
# ============================================================

if UMAP_AVAILABLE:
    print("\n" + "-"*70)
    print("CREATING UMAP VISUALIZATION")
    print("-"*70)
    
    reducer = umap.UMAP(n_components=2, random_state=42, n_jobs=1, 
                       n_neighbors=15, min_dist=0.1)
    X_umap = reducer.fit_transform(X)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for cluster_id in range(3):
        mask = assignments_k3 == cluster_id
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], 
                  c=colors[cluster_id], label=cluster_labels[cluster_id],
                  alpha=0.6, s=30, edgecolors='white', linewidths=0.5)
    
    # Add centroids
    for cluster_id in range(3):
        mask = assignments_k3 == cluster_id
        centroid = X_umap[mask].mean(axis=0)
        ax.scatter(centroid[0], centroid[1], marker='x', s=300, 
                  color='black', linewidths=4, zorder=10)
    
    ax.set_xlabel('UMAP 1', fontsize=12, fontweight='bold')
    ax.set_ylabel('UMAP 2', fontsize=12, fontweight='bold')
    ax.set_title('K=3 GMM Clusters: UMAP Dimensionality Reduction', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('k3_umap_visualization.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: k3_umap_visualization.png")
else:
    print("\nSkipping UMAP visualization (not available)")

# ============================================================
# 5. SOCIODEMOGRAPHIC DISTRIBUTIONS
# ============================================================

print("\n" + "-"*70)
print("CREATING SOCIODEMOGRAPHIC DISTRIBUTION PLOTS")
print("-"*70)

# Create dataframe with cluster assignments and sociodemographic variables
df_viz = pd.DataFrame({
    'cluster': assignments_k3,
    **{col: sociodemographic[col] for col in sociodemographic.columns}
})

# ============================================================
# 5a. RESIDENCE DISTRIBUTION
# ============================================================

print("\nCreating residence distribution plot...")

# Create contingency table
residence_table = pd.crosstab(df_viz['cluster'], df_viz['residence'], 
                              normalize='index') * 100

fig, ax = plt.subplots(figsize=(10, 6))

residence_table.plot(kind='bar', ax=ax, color=['#2E86AB', '#A23B72'], 
                     width=0.7, edgecolor='black', linewidth=1.2)

ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')
ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax.set_title('Residence Distribution by K=3 Cluster', 
             fontsize=14, fontweight='bold', pad=15)
ax.set_xticklabels([f'Cluster {i}' for i in range(3)], rotation=0)
ax.legend(title='Residence', fontsize=10, title_fontsize=11, 
          loc='upper left', framealpha=0.9)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 100])

# Add percentage labels on bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', fontsize=9, padding=3)

plt.tight_layout()
plt.savefig('k3_residence_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: k3_residence_distribution.png")

# ============================================================
# 5b. EDUCATION DISTRIBUTION
# ============================================================

print("Creating education distribution plot...")

# Create contingency table
education_table = pd.crosstab(df_viz['cluster'], df_viz['education_level'], 
                              normalize='index') * 100

# Reorder columns for better visualization
education_order = ['No education', 'Primary', 'Secondary', 'Higher']
education_table = education_table[education_order]

fig, ax = plt.subplots(figsize=(10, 6))

education_table.plot(kind='bar', ax=ax, 
                    color=['#8B4513', '#FFA500', '#2E86AB', '#A23B72'],
                    width=0.7, edgecolor='black', linewidth=1.2)

ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')
ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax.set_title('Education Level Distribution by K=3 Cluster', 
             fontsize=14, fontweight='bold', pad=15)
ax.set_xticklabels([f'Cluster {i}' for i in range(3)], rotation=0)
ax.legend(title='Education Level', fontsize=10, title_fontsize=11, 
          loc='upper left', framealpha=0.9)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 100])

# Add percentage labels on bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', fontsize=8, padding=2)

plt.tight_layout()
plt.savefig('k3_education_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: k3_education_distribution.png")

# ============================================================
# 5c. WEALTH DISTRIBUTION
# ============================================================

print("Creating wealth distribution plot...")

# Create contingency table
wealth_table = pd.crosstab(df_viz['cluster'], df_viz['wealth_quintile'], 
                           normalize='index') * 100

# Reorder columns for better visualization (only include available values)
available_wealth = wealth_table.columns.tolist()
wealth_order = ['Poorest', 'Poorer', 'Middle', 'Richer', 'Richest']
wealth_order = [w for w in wealth_order if w in available_wealth]
wealth_table = wealth_table[wealth_order]

fig, ax = plt.subplots(figsize=(10, 6))

# Use colors based on number of available wealth categories
wealth_colors = ['#8B0000', '#FF6347', '#FFA500', '#2E86AB', '#006400']
wealth_colors = wealth_colors[:len(wealth_order)]
wealth_table.plot(kind='bar', ax=ax, 
                 color=wealth_colors,
                 width=0.7, edgecolor='black', linewidth=1.2)

ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')
ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax.set_title('Wealth Quintile Distribution by K=3 Cluster', 
             fontsize=14, fontweight='bold', pad=15)
ax.set_xticklabels([f'Cluster {i}' for i in range(3)], rotation=0)
ax.legend(title='Wealth Quintile', fontsize=10, title_fontsize=11, 
          loc='upper left', framealpha=0.9)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 100])

# Add percentage labels on bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', fontsize=8, padding=2)

plt.tight_layout()
plt.savefig('k3_wealth_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: k3_wealth_distribution.png")

# ============================================================
# 6. SUMMARY STATISTICS
# ============================================================

print("\n" + "-"*70)
print("SOCIODEMOGRAPHIC SUMMARY BY CLUSTER")
print("-"*70)

for cluster_id in range(3):
    cluster_data = df_viz[df_viz['cluster'] == cluster_id]
    n = len(cluster_data)
    pct = 100 * n / len(df_viz)
    
    print(f"\nCluster {cluster_id}: {n} women ({pct:.1f}%)")
    
    # Residence
    if 'residence' in cluster_data.columns:
        residence_dist = cluster_data['residence'].value_counts(normalize=True) * 100
        print(f"  Residence:")
        for res, p in residence_dist.items():
            print(f"    {res}: {p:.1f}%")
    
    # Education
    if 'education_level' in cluster_data.columns:
        education_dist = cluster_data['education_level'].value_counts(normalize=True) * 100
        print(f"  Education:")
        for edu, p in education_dist.items():
            print(f"    {edu}: {p:.1f}%")
    
    # Wealth
    if 'wealth_quintile' in cluster_data.columns:
        wealth_dist = cluster_data['wealth_quintile'].value_counts(normalize=True) * 100
        print(f"  Wealth Quintile:")
        for wealth, p in wealth_dist.items():
            print(f"    {wealth}: {p:.1f}%")

print("\n" + "="*70)
print("K=3 VISUALIZATIONS COMPLETE")
print("="*70)

print("\nGenerated files:")
print("  - k3_pca_visualization.png")
if UMAP_AVAILABLE:
    print("  - k3_umap_visualization.png")
print("  - k3_residence_distribution.png")
print("  - k3_education_distribution.png")
print("  - k3_wealth_distribution.png")
