"""
=============================================================================
SCRIPT 06: CLUSTER VISUALIZATIONS
=============================================================================
Create comprehensive visualizations:
- Cluster utilisation profiles (heatmaps, radar plots)
- Dimensionality reduction (PCA/UMAP) with cluster coloring
- Sociodemographic patterning visualizations
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not available. Will use PCA only.")

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

print("="*70)
print("CLUSTER VISUALIZATIONS")
print("="*70)

# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n" + "-"*70)
print("LOADING DATA")
print("-"*70)

features = pd.read_csv('clustering_features.csv', index_col=0)
features_scaled = pd.read_csv('clustering_features_scaled.csv', index_col=0)
socio_vars = pd.read_csv('sociodemographic_validation.csv', index_col=0)
final_assignments = pd.read_csv('final_cluster_assignments.csv', index_col=0)

# Align indices
common_indices = features.index.intersection(final_assignments.index)
features = features.loc[common_indices]
features_scaled = features_scaled.loc[common_indices]
socio_vars = socio_vars.loc[common_indices]
labels = final_assignments.loc[common_indices, 'cluster'].values

X = features_scaled.values
feature_names = features.columns.tolist()

print(f"Data shape: {X.shape}")
print(f"Number of clusters: {len(set(labels))}")

# ============================================================
# 2. CLUSTER UTILISATION PROFILES - HEATMAP
# ============================================================

print("\n" + "-"*70)
print("CREATING CLUSTER PROFILE HEATMAP")
print("-"*70)

# Calculate mean values by cluster for each feature
cluster_profiles = []
for cluster_id in sorted(set(labels)):
    cluster_mask = labels == cluster_id
    cluster_data = features[cluster_mask]
    
    profile = {'Cluster': f'Cluster {cluster_id}'}
    for col in feature_names:
        if features[col].nunique() > 2:  # Continuous
            profile[col] = cluster_data[col].mean()
        else:  # Binary
            profile[col] = cluster_data[col].mean() * 100  # Convert to percentage
    
    profile['n'] = cluster_mask.sum()
    cluster_profiles.append(profile)

profiles_df = pd.DataFrame(cluster_profiles)
profiles_df = profiles_df.set_index('Cluster')

# Create heatmap
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(profiles_df.drop('n', axis=1).T, annot=True, fmt='.1f', 
           cmap='RdYlGn', center=0.5, vmin=0, vmax=100,
           cbar_kws={'label': 'Mean Value / Percentage'}, ax=ax)
ax.set_title('Maternal Care Utilisation Profiles by Cluster', fontsize=14, pad=20)
ax.set_xlabel('Cluster', fontsize=12)
ax.set_ylabel('Utilisation Feature', fontsize=12)
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('cluster_profiles_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: cluster_profiles_heatmap.png")

# ============================================================
# 3. DIMENSIONALITY REDUCTION - PCA
# ============================================================

print("\n" + "-"*70)
print("PRINCIPAL COMPONENT ANALYSIS")
print("-"*70)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

print(f"Explained variance (PC1): {pca.explained_variance_ratio_[0]:.1%}")
print(f"Explained variance (PC2): {pca.explained_variance_ratio_[1]:.1%}")
print(f"Total explained variance: {pca.explained_variance_ratio_.sum():.1%}")

# Plot PCA
fig, ax = plt.subplots(figsize=(12, 10))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', 
                    s=20, alpha=0.6, edgecolors='k', linewidth=0.5)
ax.set_xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
ax.set_ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
ax.set_title('PCA Visualization of Maternal Care Utilisation Patterns\nColored by Cluster', fontsize=14)
plt.colorbar(scatter, ax=ax, label='Cluster')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('cluster_pca_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: cluster_pca_visualization.png")

# ============================================================
# 4. DIMENSIONALITY REDUCTION - UMAP (if available)
# ============================================================

if UMAP_AVAILABLE:
    print("\n" + "-"*70)
    print("UMAP DIMENSIONALITY REDUCTION")
    print("-"*70)
    
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
    X_umap = reducer.fit_transform(X)
    
    # Plot UMAP
    fig, ax = plt.subplots(figsize=(12, 10))
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=labels, cmap='tab10',
                        s=20, alpha=0.6, edgecolors='k', linewidth=0.5)
    ax.set_xlabel('UMAP Dimension 1', fontsize=12)
    ax.set_ylabel('UMAP Dimension 2', fontsize=12)
    ax.set_title('UMAP Visualization of Maternal Care Utilisation Patterns\nColored by Cluster', fontsize=14)
    plt.colorbar(scatter, ax=ax, label='Cluster')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('cluster_umap_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved: cluster_umap_visualization.png")
else:
    print("\nUMAP not available. Skipping UMAP visualization.")

# ============================================================
# 5. SOCIODEMOGRAPHIC PATTERNING VISUALIZATIONS
# ============================================================

print("\n" + "-"*70)
print("SOCIODEMOGRAPHIC PATTERNING VISUALIZATIONS")
print("-"*70)

# Combine data
df_combined = features.copy()
df_combined['cluster'] = labels
for col in socio_vars.columns:
    df_combined[col] = socio_vars[col]

# Wealth quintile by cluster
if 'wealth_quintile' in df_combined.columns:
    fig, ax = plt.subplots(figsize=(12, 6))
    wealth_crosstab = pd.crosstab(df_combined['cluster'], df_combined['wealth_quintile'], 
                                  normalize='index') * 100
    wealth_crosstab.plot(kind='bar', stacked=True, ax=ax, colormap='viridis')
    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('Percentage', fontsize=12)
    ax.set_title('Wealth Quintile Distribution by Cluster', fontsize=14)
    ax.legend(title='Wealth Quintile', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_xticklabels([f'Cluster {int(x)}' for x in ax.get_xticks()], rotation=0)
    plt.tight_layout()
    plt.savefig('cluster_wealth_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved: cluster_wealth_distribution.png")

# Education by cluster
if 'education_level' in df_combined.columns:
    fig, ax = plt.subplots(figsize=(12, 6))
    edu_crosstab = pd.crosstab(df_combined['cluster'], df_combined['education_level'],
                               normalize='index') * 100
    edu_crosstab.plot(kind='bar', stacked=True, ax=ax, colormap='plasma')
    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('Percentage', fontsize=12)
    ax.set_title('Education Level Distribution by Cluster', fontsize=14)
    ax.legend(title='Education Level', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_xticklabels([f'Cluster {int(x)}' for x in ax.get_xticks()], rotation=0)
    plt.tight_layout()
    plt.savefig('cluster_education_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved: cluster_education_distribution.png")

# Residence by cluster
if 'residence' in df_combined.columns:
    fig, ax = plt.subplots(figsize=(10, 6))
    res_crosstab = pd.crosstab(df_combined['cluster'], df_combined['residence'],
                               normalize='index') * 100
    res_crosstab.plot(kind='bar', ax=ax, color=['steelblue', 'coral'], edgecolor='black')
    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('Percentage', fontsize=12)
    ax.set_title('Residence (Urban/Rural) Distribution by Cluster', fontsize=14)
    ax.legend(title='Residence')
    ax.set_xticklabels([f'Cluster {int(x)}' for x in ax.get_xticks()], rotation=0)
    plt.tight_layout()
    plt.savefig('cluster_residence_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved: cluster_residence_distribution.png")

# ============================================================
# 6. DETAILED CLUSTER PROFILE TABLE
# ============================================================

print("\n" + "-"*70)
print("CREATING DETAILED CLUSTER PROFILE TABLE")
print("-"*70)

# Create comprehensive profile table
profile_table = []
for cluster_id in sorted(set(labels)):
    cluster_mask = labels == cluster_id
    cluster_data = features[cluster_mask]
    n = cluster_mask.sum()
    
    row = {
        'Cluster': cluster_id,
        'N': n,
        'Percentage': f"{n/len(labels)*100:.1f}%"
    }
    
    # Add feature means
    for col in feature_names:
        if features[col].nunique() > 2:  # Continuous
            row[f'{col} (mean)'] = f"{cluster_data[col].mean():.2f}"
        else:  # Binary
            row[f'{col} (%)'] = f"{cluster_data[col].mean()*100:.1f}%"
    
    profile_table.append(row)

profile_df = pd.DataFrame(profile_table)
profile_df.to_csv('detailed_cluster_profiles.csv', index=False)
print("✓ Saved: detailed_cluster_profiles.csv")

# Print summary
print("\nCluster Summary:")
print(profile_df[['Cluster', 'N', 'Percentage']].to_string(index=False))

print("\n" + "="*70)
print("VISUALIZATIONS COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  - cluster_profiles_heatmap.png")
print("  - cluster_pca_visualization.png")
if UMAP_AVAILABLE:
    print("  - cluster_umap_visualization.png")
print("  - cluster_wealth_distribution.png")
print("  - cluster_education_distribution.png")
print("  - cluster_residence_distribution.png")
print("  - detailed_cluster_profiles.csv")
