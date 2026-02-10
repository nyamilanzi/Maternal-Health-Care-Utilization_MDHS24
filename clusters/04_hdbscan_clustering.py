"""
=============================================================================
SCRIPT 04: HDBSCAN CLUSTERING
=============================================================================
Apply HDBSCAN clustering to maternal care utilisation patterns.
- Density-based approach
- Handles irregular cluster shapes
- Allows noise points (outliers)
- Determine optimal parameters using stability
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    print("HDBSCAN not available. Install with: pip install hdbscan")

from sklearn.metrics import silhouette_score, silhouette_samples
import pickle

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

print("="*70)
print("HDBSCAN CLUSTERING")
print("="*70)

if not HDBSCAN_AVAILABLE:
    print("\nERROR: HDBSCAN not installed.")
    print("Install with: pip install hdbscan")
    exit(1)

# ============================================================
# 1. LOAD STANDARDIZED DATA
# ============================================================

print("\n" + "-"*70)
print("LOADING DATA")
print("-"*70)

features_scaled = pd.read_csv('clustering_features_scaled.csv', index_col=0)
X = features_scaled.values
feature_names = features_scaled.columns.tolist()

print(f"Data shape: {X.shape}")
print(f"Features: {feature_names}")

# ============================================================
# 2. METHODOLOGICAL ASSUMPTIONS
# ============================================================

print("\n" + "-"*70)
print("HDBSCAN METHODOLOGICAL ASSUMPTIONS")
print("-"*70)

print("""
HDBSCAN ASSUMPTIONS:

1. Clusters are dense regions separated by sparse regions
2. Cluster density can vary (hierarchical density-based)
3. Points in sparse regions are treated as noise
4. Clusters can have arbitrary shapes (not just spherical)
5. Based on mutual reachability distance and minimum spanning tree

KEY PARAMETERS:
- min_cluster_size: minimum points to form a cluster
- min_samples: controls conservativeness of clustering
- cluster_selection_epsilon: allows flat cluster extraction

ADVANTAGES:
- No need to specify number of clusters a priori
- Handles irregular cluster shapes
- Identifies noise/outliers
- Robust to parameter selection
- Hierarchical structure provides stability

LIMITATIONS:
- Requires density-based structure
- May struggle with high-dimensional data
- Noise points are excluded from clusters
- Sensitive to min_cluster_size parameter
""")

# ============================================================
# 3. PARAMETER SELECTION
# ============================================================

print("\n" + "-"*70)
print("PARAMETER SELECTION")
print("-"*70)

# Test different parameter combinations
min_cluster_sizes = [50, 100, 200, 300, 500]
min_samples_list = [10, 20, 30, 50]

results = []

print("\nTesting different parameter combinations...")
print("(This may take a few minutes)")

for min_cluster_size in min_cluster_sizes:
    for min_samples in min_samples_list:
        if min_samples >= min_cluster_size:
            continue  # min_samples should be < min_cluster_size
        
        try:
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric='euclidean',
                cluster_selection_method='eom'
            )
            labels = clusterer.fit_predict(X)
            
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            noise_pct = n_noise / len(labels) * 100
            
            # Calculate silhouette (only if >1 cluster and not all noise)
            if n_clusters > 1 and n_noise < len(labels) * 0.9:
                # Only use non-noise points for silhouette
                non_noise_mask = labels != -1
                if non_noise_mask.sum() > 1:
                    silhouette = silhouette_score(X[non_noise_mask], labels[non_noise_mask])
                else:
                    silhouette = -1
            else:
                silhouette = -1
            
            # Cluster stability (from HDBSCAN)
            cluster_persistence = clusterer.cluster_persistence_
            avg_persistence = cluster_persistence.mean() if len(cluster_persistence) > 0 else 0
            
            # Calculate cluster sizes
            cluster_sizes = pd.Series(labels[labels != -1]).value_counts()
            min_cluster_size_actual = cluster_sizes.min() if len(cluster_sizes) > 0 else 0
            max_cluster_size_actual = cluster_sizes.max() if len(cluster_sizes) > 0 else 0
            
            results.append({
                'min_cluster_size': min_cluster_size,
                'min_samples': min_samples,
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'noise_pct': noise_pct,
                'silhouette': silhouette,
                'avg_persistence': avg_persistence,
                'min_cluster_size_actual': min_cluster_size_actual,
                'max_cluster_size_actual': max_cluster_size_actual
            })
            
        except Exception as e:
            print(f"  Error with min_cluster_size={min_cluster_size}, min_samples={min_samples}: {e}")
            continue

results_df = pd.DataFrame(results)

# Filter reasonable solutions (not too much noise, at least 2 clusters)
reasonable = results_df[
    (results_df['noise_pct'] < 50) &  # Less than 50% noise
    (results_df['n_clusters'] >= 2) &  # At least 2 clusters
    (results_df['n_clusters'] <= 10)  # At most 10 clusters
]

if len(reasonable) > 0:
    # Select best by silhouette score
    best_idx = reasonable['silhouette'].idxmax()
    best_params = reasonable.loc[best_idx]
else:
    # Fall back to any solution
    best_idx = results_df['silhouette'].idxmax()
    best_params = results_df.loc[best_idx]

print("\n" + "-"*70)
print("PARAMETER SELECTION RESULTS")
print("-"*70)

print(f"\nBest parameters:")
print(f"  min_cluster_size: {best_params['min_cluster_size']}")
print(f"  min_samples: {best_params['min_samples']}")
print(f"  Number of clusters: {best_params['n_clusters']}")
print(f"  Noise points: {best_params['n_noise']} ({best_params['noise_pct']:.1f}%)")
print(f"  Silhouette score: {best_params['silhouette']:.3f}")
print(f"  Average persistence: {best_params['avg_persistence']:.3f}")

# Plot parameter selection results
if len(results_df) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Number of clusters
    ax1 = axes[0, 0]
    for mcs in min_cluster_sizes[:3]:  # Show top 3
        subset = results_df[results_df['min_cluster_size'] == mcs]
        if len(subset) > 0:
            ax1.plot(subset['min_samples'], subset['n_clusters'], 
                    marker='o', label=f'min_cluster_size={mcs}')
    ax1.set_xlabel('min_samples')
    ax1.set_ylabel('Number of Clusters')
    ax1.set_title('Number of Clusters by Parameters')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Noise percentage
    ax2 = axes[0, 1]
    for mcs in min_cluster_sizes[:3]:
        subset = results_df[results_df['min_cluster_size'] == mcs]
        if len(subset) > 0:
            ax2.plot(subset['min_samples'], subset['noise_pct'], 
                    marker='s', label=f'min_cluster_size={mcs}')
    ax2.set_xlabel('min_samples')
    ax2.set_ylabel('Noise Points (%)')
    ax2.set_title('Noise Percentage by Parameters')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Silhouette score
    ax3 = axes[1, 0]
    for mcs in min_cluster_sizes[:3]:
        subset = results_df[results_df['min_cluster_size'] == mcs]
        if len(subset) > 0:
            ax3.plot(subset['min_samples'], subset['silhouette'], 
                    marker='^', label=f'min_cluster_size={mcs}')
    ax3.set_xlabel('min_samples')
    ax3.set_ylabel('Silhouette Score')
    ax3.set_title('Silhouette Score by Parameters')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Persistence
    ax4 = axes[1, 1]
    for mcs in min_cluster_sizes[:3]:
        subset = results_df[results_df['min_cluster_size'] == mcs]
        if len(subset) > 0:
            ax4.plot(subset['min_samples'], subset['avg_persistence'], 
                    marker='d', label=f'min_cluster_size={mcs}')
    ax4.set_xlabel('min_samples')
    ax4.set_ylabel('Average Persistence')
    ax4.set_title('Cluster Persistence by Parameters')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('hdbscan_parameter_selection.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: hdbscan_parameter_selection.png")

# ============================================================
# 4. FIT FINAL HDBSCAN MODEL
# ============================================================

print("\n" + "-"*70)
print("FITTING FINAL HDBSCAN MODEL")
print("-"*70)

optimal_min_cluster_size = int(best_params['min_cluster_size'])
optimal_min_samples = int(best_params['min_samples'])

print(f"\nSelected parameters:")
print(f"  min_cluster_size: {optimal_min_cluster_size}")
print(f"  min_samples: {optimal_min_samples}")

clusterer_final = hdbscan.HDBSCAN(
    min_cluster_size=optimal_min_cluster_size,
    min_samples=optimal_min_samples,
    metric='euclidean',
    cluster_selection_method='eom'
)

labels_hdbscan = clusterer_final.fit_predict(X)

# Get cluster probabilities (outlier scores)
probabilities = clusterer_final.probabilities_

print(f"\n✓ Model fitted successfully")

# ============================================================
# 5. CLUSTER CHARACTERISTICS
# ============================================================

print("\n" + "-"*70)
print("CLUSTER CHARACTERISTICS")
print("-"*70)

unique_labels = set(labels_hdbscan)
n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
n_noise = list(labels_hdbscan).count(-1)

print(f"\nNumber of clusters: {n_clusters}")
print(f"Noise points: {n_noise} ({n_noise/len(labels_hdbscan)*100:.1f}%)")

cluster_sizes = pd.Series(labels_hdbscan[labels_hdbscan != -1]).value_counts().sort_index()
print("\nCluster sizes (excluding noise):")
for cluster_id, size in cluster_sizes.items():
    pct = size / (len(labels_hdbscan) - n_noise) * 100
    print(f"  Cluster {cluster_id}: {size:,} women ({pct:.1f}%)")

# ============================================================
# 6. INTERNAL VALIDATION
# ============================================================

print("\n" + "-"*70)
print("INTERNAL VALIDATION")
print("-"*70)

# Silhouette score (only for non-noise points)
non_noise_mask = labels_hdbscan != -1
if non_noise_mask.sum() > 1 and len(set(labels_hdbscan[non_noise_mask])) > 1:
    silhouette_avg = silhouette_score(X[non_noise_mask], labels_hdbscan[non_noise_mask])
    print(f"\nAverage Silhouette Score (non-noise points): {silhouette_avg:.3f}")
    
    # Silhouette by cluster
    silhouette_scores = silhouette_samples(X[non_noise_mask], labels_hdbscan[non_noise_mask])
    silhouette_by_cluster = pd.DataFrame({
        'cluster': labels_hdbscan[non_noise_mask],
        'silhouette': silhouette_scores
    }).groupby('cluster')['silhouette'].agg(['mean', 'std'])
    
    print("\nSilhouette scores by cluster:")
    print(silhouette_by_cluster.round(3))
else:
    silhouette_avg = -1
    print("\nCannot calculate silhouette score (insufficient clusters or too much noise)")

# Cluster persistence
if hasattr(clusterer_final, 'cluster_persistence_'):
    persistence = clusterer_final.cluster_persistence_
    print(f"\nCluster persistence: {persistence}")
    print(f"Average persistence: {persistence.mean():.3f}")

# ============================================================
# 7. SAVE RESULTS
# ============================================================

# Save cluster assignments
cluster_assignments = pd.DataFrame({
    'cluster': labels_hdbscan,
    'probability': probabilities,
    'is_noise': (labels_hdbscan == -1).astype(int)
}, index=features_scaled.index)

cluster_assignments.to_csv('hdbscan_cluster_assignments.csv', index=True)
print("\n✓ Saved: hdbscan_cluster_assignments.csv")

# Save model
with open('hdbscan_model.pkl', 'wb') as f:
    pickle.dump({
        'model': clusterer_final,
        'min_cluster_size': optimal_min_cluster_size,
        'min_samples': optimal_min_samples,
        'feature_names': feature_names,
        'silhouette_score': silhouette_avg,
        'n_clusters': n_clusters,
        'n_noise': n_noise
    }, f)
print("✓ Saved: hdbscan_model.pkl")

# Save parameter selection results
results_df.to_csv('hdbscan_parameter_selection_results.csv', index=False)
print("✓ Saved: hdbscan_parameter_selection_results.csv")

print("\n" + "="*70)
print("HDBSCAN CLUSTERING COMPLETE")
print("="*70)
print(f"\nNumber of clusters: {n_clusters}")
print(f"Noise points: {n_noise} ({n_noise/len(labels_hdbscan)*100:.1f}%)")
if silhouette_avg > -1:
    print(f"Average silhouette score: {silhouette_avg:.3f}")
print(f"\nNext step: Run 05_cluster_comparison.py")
