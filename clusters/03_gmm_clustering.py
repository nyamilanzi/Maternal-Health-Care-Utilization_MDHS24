"""
=============================================================================
SCRIPT 03: GAUSSIAN MIXTURE MODEL CLUSTERING
=============================================================================
Apply GMM clustering to maternal care utilisation patterns.
- Model-based, probabilistic approach
- Assumes multivariate Gaussian distributions
- Determine optimal number of components using BIC/AIC
- Assess internal validity
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, silhouette_samples
import pickle

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

print("="*70)
print("GAUSSIAN MIXTURE MODEL CLUSTERING")
print("="*70)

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
print("GMM METHODOLOGICAL ASSUMPTIONS")
print("-"*70)

print("""
GAUSSIAN MIXTURE MODEL ASSUMPTIONS:

1. Data can be modeled as a mixture of K multivariate Gaussian distributions
2. Each cluster follows a multivariate normal distribution
3. Observations are generated from one of K components with probabilities π_k
4. Covariance structure can be:
   - Full: each component has its own covariance matrix (most flexible)
   - Tied: all components share the same covariance matrix
   - Diagonal: features are independent within each component
   - Spherical: equal variance in all directions

ADVANTAGES:
- Probabilistic assignment (soft clustering)
- Handles overlapping clusters
- Provides likelihood-based model selection (BIC/AIC)
- Can estimate cluster uncertainty

LIMITATIONS:
- Assumes Gaussian distributions (may not fit binary features well)
- Sensitive to initialization
- Can struggle with non-convex clusters
""")

# ============================================================
# 3. MODEL SELECTION: NUMBER OF COMPONENTS
# ============================================================

print("\n" + "-"*70)
print("SELECTING OPTIMAL NUMBER OF COMPONENTS")
print("-"*70)

# Test different numbers of components
n_components_range = range(2, 11)
covariance_types = ['full', 'tied', 'diag']

results = []

print("\nTesting different numbers of components and covariance types...")
print("(This may take a few minutes)")

for n_components in n_components_range:
    for cov_type in covariance_types:
        try:
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type=cov_type,
                random_state=42,
                max_iter=100,
                n_init=10
            )
            gmm.fit(X)
            
            # Calculate metrics
            labels = gmm.predict(X)
            bic = gmm.bic(X)
            aic = gmm.aic(X)
            log_likelihood = gmm.score(X) * len(X)
            
            # Silhouette score (only if >1 cluster and not all same label)
            if len(np.unique(labels)) > 1:
                silhouette = silhouette_score(X, labels)
            else:
                silhouette = -1
            
            # Check for convergence
            converged = gmm.converged_
            
            results.append({
                'n_components': n_components,
                'covariance_type': cov_type,
                'bic': bic,
                'aic': aic,
                'log_likelihood': log_likelihood,
                'silhouette': silhouette,
                'converged': converged
            })
            
        except Exception as e:
            print(f"  Error with n_components={n_components}, cov_type={cov_type}: {e}")
            continue

results_df = pd.DataFrame(results)

# Find best model by BIC (lower is better)
best_bic_idx = results_df['bic'].idxmin()
best_model_bic = results_df.loc[best_bic_idx]

# Find best model by AIC (lower is better)
best_aic_idx = results_df['aic'].idxmin()
best_model_aic = results_df.loc[best_aic_idx]

# Find best model by silhouette (higher is better, among converged)
converged_results = results_df[results_df['converged'] == True]
if len(converged_results) > 0:
    best_silhouette_idx = converged_results['silhouette'].idxmax()
    best_model_silhouette = converged_results.loc[best_silhouette_idx]
else:
    best_model_silhouette = None

print("\n" + "-"*70)
print("MODEL SELECTION RESULTS")
print("-"*70)

print(f"\nBest model by BIC:")
print(f"  Components: {best_model_bic['n_components']}")
print(f"  Covariance type: {best_model_bic['covariance_type']}")
print(f"  BIC: {best_model_bic['bic']:.2f}")
print(f"  AIC: {best_model_bic['aic']:.2f}")
print(f"  Silhouette: {best_model_bic['silhouette']:.3f}")

print(f"\nBest model by AIC:")
print(f"  Components: {best_model_aic['n_components']}")
print(f"  Covariance type: {best_model_aic['covariance_type']}")
print(f"  BIC: {best_model_aic['bic']:.2f}")
print(f"  AIC: {best_model_aic['aic']:.2f}")
print(f"  Silhouette: {best_model_aic['silhouette']:.3f}")

if best_model_silhouette is not None:
    print(f"\nBest model by Silhouette (among converged):")
    print(f"  Components: {best_model_silhouette['n_components']}")
    print(f"  Covariance type: {best_model_silhouette['covariance_type']}")
    print(f"  BIC: {best_model_silhouette['bic']:.2f}")
    print(f"  AIC: {best_model_silhouette['aic']:.2f}")
    print(f"  Silhouette: {best_model_silhouette['silhouette']:.3f}")

# Plot BIC and AIC curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for cov_type in covariance_types:
    subset = results_df[results_df['covariance_type'] == cov_type]
    if len(subset) > 0:
        axes[0].plot(subset['n_components'], subset['bic'], 
                    marker='o', label=f'{cov_type} (BIC)')
        axes[1].plot(subset['n_components'], subset['aic'], 
                    marker='s', label=f'{cov_type} (AIC)')

axes[0].set_xlabel('Number of Components')
axes[0].set_ylabel('BIC (lower is better)')
axes[0].set_title('Bayesian Information Criterion')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel('Number of Components')
axes[1].set_ylabel('AIC (lower is better)')
axes[1].set_title('Akaike Information Criterion')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gmm_model_selection.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✓ Saved: gmm_model_selection.png")

# ============================================================
# 4. FIT FINAL GMM MODEL
# ============================================================

print("\n" + "-"*70)
print("FITTING FINAL GMM MODEL")
print("-"*70)

# Use BIC-selected model (typically more conservative)
optimal_n = int(best_model_bic['n_components'])
optimal_cov = best_model_bic['covariance_type']

print(f"\nSelected model:")
print(f"  Components: {optimal_n}")
print(f"  Covariance type: {optimal_cov}")

gmm_final = GaussianMixture(
    n_components=optimal_n,
    covariance_type=optimal_cov,
    random_state=42,
    max_iter=200,
    n_init=20
)

gmm_final.fit(X)

# Get cluster assignments
labels_gmm = gmm_final.predict(X)
proba_gmm = gmm_final.predict_proba(X)

print(f"\n✓ Model fitted successfully")
print(f"  Converged: {gmm_final.converged_}")
print(f"  Iterations: {gmm_final.n_iter_}")

# ============================================================
# 5. CLUSTER CHARACTERISTICS
# ============================================================

print("\n" + "-"*70)
print("CLUSTER CHARACTERISTICS")
print("-"*70)

cluster_sizes = pd.Series(labels_gmm).value_counts().sort_index()
print("\nCluster sizes:")
for cluster_id, size in cluster_sizes.items():
    pct = size / len(labels_gmm) * 100
    print(f"  Cluster {cluster_id}: {size:,} women ({pct:.1f}%)")

# ============================================================
# 6. INTERNAL VALIDATION
# ============================================================

print("\n" + "-"*70)
print("INTERNAL VALIDATION")
print("-"*70)

silhouette_avg = silhouette_score(X, labels_gmm)
print(f"\nAverage Silhouette Score: {silhouette_avg:.3f}")

# Silhouette scores by cluster
silhouette_scores = silhouette_samples(X, labels_gmm)
silhouette_by_cluster = pd.DataFrame({
    'cluster': labels_gmm,
    'silhouette': silhouette_scores
}).groupby('cluster')['silhouette'].agg(['mean', 'std'])

print("\nSilhouette scores by cluster:")
print(silhouette_by_cluster.round(3))

# BIC and AIC
bic_final = gmm_final.bic(X)
aic_final = gmm_final.aic(X)
print(f"\nFinal model BIC: {bic_final:.2f}")
print(f"Final model AIC: {aic_final:.2f}")

# ============================================================
# 7. SAVE RESULTS
# ============================================================

# Save cluster assignments
cluster_assignments = pd.DataFrame({
    'cluster': labels_gmm,
    'max_probability': proba_gmm.max(axis=1)
}, index=features_scaled.index)

cluster_assignments.to_csv('gmm_cluster_assignments.csv', index=True)
print("\n✓ Saved: gmm_cluster_assignments.csv")

# Save model
with open('gmm_model.pkl', 'wb') as f:
    pickle.dump({
        'model': gmm_final,
        'n_components': optimal_n,
        'covariance_type': optimal_cov,
        'feature_names': feature_names,
        'silhouette_score': silhouette_avg,
        'bic': bic_final,
        'aic': aic_final
    }, f)
print("✓ Saved: gmm_model.pkl")

# Save model selection results
results_df.to_csv('gmm_model_selection_results.csv', index=False)
print("✓ Saved: gmm_model_selection_results.csv")

print("\n" + "="*70)
print("GMM CLUSTERING COMPLETE")
print("="*70)
print(f"\nOptimal number of clusters: {optimal_n}")
print(f"Average silhouette score: {silhouette_avg:.3f}")
print(f"\nNext step: Run 04_hdbscan_clustering.py")
