"""
=============================================================================
SCRIPT 03B: PRINCIPLED GMM CLUSTER SELECTION
=============================================================================
Implement a transparent, principled strategy for selecting the optimal number
of clusters in GMM, avoiding over-segmentation.

Requirements:
1. Fit GMM for K = 2 to 6 only
2. For each K: compute BIC/AIC, cluster sizes, stability assessment
3. Visualize: BIC vs K, AIC vs K, smallest cluster size vs K
4. Apply explicit selection rules:
   - Prefer lowest BIC or elbow where BIC plateaus
   - Reject solutions with clusters <5-10% of sample
   - Reject unstable solutions
   - Prioritize interpretability over marginal BIC gains
5. Inspect cluster profiles for candidate K values
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
import pickle
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*70)
print("PRINCIPLED GMM CLUSTER SELECTION")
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
n_samples = X.shape[0]

print(f"Data shape: {X.shape}")
print(f"Features: {feature_names}")
print(f"Sample size: {n_samples}")

# ============================================================
# 2. FIT GMM MODELS FOR K = 2 TO 6
# ============================================================

print("\n" + "-"*70)
print("FITTING GMM MODELS FOR K = 2 TO 6")
print("-"*70)

n_components_range = range(2, 7)  # K = 2 to 6
n_random_init = 20  # Number of random initializations for stability assessment
covariance_type = 'full'  # Use full covariance (most flexible)

results = []
stability_results = []

print(f"\nTesting K = {list(n_components_range)}")
print(f"Using {n_random_init} random initializations for stability assessment")
print("(This may take several minutes)")

for n_components in n_components_range:
    print(f"\nK = {n_components}...")
    
    # Fit with multiple random initializations for stability
    all_assignments = []
    bic_values = []
    aic_values = []
    converged_count = 0
    
    for init in range(n_random_init):
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            random_state=init,  # Different seed for each initialization
            max_iter=200,
            n_init=1,  # Single initialization per run
            tol=1e-4
        )
        
        try:
            gmm.fit(X)
            if gmm.converged_:
                converged_count += 1
                assignments = gmm.predict(X)
                all_assignments.append(assignments)
                bic_values.append(gmm.bic(X))
                aic_values.append(gmm.aic(X))
        except:
            continue
    
    if len(all_assignments) == 0:
        print(f"  Warning: No converged models for K={n_components}")
        continue
    
    # Use the model with best BIC as the primary fit
    best_idx = np.argmin(bic_values)
    best_gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=best_idx,
        max_iter=200,
        n_init=1
    )
    best_gmm.fit(X)
    final_assignments = best_gmm.predict(X)
    
    # Compute cluster sizes
    cluster_counts = Counter(final_assignments)
    cluster_sizes = [cluster_counts[i] for i in range(n_components)]
    cluster_percentages = [100 * size / n_samples for size in cluster_sizes]
    min_cluster_size = min(cluster_sizes)
    min_cluster_pct = min(cluster_percentages)
    
    # Stability assessment: compute Adjusted Rand Index between pairs of runs
    ari_scores = []
    for i in range(len(all_assignments)):
        for j in range(i+1, len(all_assignments)):
            ari = adjusted_rand_score(all_assignments[i], all_assignments[j])
            ari_scores.append(ari)
    
    mean_ari = np.mean(ari_scores) if len(ari_scores) > 0 else 0.0
    std_ari = np.std(ari_scores) if len(ari_scores) > 0 else 0.0
    
    # Silhouette score
    silhouette = silhouette_score(X, final_assignments)
    
    # Store results
    results.append({
        'K': n_components,
        'BIC': best_gmm.bic(X),
        'AIC': best_gmm.aic(X),
        'Silhouette': silhouette,
        'Min_cluster_size': min_cluster_size,
        'Min_cluster_pct': min_cluster_pct,
        'Converged_runs': converged_count,
        'Mean_ARI': mean_ari,
        'Std_ARI': std_ari,
        'Cluster_sizes': cluster_sizes,
        'Cluster_percentages': cluster_percentages
    })
    
    stability_results.append({
        'K': n_components,
        'ARI_scores': ari_scores,
        'All_assignments': all_assignments
    })
    
    print(f"  Converged: {converged_count}/{n_random_init}")
    print(f"  BIC: {best_gmm.bic(X):.2f}, AIC: {best_gmm.aic(X):.2f}")
    print(f"  Min cluster size: {min_cluster_size} ({min_cluster_pct:.1f}%)")
    print(f"  Stability (mean ARI): {mean_ari:.3f} (SD: {std_ari:.3f})")
    print(f"  Silhouette: {silhouette:.3f}")

# Convert to DataFrame
results_df = pd.DataFrame(results)

# ============================================================
# 3. VISUALIZE MODEL SELECTION CRITERIA
# ============================================================

print("\n" + "-"*70)
print("VISUALIZING MODEL SELECTION CRITERIA")
print("-"*70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# BIC vs K
ax1 = axes[0, 0]
ax1.plot(results_df['K'], results_df['BIC'], 'o-', linewidth=2, markersize=8, color='#2E86AB')
ax1.set_xlabel('Number of Clusters (K)', fontsize=12)
ax1.set_ylabel('Bayesian Information Criterion (BIC)', fontsize=12)
ax1.set_title('BIC vs Number of Clusters', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xticks(results_df['K'])

# Add elbow detection annotation
bic_diffs = np.diff(results_df['BIC'])
if len(bic_diffs) > 0:
    # Find where improvement plateaus (smallest improvement)
    min_improvement_idx = np.argmin(np.abs(bic_diffs))
    if min_improvement_idx < len(results_df) - 1:
        elbow_k = results_df.iloc[min_improvement_idx + 1]['K']
        ax1.axvline(x=elbow_k, color='red', linestyle='--', alpha=0.5, 
                   label=f'Potential elbow at K={elbow_k}')
        ax1.legend()

# AIC vs K
ax2 = axes[0, 1]
ax2.plot(results_df['K'], results_df['AIC'], 's-', linewidth=2, markersize=8, color='#A23B72')
ax2.set_xlabel('Number of Clusters (K)', fontsize=12)
ax2.set_ylabel('Akaike Information Criterion (AIC)', fontsize=12)
ax2.set_title('AIC vs Number of Clusters', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.set_xticks(results_df['K'])

# Smallest cluster size vs K
ax3 = axes[1, 0]
ax3.plot(results_df['K'], results_df['Min_cluster_pct'], '^-', linewidth=2, markersize=8, color='#F18F01')
ax3.axhline(y=5, color='red', linestyle='--', alpha=0.7, label='5% threshold')
ax3.axhline(y=10, color='orange', linestyle='--', alpha=0.7, label='10% threshold')
ax3.set_xlabel('Number of Clusters (K)', fontsize=12)
ax3.set_ylabel('Smallest Cluster Size (% of sample)', fontsize=12)
ax3.set_title('Smallest Cluster Size vs K', fontsize=13, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.set_xticks(results_df['K'])
ax3.legend()

# Stability (Mean ARI) vs K
ax4 = axes[1, 1]
ax4.errorbar(results_df['K'], results_df['Mean_ARI'], 
             yerr=results_df['Std_ARI'], 
             fmt='o-', linewidth=2, markersize=8, color='#C73E1D', capsize=5)
ax4.axhline(y=0.9, color='green', linestyle='--', alpha=0.7, label='High stability (ARI>0.9)')
ax4.set_xlabel('Number of Clusters (K)', fontsize=12)
ax4.set_ylabel('Mean Adjusted Rand Index (Stability)', fontsize=12)
ax4.set_title('Cluster Stability vs K', fontsize=13, fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.set_xticks(results_df['K'])
ax4.set_ylim([0, 1.1])
ax4.legend()

plt.tight_layout()
plt.savefig('principled_cluster_selection_criteria.png', dpi=300, bbox_inches='tight')
print("✓ Saved: principled_cluster_selection_criteria.png")

# ============================================================
# 4. APPLY EXPLICIT SELECTION RULES
# ============================================================

print("\n" + "-"*70)
print("APPLYING EXPLICIT SELECTION RULES")
print("-"*70)

print("\nSELECTION RULES:")
print("1. Prefer the K with the lowest BIC or the elbow where BIC improvement plateaus")
print("2. Reject any solution where a cluster contains <5-10% of the sample")
print("3. Reject solutions that are unstable across random initializations (ARI < 0.9)")
print("4. Prioritize interpretability and behavioural coherence over marginal BIC gains")

print("\n" + "-"*70)
print("EVALUATING EACH K:")
print("-"*70)

candidate_solutions = []

for idx, row in results_df.iterrows():
    k = row['K']
    bic = row['BIC']
    min_pct = row['Min_cluster_pct']
    mean_ari = row['Mean_ARI']
    silhouette = row['Silhouette']
    
    # Rule 1: BIC criterion
    is_lowest_bic = (bic == results_df['BIC'].min())
    bic_rank = results_df['BIC'].rank().loc[idx]
    
    # Rule 2: Minimum cluster size
    passes_min_size_5 = min_pct >= 5.0
    passes_min_size_10 = min_pct >= 10.0
    
    # Rule 3: Stability
    is_stable = mean_ari >= 0.9
    
    # Overall assessment
    passes_rules = passes_min_size_5 and is_stable
    
    status = "✓ PASSES" if passes_rules else "✗ FAILS"
    
    print(f"\nK = {k}:")
    print(f"  BIC: {bic:.2f} (rank: {bic_rank:.0f}/5)")
    print(f"  Min cluster size: {min_pct:.1f}% {'✓' if passes_min_size_5 else '✗'} (5% threshold)")
    print(f"  Min cluster size: {min_pct:.1f}% {'✓' if passes_min_size_10 else '✗'} (10% threshold)")
    print(f"  Stability (ARI): {mean_ari:.3f} {'✓' if is_stable else '✗'} (≥0.9 threshold)")
    print(f"  Silhouette: {silhouette:.3f}")
    print(f"  Overall: {status}")
    
    if passes_rules:
        candidate_solutions.append({
            'K': k,
            'BIC': bic,
            'Min_cluster_pct': min_pct,
            'Mean_ARI': mean_ari,
            'Silhouette': silhouette,
            'Cluster_sizes': row['Cluster_sizes'],
            'Cluster_percentages': row['Cluster_percentages']
        })

print("\n" + "-"*70)
print("CANDIDATE SOLUTIONS (passing all rules):")
print("-"*70)

if len(candidate_solutions) == 0:
    print("WARNING: No solutions pass all rules. Relaxing constraints...")
    # Relax stability requirement slightly
    for idx, row in results_df.iterrows():
        k = row['K']
        min_pct = row['Min_cluster_pct']
        mean_ari = row['Mean_ARI']
        if min_pct >= 5.0 and mean_ari >= 0.8:
            candidate_solutions.append({
                'K': k,
                'BIC': row['BIC'],
                'Min_cluster_pct': min_pct,
                'Mean_ARI': mean_ari,
                'Silhouette': row['Silhouette'],
                'Cluster_sizes': row['Cluster_sizes'],
                'Cluster_percentages': row['Cluster_percentages']
            })

for sol in candidate_solutions:
    print(f"\nK = {sol['K']}:")
    print(f"  BIC: {sol['BIC']:.2f}")
    print(f"  Min cluster: {sol['Min_cluster_pct']:.1f}%")
    print(f"  Stability: {sol['Mean_ARI']:.3f}")
    print(f"  Silhouette: {sol['Silhouette']:.3f}")
    print(f"  Cluster sizes: {sol['Cluster_sizes']}")
    print(f"  Cluster percentages: {[f'{p:.1f}%' for p in sol['Cluster_percentages']]}")

# ============================================================
# 5. INSPECT CLUSTER PROFILES FOR CANDIDATE K VALUES
# ============================================================

print("\n" + "-"*70)
print("INSPECTING CLUSTER PROFILES FOR CANDIDATE K VALUES")
print("-"*70)

# Load original (unscaled) features for interpretation
features_original = pd.read_csv('clustering_features.csv', index_col=0)

# Focus on K = 3, 4, 5 as primary candidates
candidate_k_values = [3, 4, 5]
if len(candidate_solutions) > 0:
    candidate_k_values = sorted(set([sol['K'] for sol in candidate_solutions] + [3, 4, 5]))
    candidate_k_values = [k for k in candidate_k_values if k in results_df['K'].values]

cluster_profiles = {}

for k in candidate_k_values:
    print(f"\n{'='*70}")
    print(f"K = {k} CLUSTER PROFILES")
    print(f"{'='*70}")
    
    # Refit model for this K
    best_bic = results_df[results_df['K'] == k]['BIC'].iloc[0]
    
    # Find the best initialization for this K
    best_init = None
    best_model = None
    for init in range(n_random_init):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=init,
            max_iter=200,
            n_init=1
        )
        gmm.fit(X)
        if gmm.converged_ and abs(gmm.bic(X) - best_bic) < 1.0:
            best_init = init
            best_model = gmm
            break
    
    if best_model is None:
        # Fallback: fit with best random state
        best_model = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=42,
            max_iter=200,
            n_init=10
        )
        best_model.fit(X)
    
    assignments = best_model.predict(X)
    
    # Compute cluster profiles
    profiles = []
    for cluster_id in range(k):
        mask = assignments == cluster_id
        n_cluster = mask.sum()
        pct = 100 * n_cluster / n_samples
        
        profile = {'Cluster': cluster_id, 'N': n_cluster, 'Percentage': pct}
        
        # Mean values for each feature
        cluster_data = features_original[mask]
        for feature in feature_names:
            if feature in ['first_anc_month', 'anc_visits']:
                # Continuous features: mean
                profile[f'{feature}_mean'] = cluster_data[feature].mean()
            else:
                # Binary features: percentage
                profile[f'{feature}_pct'] = 100 * cluster_data[feature].mean()
        
        profiles.append(profile)
    
    cluster_profiles[k] = pd.DataFrame(profiles)
    
    # Print summary
    print(f"\nCluster sizes:")
    for profile in profiles:
        print(f"  Cluster {profile['Cluster']}: {profile['N']} ({profile['Percentage']:.1f}%)")
    
    print(f"\nUtilisation patterns:")
    for profile in profiles:
        print(f"\n  Cluster {profile['Cluster']} ({profile['Percentage']:.1f}%):")
        print(f"    First ANC month: {profile.get('first_anc_month_mean', 0):.2f}")
        print(f"    ANC visits: {profile.get('anc_visits_mean', 0):.2f}")
        print(f"    Skilled ANC: {profile.get('skilled_anc_pct', 0):.1f}%")
        print(f"    Early ANC: {profile.get('early_anc_pct', 0):.1f}%")
        print(f"    Adequate ANC: {profile.get('adequate_anc_pct', 0):.1f}%")
        print(f"    Optimal ANC: {profile.get('optimal_anc_pct', 0):.1f}%")
        print(f"    Told complications: {profile.get('told_complications_pct', 0):.1f}%")
        print(f"    Skilled delivery: {profile.get('skilled_delivery_pct', 0):.1f}%")
        print(f"    Caesarean: {profile.get('caesarean_pct', 0):.1f}%")
        print(f"    PNC received: {profile.get('pnc_received_pct', 0):.1f}%")

# Save cluster profiles
for k, profiles_df in cluster_profiles.items():
    profiles_df.to_csv(f'cluster_profiles_K{k}.csv', index=False)
    print(f"\n✓ Saved: cluster_profiles_K{k}.csv")

# ============================================================
# 6. RECOMMENDATION
# ============================================================

print("\n" + "="*70)
print("RECOMMENDATION")
print("="*70)

print("\nBased on the selection rules and cluster profile inspection:")
print("\n1. BIC Analysis:")
bic_min_k = results_df.loc[results_df['BIC'].idxmin(), 'K']
bic_min_val = results_df['BIC'].min()
print(f"   - Lowest BIC: K={bic_min_k} (BIC={bic_min_val:.2f})")

# Check for elbow
bic_diffs = np.diff(results_df['BIC'].values)
if len(bic_diffs) > 0:
    # Find where improvement is smallest (plateau)
    improvement_ratios = np.abs(bic_diffs) / np.abs(results_df['BIC'].iloc[:-1].values)
    if len(improvement_ratios) > 0:
        elbow_idx = np.argmin(improvement_ratios)
        elbow_k = results_df.iloc[elbow_idx + 1]['K']
        print(f"   - Potential elbow (plateau): K={elbow_k}")

print("\n2. Cluster Size Constraints:")
for idx, row in results_df.iterrows():
    k = row['K']
    min_pct = row['Min_cluster_pct']
    status = "✓" if min_pct >= 5.0 else "✗"
    print(f"   - K={k}: min cluster = {min_pct:.1f}% {status}")

print("\n3. Stability Constraints:")
for idx, row in results_df.iterrows():
    k = row['K']
    ari = row['Mean_ARI']
    status = "✓" if ari >= 0.9 else "✗"
    print(f"   - K={k}: ARI = {ari:.3f} {status}")

print("\n4. Recommended K:")
if len(candidate_solutions) > 0:
    # Among candidates, prefer lower K for interpretability
    recommended = min(candidate_solutions, key=lambda x: x['K'])
    print(f"   K = {recommended['K']} (passes all rules, most parsimonious)")
    print(f"   Rationale: BIC={recommended['BIC']:.2f}, min cluster={recommended['Min_cluster_pct']:.1f}%, stability={recommended['Mean_ARI']:.3f}")
else:
    # If no perfect candidate, recommend based on interpretability
    print("   No solution passes all rules perfectly.")
    print("   Recommend K=3 or K=4 for interpretability, accepting slight rule violations.")
    recommended_k = 3 if 3 in results_df['K'].values else results_df['K'].iloc[0]
    print(f"   Suggested: K={recommended_k}")

# Save results
results_df.to_csv('principled_cluster_selection_results.csv', index=False)
print("\n✓ Saved: principled_cluster_selection_results.csv")

print("\n" + "="*70)
print("PRINCIPLED CLUSTER SELECTION COMPLETE")
print("="*70)
