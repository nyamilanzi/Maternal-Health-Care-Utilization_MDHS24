"""
=============================================================================
SCRIPT 06: PREDICTABILITY OF CLUSTER MEMBERSHIP
=============================================================================
Assess how well cluster membership can be predicted using sociodemographic
variables as a form of explanatory validation and to inform targeting strategies.

Analysis:
1. Multinomial logistic regression (relative risk ratios)
2. Random forest classifier (non-linear comparison)
3. Model evaluation (F1, balanced accuracy, confusion matrix)
4. Interpretation of which clusters are well-predicted
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, classification_report, 
                           f1_score, balanced_accuracy_score, 
                           cohen_kappa_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

print("="*70)
print("PREDICTABILITY OF CLUSTER MEMBERSHIP")
print("="*70)

# ============================================================
# 1. LOAD DATA AND PREPARE CLUSTER ASSIGNMENTS
# ============================================================

print("\n" + "-"*70)
print("LOADING DATA")
print("-"*70)

features_scaled = pd.read_csv('clustering_features_scaled.csv', index_col=0)
sociodemographic = pd.read_csv('sociodemographic_validation.csv', index_col=0)

X_features = features_scaled.values
n_samples = X_features.shape[0]

print(f"Utilisation features: {X_features.shape}")
print(f"Sociodemographic variables: {sociodemographic.shape}")

# Fit K=3 GMM to get cluster assignments
print("\nFitting K=3 GMM model...")
gmm_k3 = GaussianMixture(
    n_components=3,
    covariance_type='full',
    random_state=42,
    max_iter=200,
    n_init=10
)
gmm_k3.fit(X_features)
cluster_assignments = gmm_k3.predict(X_features)

# Cluster sizes
unique, counts = np.unique(cluster_assignments, return_counts=True)
print(f"\nCluster distribution:")
for cluster_id, count in zip(unique, counts):
    pct = 100 * count / n_samples
    print(f"  Cluster {cluster_id}: {count} ({pct:.1f}%)")

# ============================================================
# 2. PREPARE PREDICTOR VARIABLES
# ============================================================

print("\n" + "-"*70)
print("PREPARING PREDICTOR VARIABLES")
print("-"*70)

# Create predictor dataframe
X_pred = pd.DataFrame(index=sociodemographic.index)

# Age (continuous)
if 'age' in sociodemographic.columns:
    X_pred['age'] = sociodemographic['age']

# Parity (continuous)
if 'parity' in sociodemographic.columns:
    X_pred['parity'] = sociodemographic['parity']

# Education level (categorical - one-hot encode)
if 'education_level' in sociodemographic.columns:
    education_dummies = pd.get_dummies(sociodemographic['education_level'], 
                                       prefix='education', drop_first=True)
    X_pred = pd.concat([X_pred, education_dummies], axis=1)
    print(f"  Education: {education_dummies.columns.tolist()}")

# Wealth quintile (categorical - one-hot encode)
if 'wealth_quintile' in sociodemographic.columns:
    wealth_dummies = pd.get_dummies(sociodemographic['wealth_quintile'], 
                                    prefix='wealth', drop_first=True)
    X_pred = pd.concat([X_pred, wealth_dummies], axis=1)
    print(f"  Wealth: {wealth_dummies.columns.tolist()}")

# Residence (binary - urban=1, rural=0)
if 'residence' in sociodemographic.columns:
    X_pred['residence_urban'] = (sociodemographic['residence'] == 'Urban').astype(int)
    print(f"  Residence: Urban (1) vs Rural (0)")

# Region (categorical - one-hot encode)
if 'region' in sociodemographic.columns:
    region_dummies = pd.get_dummies(sociodemographic['region'], 
                                    prefix='region', drop_first=True)
    X_pred = pd.concat([X_pred, region_dummies], axis=1)
    print(f"  Region: {region_dummies.columns.tolist()}")

# Create outcome variable
y = cluster_assignments

print(f"\nPredictor variables: {X_pred.shape[1]}")
print(f"Outcome: Cluster membership (K=3)")
print(f"Sample size: {len(X_pred)}")

# Check for missing values
if X_pred.isnull().any().any():
    print(f"\nWarning: Missing values detected. Dropping rows with missing values.")
    missing_mask = X_pred.isnull().any(axis=1)
    X_pred = X_pred[~missing_mask]
    y = y[~missing_mask]
    print(f"Final sample size: {len(X_pred)}")

# ============================================================
# 3. MULTINOMIAL LOGISTIC REGRESSION
# ============================================================

print("\n" + "="*70)
print("MULTINOMIAL LOGISTIC REGRESSION")
print("="*70)

# Split data (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_pred, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {len(X_train)} ({100*len(X_train)/len(X_pred):.1f}%)")
print(f"Test set: {len(X_test)} ({100*len(X_test)/len(X_pred):.1f}%)")

# Fit multinomial logistic regression
print("\nFitting multinomial logistic regression...")
mlr = LogisticRegression(
    solver='lbfgs',
    max_iter=1000,
    random_state=42,
    class_weight='balanced'  # Handle class imbalance
)
# For multi-class problems, sklearn automatically uses multinomial
mlr.fit(X_train, y_train)

# Predictions
y_pred_mlr = mlr.predict(X_test)
y_pred_proba_mlr = mlr.predict_proba(X_test)

# Evaluation
f1_macro_mlr = f1_score(y_test, y_pred_mlr, average='macro')
f1_weighted_mlr = f1_score(y_test, y_pred_mlr, average='weighted')
balanced_acc_mlr = balanced_accuracy_score(y_test, y_pred_mlr)
kappa_mlr = cohen_kappa_score(y_test, y_pred_mlr)

print(f"\nModel Performance:")
print(f"  Macro-averaged F1: {f1_macro_mlr:.3f}")
print(f"  Weighted F1: {f1_weighted_mlr:.3f}")
print(f"  Balanced Accuracy: {balanced_acc_mlr:.3f}")
print(f"  Cohen's Kappa: {kappa_mlr:.3f}")

# Per-cluster performance
print(f"\nPer-cluster F1 scores:")
for cluster_id in range(3):
    f1_cluster = f1_score(y_test == cluster_id, y_pred_mlr == cluster_id)
    print(f"  Cluster {cluster_id}: {f1_cluster:.3f}")

# Extract coefficients as relative risk ratios
# For multinomial logistic regression, coefficients are log-odds ratios
# relative to the reference class (Cluster 0)
print("\n" + "-"*70)
print("RELATIVE RISK RATIOS (Reference: Cluster 0)")
print("-"*70)

# Get coefficients
coef_matrix = mlr.coef_  # Shape: (n_classes-1, n_features)
feature_names = X_pred.columns.tolist()

# Create results table
results_mlr = []

# For each cluster (1 and 2, relative to 0)
for cluster_idx, cluster_id in enumerate([1, 2]):
    coefs = coef_matrix[cluster_idx]
    
    for feat_idx, feat_name in enumerate(feature_names):
        coef = coefs[feat_idx]
        rrr = np.exp(coef)  # Relative risk ratio
        
        # Approximate 95% CI (using standard errors)
        # Note: sklearn doesn't provide standard errors directly
        # We'll use a bootstrap or note this limitation
        
        results_mlr.append({
            'Cluster': cluster_id,
            'Variable': feat_name,
            'Coefficient': coef,
            'RRR': rrr,
            'Reference': 'Cluster 0'
        })

results_mlr_df = pd.DataFrame(results_mlr)

# Save results
results_mlr_df.to_csv('multinomial_regression_results.csv', index=False)
print("✓ Saved: multinomial_regression_results.csv")

# Display key results
print("\nTop predictors (by absolute coefficient):")
for cluster_id in [1, 2]:
    cluster_results = results_mlr_df[results_mlr_df['Cluster'] == cluster_id]
    cluster_results_sorted = cluster_results.reindex(
        cluster_results['Coefficient'].abs().sort_values(ascending=False).index
    )
    print(f"\n  Cluster {cluster_id} vs Cluster 0:")
    for idx, row in cluster_results_sorted.head(5).iterrows():
        print(f"    {row['Variable']}: RRR = {row['RRR']:.3f} (coef = {row['Coefficient']:.3f})")

# ============================================================
# 4. RANDOM FOREST CLASSIFIER
# ============================================================

print("\n" + "="*70)
print("RANDOM FOREST CLASSIFIER")
print("="*70)

print("\nFitting random forest classifier...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=50,
    min_samples_leaf=20,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# Predictions
y_pred_rf = rf.predict(X_test)
y_pred_proba_rf = rf.predict_proba(X_test)

# Evaluation
f1_macro_rf = f1_score(y_test, y_pred_rf, average='macro')
f1_weighted_rf = f1_score(y_test, y_pred_rf, average='weighted')
balanced_acc_rf = balanced_accuracy_score(y_test, y_pred_rf)
kappa_rf = cohen_kappa_score(y_test, y_pred_rf)

print(f"\nModel Performance:")
print(f"  Macro-averaged F1: {f1_macro_rf:.3f}")
print(f"  Weighted F1: {f1_weighted_rf:.3f}")
print(f"  Balanced Accuracy: {balanced_acc_rf:.3f}")
print(f"  Cohen's Kappa: {kappa_rf:.3f}")

# Per-cluster performance
print(f"\nPer-cluster F1 scores:")
for cluster_id in range(3):
    f1_cluster = f1_score(y_test == cluster_id, y_pred_rf == cluster_id)
    print(f"  Cluster {cluster_id}: {f1_cluster:.3f}")

# Variable importance
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

feature_importance.to_csv('random_forest_importance.csv', index=False)
print("\n✓ Saved: random_forest_importance.csv")

print("\nTop 10 most important features:")
for idx, row in feature_importance.head(10).iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")

# ============================================================
# 5. VISUALIZATIONS
# ============================================================

print("\n" + "="*70)
print("CREATING VISUALIZATIONS")
print("="*70)

# 5a. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Multinomial logistic regression
cm_mlr = confusion_matrix(y_test, y_pred_mlr)
sns.heatmap(cm_mlr, annot=True, fmt='d', cmap='Blues', ax=axes[0],
           xticklabels=[f'Cluster {i}' for i in range(3)],
           yticklabels=[f'Cluster {i}' for i in range(3)])
axes[0].set_xlabel('Predicted Cluster', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Actual Cluster', fontsize=12, fontweight='bold')
axes[0].set_title(f'Multinomial Logistic Regression\n(F1-macro: {f1_macro_mlr:.3f})', 
                 fontsize=13, fontweight='bold')

# Random forest
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1],
           xticklabels=[f'Cluster {i}' for i in range(3)],
           yticklabels=[f'Cluster {i}' for i in range(3)])
axes[1].set_xlabel('Predicted Cluster', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Actual Cluster', fontsize=12, fontweight='bold')
axes[1].set_title(f'Random Forest\n(F1-macro: {f1_macro_rf:.3f})', 
                fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('predictability_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Saved: predictability_confusion_matrices.png")

# 5b. Variable importance plot
fig, ax = plt.subplots(figsize=(12, 8))

top_n = min(15, len(feature_importance))
top_features = feature_importance.head(top_n)

colors = plt.cm.viridis(np.linspace(0, 1, top_n))
bars = ax.barh(range(top_n), top_features['Importance'].values, color=colors.tolist())
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_features['Feature'].values)
ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
ax.set_title('Random Forest: Top 15 Feature Importance', 
            fontsize=14, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, axis='x')

# Add value labels
for i, (idx, row) in enumerate(top_features.iterrows()):
    ax.text(row['Importance'] + 0.001, i, f"{row['Importance']:.3f}", 
           va='center', fontsize=9)

plt.tight_layout()
plt.savefig('predictability_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: predictability_feature_importance.png")

# 5c. Per-cluster prediction performance
fig, ax = plt.subplots(figsize=(10, 6))

clusters = [0, 1, 2]
f1_mlr_by_cluster = [f1_score(y_test == c, y_pred_mlr == c) for c in clusters]
f1_rf_by_cluster = [f1_score(y_test == c, y_pred_rf == c) for c in clusters]

x = np.arange(len(clusters))
width = 0.35

bars1 = ax.bar(x - width/2, f1_mlr_by_cluster, width, label='Multinomial Logistic Regression', 
               color='#2E86AB', alpha=0.8)
bars2 = ax.bar(x + width/2, f1_rf_by_cluster, width, label='Random Forest', 
               color='#A23B72', alpha=0.8)

ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')
ax.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
ax.set_title('Per-Cluster Prediction Performance', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels([f'Cluster {c}' for c in clusters])
ax.legend(fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 1.1])

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('predictability_per_cluster_performance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: predictability_per_cluster_performance.png")

# ============================================================
# 6. DETAILED EVALUATION BY CLUSTER
# ============================================================

print("\n" + "="*70)
print("DETAILED CLUSTER-LEVEL EVALUATION")
print("="*70)

def evaluate_cluster(y_true, y_pred, cluster_id, model_name):
    """Evaluate prediction performance for a specific cluster"""
    true_pos = ((y_true == cluster_id) & (y_pred == cluster_id)).sum()
    false_pos = ((y_true != cluster_id) & (y_pred == cluster_id)).sum()
    false_neg = ((y_true == cluster_id) & (y_pred != cluster_id)).sum()
    true_neg = ((y_true != cluster_id) & (y_pred != cluster_id)).sum()
    
    precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
    recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'Model': model_name,
        'Cluster': cluster_id,
        'TP': true_pos,
        'FP': false_pos,
        'FN': false_neg,
        'TN': true_neg,
        'Precision': precision,
        'Recall': recall,
        'F1': f1
    }

# Evaluate both models
evaluation_results = []

for model_name, y_pred in [('MLR', y_pred_mlr), ('RF', y_pred_rf)]:
    for cluster_id in range(3):
        eval_result = evaluate_cluster(y_test, y_pred, cluster_id, model_name)
        evaluation_results.append(eval_result)

evaluation_df = pd.DataFrame(evaluation_results)
evaluation_df.to_csv('cluster_prediction_evaluation.csv', index=False)
print("✓ Saved: cluster_prediction_evaluation.csv")

# Print summary
print("\nCluster Prediction Performance Summary:")
print("\nMultinomial Logistic Regression:")
for cluster_id in range(3):
    cluster_eval = evaluation_df[
        (evaluation_df['Model'] == 'MLR') & 
        (evaluation_df['Cluster'] == cluster_id)
    ].iloc[0]
    print(f"\n  Cluster {cluster_id}:")
    print(f"    Precision: {cluster_eval['Precision']:.3f}")
    print(f"    Recall: {cluster_eval['Recall']:.3f}")
    print(f"    F1: {cluster_eval['F1']:.3f}")

print("\nRandom Forest:")
for cluster_id in range(3):
    cluster_eval = evaluation_df[
        (evaluation_df['Model'] == 'RF') & 
        (evaluation_df['Cluster'] == cluster_id)
    ].iloc[0]
    print(f"\n  Cluster {cluster_id}:")
    print(f"    Precision: {cluster_eval['Precision']:.3f}")
    print(f"    Recall: {cluster_eval['Recall']:.3f}")
    print(f"    F1: {cluster_eval['F1']:.3f}")

# Classify clusters by prediction quality
print("\n" + "-"*70)
print("CLUSTER PREDICTABILITY CLASSIFICATION")
print("-"*70)

# Use random forest F1 scores (generally better)
rf_f1_scores = {c: evaluation_df[
    (evaluation_df['Model'] == 'RF') & 
    (evaluation_df['Cluster'] == c)
]['F1'].iloc[0] for c in range(3)}

print("\nCluster predictability (based on Random Forest F1):")
well_predicted = [c for c, f1 in rf_f1_scores.items() if f1 >= 0.6]
moderately_predicted = [c for c, f1 in rf_f1_scores.items() if 0.4 <= f1 < 0.6]
poorly_predicted = [c for c, f1 in rf_f1_scores.items() if f1 < 0.4]

if well_predicted:
    print(f"  Well-predicted (F1 ≥ 0.6): {well_predicted}")
    for c in well_predicted:
        print(f"    Cluster {c}: F1 = {rf_f1_scores[c]:.3f}")

if moderately_predicted:
    print(f"  Moderately predicted (0.4 ≤ F1 < 0.6): {moderately_predicted}")
    for c in moderately_predicted:
        print(f"    Cluster {c}: F1 = {rf_f1_scores[c]:.3f}")

if poorly_predicted:
    print(f"  Poorly predicted (F1 < 0.4): {poorly_predicted}")
    for c in poorly_predicted:
        print(f"    Cluster {c}: F1 = {rf_f1_scores[c]:.3f}")

print("\n" + "="*70)
print("PREDICTABILITY ANALYSIS COMPLETE")
print("="*70)

print("\nGenerated files:")
print("  - multinomial_regression_results.csv")
print("  - random_forest_importance.csv")
print("  - cluster_prediction_evaluation.csv")
print("  - predictability_confusion_matrices.png")
print("  - predictability_feature_importance.png")
print("  - predictability_per_cluster_performance.png")
