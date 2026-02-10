"""
=============================================================================
SCRIPT 02: FEATURE STANDARDIZATION
=============================================================================
Standardize maternal care utilisation features for clustering.
Justify scaling decisions for mixed continuous and binary variables.
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*70)
print("FEATURE STANDARDIZATION FOR CLUSTERING")
print("="*70)

# ============================================================
# 1. LOAD PREPARED DATA
# ============================================================

print("\n" + "-"*70)
print("LOADING PREPARED DATA")
print("-"*70)

features = pd.read_csv('clustering_features.csv', index_col=0)
print(f"Features shape: {features.shape}")
print(f"Features: {list(features.columns)}")

# ============================================================
# 2. IDENTIFY FEATURE TYPES
# ============================================================

print("\n" + "-"*70)
print("IDENTIFYING FEATURE TYPES")
print("-"*70)

# Separate continuous and binary features
continuous_features = []
binary_features = []

for col in features.columns:
    n_unique = features[col].nunique()
    if n_unique > 2:
        continuous_features.append(col)
    else:
        binary_features.append(col)

print(f"\nContinuous features ({len(continuous_features)}): {continuous_features}")
print(f"Binary features ({len(binary_features)}): {binary_features}")

# ============================================================
# 3. JUSTIFY SCALING APPROACH
# ============================================================

print("\n" + "-"*70)
print("SCALING STRATEGY")
print("-"*70)

print("""
RATIONALE FOR STANDARDIZATION:

1. CONTINUOUS FEATURES (first_anc_month, anc_visits):
   - Use StandardScaler (z-score normalization)
   - Assumes Gaussian-like distributions
   - Ensures features contribute equally to distance calculations
   - Critical for GMM which assumes multivariate Gaussian

2. BINARY FEATURES (skilled_anc, facility_delivery, etc.):
   - Keep as-is (0/1) or use MinMaxScaler to [0,1] range
   - Binary features already on same scale
   - StandardScaler would center them around 0, losing interpretability
   - For mixed feature spaces, keeping binary as 0/1 is standard practice

3. MIXED FEATURE SPACE:
   - Standardize continuous features
   - Keep binary features as 0/1
   - This approach is common in clustering literature for mixed data
""")

# ============================================================
# 4. APPLY STANDARDIZATION
# ============================================================

print("\n" + "-"*70)
print("APPLYING STANDARDIZATION")
print("-"*70)

features_scaled = features.copy()

# Standardize continuous features
if continuous_features:
    scaler_continuous = StandardScaler()
    features_scaled[continuous_features] = scaler_continuous.fit_transform(
        features[continuous_features]
    )
    print(f"✓ Standardized {len(continuous_features)} continuous features")
    print(f"  Features: {continuous_features}")

# Binary features remain as 0/1 (no scaling needed)
if binary_features:
    print(f"✓ Kept {len(binary_features)} binary features as 0/1")
    print(f"  Features: {binary_features}")

# ============================================================
# 5. VERIFY STANDARDIZATION
# ============================================================

print("\n" + "-"*70)
print("VERIFICATION")
print("-"*70)

print("\nContinuous features - after standardization:")
for col in continuous_features:
    print(f"  {col}: mean={features_scaled[col].mean():.3f}, std={features_scaled[col].std():.3f}")

print("\nBinary features - values:")
for col in binary_features:
    unique_vals = features_scaled[col].unique()
    print(f"  {col}: {unique_vals}")

# ============================================================
# 6. SAVE STANDARDIZED FEATURES
# ============================================================

features_scaled.to_csv('clustering_features_scaled.csv', index=True)
print(f"\n✓ Saved standardized features: {features_scaled.shape}")

# Save scaler for later use
import pickle
with open('scaler_continuous.pkl', 'wb') as f:
    pickle.dump({
        'scaler': scaler_continuous,
        'continuous_features': continuous_features,
        'binary_features': binary_features
    }, f)
print("✓ Saved scaler object")

print("\n" + "="*70)
print("STANDARDIZATION COMPLETE")
print("="*70)
print(f"\nNext step: Run 03_gmm_clustering.py")
