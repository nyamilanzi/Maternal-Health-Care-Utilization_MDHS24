"""
=============================================================================
SCRIPT 01: DATA PREPARATION FOR MATERNAL CARE UTILISATION CLUSTERING
=============================================================================
Construct maternal care utilisation feature space for unsupervised learning.
Focus on antenatal, delivery, and postnatal care variables.

Sociodemographic variables are NOT used for clustering - only for external validation.
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

print("="*70)
print("DATA PREPARATION FOR MATERNAL CARE UTILISATION CLUSTERING")
print("="*70)

# ============================================================
# 1. LOAD ORIGINAL DHS DATA
# ============================================================

print("\n" + "-"*70)
print("LOADING DATA")
print("-"*70)

# Load compressed DHS data
data_path = Path("../MWIR81FL_compressed.dta")
df = pd.read_stata(data_path, convert_categoricals=False)

print(f"Full dataset: {df.shape[0]:,} women, {df.shape[1]:,} variables")

# Restrict to women with recent live birth (last 5 years)
# v208 = number of births in last 5 years
df_eligible = df[df['v208'] > 0].copy()
print(f"Women with birth in last 5 years: {df_eligible.shape[0]:,}")

# ============================================================
# 2. CONSTRUCT MATERNAL CARE UTILISATION FEATURES
# ============================================================

print("\n" + "-"*70)
print("CONSTRUCTING MATERNAL CARE UTILISATION FEATURES")
print("-"*70)

features = pd.DataFrame(index=df_eligible.index)

# --- ANTENATAL CARE FEATURES ---
print("\n1. Antenatal Care Features:")

# Timing of first ANC visit (continuous, in months)
if 'm13_1' in df_eligible.columns:
    first_anc = df_eligible['m13_1'].copy()
    first_anc = first_anc.replace([98, 99], np.nan)  # DHS missing codes
    first_anc = first_anc.clip(upper=9)  # Pregnancy is ~9 months
    features['first_anc_month'] = first_anc
    print(f"   ✓ First ANC month: {features['first_anc_month'].notna().sum():,} non-missing")

# Number of ANC visits (continuous)
if 'm14_1' in df_eligible.columns:
    anc_visits = df_eligible['m14_1'].copy()
    anc_visits = anc_visits.replace([98], np.nan)  # Don't know
    anc_visits = anc_visits.clip(upper=20)
    features['anc_visits'] = anc_visits
    print(f"   ✓ ANC visits: {features['anc_visits'].notna().sum():,} non-missing")

# Skilled ANC provider (binary: doctor or nurse/midwife)
if 'm2a_1' in df_eligible.columns and 'm2b_1' in df_eligible.columns:
    features['skilled_anc'] = (
        (df_eligible['m2a_1'] == 1) | (df_eligible['m2b_1'] == 1)
    ).astype(int)
    print(f"   ✓ Skilled ANC provider: {features['skilled_anc'].sum():,} women")

# Early ANC (binary: first visit in first trimester, <=3 months)
if 'first_anc_month' in features.columns:
    features['early_anc'] = (features['first_anc_month'] <= 3).astype(float)
    features['early_anc'] = features['early_anc'].where(features['first_anc_month'].notna(), np.nan)

# Adequate ANC (binary: >=4 visits, WHO minimum)
if 'anc_visits' in features.columns:
    features['adequate_anc'] = (features['anc_visits'] >= 4).astype(float)
    features['adequate_anc'] = features['adequate_anc'].where(features['anc_visits'].notna(), np.nan)

# Optimal ANC (binary: >=8 visits, WHO recommendation)
if 'anc_visits' in features.columns:
    features['optimal_anc'] = (features['anc_visits'] >= 8).astype(float)
    features['optimal_anc'] = features['optimal_anc'].where(features['anc_visits'].notna(), np.nan)

# Told about complications (binary)
if 'm57e_1' in df_eligible.columns:
    features['told_complications'] = (df_eligible['m57e_1'] == 1).astype(int)
    print(f"   ✓ Told about complications: {features['told_complications'].sum():,} women")

# --- DELIVERY CARE FEATURES ---
print("\n2. Delivery Care Features:")

# Facility delivery (binary: m15_1 >= 20 indicates facility)
if 'm15_1' in df_eligible.columns:
    features['facility_delivery'] = (df_eligible['m15_1'] >= 20).astype(int)
    print(f"   ✓ Facility delivery: {features['facility_delivery'].sum():,} women")

# Skilled birth attendant (binary: doctor or nurse/midwife)
if 'm3a_1' in df_eligible.columns and 'm3b_1' in df_eligible.columns:
    features['skilled_delivery'] = (
        (df_eligible['m3a_1'] == 1) | (df_eligible['m3b_1'] == 1)
    ).astype(int)
    print(f"   ✓ Skilled delivery: {features['skilled_delivery'].sum():,} women")

# Caesarean section (binary)
if 'm17_1' in df_eligible.columns:
    features['caesarean'] = (df_eligible['m17_1'] == 1).astype(int)
    print(f"   ✓ Caesarean section: {features['caesarean'].sum():,} women")

# --- POSTNATAL CARE FEATURES ---
print("\n3. Postnatal Care Features:")

# Check for PNC variables - DHS variable names vary
# m50-m56 series often contain PNC information
pnc_found = False

# PNC within 48 hours (m50_1 or m51_1 may indicate timing)
for var in ['m50_1', 'm51_1', 'm52_1', 'm53_1', 'm54_1', 'm55_1', 'm56_1']:
    if var in df_eligible.columns:
        # Check if it's timing (hours) or binary
        unique_vals = df_eligible[var].dropna().unique()
        if len(unique_vals) > 0:
            max_val = unique_vals.max()
            if max_val <= 200 and max_val > 2:  # Likely hours
                features['pnc_48h'] = (df_eligible[var] <= 48).astype(float)
                features['pnc_48h'] = features['pnc_48h'].where(df_eligible[var] <= 200, np.nan)
                print(f"   ✓ PNC within 48h (from {var}): {features['pnc_48h'].notna().sum():,} non-missing")
                pnc_found = True
                break
            elif max_val <= 1:  # Binary
                features['pnc_received'] = (df_eligible[var] == 1).astype(int)
                print(f"   ✓ PNC received (from {var}): {features['pnc_received'].sum():,} women")
                pnc_found = True
                break

if not pnc_found:
    print("   ⚠ No standard PNC timing variables found")
    # Create a placeholder if needed - will be handled in missing data section
    features['pnc_48h'] = np.nan

print(f"\nTotal utilisation features created: {len(features.columns)}")
print(f"Features: {list(features.columns)}")

# ============================================================
# 3. HANDLE MISSING DATA
# ============================================================

print("\n" + "-"*70)
print("MISSING DATA ASSESSMENT")
print("-"*70)

missing_pct = (features.isnull().sum() / len(features) * 100).round(1)
missing_pct = missing_pct.sort_values(ascending=False)

print("\nMissing data by feature (%):")
print(missing_pct)

# Strategy: Drop features with >50% missing, then use complete cases
high_missing = missing_pct[missing_pct > 50].index.tolist()
if high_missing:
    print(f"\nDropping {len(high_missing)} features with >50% missing: {high_missing}")
    features = features.drop(columns=high_missing)

# Drop rows with any remaining missing values for clustering
n_before = len(features)
features_complete = features.dropna()
n_after = len(features_complete)
n_dropped = n_before - n_after

print(f"\nComplete cases: {n_after:,} ({n_after/n_before*100:.1f}%)")
print(f"Dropped: {n_dropped:,} ({n_dropped/n_before*100:.1f}%) due to missing data")

analysis_indices = features_complete.index

# ============================================================
# 4. EXTRACT SOCIODEMOGRAPHIC VARIABLES FOR VALIDATION
# ============================================================

print("\n" + "-"*70)
print("EXTRACTING SOCIODEMOGRAPHIC VARIABLES (FOR VALIDATION ONLY)")
print("-"*70)

socio_vars = pd.DataFrame(index=analysis_indices)

# Age
if 'v012' in df_eligible.columns:
    socio_vars['age'] = df_eligible.loc[analysis_indices, 'v012']

# Parity
if 'v201' in df_eligible.columns:
    socio_vars['parity'] = df_eligible.loc[analysis_indices, 'v201']

# Education
if 'v106' in df_eligible.columns:
    socio_vars['education'] = df_eligible.loc[analysis_indices, 'v106']
    socio_vars['education_level'] = socio_vars['education'].map({
        0: 'No education',
        1: 'Primary',
        2: 'Secondary',
        3: 'Higher'
    })

# Wealth index
if 'v190' in df_eligible.columns:
    socio_vars['wealth_index'] = df_eligible.loc[analysis_indices, 'v190']
    socio_vars['wealth_quintile'] = socio_vars['wealth_index'].map({
        1: 'Poorest',
        2: 'Poorer',
        3: 'Middle',
        4: 'Richer',
        5: 'Richest'
    })

# Residence (0=Rural, 1=Urban from v025)
if 'v025' in df_eligible.columns:
    socio_vars['residence'] = df_eligible.loc[analysis_indices, 'v025'].map({
        0: 'Rural',
        1: 'Urban'
    })

# Region
if 'v024' in df_eligible.columns:
    socio_vars['region'] = df_eligible.loc[analysis_indices, 'v024']

print(f"\nSociodemographic variables extracted: {len(socio_vars.columns)}")
print(f"Variables: {list(socio_vars.columns)}")

# ============================================================
# 5. SAVE PREPARED DATA
# ============================================================

print("\n" + "-"*70)
print("SAVING PREPARED DATA")
print("-"*70)

features_complete.to_csv('clustering_features.csv', index=True)
print(f"✓ Saved clustering features: {features_complete.shape}")

socio_vars.to_csv('sociodemographic_validation.csv', index=True)
print(f"✓ Saved sociodemographic variables: {socio_vars.shape}")

# Summary statistics
summary_stats = pd.DataFrame({
    'Feature': features_complete.columns,
    'Mean': features_complete.mean(),
    'Std': features_complete.std(),
    'Min': features_complete.min(),
    'Max': features_complete.max(),
    'Type': ['Continuous' if features_complete[col].nunique() > 2 else 'Binary' 
             for col in features_complete.columns]
})

summary_stats.to_csv('feature_summary_statistics.csv', index=False)
print(f"✓ Saved feature summary statistics")

print("\n" + "="*70)
print("DATA PREPARATION COMPLETE")
print("="*70)
print(f"\nFinal analysis sample: {len(features_complete):,} women")
print(f"Utilisation features: {len(features_complete.columns)}")
print(f"\nNext step: Run 02_feature_standardization.py")
