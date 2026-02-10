"""
=============================================================================
SCRIPT 03C: CLUSTER PROFILE COMPARISON VISUALIZATION
=============================================================================
Create detailed visualizations comparing cluster profiles across candidate
K values (K=3, 4, 5) to assess interpretability and distinct patterns.
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

print("="*70)
print("CLUSTER PROFILE COMPARISON")
print("="*70)

# Load cluster profiles
profiles_k3 = pd.read_csv('cluster_profiles_K3.csv')
profiles_k4 = pd.read_csv('cluster_profiles_K4.csv')
profiles_k5 = pd.read_csv('cluster_profiles_K5.csv')

# Key utilization features for visualization
util_features = [
    'first_anc_month_mean',
    'anc_visits_mean',
    'skilled_anc_pct',
    'early_anc_pct',
    'adequate_anc_pct',
    'optimal_anc_pct',
    'told_complications_pct',
    'skilled_delivery_pct',
    'caesarean_pct',
    'pnc_received_pct'
]

feature_labels = [
    'First ANC\n(months)',
    'ANC Visits\n(count)',
    'Skilled ANC\n(%)',
    'Early ANC\n(%)',
    'Adequate ANC\n(%)',
    'Optimal ANC\n(%)',
    'Complications\nCounseling (%)',
    'Skilled Delivery\n(%)',
    'Caesarean\n(%)',
    'PNC Received\n(%)'
]

# Create comparison figure
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# K=3 profiles
ax1 = fig.add_subplot(gs[0, 0])
k3_data = profiles_k3[util_features].T.values
k3_labels = [f"Cluster {i}\n({profiles_k3.iloc[i]['Percentage']:.1f}%)" 
             for i in range(len(profiles_k3))]
im1 = ax1.imshow(k3_data, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
ax1.set_xticks(range(len(k3_labels)))
ax1.set_xticklabels(k3_labels, rotation=0, ha='center')
ax1.set_yticks(range(len(feature_labels)))
ax1.set_yticklabels(feature_labels)
ax1.set_title('K=3 Clusters', fontsize=14, fontweight='bold', pad=10)
plt.colorbar(im1, ax=ax1, label='Value (%) or count')

# K=4 profiles
ax2 = fig.add_subplot(gs[0, 1])
k4_data = profiles_k4[util_features].T.values
k4_labels = [f"Cluster {i}\n({profiles_k4.iloc[i]['Percentage']:.1f}%)" 
             for i in range(len(profiles_k4))]
im2 = ax2.imshow(k4_data, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
ax2.set_xticks(range(len(k4_labels)))
ax2.set_xticklabels(k4_labels, rotation=0, ha='center')
ax2.set_yticks(range(len(feature_labels)))
ax2.set_yticklabels([])
ax2.set_title('K=4 Clusters', fontsize=14, fontweight='bold', pad=10)
plt.colorbar(im2, ax=ax2, label='Value (%) or count')

# K=5 profiles
ax3 = fig.add_subplot(gs[0, 2])
k5_data = profiles_k5[util_features].T.values
k5_labels = [f"Cluster {i}\n({profiles_k5.iloc[i]['Percentage']:.1f}%)" 
             for i in range(len(profiles_k5))]
im3 = ax3.imshow(k5_data, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
ax3.set_xticks(range(len(k5_labels)))
ax3.set_xticklabels(k5_labels, rotation=0, ha='center')
ax3.set_yticks(range(len(feature_labels)))
ax3.set_yticklabels([])
ax3.set_title('K=5 Clusters', fontsize=14, fontweight='bold', pad=10)
plt.colorbar(im3, ax=ax3, label='Value (%) or count')

# Radar plots for key clusters
def create_radar_plot(ax, profile, title, color):
    """Create a radar plot for a single cluster profile"""
    # Normalize values to 0-100 scale
    values = []
    labels_short = []
    
    # Select key features
    key_features = [
        ('early_anc_pct', 'Early ANC'),
        ('adequate_anc_pct', 'Adequate ANC'),
        ('optimal_anc_pct', 'Optimal ANC'),
        ('told_complications_pct', 'Complications\nCounseling'),
        ('skilled_delivery_pct', 'Skilled\nDelivery'),
        ('pnc_received_pct', 'PNC')
    ]
    
    for feat, label in key_features:
        if feat in profile.index:
            val = profile[feat]
            values.append(val)
            labels_short.append(label)
    
    # Convert to radians
    angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False).tolist()
    values += values[:1]  # Complete the circle
    angles += angles[:1]
    
    ax.plot(angles, values, 'o-', linewidth=2, color=color)
    ax.fill(angles, values, alpha=0.25, color=color)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_short, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(['0', '25', '50', '75', '100'], fontsize=8)
    ax.grid(True)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10)

# K=3 radar plots (largest clusters)
ax4 = fig.add_subplot(gs[1, 0], projection='polar')
create_radar_plot(ax4, profiles_k3.iloc[0], 
                 f"K=3, Cluster 0 ({profiles_k3.iloc[0]['Percentage']:.1f}%)", 
                 '#2E86AB')
ax5 = fig.add_subplot(gs[1, 1], projection='polar')
create_radar_plot(ax5, profiles_k3.iloc[2], 
                 f"K=3, Cluster 2 ({profiles_k3.iloc[2]['Percentage']:.1f}%)", 
                 '#A23B72')

# K=5 radar plots (recommended solution)
ax6 = fig.add_subplot(gs[2, 0], projection='polar')
create_radar_plot(ax6, profiles_k5.iloc[3], 
                 f"K=5, Cluster 3 ({profiles_k5.iloc[3]['Percentage']:.1f}%)", 
                 '#2E86AB')
ax7 = fig.add_subplot(gs[2, 1], projection='polar')
create_radar_plot(ax7, profiles_k5.iloc[4], 
                 f"K=5, Cluster 4 ({profiles_k5.iloc[4]['Percentage']:.1f}%)", 
                 '#A23B72')
ax8 = fig.add_subplot(gs[2, 2], projection='polar')
create_radar_plot(ax8, profiles_k5.iloc[0], 
                 f"K=5, Cluster 0 ({profiles_k5.iloc[0]['Percentage']:.1f}%)", 
                 '#F18F01')

plt.suptitle('Cluster Profile Comparison: K=3, K=4, K=5', 
             fontsize=16, fontweight='bold', y=0.98)
plt.savefig('cluster_profile_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: cluster_profile_comparison.png")

# Create detailed table comparison
print("\n" + "="*70)
print("CLUSTER PROFILE SUMMARY")
print("="*70)

for k, profiles in [(3, profiles_k3), (4, profiles_k4), (5, profiles_k5)]:
    print(f"\nK = {k}:")
    print("-" * 70)
    for idx, row in profiles.iterrows():
        print(f"\n  Cluster {int(row['Cluster'])}: {row['N']} women ({row['Percentage']:.1f}%)")
        print(f"    Pattern: ", end="")
        
        # Characterize the pattern
        if row['early_anc_pct'] >= 70 and row['adequate_anc_pct'] >= 70:
            if row['optimal_anc_pct'] >= 40:
                pattern = "Optimal comprehensive care"
            else:
                pattern = "Early adequate ANC"
        elif row['early_anc_pct'] < 30 and row['adequate_anc_pct'] < 30:
            pattern = "Late inadequate ANC"
        elif row['early_anc_pct'] >= 70 and row['adequate_anc_pct'] < 30:
            pattern = "Early but inadequate ANC"
        elif row['early_anc_pct'] < 30 and row['adequate_anc_pct'] >= 70:
            pattern = "Late but adequate ANC"
        else:
            pattern = "Mixed pattern"
        
        print(pattern)
        print(f"    Key features:")
        print(f"      - First ANC: {row.get('first_anc_month_mean', 0):.1f} months")
        print(f"      - ANC visits: {row.get('anc_visits_mean', 0):.1f}")
        print(f"      - Early ANC: {row.get('early_anc_pct', 0):.1f}%")
        print(f"      - Adequate ANC: {row.get('adequate_anc_pct', 0):.1f}%")
        print(f"      - Optimal ANC: {row.get('optimal_anc_pct', 0):.1f}%")
        print(f"      - Complications counseling: {row.get('told_complications_pct', 0):.1f}%")
        print(f"      - Skilled delivery: {row.get('skilled_delivery_pct', 0):.1f}%")
        print(f"      - PNC: {row.get('pnc_received_pct', 0):.1f}%")

print("\n" + "="*70)
print("COMPARISON COMPLETE")
print("="*70)
