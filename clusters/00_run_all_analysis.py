"""
=============================================================================
MASTER SCRIPT: RUN COMPLETE CLUSTERING ANALYSIS
=============================================================================
Execute all analysis scripts in sequence for complete unsupervised learning
analysis of maternal care utilisation patterns.
=============================================================================
"""

import subprocess
import sys
from pathlib import Path

print("="*70)
print("MATERNAL CARE UTILISATION CLUSTERING ANALYSIS")
print("Complete Analysis Pipeline")
print("="*70)

scripts = [
    '01_data_preparation.py',
    '02_feature_standardization.py',
    '03_gmm_clustering.py',
    '04_hdbscan_clustering.py',
    '05_cluster_comparison.py',
    '06_visualizations.py'
]

for i, script in enumerate(scripts, 1):
    print(f"\n{'='*70}")
    print(f"STEP {i}/{len(scripts)}: {script}")
    print(f"{'='*70}")
    
    try:
        result = subprocess.run(
            [sys.executable, script],
            check=True,
            capture_output=False
        )
        print(f"✓ {script} completed successfully")
    except subprocess.CalledProcessError as e:
        print(f"✗ {script} failed with error code {e.returncode}")
        print("Stopping analysis pipeline.")
        sys.exit(1)
    except FileNotFoundError:
        print(f"✗ {script} not found. Please ensure all scripts are in the clusters folder.")
        sys.exit(1)

print("\n" + "="*70)
print("ANALYSIS PIPELINE COMPLETE!")
print("="*70)
print("\nAll analysis steps completed successfully.")
print("Review the generated outputs and manuscript.md for results.")
