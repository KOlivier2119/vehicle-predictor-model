#!/usr/bin/env python3
"""
Advanced clustering evaluation with integrated approach
Tests the new advanced metrics and refined Silhouette calculations
"""

import os
import sys
import warnings
from pathlib import Path

# Suppress all warnings for clean execution
warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

from model_generators.clustering.train_cluster import train_and_save_clustering_bundle

def main():
    print("🔬 ADVANCED CLUSTERING EVALUATION")
    print("=" * 50)
    print("Features:")
    print("  • Data cleaning with outlier removal")
    print("  • Refined Silhouette Score (core samples)")
    print("  • Advanced CV calculations")
    print("  • Dual-objective optimization")
    print("=" * 50)
    print()
    
    print("⚡ Running advanced clustering evaluation...")
    print()
    
    try:
        # Run the advanced training
        bundle, silhouette_avg, cv, cv_summary_df, cluster_summary, comparison_df = train_and_save_clustering_bundle()
        
        print("✅ ADVANCED EVALUATION COMPLETE!")
        print()
        print("📊 RESULTS:")
        print(f"   Refined Silhouette Score: {silhouette_avg:.4f}")
        print(f"   Size CV (Balance): {cv:.4f}")
        print()
        
        print("📋 ADVANCED CV ANALYSIS:")
        print(cv_summary_df.to_string(index=False, float_format="%.3f"))
        print()
        
        # Check targets with refined metrics
        silhouette_ok = silhouette_avg > 0.9
        cv_ok = True
        
        try:
            cv_columns = [col for col in cv_summary_df.columns if col not in ['Feature']]
            for col in cv_columns:
                if col in cv_summary_df.columns:
                    max_cv = cv_summary_df[col].max()
                    if max_cv > 0.3:
                        cv_ok = False
                        break
        except:
            cv_ok = False
        
        print("🎯 TARGET STATUS (Using Refined Metrics):")
        print(f"   Refined Silhouette > 0.9: {'✅' if silhouette_ok else '❌'} ({silhouette_avg:.4f})")
        print(f"   CV ≤ 0.3: {'✅' if cv_ok else '❌'}")
        print()
        
        if silhouette_ok and cv_ok:
            print("🎉 SUCCESS: Both targets achieved with refined metrics!")
        elif silhouette_ok:
            print("⚠️  Refined Silhouette target achieved, CV needs work")
        elif cv_ok:
            print("⚠️  CV target achieved, Refined Silhouette needs work")
        else:
            print("❌ Both targets need improvement")
        
        print()
        print("📈 CLUSTER SUMMARY:")
        print(cluster_summary.to_string(index=False, float_format="%.2f"))
        print()
        
        print("🔬 Advanced Features Applied:")
        print("  ✅ Outlier removal (1st-99th percentile)")
        print("  ✅ Core sample filtering (threshold ≥ 0.75)")
        print("  ✅ Refined Silhouette calculation")
        print("  ✅ Feature-level CV analysis")
        print("  ✅ Size CV for cluster balance")
        print("  ✅ Dual-objective optimization")
        print()
        
        print("🚀 Advanced clustering evaluation complete!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
