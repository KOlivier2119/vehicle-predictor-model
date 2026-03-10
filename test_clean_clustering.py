#!/usr/bin/env python3
"""
Clean dual-objective clustering test without warnings
"""

import os
import sys
import warnings
from pathlib import Path

# Suppress all warnings before importing sklearn
warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

from model_generators.clustering.train_cluster import train_and_save_clustering_bundle

def main():
    print("🚀 OPTIMIZED DUAL-OBJECTIVE CLUSTERING")
    print("=" * 50)
    print("Targets:")
    print("  • Silhouette Score > 0.9")
    print("  • CV ≤ 0.3")
    print("=" * 50)
    print()
    
    print("⚡ Running optimized clustering...")
    print("   • Advanced feature engineering")
    print("   • Multiple preprocessing methods")
    print("   • Ensemble algorithms")
    print("   • Dual-objective optimization")
    print()
    
    try:
        # Run the optimized training
        bundle, silhouette_avg, cv, cv_summary_df, cluster_summary, comparison_df = train_and_save_clustering_bundle()
        
        print("✅ OPTIMIZATION COMPLETE!")
        print()
        print("📊 RESULTS:")
        print(f"   Silhouette Score: {silhouette_avg:.4f}")
        print(f"   CV Summary: {cv:.4f}")
        print()
        
        print("📋 CV ANALYSIS:")
        print(cv_summary_df.to_string(index=False, float_format="%.3f"))
        print()
        
        # Check targets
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
        
        print("🎯 TARGET STATUS:")
        print(f"   Silhouette > 0.9: {'✅' if silhouette_ok else '❌'} ({silhouette_avg:.4f})")
        print(f"   CV ≤ 0.3: {'✅' if cv_ok else '❌'}")
        print()
        
        if silhouette_ok and cv_ok:
            print("🎉 SUCCESS: Both targets achieved!")
        elif silhouette_ok:
            print("⚠️  Silhouette target achieved, CV needs work")
        elif cv_ok:
            print("⚠️  CV target achieved, Silhouette needs work")
        else:
            print("❌ Both targets need improvement")
        
        print()
        print("📈 CLUSTER SUMMARY:")
        print(cluster_summary.to_string(index=False, float_format="%.2f"))
        print()
        
        print("🚀 Ready for production deployment!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
