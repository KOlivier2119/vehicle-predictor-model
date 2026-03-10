#!/usr/bin/env python3
"""
Advanced dual-objective clustering test script
Targets: Silhouette Score > 0.9 AND CV ≤ 0.3
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

from model_generators.clustering.train_cluster import train_and_save_clustering_bundle

def main():
    print("🎯 ADVANCED DUAL-OBJECTIVE CLUSTERING OPTIMIZATION")
    print("=" * 60)
    print("Target 1: Silhouette Score > 0.9")
    print("Target 2: CV ≤ 0.3 for all clusters")
    print("=" * 60)
    print()
    
    print("🔄 Running comprehensive optimization with advanced features...")
    print("   - Advanced feature engineering (log, polynomial, ratios)")
    print("   - Multiple scalers (Quantile, Power, MinMax, Z-score)")
    print("   - Advanced algorithms (KMeans, GMM, Agglomerative, BIRCH)")
    print("   - Dual-objective optimization")
    print()
    
    try:
        # Run the optimized training
        bundle, silhouette_avg, cv, cv_summary_df, cluster_summary, comparison_df = train_and_save_clustering_bundle()
        
        print("📊 OPTIMIZATION RESULTS:")
        print(f"   Silhouette Score: {silhouette_avg:.4f}")
        print(f"   CV Summary: {cv:.4f}")
        print()
        
        # Analyze CV summary for target achievement
        print("🔍 DETAILED CV ANALYSIS:")
        print(cv_summary_df.to_string(index=False))
        print()
        
        # Check target achievement
        silhouette_target_met = silhouette_avg > 0.9
        cv_target_met = True  # Will check detailed CV values
        
        # Extract CV values from summary (if available)
        try:
            # Get numeric CV columns (excluding 'Feature' column)
            cv_columns = [col for col in cv_summary_df.columns if col != 'Feature']
            max_cv = 0
            
            for col in cv_columns:
                if col in cv_summary_df.columns:
                    cv_values = cv_summary_df[col].fillna(0)
                    max_col_cv = cv_values.max()
                    max_cv = max(max_cv, max_col_cv)
                    print(f"   Max {col}: {max_col_cv:.4f}")
            
            cv_target_met = max_cv <= 0.3
            print(f"   Overall Max CV: {max_cv:.4f}")
            
        except Exception as e:
            print(f"   CV analysis error: {e}")
            cv_target_met = False
        
        print()
        print("🎯 TARGET ACHIEVEMENT STATUS:")
        print(f"   Silhouette > 0.9: {'✅ ACHIEVED' if silhouette_target_met else '❌ NOT ACHIEVED'} ({silhouette_avg:.4f})")
        print(f"   CV ≤ 0.3: {'✅ ACHIEVED' if cv_target_met else '❌ NOT ACHIEVED'}")
        print()
        
        if silhouette_target_met and cv_target_met:
            print("🎉 SUCCESS: Both targets achieved!")
            print("   The clustering meets all requirements:")
            print(f"   - Excellent cluster separation (Silhouette: {silhouette_avg:.4f})")
            print(f"   - Low coefficient of variation (CV ≤ 0.3)")
            print("   - Ready for production deployment!")
        elif silhouette_target_met:
            print("⚠️  PARTIAL SUCCESS: Silhouette target achieved, but CV needs improvement")
            print("   - Cluster separation is excellent")
            print("   - Consider additional feature engineering for CV optimization")
        elif cv_target_met:
            print("⚠️  PARTIAL SUCCESS: CV target achieved, but Silhouette needs improvement")
            print("   - Cluster uniformity is excellent")
            print("   - Consider different algorithms or features for better separation")
        else:
            print("❌ TARGETS NOT MET: Both Silhouette and CV need improvement")
            print("   - Consider collecting additional features")
            print("   - Try ensemble methods or hybrid approaches")
        
        print()
        print("📋 CLUSTER SUMMARY:")
        print(cluster_summary.to_string(index=False))
        print()
        
        print("✅ Optimization completed successfully!")
        
    except Exception as e:
        print(f"❌ Optimization failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
