#!/usr/bin/env python3
"""
Test script to find optimal clustering configuration with Silhouette Score > 0.9
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

from model_generators.clustering.train_cluster import find_optimal_clustering, train_and_save_clustering_bundle

def main():
    print("=== COMPREHENSIVE CLUSTERING ANALYSIS ===")
    print("Testing all configurations to find optimal clustering with Silhouette Score > 0.9")
    print()
    
    # Run comprehensive analysis
    results_df, best_silhouette, best_cv = find_optimal_clustering()
    
    print("\n" + "="*60)
    print("FINAL RECOMMENDATIONS:")
    print("="*60)
    
    if best_silhouette['silhouette_score'] > 0.9:
        print(f"✅ ACHIEVED TARGET: Best configuration has Silhouette Score {best_silhouette['silhouette_score']:.3f}")
        print(f"   Recommended: K={best_silhouette['k']}, Algorithm={best_silhouette['algorithm']}, Scaler={best_silhouette['scaler']}")
    else:
        print(f"❌ TARGET NOT MET: Best Silhouette Score is {best_silhouette['silhouette_score']:.3f}")
        print(f"   Current best: K={best_silhouette['k']}, Algorithm={best_silhouette['algorithm']}, Scaler={best_silhouette['scaler']}")
    
    print(f"\n📊 CV Analysis:")
    print(f"   Average Income CV: {best_silhouette['avg_income_cv']:.3f}")
    print(f"   Average Price CV: {best_silhouette['avg_price_cv']:.3f}")
    print(f"   Cluster Sizes: {best_silhouette['cluster_sizes']}")
    
    # Test the actual training with best configuration
    print(f"\n🔄 Testing training with optimized configuration...")
    try:
        bundle, silhouette_avg, cv, cv_summary_df, cluster_summary, comparison_df = train_and_save_clustering_bundle()
        print(f"✅ Training completed successfully!")
        print(f"   Final Silhouette Score: {silhouette_avg}")
        print(f"   Final CV: {cv}")
        
        if silhouette_avg > 0.9:
            print(f"🎉 SUCCESS: Silhouette Score {silhouette_avg} is above 0.9!")
        else:
            print(f"⚠️  WARNING: Silhouette Score {silhouette_avg} is still below 0.9")
            
    except Exception as e:
        print(f"❌ Training failed: {e}")
    
    print(f"\n📋 Detailed results saved to analysis output.")

if __name__ == "__main__":
    main()
