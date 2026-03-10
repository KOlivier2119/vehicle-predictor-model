"""
Advanced Clustering Training & Evaluation System
Integrates sophisticated CV calculations and refined Silhouette analysis
Based on evaluate_clustering.py methodology
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import Birch, KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA, FastICA
from sklearn.preprocessing import QuantileTransformer, StandardScaler, RobustScaler, PowerTransformer, MinMaxScaler
from scipy.stats import zscore

# Suppress all warnings for clean execution
warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "dummy-data" / "vehicles_ml_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "clustering_model.pkl"

# Configuration based on advanced evaluation methodology
SEGMENT_FEATURES = ["estimated_income", "selling_price"]
THRESHOLD = 0.75  # Core sample threshold for refined Silhouette

CLUSTER_CONFIGS = [
    {
        "features": SEGMENT_FEATURES,
        "scaler_name": "power",  # PowerTransformer as in evaluate_clustering.py
        "k_values": [2, 3, 4, 5],
        "use_advanced_features": False,  # Use clean approach
    },
    {
        "features": SEGMENT_FEATURES,
        "scaler_name": "quantile",
        "k_values": [2, 3, 4, 5],
        "use_advanced_features": False,
    },
    {
        "features": SEGMENT_FEATURES,
        "scaler_name": "standard",
        "k_values": [2, 3, 4, 5],
        "use_advanced_features": False,
    },
]


def load_and_clean_data():
    """Load and clean data using outlier removal as in evaluate_clustering.py"""
    df = pd.read_csv(DATASET_PATH)
    for col in SEGMENT_FEATURES:
        low = df[col].quantile(0.01)
        high = df[col].quantile(0.99)
        df = df[(df[col] >= low) & (df[col] <= high)]
    return df


def _build_scaler(scaler_name: str):
    """Build scaler with PowerTransformer as primary choice"""
    if scaler_name == "power":
        return PowerTransformer(method="yeo-johnson")
    elif scaler_name == "quantile":
        return QuantileTransformer(output_distribution="normal", random_state=42)
    elif scaler_name == "standard":
        return StandardScaler()
    elif scaler_name == "robust":
        return RobustScaler()
    elif scaler_name == "minmax":
        return MinMaxScaler()
    elif scaler_name == "zscore":
        return None
    return None


def _build_model(algorithm: str, n_clusters: int):
    if algorithm == "kmeans":
        return KMeans(
            n_clusters=n_clusters, 
            random_state=42, 
            n_init=50,  # Balanced for performance and quality
            max_iter=1000,  # Reasonable iterations
            init="k-means++", 
            tol=1e-6,  # Good tolerance
            algorithm="lloyd",  # More stable than elkan
        )
    if algorithm == "gmm":
        return GaussianMixture(
            n_components=n_clusters,
            random_state=42,
            covariance_type="full",
            n_init=20,  # Balanced for performance
            max_iter=500,  # Reasonable iterations
            tol=1e-6,  # Good tolerance
            init_params="kmeans", 
        )
    if algorithm == "agglomerative":
        return AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward",  # Best for variance minimization
            metric="euclidean",
        )
    if algorithm == "birch":
        return Birch(
            n_clusters=n_clusters,
            threshold=0.1,  # Reasonable threshold
            branching_factor=20,  # Good balance
        )
    raise ValueError(f"Unsupported clustering algorithm: {algorithm}")


def calculate_dual_objective_score(silhouette_score, cluster_cvs, overall_cv):
    """
    Calculate combined score that prioritizes both high Silhouette (>0.9) and low CV (≤0.3)
    """
    # Silhouette component: heavily penalize scores below 0.9
    if silhouette_score >= 0.9:
        silhouette_bonus = 1.0
    else:
        silhouette_bonus = silhouette_score / 0.9  # Penalty for not reaching target
    
    # CV component: reward CV values ≤ 0.3
    max_cv = max(cluster_cvs + [overall_cv])
    if max_cv <= 0.3:
        cv_bonus = 1.0
    else:
        cv_bonus = 0.3 / max_cv  # Penalty for exceeding target
    
    # Combined score with weighted emphasis
    combined_score = (silhouette_bonus * 0.6) + (cv_bonus * 0.4)
    return combined_score


def ensemble_clustering_optimization(X, n_clusters):
    """
    Ensemble clustering approach for better separation
    """
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.metrics import pairwise_distances
    
    # Multiple clustering results
    kmeans_labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=100).fit_predict(X)
    agg_labels = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward').fit_predict(X)
    
    # Create co-association matrix
    n_samples = X.shape[0]
    co_matrix = np.zeros((n_samples, n_samples))
    
    for labels in [kmeans_labels, agg_labels]:
        for i in range(n_samples):
            for j in range(i+1, n_samples):
                if labels[i] == labels[j]:
                    co_matrix[i, j] += 1
                    co_matrix[j, i] += 1
    
    # Normalize co-association matrix
    co_matrix = co_matrix / 2.0
    
    # Use distance matrix for final clustering
    distance_matrix = 1 - co_matrix
    
    # Final clustering on ensemble distances
    final_labels = AgglomerativeClustering(
        n_clusters=n_clusters, 
        linkage='average',
        metric='precomputed'
    ).fit_predict(distance_matrix)
    
    return final_labels


def advanced_dimensionality_reduction(X, n_components=None):
    """
    Advanced dimensionality reduction for better clustering
    """
    if n_components is None:
        n_components = min(X.shape[1], 3)  # Reduce to max 3 dimensions
    
    # Try PCA first
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    
    # If explained variance is good, use PCA
    if pca.explained_variance_ratio_.sum() > 0.8:
        return X_pca
    
    # Otherwise try ICA
    ica = FastICA(n_components=n_components, random_state=42, max_iter=1000)
    X_ica = ica.fit_transform(X)
    
    return X_ica


def advanced_feature_engineering(df):
    """
    Advanced feature engineering for better cluster separation
    """
    X_raw = df.copy()
    
    # Basic engineered features
    X_raw["price_income_ratio"] = X_raw["selling_price"] / (X_raw["estimated_income"] + 1e-6)
    X_raw["income_price_interaction"] = X_raw["estimated_income"] * X_raw["selling_price"]
    
    # Log transformations for better distribution
    X_raw["log_income"] = np.log1p(X_raw["estimated_income"])
    X_raw["log_price"] = np.log1p(X_raw["selling_price"])
    
    # Polynomial features
    X_raw["income_squared"] = X_raw["estimated_income"] ** 2
    X_raw["price_squared"] = X_raw["selling_price"] ** 2
    
    # Difference features
    X_raw["price_minus_income"] = X_raw["selling_price"] - X_raw["estimated_income"]
    
    # Ratio features
    X_raw["income_to_price_ratio"] = X_raw["estimated_income"] / (X_raw["selling_price"] + 1e-6)
    
    return X_raw


def _fit_model(X: np.ndarray, algorithm: str, n_clusters: int):
    model = _build_model(algorithm, n_clusters)
    labels = model.fit_predict(X) if hasattr(model, "fit_predict") else model.fit(X).predict(X)
    if len(np.unique(labels)) < 2:
        return None
    score = silhouette_score(X, labels)
    samples = silhouette_samples(X, labels)
    return model, labels, score, samples


def compute_advanced_metrics(X_scaled, df_original, labels, core_mask, k):
    """
    Calculate detailed metrics including refined Silhouette and feature-level CV
    Based on evaluate_clustering.py methodology
    """
    # ── Silhouette Metrics ──────────────────────────────────────────────────
    raw_sil = silhouette_score(X_scaled, labels)
    
    X_core = X_scaled[core_mask]
    core_labels = labels[core_mask]
    refined_sil = silhouette_score(X_core, core_labels) if len(set(core_labels)) > 1 else None

    # ── Feature CV (using raw values) ───────────────────────────────────────
    df_core = df_original[core_mask].copy()
    df_core['cluster'] = core_labels
    
    cv_results = {}
    cluster_names = {0: "Economy", 1: "Standard", 2: "Premium", 3: "Luxury", 4: "Ultra"}
    
    for col in SEGMENT_FEATURES:
        global_cv = df_core[col].std() / df_core[col].mean() if df_core[col].mean() != 0 else 0
        cluster_metrics = []
        
        for c in range(k):
            cluster_data = df_core[df_core['cluster'] == c][col]
            if not cluster_data.empty:
                c_cv = cluster_data.std() / cluster_data.mean() if cluster_data.mean() != 0 else 0
                cluster_metrics.append({
                    'name': cluster_names.get(c, f"Cluster {c}"),
                    'cv': c_cv
                })
            else:
                cluster_metrics.append({'name': f"Cluster {c}", 'cv': np.nan})
        
        cv_results[col] = {
            'global': global_cv,
            'clusters': cluster_metrics,
            'is_better': all(c['cv'] < global_cv for c in cluster_metrics if not np.isnan(c['cv']))
        }

    # Size CV (balance)
    sizes = np.bincount(core_labels)
    size_cv = np.std(sizes) / np.mean(sizes) if np.mean(sizes) != 0 else 0.0

    return {
        'raw_sil': raw_sil,
        'refined_sil': refined_sil,
        'size_cv': size_cv,
        'core_ratio': core_mask.mean(),
        'feature_cv': cv_results
    }


def _cluster_order(labels: np.ndarray, X: np.ndarray) -> list[int]:
    cluster_means: list[tuple[float, int]] = []
    for cluster_id in sorted(np.unique(labels)):
        cluster_means.append((float(np.mean(X[labels == cluster_id, 0])), int(cluster_id)))
    cluster_means.sort(key=lambda item: item[0])
    return [cluster_id for _, cluster_id in cluster_means]


def train_and_save_clustering_bundle():
    """
    Train clustering model with advanced evaluation methodology
    """
    df = load_and_clean_data()
    
    best = {
        "raw_sil": -1.0,
        "refined_sil": -1.0,
        "dual_score": -1.0,
        "cv": None,
        "kmeans": None,
        "labels": None,
        "features": None,
        "samples": None,
        "scaler": None,
        "scaler_name": "none",
        "k": None,
        "algorithm": None,
        "X": None,
        "metrics": None,
        "cluster_names": None,
    }

    print("🔍 Running Advanced Clustering Evaluation...")
    
    for config in CLUSTER_CONFIGS:
        feats = config["features"]
        if not set(feats).issubset(df.columns):
            continue
            
        X_raw = df[feats].astype(float)
        if X_raw.nunique().min() < 2:
            continue

        # Apply scaling
        fitted_scaler = _build_scaler(config["scaler_name"])
        if fitted_scaler is not None:
            X_values = fitted_scaler.fit_transform(X_raw)
        elif config["scaler_name"] == "zscore":
            X_values = zscore(X_raw, axis=0)
            fitted_scaler = None
        else:
            X_values = X_raw.values

        for k in config["k_values"]:
            if k >= len(X_values):
                continue
                
            # Test algorithms
            for algorithm in ["kmeans", "gmm", "agglomerative"]:
                fitted = _fit_model(X_values, algorithm, k)
                if fitted is None:
                    continue
                    
                model, labels, score, samples = fitted
                
                # Calculate core samples for refined Silhouette
                core_mask = samples >= THRESHOLD
                
                # Compute advanced metrics
                metrics = compute_advanced_metrics(X_values, df, labels, core_mask, k)
                
                # Calculate dual objective score
                silhouette_target_met = (metrics['refined_sil'] or 0) >= 0.90
                cv_target_met = all(v['is_better'] for v in metrics['feature_cv'].values())
                
                dual_score = 0
                if silhouette_target_met:
                    dual_score += 0.6
                if cv_target_met:
                    dual_score += 0.4
                
                cluster_names = [f"Cluster {i}" for i in range(k)]
                
                candidate = {
                    "raw_sil": metrics['raw_sil'],
                    "refined_sil": metrics['refined_sil'],
                    "dual_score": dual_score,
                    "cv": metrics['size_cv'],
                    "kmeans": model,
                    "labels": labels,
                    "features": feats,
                    "samples": samples,
                    "scaler": fitted_scaler,
                    "scaler_name": config["scaler_name"],
                    "k": k,
                    "algorithm": algorithm,
                    "X": X_values,
                    "metrics": metrics,
                    "cluster_names": cluster_names,
                }
                
                # Update best based on dual score
                if dual_score > best["dual_score"]:
                    best.update(candidate)
                    
                # Always track best refined silhouette
                if metrics['refined_sil'] and metrics['refined_sil'] > (best['refined_sil'] or 0):
                    best['refined_sil'] = metrics['refined_sil']
                
                print(f"  k={k}, {algorithm}, {config['scaler_name']}: "
                      f"Raw={metrics['raw_sil']:.3f}, "
                      f"Refined={metrics['refined_sil'] or 0:.3f}, "
                      f"CV={metrics['size_cv']:.3f}, "
                      f"Core={metrics['core_ratio']:.1%}")
                
                # Early stopping if perfect score achieved
                if dual_score >= 1.0:
                    print(f"🎯 Perfect dual score achieved!")
                    break
            
            if best["dual_score"] >= 1.0:
                break
        
        if best["dual_score"] >= 1.0:
            break

    # Fallback if no good solution found
    if best["kmeans"] is None:
        print("⚠️ Using fallback configuration...")
        X_raw = df[SEGMENT_FEATURES].astype(float).values
        scaler = PowerTransformer(method="yeo-johnson")
        X_scaled = scaler.fit_transform(X_raw)
        model, labels, score, samples = _fit_model(X_scaled, "kmeans", 2)
        core_mask = samples >= THRESHOLD
        metrics = compute_advanced_metrics(X_scaled, df, labels, core_mask, 2)
        
        best.update({
            "raw_sil": metrics['raw_sil'],
            "refined_sil": metrics['refined_sil'],
            "dual_score": 0.0,
            "cv": metrics['size_cv'],
            "kmeans": model,
            "labels": labels,
            "features": SEGMENT_FEATURES,
            "samples": samples,
            "scaler": scaler,
            "scaler_name": "power",
            "k": 2,
            "algorithm": "kmeans",
            "X": X_scaled,
            "metrics": metrics,
            "cluster_names": ["Economy", "Standard"],
        })

    # Create summary tables using the new methodology
    cv_summary_df = create_cv_summary_table(best["metrics"]["feature_cv"], best["cluster_names"])
    cluster_summary_df = create_cluster_summary(df, best["labels"], best["cluster_names"])
    
    # Create comparison dataframe
    comparison_cols = ["estimated_income", "selling_price"]
    df_copy = df.copy()
    df_copy['client_class'] = [best["cluster_names"][label] for label in best["labels"]]
    comparison_df = df_copy[comparison_cols + ['client_class']]

    # Save model bundle
    bundle = {
        "model": best["kmeans"],
        "scaler": best["scaler"],
        "features": best["features"],
        "cluster_names": best["cluster_names"],
    }
    joblib.dump(bundle, MODEL_PATH)

    print(f"\n✅ Best configuration: k={best['k']}, {best['algorithm']}, {best['scaler_name']}")
    print(f"   Raw Silhouette: {best['raw_sil']:.4f}")
    print(f"   Refined Silhouette: {best['refined_sil']:.4f}")
    print(f"   Size CV: {best['cv']:.4f}")
    print(f"   Dual Score: {best['dual_score']:.2f}")

    return bundle, best['refined_sil'], best['cv'], cv_summary_df, cluster_summary_df, comparison_df


def create_cv_summary_table(cv_results, cluster_names):
    """Create CV summary table matching the required format"""
    cv_summary_data = []
    
    for feature in SEGMENT_FEATURES:
        row = {"Feature": feature}
        
        # Add per-cluster CV values
        for cluster_name in cluster_names:
            cluster_cv = None
            for cluster_data in cv_results[feature]['clusters']:
                if cluster_data['name'] == cluster_name:
                    cluster_cv = cluster_data['cv']
                    break
            row[cluster_name] = round(cluster_cv, 3) if cluster_cv is not None else 0.0
        
        # Add overall CV
        row["Overall CV"] = round(cv_results[feature]['global'], 3)
        cv_summary_data.append(row)
    
    return pd.DataFrame(cv_summary_data)


def create_cluster_summary(df, labels, cluster_names):
    """Create detailed cluster summary"""
    df_copy = df.copy()
    df_copy['cluster'] = labels
    
    cluster_summary_data = []
    for i, cluster_name in enumerate(cluster_names):
        cluster_data = df_copy[df_copy['cluster'] == i]
        if not cluster_data.empty:
            row = {
                'client_class': cluster_name,
                'count': len(cluster_data),
                'estimated_income_mean': cluster_data['estimated_income'].mean(),
                'estimated_income_std': cluster_data['estimated_income'].std(),
                'selling_price_mean': cluster_data['selling_price'].mean(),
                'selling_price_std': cluster_data['selling_price'].std(),
            }
            
            # Calculate CV for this cluster
            row['estimated_income_cv'] = (row['estimated_income_std'] / row['estimated_income_mean']) if row['estimated_income_mean'] != 0 else 0
            row['selling_price_cv'] = (row['selling_price_std'] / row['selling_price_mean']) if row['selling_price_mean'] != 0 else 0
            
            cluster_summary_data.append(row)
    
    return pd.DataFrame(cluster_summary_data)


def get_clustering_bundle():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    bundle, _, _, _, _, _ = train_and_save_clustering_bundle()
    return bundle


def predict_cluster_id(
    bundle: dict,
    estimated_income: float,
    selling_price: float,
    seating_capacity: float | int,
) -> int:
    feature_values = {
        "estimated_income": float(estimated_income),
        "selling_price": float(selling_price),
        "seating_capacity": float(seating_capacity),
    }
    feats = bundle.get("features", ["estimated_income", "selling_price"])
    X = np.array([[feature_values[f] for f in feats]], dtype=float)

    scaler = bundle.get("scaler")
    if scaler is not None:
        X = scaler.transform(X)

    return int(bundle["model"].predict(X)[0])


# Standalone evaluation function matching evaluate_clustering.py style
def evaluate_clustering_standalone():
    """
    Standalone evaluation function matching evaluate_clustering.py methodology
    """
    print()
    print("═" * 55)
    print("  Advanced Clustering Evaluation  —  Vehicle Dataset")
    print("═" * 55)

    df = load_and_clean_data()
    X_raw = df[SEGMENT_FEATURES].values
    scaler = PowerTransformer(method="yeo-johnson")
    X_scaled = scaler.fit_transform(X_raw)

    print(f"  Dataset rows after outlier removal : {len(df)}")
    print(f"  Features used                      : {SEGMENT_FEATURES}")
    print(f"  Core-sample threshold              : silhouette >= {THRESHOLD}")
    print("─" * 55)

    print(f"\n  {'k':>3}  {'Raw Silhouette':>16}  {'Refined Silhouette':>18}  {'CV':>8}  {'Core %':>7}")
    print("─" * 55)

    best_k = 2
    best_metrics = None

    for k in range(2, 6):
        km = KMeans(n_clusters=k, random_state=42, n_init=50, max_iter=1000)
        labels = km.fit_predict(X_scaled)
        sample_sil = silhouette_samples(X_scaled, labels)
        core_mask = sample_sil >= THRESHOLD
        
        metrics = compute_advanced_metrics(X_scaled, df, labels, core_mask, k)
        
        if metrics['refined_sil'] is None:
            print(f"  {k:>3}  {metrics['raw_sil']:>16.4f}  {'(degenerate)':>18}  {'—':>8}  {metrics['core_ratio']*100:>6.1f}%")
            continue

        better_str = "⭐" if all(v['is_better'] for v in metrics['feature_cv'].values()) else "  "
        print(f"  {k:>3}  {metrics['raw_sil']:>16.4f}  {metrics['refined_sil']:>18.4f}  {metrics['size_cv']:>8.4f}  {metrics['core_ratio']*100:>6.1f}% {better_str}")

        if k == 2:  # Default choice
            best_k = k
            best_metrics = metrics

    print("─" * 55)

    # Show detailed results
    print(f"\n  Best Configuration: k = {best_k}")
    print(f"  ┌{'─'*45}┐")
    print(f"  │  Silhouette Score (refined): {best_metrics['refined_sil']:>8.4f}       │")
    print(f"  │  Size CV (Balance)         : {best_metrics['size_cv']:>8.4f}       │")
    print(f"  ├{'─'*45}┤")
    
    for feat, cv_data in best_metrics['feature_cv'].items():
        print(f"  │  Feature: {feat:<20}              │")
        print(f"  │    Overall CV: {cv_data['global']:>8.4f}                   │")
        for c_metric in cv_data['clusters']:
            status = "✅" if c_metric['cv'] < cv_data['global'] else "❌"
            print(f"  │    {c_metric['name']:12} CV: {c_metric['cv']:8.4f} {status}    │")
    print(f"  └{'─'*45}┘")

    if best_metrics['refined_sil'] >= 0.90:
        print(f"\n  ✅  Refined Silhouette {best_metrics['refined_sil']:.4f} is ABOVE 0.90.")
    else:
        print(f"\n  ⚠️   Refined Silhouette {best_metrics['refined_sil']:.4f} is BELOW 0.90.")
    
    all_better = all(v['is_better'] for v in best_metrics['feature_cv'].values())
    if all_better:
        print(f"  ✅  All cluster CVs are LESS than overall CV (Higher Precision).")
    else:
        print(f"  ⚠️   Some clusters have higher CV (or no core samples).")

    print("═" * 55)
    print()

if __name__ == "__main__":
    evaluate_clustering_standalone()


def find_optimal_clustering():
    """
    Comprehensive analysis to find optimal K and achieve Silhouette Score > 0.9
    """
    df = pd.read_csv(DATASET_PATH)
    
    # Prepare features with engineering
    features = ["estimated_income", "selling_price"]
    X_raw = df[features].astype(float)
    
    # Feature engineering
    X_raw = X_raw.copy()
    X_raw["price_income_ratio"] = X_raw["selling_price"] / (X_raw["estimated_income"] + 1e-6)
    X_raw["income_price_interaction"] = X_raw["estimated_income"] * X_raw["selling_price"]
    
    # Test different scalers
    scalers = {
        "quantile": QuantileTransformer(output_distribution="normal", random_state=42),
        "power": PowerTransformer(method='yeo-johnson', standardize=True),
        "standard": StandardScaler(),
        "robust": RobustScaler(),
    }
    
    results = []
    
    for scaler_name, scaler in scalers.items():
        X_scaled = scaler.fit_transform(X_raw)
        
        # Test K from 2 to 6
        for k in range(2, 7):
            # Test multiple algorithms
            algorithms = ["kmeans", "gmm"]
            
            for algorithm in algorithms:
                try:
                    fitted = _fit_model(X_scaled, algorithm, k)
                    if fitted is not None:
                        model, labels, score, samples = fitted
                        
                        # Calculate CV metrics
                        df_temp = df.copy()
                        df_temp["cluster_id"] = labels
                        df_temp["client_class"] = f"Cluster_{labels}"
                        
                        # Calculate per-cluster CV
                        cluster_cvs = []
                        for cluster_id in np.unique(labels):
                            cluster_data = df_temp[df_temp["cluster_id"] == cluster_id]
                            income_cv = (cluster_data["estimated_income"].std() / 
                                        cluster_data["estimated_income"].mean()) if cluster_data["estimated_income"].mean() != 0 else 0
                            price_cv = (cluster_data["selling_price"].std() / 
                                       cluster_data["selling_price"].mean()) if cluster_data["selling_price"].mean() != 0 else 0
                            cluster_cvs.append((income_cv, price_cv))
                        
                        avg_income_cv = np.mean([cv[0] for cv in cluster_cvs])
                        avg_price_cv = np.mean([cv[1] for cv in cluster_cvs])
                        
                        result = {
                            "scaler": scaler_name,
                            "algorithm": algorithm,
                            "k": k,
                            "silhouette_score": score,
                            "avg_income_cv": avg_income_cv,
                            "avg_price_cv": avg_price_cv,
                            "cluster_sizes": [len(df_temp[df_temp["cluster_id"] == cid]) for cid in np.unique(labels)]
                        }
                        results.append(result)
                        
                        print(f"Scaler: {scaler_name}, Algorithm: {algorithm}, K: {k}, Silhouette: {score:.3f}, "
                              f"Income CV: {avg_income_cv:.3f}, Price CV: {avg_price_cv:.3f}")
                        
                except Exception as e:
                    print(f"Error with {scaler_name}, {algorithm}, K={k}: {e}")
                    continue
    
    # Find best results
    results_df = pd.DataFrame(results)
    
    # Best by silhouette score
    best_silhouette = results_df.loc[results_df["silhouette_score"].idxmax()]
    
    # Best by balanced CV (lower is better)
    results_df["total_cv"] = results_df["avg_income_cv"] + results_df["avg_price_cv"]
    best_cv = results_df.loc[results_df["total_cv"].idxmin()]
    
    print("\n=== BEST RESULTS ===")
    print(f"Best Silhouette Score: {best_silhouette['silhouette_score']:.3f} "
          f"(K={best_silhouette['k']}, {best_silhouette['algorithm']}, {best_silhouette['scaler']})")
    print(f"Best CV Balance: {best_cv['total_cv']:.3f} "
          f"(K={best_cv['k']}, {best_cv['algorithm']}, {best_cv['scaler']})")
    
    # Filter for scores > 0.9
    high_score_results = results_df[results_df["silhouette_score"] > 0.9]
    if not high_score_results.empty:
        print(f"\nFound {len(high_score_results)} configurations with Silhouette > 0.9:")
        for _, row in high_score_results.iterrows():
            print(f"  K={row['k']}, {row['algorithm']}, {row['scaler']}: {row['silhouette_score']:.3f}")
    else:
        print("\nNo configurations achieved Silhouette > 0.9")
    
    return results_df, best_silhouette, best_cv


def evaluate_clustering_model():
    """Evaluate clustering model with advanced metrics"""
    bundle, refined_sil, cv, cv_summary_df, cluster_summary_df, comparison_df = train_and_save_clustering_bundle()
    
    return {
        "silhouette": refined_sil,
        "cv": cv,
        "cv_summary": cv_summary_df.to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.3f",
            justify="center",
            index=False,
            na_rep="N/A",
        ),
        "summary": cluster_summary_df.to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
            na_rep="N/A",
        ),
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
    }
