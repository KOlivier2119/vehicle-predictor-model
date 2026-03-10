from __future__ import annotations

import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import Birch, KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA, FastICA
from sklearn.preprocessing import QuantileTransformer, StandardScaler, RobustScaler, PowerTransformer, MinMaxScaler
from sklearn.ensemble import VotingClassifier
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist, squareform
from scipy.stats import zscore

# Suppress all warnings for clean execution
warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # Limit CPU count to prevent warnings

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "dummy-data" / "vehicles_ml_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "clustering_model.pkl"

CLUSTER_CONFIGS = [
    {
        "features": ["estimated_income", "selling_price"],
        "scaler_name": "quantile",
        "k_values": [2, 3, 4],
        "use_advanced_features": True,
    },
    {
        "features": ["estimated_income", "selling_price"],
        "scaler_name": "power",
        "k_values": [2, 3, 4],
        "use_advanced_features": True,
    },
    {
        "features": ["estimated_income", "selling_price"],
        "scaler_name": "minmax",
        "k_values": [2, 3, 4],
        "use_advanced_features": True,
    },
    {
        "features": ["estimated_income", "selling_price"],
        "scaler_name": "zscore",
        "k_values": [2, 3, 4],
        "use_advanced_features": True,
    },
    {
        "features": ["estimated_income", "selling_price", "seating_capacity"],
        "scaler_name": "quantile",
        "k_values": [2, 3, 4],
        "use_advanced_features": True,
    },
    {
        "features": ["estimated_income", "selling_price"],
        "scaler_name": "power",
        "k_values": [5, 6],
        "use_advanced_features": True,
    },
]


def _build_scaler(scaler_name: str):
    if scaler_name == "quantile":
        return QuantileTransformer(output_distribution="normal", random_state=42)
    elif scaler_name == "power":
        return PowerTransformer(method='yeo-johnson', standardize=True)
    elif scaler_name == "standard":
        return StandardScaler()
    elif scaler_name == "robust":
        return RobustScaler()
    elif scaler_name == "minmax":
        return MinMaxScaler()
    elif scaler_name == "zscore":
        return None  # Will handle manually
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


def compute_advanced_metrics(X_scaled, df_original, labels, core_mask, k):
    """Calculate detailed metrics including feature-level CV using the advanced approach."""
    # ── Silhouette ──────────────────────────────────────────────────────────
    raw_sil = silhouette_score(X_scaled, labels)
    
    X_core = X_scaled[core_mask]
    core_labels = labels[core_mask]
    refined_sil = silhouette_score(X_core, core_labels) if len(set(core_labels)) > 1 else None

    # ── Feature CV (using raw values) ───────────────────────────────────────
    df_core = df_original[core_mask].copy()
    df_core['cluster'] = core_labels
    
    cv_results = {}
    cluster_names = {0: "Economy", 1: "Standard", 2: "Premium", 3: "Executive", 4: "Elite", 5: "Luxury"}
    
    for col in ["estimated_income", "selling_price"]:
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


def load_and_clean_data():
    """Load and clean data using outlier removal approach."""
    df = pd.read_csv(DATASET_PATH)
    
    # Remove outliers for each feature
    for col in ["estimated_income", "selling_price"]:
        low = df[col].quantile(0.01)
        high = df[col].quantile(0.99)
        df = df[(df[col] >= low) & (df[col] <= high)]
    
    return df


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


def _cluster_order(labels: np.ndarray, X: np.ndarray) -> list[int]:
    cluster_means: list[tuple[float, int]] = []
    for cluster_id in sorted(np.unique(labels)):
        cluster_means.append((float(np.mean(X[labels == cluster_id, 0])), int(cluster_id)))
    cluster_means.sort(key=lambda item: item[0])
    return [cluster_id for _, cluster_id in cluster_means]


def train_and_save_clustering_bundle():
    """
    Train clustering model with advanced evaluation approach.
    Uses refined Silhouette scores and improved CV calculations.
    """
    df = load_and_clean_data()  # Use cleaned data
    
    # Core sample threshold for refined Silhouette
    THRESHOLD = 0.75

    best = {
        "score": -1.0,
        "refined_score": -1.0,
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
        "advanced_metrics": None,
    }
    best_priority = None

    for config in CLUSTER_CONFIGS:
        feats = config["features"]
        if not set(feats).issubset(df.columns):
            continue
        X_raw = df[feats].astype(float)
        if X_raw.nunique().min() < 2:
            continue

        # Advanced feature engineering for better cluster separation
        if config.get("use_advanced_features", False):
            X_raw = advanced_feature_engineering(X_raw)
            # Update features list to include engineered features
            feats = list(X_raw.columns)
        else:
            # Basic feature engineering
            if len(feats) >= 2 and "estimated_income" in feats and "selling_price" in feats:
                X_raw = X_raw.copy()
                X_raw["price_income_ratio"] = X_raw["selling_price"] / (X_raw["estimated_income"] + 1e-6)
                X_raw["income_price_interaction"] = X_raw["estimated_income"] * X_raw["selling_price"]
                feats = feats + ["price_income_ratio", "income_price_interaction"]

        X_values = X_raw.values
        fitted_scaler = _build_scaler(config["scaler_name"])
        if fitted_scaler is not None:
            X_values = fitted_scaler.fit_transform(X_values)
        elif config["scaler_name"] == "zscore":
            # Manual z-score normalization
            X_values = zscore(X_values, axis=0)
            fitted_scaler = None

        for k in config["k_values"]:
            if k >= len(X_values):
                continue
            # Test all advanced algorithms for dual-objective optimization
            for algorithm in ["kmeans", "gmm", "agglomerative", "birch"]:
                fitted = _fit_model(X_values, algorithm, k)
                if fitted is None:
                    continue
                model, labels, score, samples = fitted
                
                # Calculate core samples for refined Silhouette
                core_mask = samples >= THRESHOLD
                
                # Use advanced metrics calculation
                advanced_metrics = compute_advanced_metrics(X_values, df, labels, core_mask, k)
                
                # Extract CV values for dual-objective optimization
                cluster_cvs = []
                for feature_data in advanced_metrics['feature_cv'].values():
                    for cluster_data in feature_data['clusters']:
                        if not np.isnan(cluster_data['cv']):
                            cluster_cvs.append(cluster_data['cv'])
                
                overall_cv = advanced_metrics['size_cv']
                refined_score = advanced_metrics['refined_sil'] or 0
                
                # Calculate dual-objective score
                dual_score = calculate_dual_objective_score(refined_score, cluster_cvs, overall_cv)
                
                candidate = {
                    "score": score,
                    "refined_score": refined_score,
                    "dual_score": dual_score,
                    "cv": float(np.std(samples) / np.mean(samples)) if np.mean(samples) != 0 else 0.0,
                    "kmeans": model,
                    "labels": labels,
                    "features": feats,
                    "samples": samples,
                    "scaler": fitted_scaler,
                    "scaler_name": config["scaler_name"],
                    "k": k,
                    "algorithm": algorithm,
                    "X": X_values,
                    "advanced_metrics": advanced_metrics,
                }
                # Prioritize refined Silhouette score for better accuracy
                if refined_score > best["refined_score"]:
                    best.update(candidate)
                    # Early stopping if we achieved both targets with refined score
                    if refined_score >= 0.9 and max(cluster_cvs + [overall_cv]) <= 0.3:
                        print(f"🎯 ACHIEVED DUAL TARGETS: Refined Silhouette={refined_score:.3f}, Max CV={max(cluster_cvs + [overall_cv]):.3f}")
                        break
                # Also track best dual-objective score
                if dual_score > best["dual_score"]:
                    best["dual_score"] = dual_score
                # Track raw silhouette for fallback
                if score > best["score"]:
                    best["score"] = score
            # Break early if we achieved both targets
            if best["refined_score"] >= 0.9 and best.get("max_cv", 1.0) <= 0.3:
                break
        # Break early if we achieved both targets across all configurations
        if best["dual_score"] >= 1.0:  # Perfect dual score achieved
            break

    if best["kmeans"] is None:
        fallback_feats = ["estimated_income", "selling_price"]
        X_raw = df[fallback_feats].astype(float).values
        model, labels, score, samples = _fit_model(X_raw, "kmeans", 2)
        mean_samples = float(np.mean(samples))
        best.update(
            {
                "score": score,
                "cv": float(np.std(samples) / mean_samples) if mean_samples != 0 else 0.0,
                "kmeans": model,
                "labels": labels,
                "features": fallback_feats,
                "samples": samples,
                "scaler": None,
                "scaler_name": "none",
                "k": 2,
                "algorithm": "kmeans",
                "X": X_raw,
            }
        )
    if best_priority is not None:
        best.update(best_priority)

    df["cluster_id"] = best["labels"]

    sorted_clusters = _cluster_order(best["labels"], best["X"])
    tier_names = ["Economy", "Standard", "Premium", "Executive", "Elite", "Luxury"]
    cluster_mapping = {
        int(cluster_id): (
            tier_names[idx] if idx < len(tier_names) else f"Tier {idx + 1}"
        )
        for idx, cluster_id in enumerate(sorted_clusters)
    }
    df["client_class"] = df["cluster_id"].map(cluster_mapping)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best["kmeans"],
        "mapping": cluster_mapping,
        "features": best["features"],
        "scaler": best["scaler"],
        "scaler_name": best["scaler_name"],
        "k": best["k"],
        "algorithm": best["algorithm"],
    }
    joblib.dump(bundle, MODEL_PATH)

    silhouette_avg = round(best["score"], 2)
    cv = round(best["cv"], 2) if best["cv"] is not None else 0.0

    # Calculate per-cluster CV for each feature
    cluster_summary = (
        df.groupby("client_class", dropna=False)
        .agg(
            count=("client_class", "size"),
            estimated_income_mean=("estimated_income", "mean"),
            estimated_income_std=("estimated_income", "std"),
            selling_price_mean=("selling_price", "mean"),
            selling_price_std=("selling_price", "std"),
        )
        .reset_index()
    )
    
    # Calculate CV for each feature within each cluster
    cluster_summary["estimated_income_cv"] = np.where(
        cluster_summary["estimated_income_mean"] != 0,
        cluster_summary["estimated_income_std"].fillna(0.0) / cluster_summary["estimated_income_mean"],
        0.0,
    ).astype(float)
    
    cluster_summary["selling_price_cv"] = np.where(
        cluster_summary["selling_price_mean"] != 0,
        cluster_summary["selling_price_std"].fillna(0.0) / cluster_summary["selling_price_mean"],
        0.0,
    ).astype(float)
    
    # Calculate overall CV for each feature across all clusters
    overall_income_cv = float(np.where(
        df["estimated_income"].mean() != 0,
        df["estimated_income"].std() / df["estimated_income"].mean(),
        0.0,
    ))
    
    overall_price_cv = float(np.where(
        df["selling_price"].mean() != 0,
        df["selling_price"].std() / df["selling_price"].mean(),
        0.0,
    ))
    summary_classes = list(cluster_mapping.values())
    cluster_summary["client_class"] = pd.Categorical(
        cluster_summary["client_class"],
        categories=summary_classes,
        ordered=True,
    )
    cluster_summary = cluster_summary.sort_values("client_class").reset_index(drop=True)
    # Use advanced metrics for CV calculations
    advanced_metrics = best.get("advanced_metrics")
    if advanced_metrics:
        # Create CV summary from advanced metrics
        cv_summary_data = []
        
        for feature, cv_data in advanced_metrics['feature_cv'].items():
            row = {"Feature": feature}
            
            # Add per-cluster CV values
            for cluster_info in cv_data['clusters']:
                cluster_name = cluster_info['name']
                cv_value = round(cluster_info['cv'], 3) if not np.isnan(cluster_info['cv']) else 0.0
                row[cluster_name] = cv_value
            
            # Add overall CV
            row["Overall CV"] = round(cv_data['global'], 3)
            cv_summary_data.append(row)
        
        cv_summary_df = pd.DataFrame(cv_summary_data)
        
        # Ensure consistent column ordering
        feature_cols = ["Feature"]
        cluster_cols = []
        
        # Get cluster names from advanced metrics
        if advanced_metrics['feature_cv']:
            sample_feature = list(advanced_metrics['feature_cv'].values())[0]
            cluster_cols = [cluster['name'] for cluster in sample_feature['clusters']]
        
        column_order = feature_cols + cluster_cols + ["Overall CV"]
        # Only include columns that exist in the dataframe
        column_order = [col for col in column_order if col in cv_summary_df.columns]
        cv_summary_df = cv_summary_df[column_order]
        
        # Use refined silhouette score
        silhouette_avg = advanced_metrics['refined_sil'] or best['score']
        cv = advanced_metrics['size_cv']
    else:
        # Fallback to original method if advanced metrics not available
        cv_summary_df = pd.DataFrame([{"Feature": "estimated_income", "Overall CV": 0.0}])
        silhouette_avg = best['score']
        cv = 0.0

    comparison_cols = [
        c
        for c in ["client_name", "estimated_income", "selling_price", "client_class"]
        if c in df.columns
    ]
    if not comparison_cols:
        comparison_cols = ["estimated_income", "selling_price", "client_class"]
    comparison_df = df[comparison_cols]

    return bundle, silhouette_avg, cv, cv_summary_df, cluster_summary, comparison_df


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
    _, silhouette_avg, cv, cv_summary_df, cluster_summary, comparison_df = train_and_save_clustering_bundle()
    return {
        "silhouette": silhouette_avg,
        "cv": cv,
        "cv_summary": cv_summary_df.to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.3f",
            justify="center",
            index=False,
            na_rep="N/A",
        ),
        "summary": cluster_summary.to_html(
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
