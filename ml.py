"""Fonctions de préparation, de regroupement et d'interprétation du jeu UCI.

Seules les six colonnes de dépenses sont utilisées pour les transformations,
les algorithmes de regroupement et l'analyse en composantes principales.
Le canal et la région sont conservés uniquement pour l'interprétation finale.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import cut_tree, dendrogram
from scipy.stats import chi2
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SPENDING_COLUMNS = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
SPENDING_LABELS = {
    "Fresh": "produits frais",
    "Milk": "produits laitiers",
    "Grocery": "épicerie",
    "Frozen": "produits surgelés",
    "Detergents_Paper": "détergents et papier",
    "Delicassen": "produits délicats",
}
METADATA_COLUMNS = ["Channel", "Region"]
REQUIRED_COLUMNS = METADATA_COLUMNS + SPENDING_COLUMNS
PREPROCESSING_METHOD = "log1p_standard"
PREPROCESSING_METHODS = [PREPROCESSING_METHOD]
GMM_COVARIANCE_TYPES = ("full", "tied", "diag", "spherical")
GMM_REG_COVAR_CANDIDATES = (1e-6, 1e-4, 1e-3)
GMM_N_INIT = 10
GMM_MAX_ITER = 500
GMM_UNCERTAINTY_THRESHOLD = 0.60
ALGORITHMS = ["kmeans", "agglomerative", "gmm"]
DATASET_FILENAME = "Wholesale customers data.csv"
DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / DATASET_FILENAME


@dataclass
class PreprocessorState:
    """État du prétraitement réutilisé à l’identique pour un nouveau client."""

    method: str
    scaler: StandardScaler

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = _validate_spending_array(values, allow_single=True)
        transformed = np.log1p(values)
        return np.asarray(self.scaler.transform(transformed), dtype=float)


def _validate_spending_array(values: Any, allow_single: bool = False) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Les six dépenses doivent être des valeurs numériques.") from exc
    if array.ndim == 1:
        if not allow_single:
            array = array.reshape(1, -1)
        else:
            array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != len(SPENDING_COLUMNS):
        raise ValueError("Six valeurs sont obligatoires : Fresh, Milk, Grocery, Frozen, Detergents_Paper et Delicassen.")
    if not np.isfinite(array).all():
        raise ValueError("Les dépenses doivent être finies et non manquantes.")
    if (array < 0).any():
        raise ValueError("Les dépenses doivent être positives ou nulles.")
    return array


def validate_dataset_frame(df: pd.DataFrame) -> dict[str, Any]:
    """Retourne les contrôles de qualité sans supprimer ni modifier de ligne."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError("Colonnes manquantes dans le CSV : " + ", ".join(missing_columns))

    numeric_diagnostics: dict[str, Any] = {}
    for column in SPENDING_COLUMNS:
        numeric = pd.to_numeric(df[column], errors="coerce")
        numeric_diagnostics[column] = {
            "dtype": str(df[column].dtype),
            "non_numeric": int((numeric.isna() & df[column].notna()).sum()),
            "missing": int(df[column].isna().sum()),
            "negative": int((numeric < 0).sum()),
            "non_finite": int((numeric.notna() & ~np.isfinite(numeric)).sum()),
        }

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "customer_count": int(len(df)),
        "column_names": list(df.columns),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing_by_column": {str(k): int(v) for k, v in df.isna().sum().items()},
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_diagnostics": numeric_diagnostics,
        "negative_spending_total": int(sum(item["negative"] for item in numeric_diagnostics.values())),
        "outliers_iqr": _outlier_counts(df),
    }


def _outlier_counts(df: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for column in SPENDING_COLUMNS:
        series = pd.to_numeric(df[column], errors="coerce")
        series = series[np.isfinite(series)].dropna()
        if series.empty:
            counts[column] = 0
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        counts[column] = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
    return counts


def load_dataset(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Charge et vérifie le CSV sans supprimer les lignes, doublons ou valeurs atypiques."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Jeu de données introuvable : {file_path}. Téléchargez 'Wholesale customers data.csv' "
            "depuis https://archive.ics.uci.edu/dataset/292/wholesale+customers puis placez-le dans le dossier data/."
        )
    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        raise ValueError(f"Impossible de lire le fichier CSV : {exc}") from exc
    validate_dataset_frame(df)
    return df


def _spending_frame(df: pd.DataFrame) -> pd.DataFrame:
    validate_dataset_frame(df)
    numeric = df[SPENDING_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Le regroupement nécessite six colonnes de dépenses numériques sans valeurs manquantes. Corrigez les données à la source ; aucune ligne ne sera supprimée automatiquement.")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Les dépenses contiennent des valeurs infinies ou non finies.")
    if (values < 0).any():
        raise ValueError("Des dépenses négatives ont été détectées. Vérifiez le fichier CSV avant le regroupement.")
    return numeric


def fit_preprocessor(values: Any, method: str = PREPROCESSING_METHOD) -> tuple[np.ndarray, PreprocessorState]:
    """Applique le pipeline unique : log1p, puis StandardScaler."""
    if method != PREPROCESSING_METHOD:
        raise ValueError(
            "Le projet utilise un prétraitement unique : log1p, puis standardisation (StandardScaler)."
        )
    array = _validate_spending_array(values)
    transformed = np.log1p(array)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(transformed)
    return np.asarray(scaled, dtype=float), PreprocessorState(method=PREPROCESSING_METHOD, scaler=scaler)


def transform_preview(df: pd.DataFrame, method: str = PREPROCESSING_METHOD) -> dict[str, Any]:
    original = _spending_frame(df)
    processed, state = fit_preprocessor(original.to_numpy(), method)
    processed_df = pd.DataFrame(processed, columns=SPENDING_COLUMNS)
    return {
        "method": method,
        "original_statistics": _statistics(original),
        "transformed_statistics": _statistics(processed_df),
        "original_values": original.to_dict(orient="list"),
        "transformed_values": processed_df.to_dict(orient="list"),
        "explanation": _preprocessing_explanation(method),
    }


def _statistics(frame: pd.DataFrame) -> dict[str, Any]:
    """Statistiques descriptives, y compris le nombre de valeurs réellement utilisées."""
    result = frame.describe().loc[["mean", "50%", "std", "min", "max"]].rename(index={"50%": "median"})
    output: dict[str, dict[str, float | None]] = {}
    for column in result.columns:
        output[str(column)] = {"count": int(frame[column].count())}
        for index, value in result[column].items():
            numeric_value = float(value)
            output[str(column)][str(index)] = numeric_value if np.isfinite(numeric_value) else None
    return output


def _preprocessing_explanation(method: str = PREPROCESSING_METHOD) -> str:
    if method != PREPROCESSING_METHOD:
        raise ValueError("Le pipeline retenu est log1p, puis StandardScaler.")
    return (
        ""
    )


def _build_linkage_matrix(model: AgglomerativeClustering, n_samples: int) -> np.ndarray:
    """Reconstruit la matrice de liaison SciPy depuis l'arbre sklearn complet."""
    children = np.asarray(model.children_, dtype=int)
    distances = np.asarray(model.distances_, dtype=float)
    counts = np.zeros(children.shape[0], dtype=float)
    for index, (left, right) in enumerate(children):
        left_count = 1.0 if left < n_samples else counts[left - n_samples]
        right_count = 1.0 if right < n_samples else counts[right - n_samples]
        counts[index] = left_count + right_count
    return np.column_stack((children, distances, counts)).astype(float)


def _fit_agglomerative_tree(values: np.ndarray) -> tuple[AgglomerativeClustering, np.ndarray]:
    """Construit l'arbre de Ward complet sur toutes les observations."""
    common = {"n_clusters": None, "distance_threshold": 0, "linkage": "ward", "compute_distances": True}
    try:
        model = AgglomerativeClustering(metric="euclidean", **common)
    except TypeError:
        model = AgglomerativeClustering(affinity="euclidean", **common)
    model.fit(values)
    return model, _build_linkage_matrix(model, len(values))


def _hca_labels_from_tree(linkage_matrix: np.ndarray, k: int) -> np.ndarray:
    """Coupe l'arbre complet au nombre exact de groupes demandé."""
    return cut_tree(linkage_matrix, n_clusters=[k]).reshape(-1).astype(int)


def _hca_dendrogram_data(linkage_matrix: np.ndarray, k: int, max_leaves: int = 26) -> dict[str, Any]:
    """Prépare un dendrogramme lisible et coloré, sans tronquer l'arbre calculé."""
    n_samples = linkage_matrix.shape[0] + 1
    merges_before_cut = n_samples - k
    lower = float(linkage_matrix[merges_before_cut - 1, 2]) if merges_before_cut > 0 else 0.0
    upper = float(linkage_matrix[merges_before_cut, 2]) if merges_before_cut < len(linkage_matrix) else lower
    cut_height = (lower + upper) / 2.0
    above_threshold_color = "#9A94A1"

    # La palette de SciPy distingue les sous-arbres situés sous le seuil de coupe.
    # Les fusions qui relient ces sous-arbres restent volontairement grisées.
    tree = dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=max_leaves,
        show_leaf_counts=True,
        show_contracted=True,
        color_threshold=cut_height,
        above_threshold_color=above_threshold_color,
        no_plot=True,
    )
    return {
        "icoord": [[float(value) for value in line] for line in tree["icoord"]],
        "dcoord": [[float(value) for value in line] for line in tree["dcoord"]],
        "branch_colors": [str(value) for value in tree["color_list"]],
        "above_threshold_color": above_threshold_color,
        "leaf_labels": [str(value) for value in tree["ivl"]],
        "leaf_count": len(tree["ivl"]),
        "truncated": len(tree["ivl"]) < n_samples,
        "max_leaves_displayed": max_leaves,
        "cut_height": float(cut_height),
        "lower_fusion_height": lower,
        "upper_fusion_height": upper,
        "cluster_count": int(k),
        "observation_count": int(n_samples),
        "fusion_heights": [float(value) for value in linkage_matrix[:, 2]],
        "note": "Arbre de Ward calculé sur toutes les observations et les six variables prétraitées. Les sous-arbres situés sous le seuil sont colorés ; les fusions supérieures sont grisées. Seul l'affichage est tronqué ; la coupe des groupes utilise l'arbre complet.",
    }


def _gmm_covariance_matrix(model: GaussianMixture, component: int, n_features: int) -> np.ndarray:
    """Retourne la covariance complète d'une composante quel que soit covariance_type."""
    if model.covariance_type == "full":
        return np.asarray(model.covariances_[component], dtype=float)
    if model.covariance_type == "tied":
        return np.asarray(model.covariances_, dtype=float)
    if model.covariance_type == "diag":
        return np.diag(np.asarray(model.covariances_[component], dtype=float))
    if model.covariance_type == "spherical":
        return np.eye(n_features, dtype=float) * float(model.covariances_[component])
    raise ValueError(f"Type de covariance GMM non pris en charge : {model.covariance_type}")


def _gmm_pca_ellipses(model: GaussianMixture, values: np.ndarray, confidence: float = 0.95) -> list[dict[str, Any]]:
    """Projette les covariances GMM dans le plan ACP, puis calcule les ellipses de confiance."""
    pca = PCA(n_components=2)
    pca.fit(values)
    projection = pca.components_[:2]
    means_2d = pca.transform(model.means_)
    radius = float(np.sqrt(chi2.ppf(confidence, df=2)))
    angles = np.linspace(0, 2 * np.pi, 81)
    unit_circle = np.vstack((np.cos(angles), np.sin(angles)))
    ellipses = []
    for component in range(model.n_components):
        covariance = _gmm_covariance_matrix(model, component, values.shape[1])
        covariance_2d = projection @ covariance @ projection.T
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_2d)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        transform = eigenvectors @ np.diag(np.sqrt(eigenvalues) * radius)
        coordinates = means_2d[component, :2, None] + transform @ unit_circle
        ellipses.append({
            "cluster": int(component),
            "center": {"pc1": float(means_2d[component, 0]), "pc2": float(means_2d[component, 1])},
            "pc1": [float(value) for value in coordinates[0]],
            "pc2": [float(value) for value in coordinates[1]],
            "confidence": float(confidence),
            "covariance_2d": [[float(value) for value in row] for row in covariance_2d],
        })
    return ellipses


def _fit_gmm_optimized(values: np.ndarray, k: int) -> tuple[GaussianMixture, np.ndarray, list[dict[str, Any]]]:
    """Teste les covariances/régularisations et privilégie une solution convergée."""
    candidates: list[tuple[float, GaussianMixture, np.ndarray, dict[str, Any]]] = []
    candidate_rows: list[dict[str, Any]] = []
    with threadpool_limits(limits=1):
        for covariance_type in GMM_COVARIANCE_TYPES:
            for reg_covar in GMM_REG_COVAR_CANDIDATES:
                model = GaussianMixture(
                    n_components=k,
                    covariance_type=covariance_type,
                    reg_covar=reg_covar,
                    n_init=GMM_N_INIT,
                    max_iter=GMM_MAX_ITER,
                    tol=1e-4,
                    init_params="kmeans",
                    random_state=42,
                )
                try:
                    model.fit(values)
                    labels = model.predict(values)
                    bic = float(model.bic(values))
                    aic = float(model.aic(values))
                    effective_clusters = int(np.unique(labels).size)
                    row = {
                        "covariance_type": covariance_type,
                        "reg_covar": float(reg_covar),
                        "aic": aic,
                        "bic": bic,
                        "converged": bool(model.converged_),
                        "iterations": int(model.n_iter_),
                        "effective_clusters": effective_clusters,
                        "valid_partition": effective_clusters == k,
                    }
                    candidate_rows.append(row)
                    candidates.append((bic, model, labels, row))
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    candidate_rows.append({
                        "covariance_type": covariance_type,
                        "reg_covar": float(reg_covar),
                        "aic": None,
                        "bic": None,
                        "converged": False,
                        "iterations": None,
                        "effective_clusters": None,
                        "valid_partition": False,
                        "error": str(exc),
                    })
    if not candidates:
        raise ValueError("Aucune configuration GMM n'a pu être ajustée.")
    valid = [item for item in candidates if item[3]["converged"] and item[3]["valid_partition"]]
    converged = [item for item in candidates if item[3]["converged"]]
    selected = valid or converged or candidates
    _, best_model, best_labels, _best_row = min(selected, key=lambda item: item[0])
    return best_model, best_labels, candidate_rows


def _stability_for_model(
    values: np.ndarray,
    algorithm: str,
    k: int,
    reference_labels: np.ndarray,
    model: Any,
) -> dict[str, Any]:
    """Mesure l'accord des partitions sous plusieurs initialisations contrôlées."""
    if algorithm == "agglomerative":
        return {
            "score": 1.0,
            "repeats": 1,
            "method": "Déterministe : même arbre de Ward et mêmes données",
            "interpretation": "Reproductibilité exacte sur les mêmes données ; ne mesure pas la robustesse à un échantillonnage différent.",
        }
    scores = []
    seeds = (7, 21, 84)
    with threadpool_limits(limits=1):
        for seed in seeds:
            if algorithm == "kmeans":
                candidate = KMeans(
                    n_clusters=k, init="k-means++", n_init=10,
                    max_iter=500, random_state=seed,
                )
                labels = candidate.fit_predict(values)
            else:
                candidate = GaussianMixture(
                    n_components=k,
                    covariance_type=model.covariance_type,
                    reg_covar=model.reg_covar,
                    n_init=5,
                    max_iter=GMM_MAX_ITER,
                    tol=1e-4,
                    init_params="kmeans",
                    random_state=seed,
                )
                candidate.fit(values)
                labels = candidate.predict(values)
            scores.append(float(adjusted_rand_score(reference_labels, labels)))
    return {
        "score": float(np.mean(scores)) if scores else None,
        "repeat_scores": scores,
        "repeats": len(scores),
        "method": "ARI moyen entre les partitions obtenues avec trois autres graines aléatoires",
        "interpretation": "Plus le score est proche de 1, plus les partitions se ressemblent entre initialisations. Ce test porte sur les mêmes observations, pas sur un rééchantillonnage.",
    }


def _gmm_membership_data(model: GaussianMixture, values: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    probabilities = model.predict_proba(values)
    confidence = probabilities.max(axis=1)
    uncertain_indices = np.flatnonzero(confidence < GMM_UNCERTAINTY_THRESHOLD)
    return {
        "threshold": float(GMM_UNCERTAINTY_THRESHOLD),
        "probability_matrix": [[float(value) for value in row] for row in probabilities],
        "cluster_labels": [int(value) for value in range(model.n_components)],
        "customer_indices": [int(value + 1) for value in range(len(values))],
        "max_probability": [float(value) for value in confidence],
        "uncertain_count": int(len(uncertain_indices)),
        "uncertain_customers": [
            {
                "customer": int(index + 1),
                "assigned_cluster": int(labels[index]),
                "max_probability": float(confidence[index]),
                "probabilities": [float(value) for value in probabilities[index]],
            }
            for index in uncertain_indices
        ],
        "note": f"Une appartenance est signalée comme incertaine lorsque la probabilité maximale est inférieure à {GMM_UNCERTAINTY_THRESHOLD:.0%}. Ce seuil est un repère descriptif, pas une vérité statistique universelle.",
    }

def _fit_labels(values: np.ndarray, algorithm: str, k: int):
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, random_state=42, n_init=30, max_iter=500, init="k-means++")
        labels = model.fit_predict(values)
        return model, labels
    if algorithm == "agglomerative":
        model, linkage_matrix = _fit_agglomerative_tree(values)
        labels = _hca_labels_from_tree(linkage_matrix, k)
        return model, labels
    if algorithm == "gmm":
        model, labels, _candidates = _fit_gmm_optimized(values, k)
        return model, labels
    raise ValueError("Algorithme inconnu. Choisissez K-means, le regroupement hiérarchique ou GMM.")

def _algorithm_label(algorithm: str) -> str:
    return {
        "kmeans": "K-means",
        "agglomerative": "Regroupement hiérarchique (méthode de Ward)",
        "gmm": "Mélange de gaussiennes (GMM)",
    }[algorithm]


def _cluster_profiles(df: pd.DataFrame, labels: np.ndarray) -> dict[str, Any]:
    original = _spending_frame(df)
    working = original.copy()
    working["Cluster"] = labels
    grouped_mean = working.groupby("Cluster")[SPENDING_COLUMNS].mean()
    grouped_median = working.groupby("Cluster")[SPENDING_COLUMNS].median()
    counts = working["Cluster"].value_counts().sort_index()
    sizes = []
    means: list[dict[str, Any]] = []
    medians: list[dict[str, Any]] = []
    for cluster in sorted(np.unique(labels).tolist()):
        count = int(counts.loc[cluster])
        sizes.append({"cluster": int(cluster), "count": count, "percentage": float(count / len(df) * 100)})
        means.append({"cluster": int(cluster), **{c: float(grouped_mean.loc[cluster, c]) for c in SPENDING_COLUMNS}})
        medians.append({"cluster": int(cluster), **{c: float(grouped_median.loc[cluster, c]) for c in SPENDING_COLUMNS}})
    global_means = {column: float(original[column].mean()) for column in SPENDING_COLUMNS}
    return {"sizes": sizes, "means": means, "medians": medians, "global_means": global_means}


def _categorical_composition(df: pd.DataFrame, labels: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {"channel": [], "region": []}
    label_series = pd.Series(labels, name="Cluster")
    channel_names = {1: "Hôtellerie-restauration", 2: "Commerce de détail"}
    region_names = {1: "Lisbonne", 2: "Porto", 3: "Autres régions"}
    for column, key, mapping in [
        ("Channel", "channel", channel_names),
        ("Region", "region", region_names),
    ]:
        if column not in df.columns:
            continue
        temp = pd.DataFrame({"Cluster": label_series, column: df[column].to_numpy()})
        counts = temp.groupby(["Cluster", column], dropna=False).size().reset_index(name="count")
        for row in counts.to_dict(orient="records"):
            raw_value = row[column]
            try:
                display_value = mapping.get(int(raw_value), str(raw_value))
            except (TypeError, ValueError):
                display_value = str(raw_value)
            total = int((label_series == row["Cluster"]).sum())
            result[key].append({
                "cluster": int(row["Cluster"]),
                "category": display_value,
                "count": int(row["count"]),
                "percentage": float(row["count"] / total * 100) if total else 0.0,
            })
    return result


def _interpret_profiles(
    profiles: dict[str, Any],
    composition: dict[str, Any],
) -> list[dict[str, Any]]:
    """Produit une lecture descriptive fondée sur les écarts aux moyennes globales."""
    overall = profiles["global_means"]
    interpretations: list[dict[str, Any]] = []
    channel_names = {
        "Hôtellerie-restauration": "Hôtellerie-restauration",
        "Commerce de détail": "commerce de détail",
    }

    for row in profiles["means"]:
        cluster = int(row["cluster"])
        relative = {
            column: float(row[column] / overall[column] * 100) if overall[column] else 0.0
            for column in SPENDING_COLUMNS
        }
        ordered_relative = sorted(SPENDING_COLUMNS, key=lambda column: relative[column], reverse=True)
        above = [column for column in ordered_relative if relative[column] >= 120]
        below = [column for column in sorted(SPENDING_COLUMNS, key=lambda column: relative[column]) if relative[column] <= 80]
        top_spending = sorted(SPENDING_COLUMNS, key=lambda column: row[column], reverse=True)[:3]

        deviations = sorted(
            SPENDING_COLUMNS,
            key=lambda column: abs(relative[column] - 100),
            reverse=True,
        )
        strongest = [column for column in deviations if abs(relative[column] - 100) >= 15][:2]
        if strongest:
            first = strongest[0]
            direction = "au-dessus" if relative[first] > 100 else "en dessous"
            profile_name = f"Orientation {direction} · {SPENDING_LABELS.get(first, first)}"
        else:
            profile_name = "Profil proche de la moyenne globale"

        size = next((item for item in profiles["sizes"] if item["cluster"] == cluster), None)
        channel_rows = [item for item in composition.get("channel", []) if item["cluster"] == cluster]
        region_rows = [item for item in composition.get("region", []) if item["cluster"] == cluster]
        dominant_channel = max(channel_rows, key=lambda item: item["percentage"], default=None)
        dominant_region = max(region_rows, key=lambda item: item["percentage"], default=None)

        count = int(size["count"]) if size else 0
        share = float(size["percentage"]) if size else 0.0
        if strongest:
            distinctions = [
                f"{SPENDING_LABELS.get(column, column)} {relative[column] - 100:+.1f} %"
                for column in strongest
            ]
            summary = (
                f"Ce groupe représente {share:.1f} % de l’échantillon. "
                f"Ses écarts les plus marqués à la moyenne globale concernent "
                f"{' et '.join(distinctions)}. Ces écarts décrivent des moyennes de groupe, "
                f"pas chaque client individuellement."
            )
        else:
            summary = (
                f"Ce groupe représente {share:.1f} % de l’échantillon et présente "
                "des moyennes de dépenses globalement proches de celles de l’ensemble des clients."
            )

        channel_summary = ""
        region_summary = ""
        if dominant_channel:
            channel_label = channel_names.get(dominant_channel["category"], dominant_channel["category"])
            channel_summary = (
                f"Canal principal : {channel_label} ({dominant_channel['percentage']:.1f} %)."
            )
        if dominant_region:
            region_summary = (
                f"Région la plus représentée : {dominant_region['category']} "
                f"({dominant_region['percentage']:.1f} %)."
            )

        interpretations.append({
            "cluster": cluster,
            "profile_name": profile_name,
            "summary": summary,
            "count": count,
            "percentage": share,
            "leading_categories": top_spending,
            "above_average": above,
            "below_average": below,
            "relative_to_global": relative,
            "top_spending": [
                {"variable": column, "mean": float(row[column]), "relative_percent": relative[column]}
                for column in top_spending
            ],
            "channel_summary": channel_summary,
            "region_summary": region_summary,
        })
    return interpretations
def _pca_projection(values: np.ndarray, labels: np.ndarray, original_values: np.ndarray | None = None) -> dict[str, Any]:
    """Projette les six variables en deux dimensions et calcule les centres projetés."""
    if values.shape[0] < 2:
        raise ValueError("Au moins deux clients sont nécessaires pour calculer l'ACP.")

    # Le modèle ACP est ajusté sur les six variables de l'espace demandé.
    # Les composantes supplémentaires servent uniquement au diagramme des éboulis.
    n_components = min(values.shape[1], values.shape[0], 6)
    pca = PCA(n_components=n_components)
    coordinates = pca.fit_transform(values)
    points = []
    hover_values = original_values if original_values is not None else values
    for index in range(len(values)):
        point = {
            "customer": int(index + 1),
            "pc1": float(coordinates[index, 0]),
            "pc2": float(coordinates[index, 1]),
            "cluster": int(labels[index]),
        }
        point["spending"] = {
            column: float(hover_values[index, col_index])
            for col_index, column in enumerate(SPENDING_COLUMNS)
        }
        points.append(point)

    centers = []
    for cluster in sorted(np.unique(labels).tolist()):
        center = values[labels == cluster].mean(axis=0, keepdims=True)
        projected_center = pca.transform(center)[0]
        centers.append({
            "cluster": int(cluster),
            "pc1": float(projected_center[0]),
            "pc2": float(projected_center[1]),
        })

    explained_all = [float(value * 100) for value in pca.explained_variance_ratio_]
    first_two = explained_all[:2]
    return {
        "points": points,
        "centroids": centers,
        "explained_variance": first_two,
        "explained_variance_all": explained_all,
        "total_explained_variance": float(sum(first_two)),
        "axis_titles": [
            f"Composante principale 1 ({first_two[0]:.1f} %)",
            f"Composante principale 2 ({first_two[1]:.1f} %)",
        ],
    }


def _cluster_distributions(original: pd.DataFrame, labels: np.ndarray) -> dict[str, dict[str, list[float]]]:
    """Valeurs originales par variable et par cluster pour les boxplots interactifs."""
    result: dict[str, dict[str, list[float]]] = {}
    label_array = np.asarray(labels, dtype=int)
    for cluster in sorted(np.unique(label_array).tolist()):
        mask = label_array == cluster
        result[str(int(cluster))] = {
            column: [float(value) for value in original.loc[mask, column].to_numpy(dtype=float)]
            for column in SPENDING_COLUMNS
        }
    return result


def run_experiment(
    df: pd.DataFrame,
    algorithm: str = "kmeans",
    k: int = 2,
    preprocessing: str = PREPROCESSING_METHOD,
    model_registry: dict[str, Any] | None = None,
    include_pca: bool = True,
    calculate_stability: bool = False,
) -> dict[str, Any]:
    if algorithm not in ALGORITHMS:
        raise ValueError("Algorithme invalide.")
    if not isinstance(k, int) or not 2 <= k <= 6:
        raise ValueError("K doit être un entier compris entre 2 et 6.")
    if preprocessing != PREPROCESSING_METHOD:
        raise ValueError("Le prétraitement est fixé à log1p + StandardScaler.")

    original = _spending_frame(df)
    values, preprocessor = fit_preprocessor(original.to_numpy(), PREPROCESSING_METHOD)
    # L'arbre de Ward est une visualisation autonome : il doit rester disponible
    # dans l'analyse interactive même lorsque l'expérience principale utilise
    # K-means ou GMM. Pour HCA, le même arbre sert aussi à produire les labels.
    linkage_matrix = None
    gmm_candidates: list[dict[str, Any]] = []
    if algorithm == "agglomerative":
        model, linkage_matrix = _fit_agglomerative_tree(values)
        labels = _hca_labels_from_tree(linkage_matrix, k)
    elif algorithm == "gmm":
        model, labels, gmm_candidates = _fit_gmm_optimized(values, k)
    else:
        model, labels = _fit_labels(values, algorithm, k)

    # Le dendrogramme est calculé uniquement pour les expériences qui renvoient
    # les visualisations. Les comparaisons systématiques (include_pca=False)
    # ne paient donc pas ce calcul supplémentaire.
    if include_pca and linkage_matrix is None:
        _, linkage_matrix = _fit_agglomerative_tree(values)

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(values):
        raise ValueError("Le coefficient de silhouette ne peut pas être calculé : il faut entre 2 et n-1 groupes non vides.")
    if len(unique_labels) != k:
        raise ValueError(f"Le modèle a produit {len(unique_labels)} groupes effectifs au lieu de K={k}.")

    score = float(silhouette_score(values, labels, metric="euclidean"))
    profiles = _cluster_profiles(df, labels)
    composition = _categorical_composition(df, labels)
    interpretations = _interpret_profiles(profiles, composition)
    distributions = _cluster_distributions(original, labels)
    minimum_cluster_share = min(item["percentage"] for item in profiles["sizes"])
    stability = (
        _stability_for_model(values, algorithm, k, labels, model)
        if calculate_stability else None
    )

    model_id = uuid.uuid4().hex
    gmm_parameters = ({
        "covariance_type": model.covariance_type,
        "reg_covar": float(model.reg_covar),
        "n_init": int(model.n_init),
        "max_iter": int(model.max_iter),
        "converged": bool(model.converged_),
        "iterations": int(model.n_iter_),
        "random_state": 42,
    } if algorithm == "gmm" else None)

    if model_registry is not None:
        cluster_centers = None
        if algorithm == "agglomerative":
            cluster_centers = {
                int(cluster): values[labels == cluster].mean(axis=0)
                for cluster in np.unique(labels)
            }
        model_registry[model_id] = {
            "model": model,
            "preprocessor": preprocessor,
            "algorithm": algorithm,
            "k": k,
            "labels": np.asarray(labels, dtype=int),
            "cluster_centers": cluster_centers,
            "profiles": profiles,
            "preprocessing": PREPROCESSING_METHOD,
            "gmm_parameters": gmm_parameters,
        }
        # Évite une croissance indéfinie du registre lorsque l'utilisateur
        # lance de nombreuses expériences au cours d'une même session.
        while len(model_registry) > 30:
            model_registry.pop(next(iter(model_registry)))

    result = {
        "model_id": model_id,
        "algorithm": algorithm,
        "algorithm_label": _algorithm_label(algorithm),
        "k": k,
        "preprocessing": preprocessing,
        "silhouette_score": score,
        "minimum_cluster_percentage": float(minimum_cluster_share),
        "stability": stability,
        "gmm_metrics": (
            {"aic": float(model.aic(values)), "bic": float(model.bic(values))}
            if algorithm == "gmm" else None
        ),
        "gmm_parameters": gmm_parameters,
        "gmm_candidates": gmm_candidates if algorithm == "gmm" else None,
        "profiles": profiles,
        "interpretations": interpretations,
        "composition": composition,
        "cluster_distributions": distributions,
        "scientific_note": "Le modèle est entraîné sur les six variables de dépenses après prétraitement. Channel et Region servent uniquement à décrire les groupes après l'entraînement. La silhouette est calculée dans les six dimensions prétraitées ; l'ACP est une projection visuelle.",
    }

    if include_pca:
        result["pca"] = _pca_projection(values, labels, original.to_numpy())
        result["pca_original"] = _pca_projection(original.to_numpy(), labels, original.to_numpy())
        # La coupure Ward utilise le même K que l'expérience, mais ses groupes
        # restent ceux de Ward et ne sont pas présentés comme ceux de K-means/GMM.
        result["hca_dendrogram"] = _hca_dendrogram_data(linkage_matrix, k)
        if algorithm == "gmm":
            result["gmm_ellipses"] = _gmm_pca_ellipses(model, values, confidence=0.95)
            result["gmm_membership"] = _gmm_membership_data(model, values, labels)
    return result


def compare_experiments(
    df: pd.DataFrame,
    algorithms: list[str] | None = None,
    preprocessing: str = PREPROCESSING_METHOD,
) -> dict[str, Any]:
    """Compare K=2..6 ; silhouette principale, stabilité et taille des groupes en contrôles."""
    if algorithms is None:
        algorithms = ALGORITHMS.copy()
    algorithms = list(dict.fromkeys(algorithms))
    if not algorithms or any(algorithm not in ALGORITHMS for algorithm in algorithms):
        raise ValueError("Sélectionnez au moins un algorithme valide.")
    if preprocessing != PREPROCESSING_METHOD:
        raise ValueError("Le prétraitement est fixé à log1p + StandardScaler.")

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for algorithm in algorithms:
        for k in range(2, 7):
            try:
                result = run_experiment(
                    df, algorithm, k, PREPROCESSING_METHOD,
                    include_pca=False, calculate_stability=True,
                )
                gmm_params = result.get("gmm_parameters")
                stability = result.get("stability")
                rows.append({
                    "algorithm": algorithm,
                    "algorithm_label": result["algorithm_label"],
                    "k": k,
                    "preprocessing": PREPROCESSING_METHOD,
                    "silhouette_score": result["silhouette_score"],
                    "minimum_cluster_percentage": result["minimum_cluster_percentage"],
                    "stability_score": stability["score"] if stability else None,
                    "stability_method": stability["method"] if stability else None,
                    "aic": result["gmm_metrics"]["aic"] if result["gmm_metrics"] else None,
                    "bic": result["gmm_metrics"]["bic"] if result["gmm_metrics"] else None,
                    "covariance_type": gmm_params["covariance_type"] if gmm_params else None,
                    "reg_covar": gmm_params["reg_covar"] if gmm_params else None,
                    "gmm_converged": gmm_params["converged"] if gmm_params else None,
                    "gmm_iterations": gmm_params["iterations"] if gmm_params else None,
                    "cluster_sizes": result["profiles"]["sizes"],
                    "cluster_size_text": " / ".join(str(item["count"]) for item in result["profiles"]["sizes"]),
                })
            except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                errors.append({"algorithm": algorithm, "k": k, "preprocessing": PREPROCESSING_METHOD, "error": str(exc)})

    eligible = [row for row in rows if row["minimum_cluster_percentage"] >= 5.0]
    selection_pool = eligible or rows
    best_by_silhouette = max(selection_pool, key=lambda row: row["silhouette_score"]) if selection_pool else None
    gmm_rows = [row for row in rows if row["algorithm"] == "gmm" and row["bic"] is not None]
    best_gmm_bic = min(gmm_rows, key=lambda row: row["bic"]) if gmm_rows else None
    best_gmm_silhouette = max(gmm_rows, key=lambda row: row["silhouette_score"]) if gmm_rows else None

    if best_by_silhouette:
        best_by_silhouette_reason = (
            f"{best_by_silhouette['algorithm_label']} avec K={best_by_silhouette['k']} présente la meilleure silhouette "
            f"parmi les partitions testées ({best_by_silhouette['silhouette_score']:.4f}). "
            f"Le plus petit groupe représente {best_by_silhouette['minimum_cluster_percentage']:.1f} % des clients. "
            f"La stabilité par initialisations vaut {best_by_silhouette['stability_score']:.3f} "
            "(indicateur complémentaire, non utilisé à la place de la silhouette)."
        )
    else:
        best_by_silhouette_reason = "Aucune configuration n'a pu être évaluée."

    return {
        "rows": rows,
        "errors": errors,
        "best": best_by_silhouette,
        "best_reason": best_by_silhouette_reason,
        "best_gmm_bic": best_gmm_bic,
        "best_gmm_silhouette": best_gmm_silhouette,
        "methods_tested": [PREPROCESSING_METHOD],
        "interpretation_note": (
            "La silhouette reste le critère principal de séparation. Les partitions dont le plus petit groupe "
            "représente moins de 5 % sont signalées comme très déséquilibrées et ne sont pas privilégiées pour "
            "le choix global. La stabilité est estimée séparément par accord ARI entre initialisations sur les "
            "mêmes observations ; elle ne mesure pas la robustesse à un nouvel échantillon. Pour GMM, le BIC "
            "sert à choisir une configuration probabiliste à K fixé et à comparer les K GMM entre eux, jamais "
            "à classer directement GMM face à K-means ou Ward."
        ),
    }

def create_kmeans_animation(
    df: pd.DataFrame,
    k: int = 3,
    preprocessing: str = PREPROCESSING_METHOD,
    max_iter: int = 20,
    tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Enregistre les véritables itérations de Lloyd dans les six dimensions prétraitées."""
    if not 2 <= int(k) <= 6:
        raise ValueError("K doit être compris entre 2 et 6.")
    original = _spending_frame(df)
    values, _state = fit_preprocessor(original.to_numpy(), preprocessing)
    n_samples = len(values)
    if k >= n_samples:
        raise ValueError("K doit être inférieur au nombre de clients.")
    rng = np.random.RandomState(42)
    initial_indices = rng.choice(n_samples, size=k, replace=False)
    centers = values[initial_indices].copy()
    pca = PCA(n_components=2).fit(values)

    def assign(data: np.ndarray, current_centers: np.ndarray) -> np.ndarray:
        distances = ((data[:, None, :] - current_centers[None, :, :]) ** 2).sum(axis=2)
        return distances.argmin(axis=1)

    frames: list[dict[str, Any]] = []
    initial_labels = assign(values, centers)
    frames.append(_animation_frame(0, "Centres initiaux et première affectation", values, initial_labels, centers, pca, 0.0, False))
    converged = False
    iterations_done = 0
    for iteration in range(1, max_iter + 1):
        labels = assign(values, centers)
        new_centers = centers.copy()
        for cluster in range(k):
            members = values[labels == cluster]
            if len(members):
                new_centers[cluster] = members.mean(axis=0)
        movement = float(np.linalg.norm(new_centers - centers))
        centers = new_centers
        converged = movement <= tolerance
        frames.append(_animation_frame(iteration, f"Itération {iteration} : affectation puis recalcul des centres", values, labels, centers, pca, movement, converged))
        iterations_done = iteration
        if converged:
            break
    return {
        "k": int(k),
        "preprocessing": preprocessing,
        "frames": frames,
        "iterations": iterations_done,
        "converged": converged,
        "initial_customer_indices": [int(i + 1) for i in initial_indices],
        "note": "Version pédagogique de l'algorithme de Lloyd. Les affectations et les centres sont calculés dans les six dimensions prétraitées ; seule leur représentation est projetée en deux dimensions par ACP. L'initialisation peut différer de celle de K-means de scikit-learn.",
    }


def _animation_frame(
    iteration: int,
    title: str,
    values: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    pca: PCA,
    movement: float,
    converged: bool,
) -> dict[str, Any]:
    points_2d = pca.transform(values)
    centers_2d = pca.transform(centers)
    return {
        "iteration": int(iteration),
        "title": title,
        "points": [
            {"customer": int(i + 1), "pc1": float(points_2d[i, 0]), "pc2": float(points_2d[i, 1]), "cluster": int(labels[i])}
            for i in range(len(values))
        ],
        "centroids": [
            {"cluster": int(i), "pc1": float(centers_2d[i, 0]), "pc2": float(centers_2d[i, 1])}
            for i in range(len(centers))
        ],
        "centroid_movement": float(movement),
        "converged": bool(converged),
    }


def validate_new_customer(payload: Any) -> np.ndarray:
    if not isinstance(payload, dict):
        raise ValueError("Les données du nouveau client doivent être un objet JSON.")
    noms_francais = {
        "Fresh": "produits frais",
        "Milk": "lait",
        "Grocery": "épicerie",
        "Frozen": "produits surgelés",
        "Detergents_Paper": "détergents et papier",
        "Delicassen": "produits délicats",
    }
    missing = [column for column in SPENDING_COLUMNS if column not in payload or payload[column] in (None, "")]
    if missing:
        raise ValueError("Champs obligatoires manquants : " + ", ".join(noms_francais[column] for column in missing))
    values = []
    for column in SPENDING_COLUMNS:
        try:
            values.append(float(payload[column]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"La dépense « {noms_francais[column]} » doit être numérique.") from exc
    array = _validate_spending_array(values, allow_single=True)
    return array


def assign_new_customer(payload: Any, model_id: str, model_registry: dict[str, Any]) -> dict[str, Any]:
    values = validate_new_customer(payload)
    if model_id not in model_registry:
        raise ValueError("Modèle introuvable ou expiré. Exécutez d'abord une expérience.")
    state = model_registry[model_id]
    processed = state["preprocessor"].transform(values)
    algorithm = state["algorithm"]
    if algorithm == "kmeans":
        cluster = int(state["model"].predict(processed)[0])
        method_note = "Affectation effectuée avec la fonction native de prédiction de K-means."
        probabilities = None
    elif algorithm == "agglomerative":
        centers = state["cluster_centers"]
        distances = {key: float(np.linalg.norm(processed[0] - center)) for key, center in centers.items()}
        cluster = int(min(distances, key=distances.get))
        method_note = "Approximation : le regroupement hiérarchique ne possède pas de fonction de prédiction native ; le nouveau client est affecté au centre moyen le plus proche dans l'espace prétraité."
        probabilities = None
    elif algorithm == "gmm":
        probabilities_array = state["model"].predict_proba(processed)[0]
        cluster = int(np.argmax(probabilities_array))
        probabilities = [
            {"cluster": int(index), "probability": float(probability)}
            for index, probability in enumerate(probabilities_array)
        ]
        method_note = "Affectation effectuée avec la fonction de prédiction du mélange gaussien. Les probabilités indiquent le degré d'appartenance estimé à chaque composante ; il ne s'agit pas de probabilités issues d'un apprentissage supervisé."
    else:
        raise ValueError("Type de modèle non pris en charge.")
    mean_profile = next(row for row in state["profiles"]["means"] if row["cluster"] == cluster)
    return {
        "cluster": cluster,
        "spending": {column: float(values[0, index]) for index, column in enumerate(SPENDING_COLUMNS)},
        "cluster_mean_profile": mean_profile,
        "cluster_probabilities": probabilities,
        "method_note": method_note,
        "interpretation": "Comparez les dépenses saisies à la moyenne et à la médiane du groupe. Cette affectation relève du regroupement non supervisé et non d'une classification supervisée.",
        "algorithm": state["algorithm"],
        "k": state["k"],
        "preprocessing": state["preprocessing"],
    }


def get_eda_data(df: pd.DataFrame) -> dict[str, Any]:
    diagnostics = validate_dataset_frame(df)
    spend = df[SPENDING_COLUMNS].apply(pd.to_numeric, errors="coerce")
    spend_finite = spend.replace([np.inf, -np.inf], np.nan)
    stats = _statistics(spend_finite)
    histograms = {}
    boxplots = {}
    for column in SPENDING_COLUMNS:
        series = spend_finite[column].dropna().astype(float)
        histograms[column] = [float(v) for v in series.tolist()]
        boxplots[column] = [float(v) for v in series.tolist()]
    correlations = spend_finite.corr(method="pearson")
    correlation_values = [
        [float(value) if pd.notna(value) and np.isfinite(value) else None for value in row]
        for row in correlations.to_numpy()
    ]
    return {
        "diagnostics": diagnostics,
        "statistics": stats,
        "histograms": histograms,
        "boxplots": boxplots,
        "correlation": {
            "labels": SPENDING_COLUMNS,
            "values": correlation_values,
        },
        "channel_counts": {str(k): int(v) for k, v in df["Channel"].value_counts(dropna=False).items()},
        "region_counts": {str(k): int(v) for k, v in df["Region"].value_counts(dropna=False).items()},
    }
