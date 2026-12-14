# Segmentation des clients — Wholesale Customers (UCI)

Projet universitaire de clustering non supervisé. L'application Flask permet d'explorer les 440 clients du jeu UCI Wholesale Customers, de comparer K-means, le clustering hiérarchique de Ward et Gaussian Mixture Model (GMM), puis d'interpréter les groupes à partir des dépenses d'origine.

Le code d'entraînement utilise uniquement six variables : `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper` et `Delicassen`. `Channel` et `Region` sont conservées pour décrire les groupes après l'entraînement ; elles ne participent ni au prétraitement, ni au calcul des distances, ni au clustering, ni à l'ACP.

## Démarrage sous Windows

1. Extraire l'archive ZIP dans un dossier classique.
2. Installer Python 3.10 ou plus récent.
3. Double-cliquer sur `start_app.bat`.

Le script crée `.venv`, purge le cache pip, installe sans cache uniquement les dépendances nécessaires à l'application (`requirements.txt`), vérifie le CSV et démarre Flask. Matplotlib et pytest ne sont pas installés au démarrage : ils sont facultatifs et réservés aux scripts d'analyse et aux tests (`requirements-analysis.txt`). Garder la fenêtre de commande ouverte pendant l'utilisation ; `Ctrl+C` arrête le serveur.

Le premier démarrage nécessite Internet pour installer les dépendances Python. Le CSV est inclus dans l'archive : son téléchargement depuis UCI n'est nécessaire que s'il manque. Les graphiques interactifs utilisent une copie locale de Plotly.js ; aucun CDN ni police distante n'est requis pour afficher l'application.

### Démarrage manuel

Depuis PowerShell, dans le dossier du projet :

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --no-cache-dir -r requirements.txt
python app.py
```

Le serveur utilise le port 5000 lorsqu'il est libre et choisit automatiquement un autre port local si nécessaire.

## Données utilisées

Le fichier fourni est `data/Wholesale customers data.csv` (440 observations, 8 colonnes). Le code contrôle les colonnes obligatoires, les types, les valeurs manquantes, négatives et non finies, les doublons exacts et les valeurs atypiques via l'écart interquartile. Les observations atypiques sont signalées, jamais supprimées automatiquement.

Le jeu de données exprime des montants annuels dans ses unités d'origine ; aucune devise n'est présumée.

## Pipeline fixe de prétraitement

Toutes les méthodes utilisent le même pipeline :

`Dépenses originales → log1p → StandardScaler → données standardisées`

- `log1p(x) = log(1 + x)` réduit l'asymétrie des distributions.
- `StandardScaler` centre les six variables et les met à une échelle comparable.
- Les statistiques avant/après sont calculées sur les matrices réelles ; les statistiques après désignent bien les valeurs standardisées, et non les seules valeurs logarithmiques.
- Les moyennes, médianes et profils de clusters sont toujours calculés sur les six dépenses originales.

L'interface propose un choix de variable, de type de graphique (histogramme ou boîte à moustaches) et d'état des données (avant ou après). Les graphiques et les statistiques se mettent à jour sans recalculer les modèles de clustering.

## Fonctionnalités de l'application

### Étape 01 — Exploration

- Dimensions, types, contrôles de qualité et statistiques descriptives.
- Histogrammes et boîtes à moustaches des six dépenses.
- Matrice de corrélation de Pearson.

### Étape 02 — Prétraitement

- Présentation du pipeline `log1p → StandardScaler`.
- Sélecteurs fonctionnels : variable, histogramme/boxplot et données originales/standardisées.
- Tableau avant/après : nombre d'observations, moyenne, médiane, écart-type, minimum et maximum.

### Étape 03 — Expériences

L'utilisateur sélectionne d'abord l'algorithme et K (2 à 6), puis le graphique à consulter. Les visualisations communes aux trois algorithmes sont :

- Projection ACP 2D des 440 clients, colorés selon les étiquettes du modèle courant.
- Répartition des clients (effectifs et pourcentages).
- Moyennes réelles des six dépenses.
- Heatmap des profils relatifs à la moyenne globale.
- Boxplots par cluster avec sélection d'une dépense.
- Composition `Channel` et `Region` après le clustering.

Le changement de graphique réutilise les résultats du modèle sélectionné ; il ne relance pas l'entraînement. Les étiquettes ne sont pas partagées entre méthodes : les numéros de clusters sont propres à chaque partition.

**Spécificités HCA/Ward :** l'arbre hiérarchique est calculé sur les 440 observations et les six variables prétraitées. Le dendrogramme peut être tronqué pour la lisibilité, mais les 439 hauteurs de fusion et la coupe au K sélectionné proviennent de l'arbre complet.

**Spécificités GMM :** 12 configurations sont testées pour chaque K : quatre types de covariance (`full`, `tied`, `diag`, `spherical`) et trois régularisations (`1e-6`, `1e-4`, `1e-3`). Les paramètres utilisent `n_init=10`, `max_iter=500`, `tol=1e-4`, `init_params='kmeans'` et `random_state=42`. La configuration retenue pour un K privilégie le BIC parmi les solutions convergées avec K composantes effectivement occupées. L'interface affiche le BIC, les probabilités postérieures et les clients à appartenance incertaine (probabilité maximale inférieure à 60 %). Les ellipses à 95 % sont dérivées des covariances estimées, puis projetées dans le plan ACP ; ce ne sont pas des formes décoratives.

**Spécificités K-means :** initialisation `k-means++`, `n_init=30`, `max_iter=500` et `random_state=42`. Les centres des groupes sont projetés dans l'ACP.

### Étape 04 — Résultats et interprétation

Les résultats incluent les effectifs et proportions, les moyennes et médianes réelles, les écarts à la moyenne globale, les profils descriptifs, ainsi que la composition de `Channel` et `Region`. Les noms de profils sont produits à partir des valeurs observées ; ils ne sont pas des catégories UCI préexistantes.

### Comparaison des modèles

La comparaison évalue K=2 à 6 pour les algorithmes sélectionnés. La silhouette est l'indicateur principal, calculé dans les six dimensions prétraitées. Le tableau affiche aussi la taille du plus petit groupe et une mesure de reproductibilité (ARI entre initialisations pour K-means/GMM ; Ward est déterministe sur les mêmes données). Les partitions dont le groupe le plus petit représente moins de 5 % des observations ne sont pas privilégiées pour la sélection globale.

Le BIC sert à comparer des configurations GMM ajustées sur les mêmes données et à choisir entre les K GMM testés. Il ne sert pas à classer directement GMM face à K-means ou HCA. Aucune métrique Davies–Bouldin, Calinski–Harabasz ou temps d'exécution n'est utilisée comme critère de qualité.

## Résultats de référence du CSV fourni

Avec le pipeline fixe, le meilleur résultat global observé selon la silhouette est K-means K=2 : **0,2903**, avec 252 et 188 clients (42,7 % pour le plus petit groupe). Ce score est modéré et ne décrit pas une séparation parfaite.

Le meilleur GMM selon le BIC parmi les K évalués est K=3, covariance `full`, `reg_covar=1e-6`, BIC **6 267,995** et silhouette **0,2396**. Le meilleur GMM selon la silhouette est K=2, silhouette **0,2656**. Ces deux choix ne répondent pas au même critère.

## Scripts Python et exports PNG

Depuis le dossier racine, après installation de `requirements.txt` :

```powershell
python analysis_scripts/01_exploration.py
python analysis_scripts/02_preprocessing.py
python analysis_scripts/03_model_comparison.py
python analysis_scripts/04_cluster_interpretation.py
```

Les scripts utilisent le CSV UCI du projet, un `random_state` fixé lorsque nécessaire et la palette mauve/noir/blanc. Les PNG sont écrits dans `outputs/figures/` à 220 dpi. Les tableaux CSV sont écrits dans `outputs/`. `analysis_scripts/common.py` centralise le chargement, la palette et le dossier d'export.

Les captures issues de la vérification navigateur sont conservées dans `outputs/screenshots/`.

## Tests et vérifications

Pour les tests et la régénération des figures, installer les dépendances facultatives puis exécuter :

```powershell
python -m pip install --no-cache-dir -r requirements-analysis.txt
```

```powershell
python -m pytest -q
node --check static/js/app.js
```

Les tests couvrent le dataset, le pipeline, les trois algorithmes, les moyennes calculées sur les dépenses originales, les 439 fusions HCA, les probabilités et covariances GMM, les routes Flask, l'affectation d'un nouveau client et les ressources statiques. Le rapport `RAPPORT_AUDIT.md` précise les vérifications exécutées et les limites.

## Structure

```text
customer-clustering/
├── app.py
├── ml.py
├── download_dataset.py
├── start_app.bat
├── requirements.txt
├── README.md
├── RAPPORT_AUDIT.md
├── data/
│   ├── README.md
│   └── Wholesale customers data.csv
├── analysis_scripts/
│   ├── common.py
│   ├── 01_exploration.py
│   ├── 02_preprocessing.py
│   ├── 03_model_comparison.py
│   └── 04_cluster_interpretation.py
├── outputs/
│   ├── figures/
│   ├── screenshots/
│   └── *.csv
├── static/
│   ├── css/style.css
│   ├── favicon.svg
│   └── js/
│       ├── app.js
│       └── vendor/plotly.min.js
├── templates/index.html
└── tests/
    ├── test_ml.py
    └── test_api.py
```

## Référence du jeu de données

Cardoso, M. (2013). *Wholesale customers*. UCI Machine Learning Repository. <https://doi.org/10.24432/C5030X>. Licence : CC BY 4.0.
