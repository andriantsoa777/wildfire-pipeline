# wildfire-pipeline

![tests](https://github.com/andriantsoa777/wildfire-pipeline/actions/workflows/tests.yml/badge.svg)

Ce projet prédit le **risque qu'un feu de forêt démarre** en un lieu des États-Unis à partir
des 60 jours de météo qui précèdent. Il transforme le jeu Kaggle FireCastRL (météo gridMET et
départs de feu) en une table d'apprentissage reproductible : une ligne par séquence, avec des
variables météo connues **avant** le jour de référence, et l'étiquette `ignition`.

C'est la reprise, en suivant les TP de *Processus Data*, du projet de *Fouille de données*
réalisé avec Fadila Zaiba (classification de l'ignition et k-means sur les types de temps).
Le notebook d'origine est gardé dans `notebooks/messy_notebook.ipynb` comme point de départ.

## Données

**Source d'apprentissage : Kaggle FireCastRL**,
[`firecastrl/us-wildfire-dataset`](https://www.kaggle.com/datasets/firecastrl/us-wildfire-dataset),
fichier `Wildfire_Dataset.csv` (1,1 Go, **9 509 925 lignes**, 19 colonnes, 2014 à 2025). Le
fichier est fait de **126 799 blocs de 75 jours consécutifs** pour un même lieu :

- colonnes `latitude`, `longitude`, `datetime` (jour) et `Wildfire` (`Yes`/`No`) ;
- 15 variables météo quotidiennes gridMET (University of Idaho) : `pr` pluie (mm), `rmax`
  et `rmin` humidité relative (%), `sph` humidité spécifique (kg/kg), `srad` rayonnement
  (W/m²), `tmmn` et `tmmx` températures (**kelvins** dans le fichier), `vs` vent (m/s), `bi`
  indice de combustion, `fm100` et `fm1000` humidité du bois mort (%), `erc` énergie libérée
  (sans unité), `etr` et `pet` évapotranspiration (mm), `vpd` déficit de vapeur (kPa) ;
- pour une séquence avec feu, `Wildfire` vaut `Yes` du **jour 60 au jour 74**. Le jour 60
  est le **jour de référence** : le feu y démarre (ou non). Seuls les jours **30 à 59**
  servent à construire les variables, plus la météo du jour 60 lui-même ;
- `32767` est le code « valeur manquante » de gridMET (entier 16 bits) : 25 725 jours par
  variable, soit 343 séquences incomplètes.

Le fichier complet n'est **pas** dans Git (trop gros). Il se télécharge sans compte Kaggle,
avec `kagglehub`, par la commande du pipeline (TP2) ; il est rangé dans
`~/.cache/kagglehub/`.

**Copies figées, versionnées dans `data/frozen/`** :

- `wildfire_sample.csv.gz` (4,4 Mo) : **2 000 séquences entières tirées au hasard**
  (graine 42), soit 150 000 lignes. Tout le TP1 et les tests tournent sur cette copie, sans
  réseau ;
- `gridmet_sites.csv` (0,5 Mo) : la météo gridMET de **8 sites surveillés** (Paradise,
  Redding et Santa Rosa en Californie, Bend, Boise, Missoula, Flagstaff, Santa Fe) du
  1er septembre 2025 au 9 décembre 2026, téléchargée le 11 décembre 2026 depuis le
  serveur THREDDS de gridMET, en entiers « compactés » tels que l'API les renvoie.

Ces copies se refont avec `uv run python -m wildfire_pipeline.freeze sample` (il faut le
fichier Kaggle) et `uv run python -m wildfire_pipeline.freeze weather` (réseau).

Avec la copie figée, la table produite contient **1 997 séquences** (3 retirées : répétées ou
avec un jour manquant), dont **565 départs de feu** (28,3 %), du 3 mars 2014 au 27 janvier
2025. Avec le fichier complet : **126 442 séquences**, 26,5 % de départs de feu, du 1er mars
2014 au 29 mars 2025.

**Attention à l'étiquette.** Les jours sans feu ont été tirés par les auteurs du jeu, en
nombre différent chaque année : la part de séquences avec feu passe de 10 % en 2014 à 86 % en
2024. Ce n'est pas la probabilité réelle qu'un feu démarre un jour donné, et c'est pour cela
que les modèles sont comparés sur la **ROC-AUC**, qui ne dépend pas de cette part.

## Installation

Prérequis : Git et Python **3.11 minimum** ; Python 3.12 est recommandé et indiqué dans
`.python-version`. Ouvrir le terminal à la racine du projet, à côté de `pyproject.toml`. Ne
pas utiliser l'environnement conda `base`.

### Récupérer le projet

Sur Etulab, avec une clé SSH déjà associée au compte AMU :

```bash
git clone git@etulab.univ-amu.fr:n22021899/wildfire-pipeline.git
cd wildfire-pipeline
```

Copie publique : `https://github.com/andriantsoa777/wildfire-pipeline`.

### Option A : uv (recommandée)

Si uv n'est pas installé, sur macOS/Linux :

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Sur Windows, dans PowerShell :

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Rouvrir le terminal, revenir dans le projet, puis :

```bash
uv sync --locked
uv run python check_setup.py
```

`uv sync` installe Python si nécessaire et crée `.venv` avec les dépendances de
`pyproject.toml` aux versions exactes de `uv.lock` (groupe de développement inclus).
`check_setup.py` vérifie aussi l'identité Git et l'accès à GitHub (réseau nécessaire).

### Option B : conda

```bash
conda create -n mlops python=3.12 -y
conda activate mlops
python -m pip install --upgrade pip
python -m pip install -e . --group dev
python check_setup.py
```

Garder cet environnement activé et retirer le préfixe `uv run` des commandes. Conda/pip
respecte les bornes de `pyproject.toml`, mais pas les versions exactes de `uv.lock`.

## Configuration

`config.toml` contient tout ce qui n'est pas du code, sans aucun secret :

| Section | Contenu |
| --- | --- |
| `[paths]` | `data_dir = "data"` |
| `[dataset]` | identifiant Kaggle, `sequence_days = 75`, `reference_day = 60` |
| `[model]` | cible `ignition`, début du test `2022-01-01`, début des « données nouvelles » `2024-01-01`, graine `42` |
| `[[sites]]` | nom, latitude et longitude des 8 sites surveillés |

```bash
uv run python -c "from wildfire_pipeline.config import load_config; print(load_config())"
```

`DATA_DIR`, si cette variable d'environnement n'est pas vide, remplace `paths.data_dir`. Les
chemins relatifs, y compris ceux de `DATA_DIR`, sont interprétés par rapport au dossier de
`config.toml`, pas au terminal courant. Le dossier choisi doit contenir `frozen/`.

```bash
DATA_DIR=/chemin/vers/data uv run python -c "from wildfire_pipeline.config import load_config; print(load_config())"
```

Sous PowerShell : `$env:DATA_DIR = 'C:\chemin\vers\data'`, puis la commande Python.
`load_config` refuse un jour de référence en dehors de la séquence (`ValueError`).

## Pipeline complet (TP2)

```text
ingest -> validate -> transform -> validate -> save
```

Deux tables, deux commandes :

```bash
# table d'apprentissage : data/processed/sequences.parquet
uv run python -m wildfire_pipeline.pipeline sequences --source frozen   # 2 000 séquences, sans réseau
uv run python -m wildfire_pipeline.pipeline sequences --source kaggle   # fichier complet (1,1 Go la 1re fois)

# météo quotidienne des 8 sites surveillés : data/processed/sites_daily.parquet
uv run python -m wildfire_pipeline.pipeline weather --source frozen            # copie figée
uv run python -m wildfire_pipeline.pipeline weather --source api --days 10     # API gridMET
```

- `ingest.py` lit la copie figée, télécharge le fichier Kaggle (`kagglehub`) ou interroge
  le serveur THREDDS de gridMET (une requête par variable et par site, `timeout=60`,
  `raise_for_status()`, pause de 0,2 s entre deux requêtes). Le fichier Kaggle est lu par
  morceaux de 20 000 séquences (1,5 million de lignes) pour tenir en mémoire.
- `validate.py` contient quatre schémas pandera : jours bruts Kaggle, table des séquences,
  réponse brute de gridMET, table quotidienne des sites (`strict=True`, `lazy=True`).
- `pipeline.py` enchaîne les étapes, écrit une ligne de log par étape avec un nombre de lignes
  et quitte avec le code 1, **sans rien enregistrer**, si une validation échoue.
- La table des séquences est **reconstruite** à chaque exécution (le fichier Kaggle est
  fixe) ; la table des sites est **fusionnée** avec l'existante : un jour déjà présent est
  remplacé par sa nouvelle valeur, jamais dupliqué. Les deux commandes peuvent donc être
  relancées sans risque.

Journal de la commande sur le fichier complet (24 s) :

```text
INFO ingest: 9509925 daily rows (source=kaggle)
INFO validate: raw daily rows are valid
INFO transform: 126799 sequences built, 126442 kept (357 repeated or with missing weather), 26.5% ignitions, 2014-03-01 -> 2025-03-29
INFO validate: sequences table is valid
INFO save: 126442 rows written to .../data/processed/sequences.parquet
```

## Automatisation (TP3)

Deux workflows GitHub Actions, dans `.github/workflows/` :

| Workflow | Quand | Ce qu'il fait |
| --- | --- | --- |
| `tests.yml` (*tests*) | à chaque `push` sur n'importe quelle branche et à chaque pull request | `uv sync --locked`, puis `ruff check`, `ruff format --check` et `pytest` sur une machine Linux neuve |
| `refresh.yml` (*refresh data*) | chaque jour à **05:17 UTC** (06:17 à Paris en hiver), ou à la main avec *Run workflow* | lance `python -m wildfire_pipeline.pipeline weather --source api --days 10`, puis commite `data/processed/sites_daily.parquet` au nom de `github-actions[bot]` seulement si la table a changé |
| `retrain.yml` (*weekly retraining*) | chaque lundi à **04:43 UTC**, ou à la main | télécharge le fichier Kaggle, reconstruit les séquences, réentraîne toute la grille de classifieurs avec MLflow et affiche leurs métriques dans le résumé de l'exécution (rien n'est commité) |

Où voir les résultats :

- le badge *tests* en haut de ce README (vert = la dernière exécution sur `main` passe) ;
- l'onglet **Actions** du dépôt GitHub : chaque exécution, chaque étape et son journal ;
- l'historique des commits : les commits `Refresh data AAAA-MM-JJ` viennent du workflow
  quotidien ; en cas d'échec (validation, API indisponible), GitHub envoie un e-mail et rien
  n'est enregistré.

Le fichier Kaggle ne change pas : la table d'apprentissage n'a pas besoin d'être rafraîchie
(le TP l'autorise pour un projet de classification). Ce qui change chaque jour, c'est la
**météo des sites surveillés**, sur laquelle l'application calcule le risque du jour : c'est
elle que rafraîchit le workflow planifié. `data/processed/sites_daily.parquet` (110 Ko) est
donc versionné (exception dans `.gitignore`). Après une exécution planifiée, faire `git pull`
avant de travailler (ou `git pull --rebase` si un `push` est refusé).

Les modifications passent par une branche et une pull request : le check *tests* doit être
vert avant la fusion dans `main`.

### Clés d'API

Aucune clé n'est nécessaire : gridMET est public et `kagglehub` télécharge ce jeu Kaggle
public sans compte. Si une source en demandait une (par exemple l'API Kaggle pour un jeu
privé) : la mettre dans `.env` (ignoré par Git, comme `kaggle.json`) sous la forme
`KAGGLE_KEY=...`, lancer avec `uv run --env-file .env python ...`, et sur GitHub la déclarer
dans *Settings > Secrets and variables > Actions*. Le code lit `os.environ` et s'arrête avec un
message clair si la variable manque.

## Application (TP5)

Une application web Streamlit, en français, affiche les trois produits du TP4 et l'état des
données. Elle se lance avec **une seule commande**, depuis la racine du dépôt :

```bash
uv run streamlit run app/streamlit_app.py      # conda : streamlit run app/streamlit_app.py
```

Le navigateur s'ouvre sur <http://localhost:8501> (sinon, ouvrir l'adresse à la main ;
`--server.port 8502` si le port est occupé). Arrêt : `Ctrl+C` dans le terminal.

| Onglet | Contenu |
| --- | --- |
| *Indicateurs* | sites surveillés, site sans pluie depuis le plus longtemps, ERC le plus élevé, plus longue sécheresse, avec la définition de chaque chiffre ; tableau du dernier jour par site ; ERC quotidien par site ; part des séquences avec feu par mois (avec son avertissement) |
| *Risque d'ignition* | fiche du modèle, seuil de décision réglable, risque du jour pour chaque site, un site et un jour avec un formulaire « et si… », prédictions en lot depuis un CSV (téléchargeables) |
| *Types de temps* | profils et noms des 3 types de temps, part de feux par type (calculée après coup), types par mois sur les sites, type d'un site un jour donné |
| *Monitoring* | lignes, âge du dernier jour, jours-sites manquants, dérive, performance du classifieur et parts des types de temps (`reports/monitoring.json`) |

Un bandeau en haut donne la date de la dernière météo disponible ; il devient rouge au-delà de
96 heures. L'onglet du classifieur donne ses dates d'apprentissage et de test, celui du
clustering ses années d'apprentissage (fraîcheur des modèles, demandée pour un projet de
classification ou de clustering).

L'application ne lit que des fichiers versionnés : `data/processed/sites_daily.parquet`
(table quotidienne des sites), `models/*.joblib` et `models/*.json` (modèles et fiches, produits
par `uv run python -m wildfire_pipeline.export_models` depuis le registre MLflow local),
`models/training_reference.parquet` (5 000 séquences d'apprentissage) et
`reports/monitoring.json`. Elle ne calcule rien qui ne soit déjà une fonction de `src/`. Le
thème est dans `.streamlit/config.toml`. Le test `tests/test_app.py` vérifie qu'elle démarre
sans erreur.

Captures (11 décembre 2026) : `reports/app_indicators.png`, `reports/app_risk.png` et
`reports/app_weather_types.png`.

![L'onglet Risque d'ignition](reports/app_risk.png)

## Monitoring (TP6)

```bash
uv run python -m wildfire_pipeline.monitoring           # écrit reports/monitoring.html, model_monitoring.html et .json
uv run python -m wildfire_pipeline.monitoring --check   # idem, code de sortie 1 si un contrôle bloquant échoue
```

**Ce qui est surveillé** (`src/wildfire_pipeline/monitoring.py`) :

| Contrôle | Question | Seuil d'alerte | Bloquant ? |
| --- | --- | --- | --- |
| Fraîcheur | le dernier jour de météo est-il récent ? | plus de **96 heures** depuis la fin du dernier jour (gridMET publie avec 1 à 2 jours de retard, plus 2 jours de marge) | **oui** |
| Complétude | manque-t-il des jours-sites (ou l'ERC) sur les 30 derniers jours ? | plus de **2 %** des 240 jours-sites (plus de 4) | **oui** |
| Qualité des tables du modèle | valeurs manquantes, séquences en double, valeurs refusées par le schéma pandera du TP2, dans `training_reference.parquet` et `new_data.parquet` | une seule | **oui** |
| Performance du classifieur | ROC-AUC sur les données nouvelles (2024-2025, jamais vues) | ROC-AUC < **0,60** | **oui** |
| Clustering sur les données nouvelles | plus petit type de temps ; stabilité quand on le réentraîne sur cette période (ARI) | plus petit type < **5 %** ou ARI < **0,8** | **oui** |
| Dérive de la météo des sites | les 30 derniers jours ressemblent-ils aux mêmes jours un an plus tôt ? | distance de Wasserstein normalisée > 0,1 (`tmmx`, `rmin`, `vs`, `vpd`, `fm100`, `erc`) | non : signalée |
| Dérive des entrées du modèle | les données nouvelles ressemblent-elles à l'apprentissage ? | idem, sur 7 variables du modèle | non : signalée |
| Parts des types de temps | apprentissage, données nouvelles, sites un an plus tôt, sites récents | (aucun seuil) | non |

**Les « données nouvelles ».** Le fichier Kaggle est fixe et il n'existe pas d'étiquette pour la
météo des sites (il faudrait les départs de feu officiels autour de chaque site). Comme le
permet le TP pour un fichier fixe, les séquences **à partir du 1er janvier 2024** (4 855) ont
été mises de côté : elles n'ont servi ni à entraîner ni à choisir le modèle, et jouent le rôle
des jours qui arrivent après le déploiement. Elles sont exportées avec les modèles
(`models/new_data.parquet`).

**Où voir les résultats.** `reports/monitoring.json` (résumé court, commité chaque matin par le
workflow), l'onglet *Monitoring* de l'application, et les pages complètes d'Evidently
`reports/monitoring.html` (météo des sites) et `reports/model_monitoring.html` (entrées du
modèle), non versionnées : localement, ou dans l'artefact `monitoring-report` de chaque
exécution de *refresh data* (conservé 14 jours).

**Ce que veut dire une exécution rouge.** Chaque matin, *refresh data* lance le pipeline puis
`monitoring --check`. Si l'exécution est rouge à l'étape *Monitor the data and the models*, la
ligne `CHECK FAILED` du journal donne la raison : données **périmées** (l'API ne répond plus,
le pipeline échoue, ou le workflow n'a pas tourné), **incomplètes**, tables du modèle
**abîmées**, classifieur ou clustering **sous leur minimum**. Les pages Evidently et le résumé
JSON sont quand même conservés (`if: always()`). Une dérive seule ne rend jamais l'exécution
rouge.

**Qui est prévenu.** GitHub envoie un e-mail au propriétaire du workflow (le compte qui a
modifié en dernier la planification `cron`, ici le propriétaire du dépôt). L'application
affiche aussi un bandeau rouge dès que la météo a plus de 96 heures.

![L'onglet Monitoring de l'application](reports/app_monitoring.png)

## Construire la table d'apprentissage à la main (TP1)

Depuis la racine, avec les fonctions du paquet (macOS/Linux) :

```bash
uv run python - <<'PY'
import pandas as pd
from wildfire_pipeline.config import load_config
from wildfire_pipeline.transform import build_sequences, clean_raw_days, finalize_sequences

config = load_config()
raw = pd.read_csv(config.data_dir / "frozen" / "wildfire_sample.csv.gz")
days = clean_raw_days(raw)
table = finalize_sequences(build_sequences(days, config.sequence_days, config.reference_day))
output = config.data_dir / "processed" / "sequences.parquet"
output.parent.mkdir(parents=True, exist_ok=True)
table.to_parquet(output, index=False)
print(table.shape)  # (1997, 50) avec la copie figée
print(f"Table enregistrée : {output}")
PY
```

Sur Windows ou avec conda, exécuter le même code dans la console Python de l'environnement ou
dans le notebook d'exploration. Le Parquet produit est ignoré par Git.

### Colonnes de sortie (`sequences.parquet`)

| Colonne | Signification | Unité |
| --- | --- | --- |
| `latitude`, `longitude` | lieu de la séquence | degrés |
| `date_ref` | jour de référence (jour 60 de la séquence) | date |
| `ignition` | 1 si un feu démarre le jour de référence, sinon 0 | 0/1 |
| `pr`, `rmax`, …, `vpd` (15) | météo **du jour de référence** | unités gridMET ci-dessus, températures en **°C** |
| `{variable}_mean7d` (14) | moyenne des **7 jours précédents** (jours 53 à 59) | idem |
| `{variable}_mean30d` (14) | moyenne des **30 jours précédents** (jours 30 à 59) | idem |
| `pr_sum7d`, `pr_sum30d` | pluie cumulée sur 7 et 30 jours précédents | mm |
| `dry_days_30d` | jours de pluie < 1 mm parmi les 30 précédents | jours |

46 variables météo au total. La position et la date ne sont **pas** des variables du modèle :
il doit apprendre la météo, pas les lieux ou les années où le jeu contient beaucoup de feux.

Règles de nettoyage (`transform.py`) : les fonctions ne modifient jamais leur entrée ; les
textes numériques deviennent des nombres ; `32767` devient une valeur manquante ; les kelvins
deviennent des °C ; `Yes`/`No` devient 1/0. Chaque bloc doit être un même lieu sur 75 jours
consécutifs, sinon `ValueError`. Une étiquette `Yes` **avant** le jour de référence est
refusée (`ValueError`), car elle signifierait que les blocs sont mal découpés. Une séquence
répétée (même lieu, même jour de référence) n'est gardée qu'une fois ; une séquence avec un
jour manquant est retirée (une pluie inconnue n'est pas un jour sec).

### Colonnes de `sites_daily.parquet`

| Colonne | Signification | Unité |
| --- | --- | --- |
| `site` | nom du site surveillé (`config.toml`) | texte |
| `date` | jour gridMET | date |
| `latitude`, `longitude` | coordonnées demandées à l'API | degrés |
| `pr`, `rmax`, …, `vpd` (15) | mêmes variables que l'apprentissage, décompactées | mêmes unités, températures en °C |

gridMET renvoie des entiers : chaque valeur est décompactée (`valeur × échelle + décalage`,
par exemple `tmmx = 816 × 0,1 + 220 = 301,6 K = 28,5 °C`), `32767` devient une valeur
manquante. Une ligne Kaggle a été comparée à l'API pour le même lieu et le même jour : mêmes
valeurs. `transform.site_features` calcule ensuite, pour chaque site et chaque jour qui a ses
30 jours précédents sans trou, **exactement les 46 variables de l'apprentissage**
(`test_site_features_are_the_features_of_training`).
Les jours où la température minimale dépasse la maximale sont retirés (TP3, exercice A).

## Vérifications

```bash
uv run ruff check
uv run ruff format --check
uv run pytest
```

Les tests ne dépendent d'aucune API distante. Ils couvrent la conversion des kelvins et du code
`32767`, les entrées non modifiées, les nombres en texte, les moyennes et cumuls sur 7 et 30
jours, les blocs mal découpés, la pluie inconnue, les doublons et la configuration, et le
résultat exact sur la copie figée. Le test demandé pour un projet de classification,
`test_no_information_from_after_the_reference_day_enters_the_features`, change toute la météo
**après** le jour de référence (jours 61 à 74) et vérifie que les 46 variables ne bougent pas.

L'expérience demandée a été faite : remplacer `.mean(axis=1)` par `.max(axis=1)` dans
`weather_features` fait échouer `test_weather_features_averages_the_history` (`59.0` obtenu au
lieu de `56.0`). La version livrée utilise bien la moyenne et tous les tests passent.

## Notebooks et organisation

```text
config.toml                          paramètres sans secrets
pyproject.toml / uv.lock             dépendances et versions
src/wildfire_pipeline/config.py      chargement de la configuration
src/wildfire_pipeline/transform.py   nettoyage et variables, sans effets de bord
src/wildfire_pipeline/ingest.py      copie figée, Kaggle ou API gridMET
src/wildfire_pipeline/validate.py    schémas pandera
src/wildfire_pipeline/pipeline.py    commande unique du pipeline
src/wildfire_pipeline/freeze.py      refaire les copies figées
src/wildfire_pipeline/kpis.py        indicateurs de temps sec (TP4, partie A)
src/wildfire_pipeline/features.py    variables, découpage chronologique
src/wildfire_pipeline/train.py       classification et clustering suivis avec MLflow
src/wildfire_pipeline/describe_clusters.py  interprétation des clusters (exercice F)
src/wildfire_pipeline/export_models.py      modèles et fiches hors de MLflow (TP5)
src/wildfire_pipeline/monitoring.py  fraîcheur, complétude, dérive, modèles (TP6)
app/streamlit_app.py                 l'application (TP5)
tests/                               un fichier de tests par module
notebooks/messy_notebook.ipynb       notebook d'origine, archive pédagogique (imports et chemin corrigés)
notebooks/exploration.ipynb          exploration utilisant les fonctions du paquet
data/frozen/                         copies figées versionnées
data/processed/                      résultats régénérables ; seul sites_daily.parquet est versionné (TP3)
.github/workflows/                   tests.yml, refresh.yml et retrain.yml
models/                              modèles exportés, fiches, tables de référence (TP5)
reports/                             captures MLflow, figures des clusters, monitoring.json
```

Lancer `uv run jupyter lab`, ouvrir `notebooks/exploration.ipynb` et choisir le kernel Python
de `.venv`. Ce notebook importe les fonctions et peut être réexécuté dans n'importe quel ordre.

Le notebook historique reste une archive pédagogique ; l'exécuter avec `notebooks/` comme
répertoire courant. Son export `final_final2.csv` est ignoré par Git. Ruff exclut
`notebooks/`, conformément au TP.

## TP1 : observations et réponses

### Étape 1 : erreurs et figures

Le notebook historique reconstitue le script du projet de *Fouille de données*. L'import de
`seaborn` échouait avec `ModuleNotFoundError: No module named 'seaborn'` : la bibliothèque
n'est utilisée par aucune figure, l'import a été retiré sans rien installer. La lecture visait
`/Users/nirinaandriantsoa/.cache/kagglehub/.../Wildfire_Dataset.csv` : ce chemin absolu
n'existe que sur mon ordinateur, après un téléchargement Kaggle fait à la main. Il a été
remplacé par `../data/frozen/wildfire_sample.csv.gz` (même format, 2 000 séquences).

Le nuage de points `tmmx` / `erc` montre une relation **croissante** (corrélation 0,57) :
l'énergie libérable par le combustible augmente avec la chaleur, avec une forte dispersion (la
sécheresse du combustible dépend aussi de la pluie des semaines précédentes). Les départs de
feu sont plus fréquents par temps chaud : 14 % des séquences sous 0 °C, 20 % entre 0 et 10 °C,
27 % entre 10 et 20 °C, 31 % au-delà de 20 °C. Ce ne sont que des proportions de l'échantillon
(voir *Données*) : elles ne prouvent pas une causalité.

La cellule « ne pas relancer cette cellule 2 fois !! » soustrait 273,15 aux colonnes de
température. Relancée, elle les soustrait une seconde fois : la moyenne de `tmmx` passe de
**21,43 °C à −251,72 °C**. Le nuage de points glisse tout entier vers la gauche, et la cellule
« situations chaudes » (`tmmx > 30`) passe de **410 séquences (30,7 % de feux) à 0**. Ce
n'est pas une nouvelle information : c'est une variable globale modifiée deux fois. Dans le
paquet, `clean_raw_days` part d'une copie et crée la table nettoyée une seule fois.

### Question 1 : obstacles à la réutilisation dans six mois

1. `import seaborn` non déclaré et inutile : le notebook s'arrête dès la première cellule.
2. Chemin absolu vers mon dossier personnel et mon cache Kaggle.
3. Le fichier complet (1,1 Go) est lu en entier en mémoire, sans copie plus petite pour
   travailler ou tester.
4. Ordre d'exécution imposé (« il faut lancer les cellules dans l'ordre sinon ça marche
   pas ») et état global caché.
5. Conversion des kelvins en place, non idempotente : une relance change les unités.
6. Constantes en dur et dispersées (75, 60, 30 000, `30` °C) sans configuration.
7. Découpage par `reshape(-1, 75, 15)` jamais vérifié : un bloc décalé d'un jour mélangerait
   deux lieux sans aucune erreur.
8. Aucune vérification que l'étiquette ne commence pas avant le jour de référence, ni
   qu'aucune variable n'utilise les jours d'après (fuite de données).
9. `warnings.filterwarnings('ignore')` masque les avertissements ; noms peu explicites
   (`seq`, `final2`, `taux`), axes sans unités.
10. Aucun test, et un export au nom ambigu (`final_final2.csv`) qui dépend du dossier courant.

### Question 2 : notebook seul et dépendances

Sans `pyproject.toml`, un collègue doit deviner les bibliothèques, leurs versions compatibles
et la version de Python. Avec seulement le notebook, `import seaborn` échouerait chez lui s'il
ne l'a pas installé ; un succès sur ma machine ne rend pas le travail reproductible.

Les dépendances du projet au TP1 sont `pandas` (bornée sous 3, car Evidently au TP6 ne la
supporte pas encore), `pyarrow`, `requests`, `pandera` et `matplotlib`. Le groupe `dev`
contient `pytest`, `ruff` et `jupyterlab` ; `requires-python = ">=3.11"`.
`kagglehub` a été ajouté au TP2 (téléchargement du fichier Kaggle).
`scikit-learn`, `mlflow`, `streamlit` et `evidently` ont été ajoutés au TP4.

### Question 3 : pourquoi `path.parent / data_dir` ?

1. `pathlib` assemble des objets `Path` avec le bon séparateur sous Windows, macOS ou Linux,
   sans concaténation de chaînes fragile.
2. L'ancrage dans le dossier du fichier de configuration rend le chemin indépendant du
   répertoire depuis lequel Python est lancé (terminal, notebook, test, GitHub Actions).

### Question 4 : doublons et règle de choix

Le fichier Kaggle contient **14 séquences en double** (même lieu, même jour de référence,
mêmes valeurs). Le notebook faisait `seq.drop_duplicates()` sur **toutes** les colonnes :
deux lignes qui ne diffèrent que par une valeur corrigée seraient toutes deux gardées, et la
même séquence compterait deux fois, éventuellement dans l'apprentissage et dans le test.
`finalize_sequences` déduplique sur la **clé** (`latitude`, `longitude`, `date_ref`) : une
séquence n'apparaît qu'une fois, quelles que soient les valeurs.

Pour la météo des sites (TP2), gridMET publie chaque jour en trois versions : *early* (le
lendemain), *provisional* (quelques jours plus tard) puis *permanent* (environ deux mois
après). Si le même jour est d'abord reçu avec `pr = 0` (version précoce) puis corrigé à
`pr = 12 mm`, garder « la première ligne venue » garderait la valeur fausse et ferait croire à
un jour sec de plus. La règle du pipeline garde la ligne **la plus récente** pour chaque
`(site, date)`, quel que soit l'ordre des lignes (`test_merge_keeps_the_new_row_for_the_same_site_and_day`).

### Question 5 : pourquoi copier l'entrée ?

`raw.copy()` supprime le problème de l'étape 1 : la double conversion des kelvins. La
fonction ne modifie jamais la table de l'appelant ; pour une même entrée, elle donne toujours
le même résultat, et on peut la rappeler autant de fois qu'on veut
(`test_clean_raw_days_does_not_modify_its_input_and_can_be_run_twice`).

### Exercices et test spécifique au projet

- *Exercices A et B (adaptés)* : `weather_features` calcule les variables d'une fenêtre de
  31 jours ; `build_sequences` découpe le fichier en blocs, vérifie chacun (`check_blocks`) et
  n'utilise que les jours 30 à 60.
- *Exercice C (adapté)* : `test_clean_raw_days_converts_text_numbers` (la pluie `"2.5"` en
  texte devient le nombre 2,5) et `test_finalize_drops_repeated_and_incomplete_sequences`
  (une séquence répétée et une séquence avec un jour à `32767` sont retirées).
- *Exercice D (adapté)* : il n'y a pas d'heures dans ce projet ; l'équivalent est la frontière
  entre passé et futur dans la séquence.
  `test_no_information_from_after_the_reference_day_enters_the_features` et
  `test_label_before_the_reference_day_is_refused` garantissent qu'aucune information
  postérieure au jour de référence n'entre dans les variables.

## TP2 : réponses

### Question 1 : les versions d'une donnée

L'équivalent de la colonne `nature` d'ODRÉ est le **statut de publication de gridMET** :

- *early* : calculé le lendemain à partir d'observations encore incomplètes ;
- *provisional* : recalculé quelques jours plus tard, avec davantage de stations ;
- *permanent* : version définitive, environ deux mois après.

Pour un rapport, la version **permanente** est la plus fiable. Une ligne Kaggle comparée à
l'API pour le même lieu et le même jour donne aujourd'hui exactement les mêmes valeurs (`erc` 54 et 56, `tmmx` 816
compacté, soit 301,6 K).

### Question 2 : valeurs manquantes des derniers jours

gridMET est construit à partir d'observations et de réanalyses qui arrivent avec retard :
le 11 décembre, le dernier jour disponible était le 9 décembre, et un jour récent peut encore
manquer pour une variable. Dans `clean_gridmet`, la ligne
`df[column] = packed.mask(packed == MISSING_CODE) * scale + offset` transforme le code
`32767` en valeur manquante ; ensuite `site_features` ne calcule les variables d'un jour que
si ses 30 jours précédents sont complets. Dans le fichier Kaggle, `finalize_sequences` retire
de même les 343 séquences contenant un jour à `32767`.

### Question 3 : choisir les plages

Les plages de `validate.CLEAN_RANGES` ont été choisies à partir des extrêmes des 9,5 millions
de jours du fichier, avec une marge (par exemple `tmmx` de −50 à 60 °C pour des extrêmes de
−31 et 51 °C ; `pr` de 0 à 600 mm pour un maximum de 528). Trop étroite (par exemple `tmmx`
de 0 à 40 °C), une plage rejetterait de vraies journées de froid ou de canicule et bloquerait
le pipeline pour rien. Trop large (par exemple −1 000 à 1 000), elle laisserait passer les
erreurs que l'on veut attraper : une température restée en kelvins (`300`), une valeur restée
compactée (`816`), ou le code `32767`.

### Question 4 : `strict=True`

Si Kaggle ajoute ou renomme une colonne, ou si l'API change le nom d'une variable, la
validation échoue immédiatement au lieu de laisser une colonne non décrite arriver dans la
table (ou une colonne attendue disparaître). Pour un projet de classification, c'est aussi la
protection contre la fuite : la table finale ne peut contenir que les 46 variables décrites,
la cible et la clé ; une colonne calculée sur les jours d'après le jour de référence, ou
l'étiquette sous un autre nom, est refusée
(`test_a_column_from_after_the_reference_day_is_rejected`).

### Question 5 : Parquet plutôt que CSV

`pd.read_parquet(...).dtypes` donne `date_ref` en `datetime64[ns]`, `ignition` en `int64` et
les variables en `float64`. Relu depuis un CSV, `date_ref` revient en `object` (texte) : il
faut reparser les dates, et une colonne de nombres pourrait revenir en texte. Parquet garde
les types et il est bien plus compact : **13,2 Mo** pour la table complète, contre
**80,6 Mo** en CSV.

### Question 6 : ce que montrent les comptes de lignes

Si `ingest` annonce 9 509 925 lignes mais `transform` ne construit que quelques séquences, ou
retire bien plus que 357 séquences, le découpage en blocs ou la gestion du code `32767` est
cassé, sans même ouvrir les données. De même, `ingest: 0 gridMET rows` avec `--source api`
signale une requête qui ne renvoie rien (site hors de la grille, dates futures), et un nombre
de lignes Kaggle qui n'est pas un multiple de 75 arrête le pipeline (`check_blocks`).

### Exercice B et question 7 : idempotence

`merge_with_existing` concatène l'ancien fichier et les nouvelles lignes, garde la
**dernière** ligne de chaque `(site, date)` (`drop_duplicates(keep="last")`) et trie par site
puis date. Les deux exécutions `weather --source frozen` donnent **3 720 lignes**. L'exécution
`weather --source api --days 10` du 11 décembre 2026 a reçu 72 jours-sites (du 1er au
9 décembre) et la table reste à 3 720 lignes : ces jours étaient déjà là, ils ont été
**remplacés** par leur version la plus récente, pas ajoutés.

On garde la nouvelle ligne parce qu'un même jour est publié d'abord en version *early*, puis
*provisional*, puis *permanent* : la nouvelle valeur est plus corrigée que l'ancienne. La table
des séquences, elle, est reconstruite à chaque fois depuis un fichier fixe : deux exécutions
donnent la même table (`test_sequences_are_rebuilt_not_appended`).

### Exercices C et D

- `test_pipeline_works_in_path_with_spaces_and_accents` : tout le pipeline dans
  `tmp_path / "Mes données 2026"`.
- `tests/test_validate.py` : une table correcte est acceptée ; sont refusés un code `32767`
  resté dans les séquences, une température restée en kelvins, une séquence en double, une
  colonne venant d'après le jour de référence, une étiquette manquante, une valeur gridMET
  non décompactée.
- Exercice D : `test_invalid_frozen_sample_exits_with_code_1_and_saves_nothing` écrit une
  étiquette `Maybe` dans une copie de l'échantillon figé : `main()` quitte avec le code 1 et
  aucun fichier n'est écrit.

### Le schéma qui aurait attrapé un problème du projet d'origine

Dans le projet de *Fouille de données*, deux surprises ont occupé nos premières séances :
(1) le fichier contenait 9,5 millions de lignes au lieu des 126 800 échantillons annoncés,
car chaque échantillon est un bloc de 75 jours ; (2) l'examen des plages a révélé des valeurs
`32767` dans toutes les variables (une pluie de 32 767 mm, une température de 32 767 K). Les
deux sont maintenant vérifiées à chaque exécution : `check_blocks` refuse un fichier dont les
blocs mélangent des lieux ou sautent des jours, `RAW_DAYS_SCHEMA` n'accepte que la plage
physique ou exactement `32767`, et `SEQUENCES_SCHEMA` refuse une table où le code serait resté
après le nettoyage, avant qu'elle soit écrite
(`test_missing_code_left_in_the_sequences_is_rejected`). Une troisième erreur évitée de
justesse à l'époque (une pluie inconnue comptée comme jour sec, car `NaN < 1` vaut `False`)
est couverte par `test_missing_rain_is_not_counted_as_a_dry_day`.

## TP3 : réponses

### Question 1 : pourquoi `uv sync --locked` sur un serveur ?

Sur le serveur, personne ne regarde ce qui s'installe. Sans `--locked`, uv pourrait résoudre
de nouvelles versions : le serveur testerait d'autres paquets que ceux de mon ordinateur, et un
test vert ne prouverait plus rien sur le code livré. Avec `--locked`, un `uv.lock`
désynchronisé de `pyproject.toml` fait échouer l'exécution tout de suite. L'environnement est
le même sur toutes les machines, aujourd'hui comme dans six mois.

### Question 2 : ce que la machine GitHub aurait révélé dans le notebook

1. Le **chemin absolu** `/Users/nirinaandriantsoa/.cache/kagglehub/...` : le fichier n'existe
   pas sur la machine Linux, la lecture échoue immédiatement.
2. **`import seaborn`** non déclaré : la machine n'installe que ce que listent
   `pyproject.toml` et `uv.lock`, d'où `ModuleNotFoundError`.

Plus généralement, le fichier de 1,1 Go téléchargé à la main et l'ordre d'exécution des
cellules n'existent pas sur une machine neuve.

### Question 3 : qu'est-ce qui a protégé `main` ?

Le workflow *tests*, lancé automatiquement par le `push` et par la pull request. Dans la
[PR #1](https://github.com/andriantsoa777/wildfire-pipeline/pull/1), remplacer `.mean(axis=1)` par `.max(axis=1)` dans `weather_features` a
fait échouer `test_weather_features_averages_the_history` (`assert np.float64(59.0) == 56.0 ± 5.6e-05`, 1 test en échec sur 40, [exécution 48986643468](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48986643468)). La PR affichait une
croix rouge : l'erreur est restée sur la branche `try-max` et n'a été fusionnée qu'après le
retour à la moyenne (check vert).

**Exercice A** ([PR #2](https://github.com/andriantsoa777/wildfire-pipeline/pull/2)) : `clean_gridmet` retire désormais les jours où la
température minimale dépasse la maximale (physiquement impossible : erreur d'interpolation ou
de saisie), avec le test `test_clean_gridmet_drops_days_with_minimum_above_maximum`. Un tel
jour devient un jour manquant : la complétude du TP6 le compte, et `site_features` ne
l'utilise pas. Dans le fichier Kaggle, une seule des 126 442 séquences a ce défaut au jour de
référence.

### Question 4 : relancer 10 jours chaque jour

C'est l'**idempotence** construite au TP2 : `merge_with_existing` garde la dernière ligne de
chaque `(site, date)`, donc un jour déjà présent est remplacé, pas dupliqué. On prend 10 jours
plutôt qu'un car (1) gridMET corrige ses jours récents (version *early* puis *provisional*) et
on récupère ces corrections ; (2) le jour le plus récent arrive avec 1 à 2 jours de retard ;
(3) si une exécution échoue ou si le serveur gridMET est en panne un jour, les suivantes
rattrapent le trou automatiquement.

### Question 5 : « No new data. » plutôt qu'un commit vide

Le premier lancement à la main ([exécution 48986918635](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48986918635)) a ajouté le 10 décembre (3 728 lignes) et commité `Refresh data 2026-12-12` ; le second, lancé juste après ([exécution 48987125137](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48987125137)), a affiché `No new data.` sans commit. Un commit par jour sans changement pollue l'historique (on ne voit plus quand les
données ont vraiment changé), alourdit le dépôt, oblige à faire `git pull` pour rien et
provoque des `push` refusés. Un commit n'apparaît que lorsque les données changent.

### Question 6 : pourquoi Git ne convient pas aux grosses données

1. Git garde **toutes les versions** de chaque fichier binaire : le fichier Kaggle (1,1 Go)
   dépasse déjà la limite de GitHub (100 Mo par fichier), et une table modifiée chaque jour
   ferait grossir le dépôt et le temps de `clone` sans fin.
2. Git ne sait ni comparer ni fusionner des binaires, et il n'est pas fait pour des écritures
   fréquentes et concurrentes : conflits et `push` refusés.

On stocke alors les données dans un stockage objet (S3, GCS, MinIO) ou une base, et on ne
versionne dans Git que le code et une référence aux données (DVC, Git LFS, ou une table
versionnée comme Delta Lake ou Iceberg). C'est ce que fait déjà ce projet pour le fichier
Kaggle : seul son identifiant est dans `config.toml`.

### Exercice B : échec de validation la nuit

Sur la branche `break-validation`, la plage de `erc` dans le schéma brut de gridMET a été
réduite à `in_range(0, 20)`. Le workflow *refresh data* lancé sur cette branche a échoué
([exécution](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48987371396)) avec :

```text
INFO ingest: 72 gridMET rows for 8 sites (source=api)
ERROR validation failed, nothing was saved. 45 problem(s), first ones:
   erc in_range(0, 20)          28.0
   erc in_range(0, 20)          22.0
```

Le pipeline a quitté avec le code 1 avant l'écriture et l'étape de commit a été sautée
(*skipped*) : **rien n'a été enregistré ni commité**, la table de `main` est restée intacte. La branche a ensuite été supprimée.

### Exercice C : un secret dans le journal

Un secret `DEMO_API_KEY` de 6 caractères a été créé dans le dépôt. Avec
`print(len(os.environ['DEMO_API_KEY']))`, le journal affiche `6` ; avec
`echo $DEMO_API_KEY`, il affiche `***` ([exécution](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48987655756)) : GitHub masque la valeur des
secrets dans les journaux. L'étape a été testée sur une branche temporaire, puis retirée.

### Question 7 : une clé commitée puis supprimée

Le commit qui contenait la clé reste dans l'historique : n'importe qui peut le consulter
(`git log -p`, la page du commit sur GitHub, les clones et les forks), et des robots
parcourent les dépôts publics en quelques minutes. Supprimer le fichier ne retire que la
version courante. La seule vraie solution est de **révoquer la clé et d'en créer une
nouvelle** chez le fournisseur (pour Kaggle : *Settings > API > Expire token*), puis de la
placer dans `.env` et dans les secrets GitHub. Réécrire l'historique ne suffit pas : la clé a
pu être copiée entre-temps.

## TP4 : trois produits à partir du pipeline

```bash
uv run python -m wildfire_pipeline.train classify        # classifieur « départ de feu »
uv run python -m wildfire_pipeline.train cluster         # types de temps (k-means, mélange gaussien)
uv run python -m wildfire_pipeline.describe_clusters     # exercice F : figures dans reports/
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db # http://127.0.0.1:5000
```

Ces commandes lisent `data/processed/sequences.parquet` construit **à partir du fichier
complet** (`pipeline sequences --source kaggle`). `mlflow.db`, `mlruns/` et `mlartifacts/`
sont ignorés par Git : ce sont des résultats régénérables. Captures de l'interface MLflow dans
`reports/` : `mlflow_ignition_charts.png` (comparaison des runs de classification),
`mlflow_ignition_runs.png` (liste des runs, avec les versions 1 et 2 du modèle enregistré),
`mlflow_registered_classifier.png`, `mlflow_fire_weather_charts.png` (runs de clustering) et
`mlflow_registered_clusters.png`.

![Comparaison des runs de classification dans MLflow](reports/mlflow_ignition_charts.png)

### Partie A : KPIs (`kpis.py`, `tests/test_kpis.py`)

Un projet de classification n'a pas de tableau d'indicateurs à proprement parler, mais
l'application montre la météo du jour des 8 sites : ses chiffres doivent avoir une définition
unique et testée.

| KPI | Définition |
| --- | --- |
| `days_since_rain` | jours secs (pluie < 1 mm) consécutifs jusqu'au dernier jour disponible ; une pluie inconnue arrête le compte |
| `longest_dry_spell` | plus grand nombre de jours secs consécutifs par site ; un jour manquant interrompt la série |
| `fire_weather_summary` | dernier jour de chaque site : température max, humidité min, vent, déficit de vapeur, humidité du bois 100 h, ERC, pluie des 30 derniers jours (inconnue si un jour manque), jours sans pluie |
| `ignition_rate_by_month` | part des séquences avec feu, par mois du jour de référence, avec l'avertissement d'échantillonnage |

Sur la table du 9 décembre 2026 : Bend est sans pluie depuis **9 jours** ; la plus longue
sécheresse depuis le 1er septembre 2025 est celle de **Paradise : 97 jours** (Santa Rosa 96,
Redding 73). Sur la table complète, la part de séquences avec feu varie peu selon le mois
(0,23 à 0,33).

**Question 1 (adaptée).** Mes données sont déjà des **jours** gridMET : je ne regroupe pas
d'heures, donc mon code ne choisit pas de fuseau. Le problème du TP existe pourtant chez moi
sous une autre forme : le jour d'un départ de feu (date de découverte, en heure locale) et le
jour météo gridMET ne coïncident pas toujours. Un feu découvert tard le soir peut avoir démarré
la veille, et la météo « du jour » peut décrire en partie le lendemain. C'est une des raisons
d'utiliser surtout les **jours précédents** (moyennes sur 7 et 30 jours), moins sensibles à un
décalage d'un jour.

**Question 2 (adaptée).** Un jour manquant fausse surtout les **sommes et les comptes** : la
pluie cumulée sur 30 jours serait sous-estimée, `days_since_rain` relierait deux périodes
sèches séparées par un jour inconnu. C'est pourquoi `rain_30d_mm` devient inconnu et une pluie
inconnue arrête le compte (`test_summary_rain_is_unknown_when_a_day_is_missing`,
`test_unknown_rain_ends_the_dry_spell`). Les **moyennes** (température, ERC du dernier jour)
bougent à peine.

**Question 3 (adaptée).** Mon indicateur trompeur est la **part de séquences avec feu**. Ce
n'est pas « la probabilité qu'un feu démarre » : les jours sans feu ont été tirés par les
auteurs du jeu, et cette part passe de 10 % en 2014 à 86 % en 2024 pour cette seule raison.
L'avertissement est écrit **sous le graphique** de l'application, dans la docstring de
`ignition_rate_by_month` et dans `fire_weather_summary`.

**Exercice A (adapté).** Les tests couvrent les cas limites de chaque KPI : un site toujours
humide a une sécheresse de 0 jour ; un jour manquant au milieu d'une période sèche la coupe en
deux (`test_longest_dry_spell_counts_consecutive_days_only`) ; le résumé lit bien le dernier
jour et 30 jours de pluie.

**Exercice B.** Mon KPI : `longest_dry_spell(daily)`, la plus longue série de jours secs par
site, avec le test `test_longest_dry_spell_counts_consecutive_days_only`. Pour un service de
prévention des feux, une longue période sans pluie assèche le bois mort et prépare les grands
feux.

### Partie B : classifieur suivi avec MLflow (`features.py`, `train.py`)

Découpage chronologique (`features.time_split`), jamais aléatoire :

| Partie | Jours de référence | Séquences | Part de feux |
| --- | --- | --- | --- |
| apprentissage | 1er mars 2014 → 1er décembre 2021 | 106 182 | 20,4 % |
| (purge de 30 jours) | décembre 2021 | — | — |
| test (choix du modèle) | 2022-2023 | 14 832 | 50,0 % |
| données nouvelles (TP6) | 2024 → mars 2025 | 4 855 | 85,5 % |

Les 30 derniers jours avant le test sont retirés de l'apprentissage : une séquence de
décembre 2021 utilise des jours qui chevauchent ceux d'une séquence de janvier 2022 au même
endroit (`test_time_split_purges_the_last_30_days_before_the_test`). Le modèle est choisi sur
la **ROC-AUC**, qui ne dépend pas de la part de feux ; la PR-AUC est donnée à côté (hasard =
part de feux du test, 0,50). Les modèles utilisent `class_weight="balanced"`.

**Question 4.** L'équivalent de `mean_mw` du jour serait **l'étiquette des jours 60 à 74**, ou
toute variable calculée sur ces jours (la météo du lendemain du départ, l'ERC après le feu) :
pendant un feu, la météo locale porte sa trace. Le modèle « prédirait » parfaitement, mais au
matin du jour de référence ces jours n'existent pas encore : modèle parfait et inutilisable.
C'est une **fuite de données** (*data leakage*, fuite de la cible). Deux protections :
`build_sequences` n'utilise que les jours 30 à 60
(`test_no_information_from_after_the_reference_day_enters_the_features`), et le schéma strict
refuse toute colonne non prévue. La position et la date sont aussi exclues des variables
(`test_no_place_or_date_among_the_features`) : avec un échantillonnage qui dépend de l'année,
la date seule « prédirait » le feu.

**Question 5.** Les séquences voisines se ressemblent beaucoup : même vague de chaleur, même
région, et des séquences qui partagent jusqu'à 29 jours de météo. Avec un tirage aléatoire, le
modèle verrait dans l'apprentissage la séquence du 14 août d'un lieu et serait testé sur celle
du 15 août du lieu voisin : il « reconnaîtrait » l'épisode au lieu de prédire, et le score
serait surestimé. En production on prédit toujours un jour jamais vu : seul un découpage
chronologique (avec la purge) reproduit cette situation.

**Question 6 (adaptée).** Il n'y a pas de seuil pour définir la cible ici (le feu a eu lieu ou
non). Ce qui fuirait si on le calculait sur toutes les données : la **standardisation**
(moyennes et écarts-types appris sur la période de test) et la **pondération des classes**
(part de feux du test, 50 % au lieu de 20 %). Le `Pipeline` apprend `StandardScaler` et les
poids sur l'apprentissage seulement, et les sauvegarde avec le modèle.

**Le cas de la période de test.** Le choix des années de test change tout : en 2024-2025 la
part de feux est de 85,5 % (sur 2025 seul, presque une seule classe). La précision y serait
excellente pour n'importe quel modèle qui dit « feu » ; F1 et PR-AUC ne seraient pas
comparables à ceux de 2022-2023. `time_split` refuse une période d'une seule classe
(`test_time_split_refuses_a_period_with_one_class`), et la ROC-AUC sert de critère.

**Exercice C.** `tests/test_features.py` : ordre des trois périodes, purge de 30 jours, refus
d'une période d'une seule classe ou de dates dans le mauvais ordre, absence de lieu et de date
parmi les variables, description d'une période.

**Lecture de `run_classification`.** Un run commence au `with mlflow.start_run(...)` et se
termine à la sortie du bloc. On y enregistre les **paramètres** (`log_params` : modèle,
hyperparamètres, dates et tailles des périodes, part de feux, nombre de variables), les
**métriques** (`log_metrics` : ROC-AUC, PR-AUC, F1, précision, rappel), la **matrice de
confusion** (`log_figure`) et le **modèle** (`log_model`, au format skops avec une liste de
types de confiance). Le modèle est un `Pipeline` qui contient le `StandardScaler` : charger le
modèle redonne exactement le même prétraitement.

Résultats (test 2022-2023, 14 832 séquences, 50 % de feux) :

| Modèle | Paramètres | ROC-AUC | PR-AUC | F1 | Précision | Rappel |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | `strategy=prior` | 0,500 | 0,500 | 0,000 | 0,000 | 0,000 |
| logistic_regression | C = 0,1 | **0,654** | **0,630** | 0,645 | 0,597 | 0,703 |
| logistic_regression | C = 10 | 0,654 | 0,629 | 0,646 | 0,597 | 0,704 |
| random_forest | profondeur 15, 50 par feuille | 0,644 | 0,621 | 0,606 | 0,596 | 0,616 |
| random_forest | profondeur 6, 200 par feuille | 0,645 | 0,620 | 0,657 | 0,588 | 0,744 |
| hist_gradient_boosting | réglages du projet d'origine (200 itérations) | 0,642 | 0,620 | 0,625 | 0,594 | 0,659 |
| hist_gradient_boosting | 800 itérations, 127 feuilles | 0,633 | 0,616 | 0,554 | 0,605 | 0,511 |
| k_neighbors (ex. D) | k = 50 uniforme | 0,617 | 0,602 | 0,069 | 0,785 | 0,036 |
| k_neighbors (ex. D) | k = 200 pondéré par la distance | 0,632 | 0,617 | 0,038 | 0,818 | 0,019 |

Modèle enregistré : `ignition-classifier`, **régression logistique C = 0,1** (ROC-AUC 0,654).
Les modèles non linéaires ne font pas mieux. Dans le projet d'origine, avec un découpage par
mois tirés au hasard (tous les jours d'un mois du même côté), nous obtenions des ROC-AUC de
0,635 (régression logistique) à 0,652 (forêt aléatoire) : le découpage chronologique, plus
honnête, donne le même ordre de grandeur, et l'estimation d'origine tient.

**Question 7.** La baseline sert de **point de référence** : elle donne la même probabilité à
toutes les séquences (ROC-AUC 0,5, PR-AUC = part de feux). Un modèle ne vaut que par son
écart avec elle. La garder dans MLflow prouve que les autres apprennent quelque chose, et sert
de garde-fou : une ROC-AUC de 0,52 ne serait pas mieux que le hasard.

**Question 8 (adaptée).** Ici la ROC-AUC n'est que de **0,65** : le problème est **difficile**.
Par permutation sur le test, les variables qui comptent le plus sont l'humidité du bois mort
`fm1000` (perte de ROC-AUC 0,11), la température minimale moyenne sur 30 jours (0,09) et
l'ERC moyen sur 30 jours (0,09) ; seule, la meilleure variable (`dry_days_30d`) atteint 0,62.
Toutes décrivent la **sécheresse du combustible** : la météo dit si un feu *peut* démarrer,
pas s'il *va* démarrer (il faut une source d'ignition, foudre ou activité humaine, absente des
données). Les coefficients de la régression logistique sont trompeurs (ERC du jour −0,82, ERC
sur 30 jours +0,55) car ces variables sont très corrélées. Questions plus utiles avec les
mêmes données : prédire si le feu **deviendra grand** (surface brûlée), ou classer les
**jours** d'un même lieu (quel jour de l'été est le plus dangereux), plutôt que des lieux et
des années échantillonnés différemment.

**Question 9.** Dans trois mois, un nouveau fichier Kaggle (ou d'autres dates dans
`config.toml`) donnera d'autres périodes et une autre part de feux. Ces paramètres disent
**sur quelles données** chaque score a été obtenu : ils permettent de reproduire le run, de
savoir si deux runs sont comparables (même période de test, même part de feux) et de
comprendre une baisse de score (données différentes plutôt que modèle moins bon).

**Exercice D.** Famille `k_neighbors` ajoutée (k = 50 uniforme, k = 200 pondéré par la
distance). Ses structures de recherche (`KDTree`, `EuclideanDistance64`) ont dû être ajoutées à
`TRUSTED_TYPES`, sinon `log_model` refuse de les sauvegarder. Les KNN classent moins bien
(ROC-AUC 0,62-0,63) et, avec le seuil de 0,5 sur une part de feux de 20 % à l'apprentissage, ne
prédisent presque jamais « feu » (rappel 0,02-0,04 : `class_weight` n'existe pas pour eux). La
deuxième exécution enregistre une **version 2** de `ignition-classifier` : même famille
(régression logistique C = 0,1), mêmes scores, mais **pas le même run** (`3a93e713…` pour la v2,
`ebe77917…` pour la v1). Chaque exécution crée de nouveaux runs ; le registre garde la trace de
chaque version et de son run d'origine.

**Exercice E.** Chaque run contient `confusion_matrix.png` (onglet *Artifacts*), créé avec
`ConfusionMatrixDisplay.from_predictions` puis `mlflow.log_figure`.

### Partie C : clustering suivi de la même façon

Le clustering porte sur 10 variables qui décrivent le **type de temps** des jours précédents
(`pr_sum7d`, `pr_sum30d`, `dry_days_30d`, `tmmx`, `rmin`, `vpd`, `vs`, `fm100`, `fm1000`,
`erc`), jamais sur l'étiquette. Les cumuls de pluie passent par `log1p` (très asymétriques),
puis tout est standardisé dans un seul `Pipeline`
(`test_clustering_pipeline_handles_a_constant_column_and_zero_rain`).

| Algorithme | k | Silhouette | Davies-Bouldin | Stabilité (ARI) | Plus petit groupe |
| --- | --- | --- | --- | --- | --- |
| kmeans | 2 | **0,344** | 1,088 | 0,999 | 45,0 % |
| kmeans | 3 | 0,233 | 1,429 | 0,988 | 27,6 % |
| kmeans | 4 | 0,195 | 1,600 | 0,969 | 19,9 % |
| kmeans | 5 | 0,181 | 1,567 | 0,957 | 15,7 % |
| kmeans | 6 | 0,169 | 1,600 | 0,977 | 13,0 % |
| kmeans | 7 | 0,169 | 1,563 | 0,991 | 8,6 % |
| kmeans | 8 | 0,165 | 1,535 | 0,984 | 8,0 % |
| gaussian_mixture | 2 | 0,342 | 1,081 | 0,999 | 42,6 % |
| gaussian_mixture | 3 | 0,223 | 1,445 | 0,993 | 25,9 % |
| gaussian_mixture | 4 | 0,117 | 2,192 | 0,999 | 16,4 % |
| gaussian_mixture | 5 | 0,121 | 1,994 | 0,991 | 15,7 % |
| gaussian_mixture | 6 | 0,116 | 1,951 | **0,821** | 11,8 % |
| gaussian_mixture | 7 | 0,097 | 2,044 | 0,912 | 8,5 % |
| gaussian_mixture | 8 | 0,085 | 2,144 | **0,723** | 8,1 % |

`choose_clustering` retire les runs instables (ARI < 0,9), ceux dont un groupe fait moins de
5 %, et ceux à moins de **3 groupes** (k = 2 ne fait que séparer « sec » et « humide »), puis
prend la meilleure silhouette. Modèle enregistré : `fire-weather-clusters`, **k-means k = 3**
(silhouette 0,233, stabilité 0,988).

**Question 10.**
- **Silhouette** (de −1 à 1, **élevée** = mieux) : chaque séquence est-elle plus proche de son
  groupe que du groupe voisin ?
- **Davies-Bouldin** (≥ 0, **faible** = mieux) : dispersion interne des groupes rapportée à la
  distance entre leurs centres.
- **Stabilité ARI** (**élevée**, 1 = mêmes groupes) : les groupes survivent-ils à un autre
  point de départ ?
- **Taille du plus petit groupe** (**pas trop petite**) : un groupe de quelques séquences
  décrit des anomalies, pas un type de temps.

**Question 11.** Une stabilité de 0,4 signifie qu'avec une autre graine, l'algorithme range
les séquences dans des groupes très différents : les groupes sont un **artefact de
l'initialisation**. Un rapport qui décrit « le groupe 3 » décrirait un groupe qui n'existerait
plus au prochain calcul. La silhouette ne note qu'**une** exécution. Ici, le mélange gaussien
à k = 6 (0,82) et k = 8 (0,72) est dans ce cas.

**Question 12.** Non. La silhouette préfère les découpages grossiers : k = 2 (0,344) sépare
seulement « temps sec » et « temps humide », ce que la pluie seule dit déjà. Un découpage plus
fin, moins bien noté, peut être plus utile. Les métriques servent à **éliminer** les mauvais
candidats ; le **choix final revient à la personne qui connaît le métier et l'usage** (ici un
service de prévention des feux, avec l'analyste). C'est pourquoi j'ai imposé au moins 3
groupes.

**Exercice F : que sont les clusters ?** (`describe_clusters.py`, figures
`reports/clusters_registered.png`, `reports/clusters_k3.png` et `reports/clusters_k6.png`)

*k = 3 (modèle enregistré)*, moyennes en unités d'origine sur l'apprentissage :

| Cluster | Part | Pluie 30 j | T max | Humidité min | ERC | Été | Part de feux | Nom proposé |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 33 % | 104 mm | 15,3 °C | 49 % | 21 | 15 % | 10 % | **Humide** |
| 0 | 39 % | 37 mm | 21,7 °C | 30 % | 43 | 30 % | 25 % | **Sec modéré** |
| 2 | 28 % | 8 mm | 30,2 °C | 16 % | 76 | 57 % | 26 % | **Chaud et très sec** |

![Profils des trois types de temps](reports/clusters_registered.png)

La part de feux n'a été regardée **qu'après** avoir nommé les groupes : elle est 2,5 fois plus
faible par temps humide.

*k = 6 (run k-means k = 6)* : il coupe chaque type en deux selon la température. Par
exemple « humide et froid » (10 °C, 60 % d'humidité, presque jamais en été, 6 % de feux) et
« humide et doux » (22 °C, surtout printemps et été, 13 % de feux), ou « canicule » (33 °C,
ERC 83, 65 % en été) et « sec et chaud » (27 °C, ERC 52).

**Choix pour un service de prévention : k = 3.** Les trois groupes sont stables (ARI 0,99,
plus petit groupe 28 %), faciles à nommer et ordonnés comme une échelle de danger. k = 6 ajoute
surtout la saison, que le service connaît déjà par le calendrier.

**Exercice G.** `run_clustering` compare `kmeans` et `gaussian_mixture` (covariance
diagonale), avec un paramètre `model` journalisé et des noms de run `kmeans_k3`,
`gaussian_mixture_k3`… Le mélange gaussien donne des résultats proches jusqu'à k = 3, puis
devient instable. Certains algorithmes (`AgglomerativeClustering`, DBSCAN) n'ont **pas de
`predict`** : ils n'étiquettent que les séquences vues à l'apprentissage. Pour ranger **le jour
d'aujourd'hui** d'un site dans un type de temps, il faudrait tout réentraîner (groupes et
numéros pouvant changer) ou ajouter un second modèle (plus proche centroïde, classifieur
entraîné sur les étiquettes). Les deux algorithmes retenus ont un `predict`, ce que
l'application utilise.

**Réentraînement hebdomadaire (option du TP3 pour un projet de classification).** Le workflow
`retrain.yml` refait chaque lundi toute la chaîne sur une machine neuve : téléchargement du
fichier Kaggle, `pipeline sequences --source kaggle`, `train classify`, puis le tableau des
métriques de chaque run dans le résumé de l'exécution. Il ne commite rien : il prouve que les
résultats ci-dessus se reproduisent à partir du seul dépôt. Premier lancement à la main
([exécution 48988028426](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48988028426), 2 min 8 s) : 126 442 séquences, et le même
choix, une régression logistique à ROC-AUC 0,654.

## TP5 : l'application

Fichiers : `src/wildfire_pipeline/export_models.py`, `models/` (deux modèles, leurs fiches et
deux tables de séquences), `app/streamlit_app.py`, `.streamlit/config.toml`,
`tests/test_app.py`, `src/wildfire_pipeline/monitoring.py` (version de base, étudiée au TP6).

Modèles exportés : `ignition-classifier` **version 2** (régression logistique C = 0,1,
apprentissage du 1er mars 2014 au 1er décembre 2021, test 2022-2023, ROC-AUC 0,654, PR-AUC
0,630, précision 0,597, rappel 0,703 ; 2,6 Ko) et `fire-weather-clusters` **version 1**
(k-means k = 3, silhouette 0,233, stabilité 0,988 ; 42 Ko).

**Question 1.** Les trois éléments à examiner d'abord :
1. **Les dates d'apprentissage et de test** : le modèle n'a vu que des séquences jusqu'à fin
   2021. Si les jours signalés en mars ressemblent peu à ce qu'il a appris (hiver très sec,
   site hors des régions du jeu), il est simplement trop ancien ou hors de son domaine.
2. **La part de feux du test** (`test_ignition_rate`, 0,50) et le seuil de décision : les
   probabilités sont calibrées sur un échantillon où un jour sur deux est un jour de feu. Un
   utilisateur qui compare à la réalité (où un feu au même endroit est rare) trouvera les
   probabilités beaucoup trop hautes alors que le modèle fonctionne comme prévu. C'est
   l'équivalent du seuil `threshold_mw` du TP : il définit ce que veut dire « alerte ».
3. **Les métriques** : ROC-AUC 0,65, précision 0,60, rappel 0,70 au moment du choix. Quatre
   alertes sur dix étaient déjà fausses et trois feux sur dix manqués : une erreur isolée
   n'est pas une panne. On recalcule ces métriques sur des jours dont on connaît maintenant la
   vérité (TP6, exercice C) et on compare.

Le `run_id` permet ensuite de retrouver le run complet dans MLflow (matrice de confusion,
paramètres).

**Question 2.** `joblib` repose sur `pickle` : charger le fichier peut exécuter n'importe quel
code qu'il contient. C'est acceptable ici parce que **nous avons produit le fichier
nous-mêmes**, depuis notre propre run MLflow, et qu'il arrive dans l'application par notre
dépôt Git : on sait qui l'a écrit, chaque changement est un commit visible. Ce ne serait **pas**
acceptable pour un fichier venu d'une source non maîtrisée : téléversé par un utilisateur de
l'application, téléchargé sur Internet (un « modèle pré-entraîné » trouvé sur Kaggle), apporté
par une pull request d'un inconnu qui remplace `models/*.joblib`. Il faudrait alors un format
sans code (skops avec une liste de types de confiance, comme `TRUSTED_TYPES` au TP4, ou ONNX),
ou vérifier une empreinte du fichier avant de le charger.

**Question 3.** Sans `ttl`, `st.cache_data` garde le résultat **tant que le serveur tourne**.
Demain, après le rafraîchissement quotidien et `git pull`, le Parquet sur disque est nouveau,
mais l'application affiche toujours la météo d'hier : mêmes risques par site, même date dans
le bandeau. Pire, l'âge des données est calculé avec l'heure actuelle : il augmente, et au bout
de 96 heures le bandeau devient rouge (« le rafraîchissement est peut-être cassé ») alors que
les données sont à jour sur le disque. Avec `ttl=3600`, la table est relue au plus une heure
après la mise à jour.

**Question 4.** Toute la logique (`kpis`, `features`, `transform.site_features`,
`monitoring`) est dans `src/` et couverte par des tests rapides qui n'ont besoin ni de
navigateur ni de Streamlit. L'application n'est qu'une couche d'affichage : un test de
démarrage suffit, et une erreur de calcul est détectée par un test précis, au bon endroit. En
particulier, le risque du jour d'un site passe par `site_features`, la **même** fonction de
variables que l'apprentissage, testée par `test_site_features_are_the_features_of_training`.
Si Streamlit est remplacé (Dash, une API FastAPI, un rapport), on réutilise les mêmes fonctions
et chaque outil affiche les mêmes chiffres.

**Question 5.** Dans la copie propre :
- le **code** vient du dépôt GitHub (`git clone`) : `src/`, `app/`, `.streamlit/` ;
- les **données** viennent de `data/processed/sites_daily.parquet`, versionné depuis le TP3
  et mis à jour chaque matin par *refresh data* ;
- les **modèles** viennent de `models/*.joblib` et `models/*.json`, copiés hors de MLflow par
  `export_models` puis commités (avec `training_reference.parquet` pour les graphiques) :
  l'application n'a besoin ni de `mlflow.db` ni du fichier Kaggle ;
- les **paquets** viennent de PyPI : `uv sync` lit `pyproject.toml` et `uv.lock` et installe
  exactement les versions verrouillées dans un nouveau `.venv` (et la version de Python de
  `.python-version`).

**Exercice A.** Dans *Indicateurs*, quatrième chiffre : **plus longue sécheresse**
(`kpis.longest_dry_spell`, défini au TP4), **97 jours à Paradise**, avec sa définition dessous :
plus grand nombre de jours consécutifs avec moins de 1 mm de pluie depuis le début de la
table ; un jour manquant interrompt la série.

**Exercice B.** Dans *Risque d'ignition*, un curseur `st.slider` règle le seuil de décision
(0,05 à 0,95, par défaut 0,5). Une phrase en clair donne la décision : « Paradise, CA,
09/12/2026 : pas d'alerte (39 % < 50 %). » en vert, ou « Bend, OR, 09/12/2026 : conditions
d'ignition (51 % ≥ 50 %). » en rouge. Une
ligne explique le compromis : **baisser** le seuil déclenche plus d'alertes et manque moins de
départs de feu (rappel plus élevé, plus de fausses alertes) ; **l'augmenter** donne des alertes
plus sûres mais en manque davantage. Le même seuil ajoute une colonne *Alerte* au tableau des
sites et une colonne `alert` aux prédictions en lot.

**Exercice C.** Dans *Types de temps*, « Type 0/1/2 » sont remplacés par les noms du TP4
(dictionnaire `CLUSTER_NAMES`) : **Sec modéré**, **Humide** et **Chaud et très sec**. Ils
apparaissent dans le profil, les graphiques et la phrase « Paradise, CA, le 09/12/2026 :
Humide. »

**Vérifications.** `ruff check` et `pytest` passent. L'application a été relancée depuis une
copie neuve du dépôt (`git clone` puis `uv sync --locked`) : les quatre onglets fonctionnent,
sans « Pas encore de modèle ». Chaîne complète : le workflow *refresh data* lancé à la main ([exécution 48986918635](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48986918635)) a commité `Refresh data 2026-12-12` avec le 10 décembre ; après `git pull`, le bandeau de l'application indique une météo jusqu'au **2026-12-10** au lieu du 9 (3 728 jours-sites). Relancé après le commit de l'application ([exécution 48988495949](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48988495949)), il affiche `No new data.` : gridMET n'avait pas encore publié le 11 décembre.

## TP6 : monitoring

Fichiers : `src/wildfire_pipeline/monitoring.py` (avec les exercices C et D et les contrôles
d'un projet de classification et de clustering), `tests/test_monitoring.py` (18 tests),
`.github/workflows/refresh.yml` (étapes de monitoring), `.gitignore` (pages HTML),
`reports/monitoring.json`, onglet *Monitoring* de l'application.

Résultat du 11 décembre 2026 (météo jusqu'au 9 décembre, 3 720 jours-sites) : fraîcheur
**45,7 h** (ok), **0 jour-site manquant** sur 240 (ok). Période récente du 10 novembre au
9 décembre 2026, référence du 10 novembre au 9 décembre 2025.

| Colonne | Score (Wasserstein normalisé) | Seuil | Dérive | Moyenne 2025 → 2026 |
| --- | --- | --- | --- | --- |
| `tmmx` | 0,131 | 0,1 | oui | 12,0 → 11,4 °C |
| `rmin` | 0,152 | 0,1 | oui | 48,9 → 51,0 % |
| `vs` | 0,432 | 0,1 | oui | 3,1 → 3,7 m/s |
| `vpd` | 0,162 | 0,1 | oui | 0,40 → 0,36 kPa |
| `fm100` | 0,217 | 0,1 | oui | 17,3 → 18,2 % |
| `erc` | 0,319 | 0,1 | oui | 25,5 → 21,0 |

Contrôles des modèles, sur les données nouvelles (2024 → mars 2025, 4 855 séquences) :

| Contrôle | Résultat | Fiche du modèle | Seuil | État |
| --- | --- | --- | --- | --- |
| ROC-AUC du classifieur | **0,766** | 0,654 | ≥ 0,60 | ok |
| PR-AUC | 0,942 | 0,630 | — | (part de feux 85,5 % contre 50 %) |
| Précision / rappel | 0,942 / 0,686 | 0,597 / 0,703 | — | — |
| Plus petit type de temps | 30,5 % | 27,6 % | ≥ 5 % | ok |
| Stabilité du clustering réentraîné sur la période (ARI) | 0,903 | 0,988 | ≥ 0,8 | ok |
| Qualité des deux tables | 0 manquant, 0 doublon, 0 refus du schéma | — | 0 | ok |

Le workflow *refresh data* avec les étapes de monitoring, lancé à la main le 12 décembre, est vert ([exécution 48989013582](https://github.com/andriantsoa777/wildfire-pipeline/actions/runs/48989013582)) : tous les contrôles bloquants passent (météo jusqu'au 10 décembre, 39 h ; ROC-AUC 0,766 ; ARI 0,903), l'artefact `monitoring-report` (2,4 Mo, les deux pages Evidently) est téléchargeable, et le bot a commité `reports/monitoring.json` (`Refresh data 2026-12-12`). Après `git pull`, l'onglet *Monitoring* de l'application affiche ces résultats.

**Question 1.** Avec les **30 jours précédents** (11 octobre → 9 novembre 2026), on compare
un mois d'automne à un début d'hiver : `tmmx` moyen 17,5 °C contre 11,4 °C, ERC 36,6 contre
21,0. Les six colonnes dérivent, avec des scores de 0,18 à 0,99. La dérive serait signalée
**chaque automne** (et chaque printemps, en sens inverse), pour la seule raison que les
saisons changent : une fausse alarme garantie qui apprendrait à tout le monde à l'ignorer. Avec
**tout l'historique** (depuis septembre 2025), on compare un mois d'une seule saison au mélange
de toutes : scores de 0,17 à 1,08, dérive presque toute l'année, sauf peut-être aux
intersaisons. Dans les deux cas, le contrôle mesurerait le calendrier, pas un changement réel.

**Question 2.** Trois questions différentes :
- **Combien de degrés ?** Dans la page Evidently, les deux distributions de `tmmx` se
  recouvrent largement. La moyenne passe de **12,0 °C** (novembre-décembre 2025) à **11,4 °C**
  (2026) : **0,6 °C de moins** cette année. Le score de 0,131 est cet écart rapporté à l'écart-type : avec un seuil de 0,1,
  un écart d'un dixième d'écart-type déclenche l'alerte, ce que la variabilité normale d'une
  année à l'autre dépasse facilement. L'ERC (25,5 → 21,0) et le bois mort plus humide disent
  la même chose : cet automne est un peu plus humide et plus venteux que le précédent.
- **Le pipeline est-il cassé ?** **Non.** Les contrôles du pipeline sont verts : météo de
  moins de 46 h, aucun jour-site manquant, et la validation pandera (plages, types, unicité)
  passe à chaque exécution. Les valeurs sont plausibles et cohérentes entre elles : plus
  humide (`rmin` +2 points), donc bois plus humide (`fm100` +0,9) et ERC plus bas. Une panne
  donnerait plutôt des valeurs constantes, nulles, compactées ou en kelvins (refusées par le
  schéma), ou des jours manquants.
- **Le modèle est-il encore valable ?** La dérive des entrées ne suffit pas à répondre : le
  modèle a appris une **relation** (bois sec, chaleur → feu plus probable), et un automne
  plus humide reste dans le domaine qu'il a vu (novembre existe dans l'apprentissage). Il faut
  mesurer sa performance sur des séquences dont on connaît la vérité (exercice C) : sur 2024 →
  mars 2025, jamais vus, la ROC-AUC est de **0,766**, au-dessus de la fiche (0,654). Le modèle
  classe toujours mieux que le hasard. Mais la PR-AUC (0,942) et la précision (0,942) ne
  sont **pas** comparables à la fiche : elles montent parce que 85,5 % des séquences de 2024
  sont des feux, contre 50 % en test. C'est la raison du choix de la ROC-AUC comme contrôle
  bloquant.

**Question 3.** Des données **périmées** ou **incomplètes** sont toujours une panne (API
gridMET indisponible, workflow arrêté, trou dans la table) : il y a quelque chose à réparer,
et les risques affichés sont faux. Une **dérive**, au contraire, décrit le plus souvent le
monde réel (un automne plus humide) : les données sont justes. La rendre bloquante ferait
passer le workflow au rouge presque tous les jours (6 colonnes sur 6 aujourd'hui) : fatigue
d'alerte, et on finirait par ignorer aussi les vraies pannes. Je la rendrais bloquante dans
deux cas : (1) une dérive **physiquement impossible**, qui trahit un bug plutôt que la météo :
score très élevé (plus d'un écart-type, par exemple des températures restées en kelvins ou
une variable devenue constante) ; (2) si le modèle déclenchait des **décisions
automatiques** (envoi d'alertes aux pompiers) : on bloquerait leur envoi tant qu'un humain n'a
pas vérifié les nouvelles entrées.

**Question 4.** Sans `method=DRIFT_METHOD`, Evidently choisit seul : avec 240 lignes (moins
de 1 000), il prend le **test de Kolmogorov-Smirnov** (`K-S p_value`, seuil 0,05). Le score
devient une **p-value**, et une dérive correspond à une p-value **inférieure** au seuil.
Résultats : `tmmx` 0,221, `rmin` 0,076, `vs` 0,0066, `vpd` 0,047, `fm100` 0,028, `erc` 0,0066.
La page Evidently annonce 4 colonnes en dérive sur 6 (`vs`, `vpd`, `fm100`, `erc`). Mais la
ligne `drifted = value > threshold` donnerait **exactement l'inverse** : « dérive » pour
`tmmx` et `rmin` (0,221 > 0,05) et « pas de dérive » pour les quatre autres (0,0066 < 0,05).
Le résumé JSON, l'application et le journal annonceraient une dérive là où il n'y en a pas,
et aucune là où elle est la plus nette. De plus, le choix dépend du nombre de lignes : avec plus
de sites ou une période plus longue, Evidently repasse à Wasserstein, et le sens du score
changerait sans que personne ne s'en aperçoive. L'argument a été remis.

**Question 5.** Sans `if: always()`, quand `monitoring --check` échoue, GitHub saute les étapes
suivantes. On perdrait, le jour même où l'on en a besoin : (1) les **pages Evidently**
(artefact `monitoring-report`), qui servent à comprendre ce qui s'est passé ; (2) le **commit
de `reports/monitoring.json`** : l'onglet *Monitoring* continuerait d'afficher le résumé
d'hier, où tout allait bien, et l'historique Git ne garderait aucune trace de l'incident ;
(3) le **commit de la table** : les jours que le pipeline a bien récupérés seraient jetés, alors
qu'ils sont valides (par exemple quand seul le classifieur est sous son minimum).

**Question 6.** Pour un workflow planifié, GitHub prévient **une seule personne** : le compte
qui a modifié en dernier la ligne `cron` (ou qui a lancé l'exécution à la main). Dans le groupe
du projet (Fadila et moi), Fadila ne recevrait rien et pourrait présenter des données
périmées. Pour que tout le groupe le sache :
- ajouter une étape `if: failure()` qui **ouvre une issue GitHub**
  (`gh issue create --title "Refresh failed $(date -u +%F)" --assignee ...`) assignée à tous
  les membres : chacun reçoit une notification et l'issue garde la trace jusqu'à sa
  résolution ;
- ou envoyer un message sur le **canal du groupe** (Discord, Teams) par un webhook dont
  l'adresse est un secret GitHub (`secrets.ALERT_WEBHOOK`) ;
- et demander à chaque membre de **suivre le dépôt** (*Watch > Custom > Actions*), avec dans
  le README la personne de garde chaque semaine.

**Exercice A.** Tests ajoutés dans `tests/test_monitoring.py`, en plus de ceux du sujet :
- `test_freshness_fails_when_last_day_is_nine_days_old` : âge de 216 h, `ok` faux ;
- `test_completeness_counts_two_missing_days_near_the_end` : table de 40 jours et 2 sites, deux
  jours retirés près de la fin → **4 jours-sites manquants** sur 60 (6,7 %), `ok` faux
  (l'équivalent des 48 heures du sujet : mon unité est le jour-site, pas l'heure) ;
- `test_completeness_ok_when_nothing_is_missing` et
  `test_completeness_counts_a_day_without_erc_as_missing` ;
- `test_failed_checks_one_message_when_only_freshness_fails` : **un seul message**, qui
  commence par `data is stale` ;
- `test_failed_checks_nothing_when_only_drift_is_flagged` : **aucun message** ;
- `test_failed_checks_two_messages_when_stale_and_incomplete` ;
- `test_freshness_tolerates_the_usual_delay_of_gridmet` : 54 h de retard ne sont pas une panne.

**Étape 3 : déclencher une alerte.** En retirant les 7 derniers jours :
`{'last_date': '2026-12-02', 'age_hours': 213.7, 'ok': False}` et
`['data is stale: last day ended 213.7 h ago']`.

**Exercice B.** En retirant trois jours au milieu du dernier mois (du 23 au 25 novembre 2026) :
fraîcheur **ok** (45,7 h, le dernier jour est toujours là), complétude **en échec** :
**24 jours-sites manquants** sur 240 (10 %), message `24 site-days missing in 30 days`. C'est
**le contrôle de complétude** qui détecte le trou. La fraîcheur seule ne l'aurait **pas vu** :
elle ne regarde que le dernier jour. C'est exactement ce qui arrive si le workflow ne tourne
pas pendant plus de 10 jours (il ne recharge que les 10 derniers) : le trou ne se comble
jamais.

**Exercice C (classification).** La vraie étiquette des sites n'est pas connue (il faudrait
les départs de feu officiels autour de chaque site, par exemple les données IRWIN de la NIFC,
interrogées chaque jour). Comme le TP le permet pour un fichier fixe, `classifier_performance`
évalue le classifieur exporté sur les **données nouvelles** mises de côté (2024 → mars 2025),
et ajoute à `monitoring.json` ROC-AUC, PR-AUC, précision et rappel à côté de ceux de la fiche.
Voir le tableau ci-dessus. Ce contrôle est **bloquant** sous 0,60 de ROC-AUC
(`test_classifier_performance_fails_when_the_ranking_is_lost`).

**Exercice D (clustering).** `cluster_shares` range chaque séquence ou jour-site des
différentes périodes dans un type de temps et ajoute leurs parts à `monitoring.json` :

| Type de temps | Apprentissage 2014-2021 | Données nouvelles 2024-2025 | Sites, 10 nov. → 9 déc. 2025 | Sites, 10 nov. → 9 déc. 2026 |
| --- | --- | --- | --- | --- |
| Sec modéré | 39,5 % | 37,0 % | 26,3 % | 17,9 % |
| Humide | 32,3 % | 30,5 % | 70,4 % | 82,1 % |
| Chaud et très sec | 28,2 % | 32,5 % | 3,3 % | 0 % |

Les parts des données nouvelles restent proches de l'apprentissage : les types de temps
décrivent toujours les données. Sur les sites, la fin d'automne est surtout « humide », et
encore plus cette année (82 % contre 70 %), ce qui confirme la question 2. Pour un projet de
clustering, le TP demande aussi de **revérifier la stabilité sur la période récente** :
`cluster_check` réentraîne le même k-means sur les seules données nouvelles et compare ses
groupes à ceux du modèle exporté (ARI **0,903**), et contrôle le plus petit groupe (30,5 %).
Les deux sont bloquants (`test_cluster_check_fails_when_a_group_almost_disappears`).

**Qualité de la table d'apprentissage.** `table_quality` applique aux deux tables exportées
avec les modèles le schéma pandera du TP2, et compte valeurs manquantes et séquences en
double (`test_table_quality_finds_missing_duplicate_and_out_of_range_values`) : un modèle
exporté depuis une table que le pipeline aurait refusée est arrêté là.

Ces résultats s'affichent dans l'onglet *Monitoring* de l'application.

## Rappel TP0 : `.gitignore`

`.venv/` exclut l'environnement local, recréable avec `uv sync` à partir de `pyproject.toml` et
`uv.lock`. `data/frozen/` reste versionné : ce sont les sources figées, petites, sur
lesquelles tout le monde doit obtenir les mêmes résultats (l'échantillon de 2 000 séquences
au lieu du fichier Kaggle de 1,1 Go). `data/processed/` est ignoré : ces résultats se
régénèrent avec une commande, peuvent être volumineux (13 Mo pour la table complète) et
deviennent obsolètes dès que les sources ou le code changent. `.env` et `kaggle.json` sont
ignorés pour qu'aucune clé ne soit jamais commitée.
