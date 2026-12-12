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
tests/                               un fichier de tests par module
notebooks/messy_notebook.ipynb       notebook d'origine, archive pédagogique (imports et chemin corrigés)
notebooks/exploration.ipynb          exploration utilisant les fonctions du paquet
data/frozen/                         copies figées versionnées
data/processed/                      résultats régénérables ; seul sites_daily.parquet est versionné (TP3)
.github/workflows/                   tests.yml, refresh.yml et retrain.yml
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

## Rappel TP0 : `.gitignore`

`.venv/` exclut l'environnement local, recréable avec `uv sync` à partir de `pyproject.toml` et
`uv.lock`. `data/frozen/` reste versionné : ce sont les sources figées, petites, sur
lesquelles tout le monde doit obtenir les mêmes résultats (l'échantillon de 2 000 séquences
au lieu du fichier Kaggle de 1,1 Go). `data/processed/` est ignoré : ces résultats se
régénèrent avec une commande, peuvent être volumineux (13 Mo pour la table complète) et
deviennent obsolètes dès que les sources ou le code changent. `.env` et `kaggle.json` sont
ignorés pour qu'aucune clé ne soit jamais commitée.
