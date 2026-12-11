# wildfire-pipeline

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
tests/                               un fichier de tests par module
notebooks/messy_notebook.ipynb       notebook d'origine, archive pédagogique (imports et chemin corrigés)
notebooks/exploration.ipynb          exploration utilisant les fonctions du paquet
data/frozen/                         copies figées versionnées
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

## Rappel TP0 : `.gitignore`

`.venv/` exclut l'environnement local, recréable avec `uv sync` à partir de `pyproject.toml` et
`uv.lock`. `data/frozen/` reste versionné : ce sont les sources figées, petites, sur
lesquelles tout le monde doit obtenir les mêmes résultats (l'échantillon de 2 000 séquences
au lieu du fichier Kaggle de 1,1 Go). `data/processed/` est ignoré : ces résultats se
régénèrent avec une commande, peuvent être volumineux (13 Mo pour la table complète) et
deviennent obsolètes dès que les sources ou le code changent. `.env` et `kaggle.json` sont
ignorés pour qu'aucune clé ne soit jamais commitée.
