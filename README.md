# wildfire-pipeline

Prédiction du risque d'ignition des feux de forêt aux États-Unis à partir de la météo gridMET
(Kaggle FireCastRL) : du notebook au pipeline reproductible, TP de *Processus Data*.

## Rappel TP0 : `.gitignore`

`.venv/` exclut l'environnement local, recréable avec `uv sync` à partir de `pyproject.toml` et
`uv.lock`. `data/frozen/` reste versionné : ce sont les sources figées, petites, sur
lesquelles tout le monde doit obtenir les mêmes résultats (l'échantillon de 2 000 séquences
au lieu du fichier Kaggle de 1,1 Go). `data/processed/` est ignoré : ces résultats se
régénèrent avec une commande, peuvent être volumineux (13 Mo pour la table complète) et
deviennent obsolètes dès que les sources ou le code changent. `.env` et `kaggle.json` sont
ignorés pour qu'aucune clé ne soit jamais commitée.
