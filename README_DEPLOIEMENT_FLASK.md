# Deploiement Flask - predictions des cours

Cette version transforme le notebook `predictions_des_cours.ipynb` en dashboard Flask.
Elle affiche directement les visuels de prediction deja produits par le notebook,
sans formulaire d'upload.

## Lancement local

```bash
python -m pip install -r requirements.txt
python app.py
```

Puis ouvre :

```text
http://127.0.0.1:5000
```

## Format attendu du fichier Excel

Le dashboard actuel affiche les resultats deja integres au notebook. Pour
recalculer les predictions dans le code Python, chaque feuille d'entreprise doit
contenir au minimum :

```text
date, ouverture, haut, bas, cloture, volume
```

Les alias anglais `open`, `high`, `low`, `close` sont aussi acceptes.

Le fichier `BASE_FINALE_1.xlsx` present dans ce dossier est une base financiere
avec les colonnes `entreprise, etat, poste, poste_std, annee, valeur`. Il ne
contient donc pas les colonnes de cours necessaires pour ce modele de prediction.

## Visuels affiches

Les images extraites du notebook sont dans :

```text
static/prediction_visuals/
```

La page principale affiche :

- la synthese globale ;
- les cartes MAPE par entreprise ;
- les graphiques EDA ;
- les comparaisons modeles vs reel ;
- les previsions a 30 jours.

## Sorties generees par le moteur Flask si on relance un entrainement

- `outputs/synthese_performances_ml.csv`
- `outputs/<entreprise>_previsions.csv`
- `outputs/<entreprise>_forecast.png`

L'application propose aussi un telechargement ZIP des fichiers generes.
