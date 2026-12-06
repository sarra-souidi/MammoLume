# MammoLume

**Un second regard sur les masses du sein, en quelques secondes.**

MammoLume est une application web d'aide à la lecture des mammographies. Le médecin dépose l'image recadrée d'une masse ; Rose, l'assistante de MammoLume, délimite son contour, étudie sa forme et sa texture, puis donne un résultat clair : *masse bénigne* ou *masse maligne*, avec la probabilité de malignité, le niveau de confiance et une conduite suggérée.

> Prototype de recherche réalisé dans un cadre universitaire (Projet Breast Cancer Lab, Esprit 2026-2027). Ce n'est pas un dispositif médical : il ne doit pas servir à poser un diagnostic.

## Comment ça marche

1. **Prétraitement** de l'image (recadrage, normalisation, réduction du bruit).
2. **Agent d'apprentissage par renforcement (PPO)** : il délimite la masse, action après action.
3. **Extraction des caractéristiques** : forme, intensité, texture, et les scores de 5 réseaux CNN (ResNet18).
4. **Classification** par un réseau de neurones (ANN).
5. **Résultat** affiché au médecin (bénigne ou maligne, probabilité, confiance), avec le contour de la masse sur l'image.

Les modèles ont été entraînés sur le jeu de données **CBIS-DDSM** (Kaggle) avec le notebook `Breast_Cancer_Lab_v12_kaggle.ipynb`.

## Installer et lancer (Windows)

1. **Cloner le dépôt**
   ```bash
   git clone https://github.com/sarra-souidi/MammoLume.git
   ```
2. **Télécharger les modèles** : onglet **Releases** du dépôt → le fichier zip des modèles.
   Décompresser les 8 fichiers dans `MammoLume\backend\outputs\` :
   `ppo_seg.zip`, `ann_rl_both.joblib`, `deploy_cfg.json`, `cnn_rl_fold0.pt` … `cnn_rl_fold4.pt`.
3. **Installer** (une seule fois) : installer **Python 3.13** depuis python.org (cocher *Add to PATH*), puis double-cliquer sur `setup.bat` (environ 1 à 2 Go à télécharger).
4. **Lancer** : double-cliquer sur `start.bat`. Le navigateur s'ouvre sur `http://localhost:8000`.
   Vérification du serveur : `http://localhost:8000/health` doit afficher `"cnn_models": 5`.

## Organisation du projet

```
MammoLume/
├── backend/            serveur d'analyse (FastAPI)
│   ├── api.py          POST /predict : image -> orientation + contour
│   ├── lab.py          pipeline du lab (segmentation RL, caractéristiques, CNN, ANN)
│   ├── server.py       sert l'API et le site à la même adresse
│   └── outputs/        les modèles (à télécharger depuis Releases)
├── site/               le site web (HTML, CSS, JavaScript)
│   ├── index.html      accueil
│   ├── bilan.html      analyse d'une image
│   └── js/rose.js      Rose, l'assistante qui parle français
├── setup.bat / start.bat
└── exporter_exemples_kaggle.py   exporte des cas d'exemple pour la galerie du site
```

## Mettre en ligne (facultatif)

Le dossier `backend/` contient un `Dockerfile` pour Hugging Face Spaces (SDK Docker). Copier `site/` dans `backend/` avant l'envoi, puis ajouter les modèles dans `backend/outputs/`.

## Équipe

Projet Breast Cancer Lab, Esprit 2026-2027 : Sarra et l'équipe.
