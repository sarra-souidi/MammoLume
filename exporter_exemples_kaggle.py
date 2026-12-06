# Cellule a ajouter A LA FIN du notebook Kaggle (apres la section 4 "build").
# Elle exporte 8 masses du jeu de TEST (patientes jamais vues par les modeles) pour la galerie du site.
# Resultat : exemples.zip dans l'onglet Output -> a decompresser dans site/assets/exemples/
import json, os, shutil
import numpy as np
from PIL import Image

d = np.load("outputs/dataset.npz")
test = np.where(d["split"] == 1)[0]
rng = np.random.default_rng(0)
pick = np.concatenate([rng.choice(test[d["labels"][test] == c], 4, replace=False) for c in (0, 1)])
rng.shuffle(pick)

os.makedirs("exemples", exist_ok=True)
liste = []
for k, i in enumerate(pick):
    nom = f"cas{k + 1}.png"
    Image.fromarray(d["patches"][i]).resize((256, 256), Image.BICUBIC).save(f"exemples/{nom}")
    liste.append({"fichier": nom, "diagnostic": "maligne" if d["labels"][i] else "bénigne"})
json.dump(liste, open("exemples/liste.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
shutil.make_archive("exemples", "zip", "exemples")
print(liste)
print("exemples.zip pret : telechargez-le dans l'onglet Output.")
