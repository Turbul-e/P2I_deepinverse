# P2I_deepinverse
> Documentation technique du projet P2I — *Créer une fonction `view_napari` dans la librairie Python DeepInverse*
 
Ce README est une documentation technique destinée à naviguer dans les différentes fonctions produites au cours de ce P2I. Il vient en complément du rapport final.

---
 
## Table des matières
 
1. [Objectif du projet](#objectif-du-projet)
2. [Prise en main rapide](#prise-en-main-rapide)
3. [Ce qui a été réalisé](#ce-qui-a-été-réalisé)
   - [La fonction `view_napari`](#la-fonction-view_napari)
   - [La fonction de seuillage `quantile_threshold`](#la-fonction-de-seuillage-quantile_threshold)
   - [Le chargement de fichiers IRM avec `load_file`](#le-chargement-de-fichiers-irm-avec-load_file)
   - [Les tests automatisés](#les-tests-automatisés)
4. [Note sur les commentaires](#note-sur-les-commentaires)
---
 
## Objectif du projet
 
Ce projet a pour objectif de contribuer à la bibliothèque open-source [DeepInverse](https://deepinv.github.io/deepinv/) en y ajoutant une fonction de visualisation interactive de volumes IRM en 3D : `view_napari`. DeepInverse est une bibliothèque Python basée sur PyTorch, dédiée à la résolution de problèmes inverses en imagerie par deeplearning. La visualisation 3D y était absente ; `view_napari` vient combler ce manque pour les chercheurs travaillant sur ce type de données, en particulier en IRM.
 
---
 
## Prise en main rapide
 
Cloner le dépôt :
 
```bash
git clone https://github.com/Turbul-e/P2I_deepinverse.git
cd P2I_deepinverse
```
 
Ouvrir le fichier `demo-view_napari.py`, décommenter les appels correspondant au cas d'usage souhaité (blobs synthétiques, données BrainWeb, fichier NIfTI), puis exécuter le script.

 
## Ce qui a été réalisé
 
### La fonction `view_napari`

`view_napari` est le cœur du projet. Elle permet d'afficher de un à six volumes 3D dans une fenêtre interactive [napari](https://napari.org) en mode `ndisplay=3`. Elle accepte trois types d'entrée : des chemins de fichiers (`str` ou `pathlib.Path`), des tableaux NumPy (`np.ndarray`), et des tenseurs PyTorch (`torch.Tensor`). Lorsque plusieurs volumes sont passés simultanément, ils sont disposés automatiquement dans une grille napari et centrés pour faciliter la comparaison visuelle.
 
La fonction supporte également un paramètre optionnel `factors`, ainsi qu'un paramètre `quantiles` pour écrêter les intensités avant affichage (voir section [quantile_threshold](#la-fonction-de-seuillage-quantile_threshold)).
 
Les illustrations ci-dessous montrent les différents cas d'usage de la fonction. Les fichiers NIfTI sont issus du template MNI152 fourni par [nilearn](https://nilearn.github.io/), et les tableaux NumPy proviennent de la base de données [BrainWeb](https://brainweb.bic.mni.mcgill.ca/), accessible via la bibliothèque [brainweb-dl](https://github.com/paquiteau/brainweb-dl).

- Image d'un blob (Volume synthétique avec skdata) affiché par Napari :

<div align="center"> 
  <img src="./files/imge_blobs.png" title="Image d'un volume synthétique avec Napari" width="400">
</div>


- Image d'un fichier Numpy arrays (BrainWeb) affiché avec Napari (en 3D) :

<div align="center"> 
  <img src="./files/imge_numpy_1.png" title="Image d'un fichier Nifti affiché avec Napari" width="400">
</div>



- Coupe d'unfichier Numpy arrays (BrainWeb) affiché avec Napari (en 2D) :

<div align="center"> 
  <img src="./files/imge_numpy_2D.png" title="Coupe d'un fichier Numpy arrays affiché avec Napari en 2D" width="400">
</div>


- Image de plusieurs fichiers Numpy arrays (BrainWeb) affichés avec Napari :

<div align="center"> 
  <img src="./files/imge_numpy_2.png" title="Image de plusieurs fichiers Numpy arrays (BrainWeb) affichés avec Napari" width="400">
</div>    

- Images NIfTI et Numpy arrays

<div align="center">
  <img src="./files/imge_nifti_numpy.png" title="Images NIfTI et Numpy arrays" width="400">
</div>

- Exemple de changement de couleur (ici avec un fichier NIfTI)
    <div align="center">
  <img src="./files/imge_nifti_earth.png" title="Changement de couleur dans Napari (coupe 2D avec palette earth gist)" width="400">
</div>
    
- Exemple de changement de texture (ici avec un fichier NIfTI)

    <div align="center">
  <img src="./files/imge_nifti_iso.png" title="Changement de couleur dans Napari (vue 3D avec texture iso)" width="400">
</div>


### La fonction de seuillage `quantile_threshold`
 
Stockée dans `uq.py`, `quantile_threshold` est utilisée optionnellement par `view_napari` pour améliorer le contraste des volumes avant affichage. En IRM, les acquisitions brutes contiennent fréquemment des voxels aberrants — artefacts, fond bruité, pics d'intensité isolés — dont les valeurs extrêmes compriment la plage utile de la colormap et dégradent la lisibilité visuelle du volume. Le seuillage par quantiles résout ce problème : les intensités inférieures au quantile bas `q_low` et supérieures au quantile haut `q_high` sont ramenées aux seuils correspondants, sans modifier les valeurs centrales.
 
La fonction opère indépendamment sur chaque couple `(batch, canal)` du tenseur d'entrée, ce qui la rend compatible avec les conventions de forme `(B, C, H, W)` et `(B, C, D, H, W)` de [DeepInverse](https://deepinv.github.io/deepinv/) et [PyTorch](https://pytorch.org/).

### Le chargement de fichiers IRM avec `load_file`
 
[DeepInverse](https://deepinv.github.io/deepinv/) représente l'ensemble de ses données sous forme de tenseurs PyTorch de forme `(B, C, ...)` et ne fournit pas nativement de chargeur pour les formats de fichiers IRM courants. La fonction `load_file`, stockée dans `load_file.py`, pallie cette limitation en exposant un point d'entrée unique capable de dispatcher vers le bon chargeur selon l'extension du fichier :
 
| Format | Extension | Bibliothèque |
|---|---|---|
| NumPy binaire | `.npy` | [`numpy`](https://numpy.org/) |
| NIfTI‑1/2 | `.nii`, `.nii.gz` | [`nibabel`](https://nipy.org/nibabel/) |
| MINC | `.mnc` | [`nibabel`](https://nipy.org/nibabel/) |
| FreeSurfer | `.mgh`, `.mgz` | [`nibabel`](https://nipy.org/nibabel/) |
 
Dans tous les cas, la fonction retourne un tableau NumPy `float32` de forme `(D, H, W)`, directement utilisable par `view_napari`. Une attention particulière a concerné les fichiers NIfTI : [nibabel](https://nipy.org/nibabel/) stocke les données en convention `(X, Y, Z)` (orientation RAS), tandis que napari attend `(D, H, W)`, soit `(Z, Y, X)`. `load_file` applique donc la transposition pour que ces fichiers soient supportés.

### Tests avant une pull request
 
Les tests sont une exigence formelle de [DeepInverse](https://deepinv.github.io/deepinv/contributing.html) avant toute pull request. Ils sont regroupés dans `test_plot_3D.py` et s'exécutent avec [pytest](https://docs.pytest.org/) :
 
```bash
pytest test_plot_3D.py -v
```
Les tests couvrent les aspects suivants : 

- **Chargement `.npy`** — compatibilité avec le format NumPy natif utilisé dans les pipelines existants.
- **Gestion des erreurs** — `FileNotFoundError` sur chemin inexistant, `ValueError` sur extension non reconnue, `ImportError` explicite lorsque nibabel est absent (simulé via `monkeypatch` sur le flag `_HAS_NIBABEL`).
- **Logique de `view_napari`** — napari est entièrement remplacé par un `MagicMock` injecté dans `sys.modules` au moment de l'import, ce qui permet de tester toute la logique de la fonction (création du viewer, appels à `add_image`, activation de la grille, appel à `napari.run()`) sans ouvrir aucune fenêtre graphique. Sont vérifiés : le nombre d'appels à `add_image`, les arguments `scale` et `translate`, la normalisation des données dans `[0, 1]`, et la levée des exceptions attendues (0 ou 7+ volumes, `factors` de longueur incorrecte).

=> Bullet point de tout ce qui est testé (les grandes lignes, sans entrer dans le détail du code. Donner par exemple des explications du mockup napari, test des différents formats, ...)

## Note sur les commentaires
 
Les fichiers de ce dépôt contiennent des commentaires détaillés en français, destinés à faciliter la lecture par le jury de l'ENSC. Ces commentaires seront retirés lors de la pull request vers DeepInverse, à l'exception de la docstring de `view_napari` — rédigée en anglais dans le style Sphinx/NumPy de la bibliothèque — qui constituera la [documentation officielle de la fonction](https://deepinv.github.io/deepinv/api/deepinv.utils.html) sur le site de DeepInverse.