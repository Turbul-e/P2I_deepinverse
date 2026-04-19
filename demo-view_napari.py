"""
Démonstration de la fonction view_napari, implémentée dans DeepInverse.
Cette démonstration suit la progression logique de mon travail :
    1. On commence par des blobs synthétiques,
    2. Puis des numpy arrays,
    3. Et enfin des fichiers NIfTI.

Dépendances :
    pip install napari[all] nilearn brainweb-dl

Afin de lancer le code de démo, il est vivement conseillé d'enlever
les commentaires avant les appel aux fonctions "napari.view_image",
"napari.run", ou encore la fonction "view_napari".
Attention à bien séparer les fonction : "napari.run" est une fonction de base de Napari
qui lui permet d'ouvrir et d'afficher le viewer, à ne pas confondre avec la fonction "view_napari"
qui a été développée dans le cadre de ce présent P2I.
"""

import numpy as np
from skimage import data as skdata

# from deepinv import view_napari
from P2I_deepinverse.plot_3D import view_napari
from P2I_deepinverse.load_file import load_file


# =============================================================================
# ÉTAPE 1 — Blobs
# C'est le point de départ dans ma démarche : je génère des volumes 3D artificiels
# grâce à scikit-image (aka skdata) pour vérifier que napari s'ouvre
# et affiche correctement des données basiques.
# =============================================================================

volume_3d = skdata.binary_blobs(length=64, n_dim=3, volume_fraction=0.1).astype(float)

# Test de Napari :
# viewer = napari.view_image(data, ndisplay=3)
# napari.run()

# Test de view_napari :
# view_napari(volume_3d)

# Test d'affichage de deux volumes côte à côte
volume_3d_inv = volume_3d[::-1].copy()
# view_napari(volume_3d, volume_3d_inv)


# =============================================================================
# ÉTAPE 2 — Numpy arrays (données BrainWeb)
# On charge de vraies données IRM simulées depuis la base de donnée BrainWeb
# via brainweb-dl.
# Les données sont retournées directement sous forme de numpy array.
# =============================================================================

from brainweb_dl import get_mri

data1 = get_mri(sub_id=44, contrast="T1")
data2 = get_mri(sub_id=43, contrast="T1")

# Affichage d'un seul sujet
# view_napari(data1)

# Affichage de deux sujets côte à côte
# view_napari(data1, data2)


# =============================================================================
# ÉTAPE 3 — Fichiers NIfTI
# On charge un vrai fichier .nii.gz via la fonction load_file, qui gère la
# transposition nibabel (X,Y,Z) -> (D,H,W) attendue par napari.
# Ici on utilise le template MNI152 fourni avec nilearn (donc il n'y a pas de
# téléchargement à faire).
# =============================================================================

from nilearn.datasets import MNI152_FILE_PATH

arr = load_file(MNI152_FILE_PATH)

# Affichage du template MNI152
# view_napari(arr)

# Comparaison NIfTI et BrainWeb dans la même fenêtre
# view_napari(arr, data1)
