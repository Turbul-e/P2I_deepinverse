import numpy as np
from skimage import data
import napari
from napari import Viewer
import torch
import plot_3D
from plot_3D import view_napari
from brainweb_dl import get_mri
import deepinv as dinv
import os

# print(os.getcwd())

# from pathlib import Path
# print(list(Path("data/brainweb").glob("*.nii.gz")))  # doit retourner une liste non vide


"""dataset = dinv.datasets.ImageFolder(
    "data/brainweb",
    x_path="*.nii.gz",  # Tous les sujets en nifti
    loader=lambda f: get_mri(  # f = objet path vers fichier nii.gz
        int(f.stem[7:9]),  # Prends les ID de 7 et 8
        contrast="T1",  # pondération T1
        brainweb_dir="data/brainweb",
    ),
    transform=lambda x: torch.from_numpy(x).unsqueeze(0)
    / 4095,  # transformation en array numpy 3D
)"""

data = get_mri(sub_id=44, contrast="T1")

viewer = napari.view_image(data, ndisplay=3)
napari.run()  # starts the event loop and displays the viewer

""" TESTS AVEC LA FONCTION DE WANG

plot_3D.view_napari("valid_x.npy")  # IMPORTANT -> indice sur où mettre le code
np.save("valid_x.npy", arr)
view_napari("valid_x.npy")


volume_3d = data.binary_blobs(length=64, n_dim=3, volume_fraction=0.1).astype(float)

view_napari(volume_3d)  # run pas, demande Path et pb import view_napari
"""

""" TESTS AVEC BLOBS
 batch = np.stack([volume_3d, volume_3d[::-1]], axis=0)  # shape (2, 64, 64, 64)
viewer = napari.view_image(
    batch, ndisplay=3
)  # Napari l’affiche en traitant la première dimension comme canal/batch
napari.run() """

""" # Générer un volume 3D de test

# Option simple : crée un viewer et ajoute l'image en 3D
viewer = napari.view_image(volume_3d, ndisplay=3)
napari.run() """
