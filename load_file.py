import numpy as np
from pathlib import Path

"""
    Utilitaire de chargement de fichiers IRM pour view_napari.

    Ce module expose deux fonctions :
      - _load_nifti(path)  : loader interne pour les formats NIfTI/MINC/MGH
      - load_file(path)    : dispatcher public — détecte le format et appelle le bon loader

    Fonctionnement général
    ----------------------
    load_file() inspecte l'extension du fichier et dispatche vers le loader approprié.
    Le résultat est toujours un np.ndarray float32 de shape (D, H, W), prêt à être
    passé directement à viewer.add_image() dans view_napari.

    Comment fonctionne nibabel
    --------------------------
    nibabel est la bibliothèque de référence en neuroimagerie Python pour lire les
    formats NIfTI, MINC et FreeSurfer (MGH/MGZ).

    Un fichier NIfTI contient deux choses :
      1. Un header (métadonnées : dimensions, résolution des voxels, orientation, etc.)
      2. Un tableau de voxels stocké en ordre (X, Y, Z) selon la convention RAS
         (Right-Anterior-Superior), qui est le standard radiologique.

    nibabel charge le fichier de façon "paresseuse" (lazy) via un objet `dataobj` :
    les données ne sont lues depuis le disque que lorsqu'on appelle np.asanyarray().
    Cela évite de chagrer en mémoire des volumes qu'on ne va pas utiliser.

    Convention d'axes nibabel vs napari :
    -------------------------------------
    nibabel retourne les données en (X, Y, Z) :
        X = axe gauche-droite
        Y = axe antérieur-postérieur
        Z = axe inférieur-supérieur (profondeur)

    napari attend les données en (D, H, W) = (profondeur, hauteur, largeur),
    ce qui correspond à (Z, Y, X) dans la convention RAS.

    On applique donc une transposition (2, 1, 0) pour passer de (X, Y, Z) à (Z, Y, X) :
        data.transpose(2, 1, 0)
        (91, 109, 91) → (91, 109, 91)   # pour le template MNI152 par exemple

    Cas particulier des NIfTI 4D (fMRI)
    -------------------------------------
    Certains fichiers NIfTI sont 4D : (X, Y, Z, T) où T est le temps (volumes fMRI).
    Dans ce cas on ne garde que le premier volume : data[..., 0] avant de transposer.
    """
try:
    import nibabel as nib

    _HAS_NIBABEL = True
except ImportError:
    _HAS_NIBABEL = False


_NIFTI_SUFFIXES = {".nii", ".nii.gz", ".mnc", ".mgh", ".mgz"}


def _load_nifti(path: Path) -> np.ndarray:
    """ """
    if not _HAS_NIBABEL:
        raise ImportError(
            "nibabel is required to load NIfTI/MINC/MGH files.\n"
            "Install it with:  pip install nibabel"
        )

    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    data = data.astype(np.float32)

    # nibabel convention: (X, Y, Z) — transpose en (Z, Y, X) for napari
    if data.ndim == 3:
        data = data.transpose(2, 1, 0)
    elif data.ndim == 4:
        # 4-D NIfTI — keep first volume only
        data = data[..., 0].transpose(2, 1, 0)
    else:
        raise ValueError(
            f"Unsupported NIfTI dimensionality: {data.ndim}D (expected 3 or 4)"
        )

    return data


def load_file(path: str | Path) -> np.ndarray:
    """
    Load an MRI file and return a 3-D float32 numpy
    array with shape (D, H, W), ready for napari.

    Supported inputs
    ----------------
    * NIfTI          : .nii, .nii.gz
    * MINC           : .mnc
    * FreeSurfer     : .mgh, .mgz
    * NumPy          : .npy

    Parameters
    ----------
    path : str | Path
        Path to a file.

    Returns
    -------
    np.ndarray
        float32 array of shape (D, H, W).

    Raises
    ------
    ValueError
        If the format is not recognised.
    ImportError
        If a required optional dependency (nibabel) is missing.
    FileNotFoundError
        If *path* does not exist.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    suffix = path.suffix.lower()

    # handle double extension .nii.gz
    if path.name.endswith(".nii.gz"):
        suffix = ".nii.gz"

    #  NIfTI / MINC / MGH
    if suffix in _NIFTI_SUFFIXES:
        return _load_nifti(path)

    #  NumPy (legacy support)
    if suffix == ".npy":
        return np.load(path).astype(np.float32)

    raise ValueError(
        f"Unrecognised file format: '{path.suffix}'\n"
        f" Supported formats: NIfTI (.nii/.nii.gz), MINC (.mnc), "
        f" FreeSurfer (.mgh/.mgz), NumPy (.npy). "
    )
