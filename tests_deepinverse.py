"""
Tests de load_file() et view_napari() avant déploiement dans DeepInverse.

Lancer avec :
    pytest test_plot_3D.py -v

Structure générale
------------------
Ce fichier teste deux fonctions :
  - load_file()    : charge un fichier IRM (NIfTI, .npy) et retourne un np.ndarray (D, H, W)
  - view_napari()  : ouvre un viewer napari 3D à partir de fichiers ou d'arrays

Stratégie de test
-----------------
On distingue trois niveaux :

  1. Données synthétiques (générées à la volée)
     Rapides, sans dépendances externes, tournent en CI.
     Utilisées dans : make_random_volume(), fixtures nifti_file, nifti_gz_file, nifti_4d_file.

  2. Données réelles (fichiers IRM fournis manuellement)
     Marquées @pytest.mark.real_data, skippées par défaut en CI.
     Fournir --real-nifti en ligne de commande.

  3. napari entièrement mocké
     view_napari() ouvre une fenêtre GUI : on remplace napari par un MagicMock
     pour tester la logique sans jamais ouvrir d'affichage.
     → fixture mock_napari_patch (patch.dict sur sys.modules)

Dépendances optionnelles
------------------------
nibabel est optionnel. Les tests qui en ont besoin sont décorés avec
@requires_nibabel et skippés automatiquement si la lib n'est pas installée.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# =============================================================================
# Guard pour la dépendance optionnelle nibabel
# =============================================================================
# On tente d'importer nibabel. Si l'import échoue, on pose un flag
# et on définit un marker pytest qui skipera automatiquement les tests concernés.

try:
    import nibabel as nib

    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False

requires_nibabel = pytest.mark.skipif(not HAS_NIBABEL, reason="nibabel not installed")


# =============================================================================
# Imports des modules sous test
# =============================================================================

from P2I_deepinverse.load_file import load_file
from P2I_deepinverse.plot_3D import view_napari


# =============================================================================
# Helpers et fixtures — données synthétiques
# =============================================================================


def make_random_volume(shape=(16, 32, 32), seed=42) -> np.ndarray:
    """Génère un volume 3D aléatoire reproductible (float32)."""
    rng = np.random.default_rng(seed)
    return rng.random(shape).astype(np.float32)


@pytest.fixture
def tmp(tmp_path):
    """Alias court pour tmp_path (dossier temporaire pytest, supprimé après le test)."""
    return tmp_path


# --- Fixtures NIfTI synthétiques -------------------------------------------
# Ces fixtures créent de vrais fichiers .nii / .nii.gz sur disque dans un
# dossier temporaire, en utilisant nibabel pour écrire un fichier valide.
# nibabel attend des données en (X, Y, Z) — on transpose donc avant d'écrire,
# pour que load_file() retranspose et retrouve la shape (D, H, W) d'origine.


@pytest.fixture
def nifti_file(tmp):
    """Fichier .nii minimal avec un volume (16, 32, 32)."""
    pytest.importorskip("nibabel")
    vol = make_random_volume()
    img = nib.Nifti1Image(vol.transpose(2, 1, 0), affine=np.eye(4))
    p = tmp / "test.nii"
    nib.save(img, str(p))
    return p


@pytest.fixture
def nifti_gz_file(tmp):
    """Même chose mais compressé en .nii.gz (double extension à gérer)."""
    pytest.importorskip("nibabel")
    vol = make_random_volume()
    img = nib.Nifti1Image(vol.transpose(2, 1, 0), affine=np.eye(4))
    p = tmp / "test.nii.gz"
    nib.save(img, str(p))
    return p


@pytest.fixture
def nifti_4d_file(tmp):
    """NIfTI 4D (ex: série fMRI) — load_file doit ne retourner que le premier volume."""
    pytest.importorskip("nibabel")
    vol4d = np.random.rand(16, 32, 32, 5).astype(np.float32)
    img = nib.Nifti1Image(vol4d, affine=np.eye(4))
    p = tmp / "test_4d.nii"
    nib.save(img, str(p))
    return p


# --- Fixture données réelles -----------------------------------------------
# Récupère un chemin passé en ligne de commande. Skippée si non fourni.
#
# Usage :
#   pytest test_plot_3D.py -m real_data --real-nifti /path/to/T1.nii.gz
#
# Déclarer l'option dans conftest.py :
#   def pytest_addoption(parser):
#       parser.addoption("--real-nifti", default=None)


@pytest.fixture
def real_nifti(request):
    path = request.config.getoption("--real-nifti", default=None)
    if path is None:
        pytest.skip("--real-nifti not provided")
    return Path(path)


# --- Fixture mock napari ---------------------------------------------------
# Le problème est que view_napari() appelle napari.Viewer() et napari.run(), ce qui ouvre une
# fenêtre GUI. Pour tester sans affichage, on remplace napari dans sys.modules
# par un MagicMock avant que view_napari() ne l'importe.
#
# patch.dict("sys.modules", ...) agit au niveau de l'importeur Python :
# quand view_napari() fait `import napari`, il reçoit notre mock au lieu
# du vrai module.


def _make_mock_napari():
    """Construit un faux napari avec un faux Viewer."""
    mock_napari = MagicMock()
    mock_viewer = MagicMock()
    mock_napari.Viewer.return_value = mock_viewer
    return mock_napari, mock_viewer


@pytest.fixture
def mock_napari_patch():
    mock_napari, mock_viewer = _make_mock_napari()
    with patch.dict("sys.modules", {"napari": mock_napari}):
        yield mock_napari, mock_viewer


# =============================================================================
# Tests de load_file : fichiers NIfTI
# =============================================================================
# On vérifie que load_file() retourne bien un np.ndarray float32 3D avec la
# bonne shape après transposition (X,Y,Z) -> (D,H,W).


class TestLoadFileNifti:

    @requires_nibabel
    def test_nifti_returns_ndarray(self, nifti_file):
        arr = load_file(nifti_file)
        assert isinstance(arr, np.ndarray)

    @requires_nibabel
    def test_nifti_dtype_float32(self, nifti_file):
        arr = load_file(nifti_file)
        assert arr.dtype == np.float32

    @requires_nibabel
    def test_nifti_3d(self, nifti_file):
        arr = load_file(nifti_file)
        assert arr.ndim == 3, f"Expected 3D array, got {arr.ndim}D"

    @requires_nibabel
    def test_nifti_shape_transposed(self, nifti_file):
        """Vérifie que la transposition (X,Y,Z) → (D,H,W) est correcte.
        Le volume a été écrit en (X=32, Y=32, Z=16) dans nibabel,
        on attend donc (D=16, H=32, W=32) en sortie."""
        arr = load_file(nifti_file)
        assert arr.shape == (16, 32, 32)

    @requires_nibabel
    def test_nifti_gz(self, nifti_gz_file):
        """La double extension .nii.gz doit être détectée correctement."""
        arr = load_file(nifti_gz_file)
        assert arr.ndim == 3

    @requires_nibabel
    def test_nifti_4d_returns_first_volume(self, nifti_4d_file):
        """Un NIfTI 4D (fMRI) doit retourner seulement le premier volume 3D."""
        arr = load_file(nifti_4d_file)
        assert arr.ndim == 3, "4D NIfTI should return only the first volume (3D)"

    @requires_nibabel
    def test_nifti_accepts_string_path(self, nifti_file):
        """load_file doit accepter un str en plus d'un Path."""
        arr = load_file(str(nifti_file))
        assert arr.ndim == 3

    @pytest.mark.real_data
    @requires_nibabel
    def test_real_nifti(self, real_nifti):
        arr = load_file(real_nifti)
        assert arr.ndim == 3
        assert arr.dtype == np.float32
        assert arr.min() >= 0.0


# =============================================================================
# Tests — load_file : .npy et gestion des erreurs
# =============================================================================


class TestLoadFileMisc:

    def test_npy_file(self, tmp):
        """Compatibilité avec les fichiers .npy (pipeline existant)."""
        vol = make_random_volume()
        p = tmp / "vol.npy"
        np.save(p, vol)
        arr = load_file(p)
        assert arr.shape == vol.shape
        assert arr.dtype == np.float32

    def test_file_not_found(self, tmp):
        """Un chemin inexistant doit lever FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_file(tmp / "does_not_exist.nii")

    def test_unsupported_extension(self, tmp):
        """Une extension inconnue doit lever ValueError avec un message clair."""
        p = tmp / "scan.xyz"
        p.write_bytes(b"\x00" * 64)
        with pytest.raises(ValueError, match="Unrecognised file format"):
            load_file(p)

    def test_missing_nibabel(self, tmp, monkeypatch):
        """Si nibabel n'est pas installé, un ImportError explicite doit être levé.
        On simule l'absence de nibabel via monkeypatch sur le flag _HAS_NIBABEL."""
        import P2I_deepinverse.load_file as lf_module

        monkeypatch.setattr(lf_module, "_HAS_NIBABEL", False)
        p = tmp / "fake.nii"
        p.write_bytes(b"\x00" * 64)
        with pytest.raises(ImportError, match="nibabel"):
            load_file(p)


# =============================================================================
# Tests — view_napari avec arrays/tenseurs
# =============================================================================


class TestViewNapariWithArrays:
    """Vérifie la logique interne de view_napari sans toucher au filesystem."""

    def test_single_array(self, mock_napari_patch):
        """Un seul array -> Viewer créé en 3D, add_image appelé une fois."""
        mock_napari, mock_viewer = mock_napari_patch
        vol = make_random_volume()
        view_napari(vol)
        mock_napari.Viewer.assert_called_once_with(ndisplay=3)
        mock_viewer.add_image.assert_called_once()

    def test_multiple_arrays_enable_grid(self, mock_napari_patch):
        """Plusieurs arrays -> grid activée, add_image appelé autant de fois."""
        mock_napari, mock_viewer = mock_napari_patch
        vols = [make_random_volume() for _ in range(4)]
        view_napari(*vols)
        assert mock_viewer.add_image.call_count == 4
        assert mock_viewer.grid.enabled is True or mock_viewer.grid.enabled == True

    def test_grid_shape_2(self, mock_napari_patch):
        """Deux volumes -> grid (1, 2), accès à grid.shape sans erreur."""
        mock_napari, mock_viewer = mock_napari_patch
        view_napari(make_random_volume(), make_random_volume())
        mock_viewer.grid.shape  # accédé — ne doit pas lever d'exception

    def test_six_arrays_accepted(self, mock_napari_patch):
        """6 volumes = maximum accepté."""
        mock_napari, mock_viewer = mock_napari_patch
        vols = [make_random_volume() for _ in range(6)]
        view_napari(*vols)
        assert mock_viewer.add_image.call_count == 6

    def test_zero_files_raises(self, mock_napari_patch):
        """0 argument → ValueError."""
        with pytest.raises(ValueError, match="Expected 1-6"):
            view_napari()

    def test_seven_files_raises(self, mock_napari_patch):
        """7 arguments -> ValueError (au-delà du maximum)."""
        mock_napari_patch
        vols = [make_random_volume() for _ in range(7)]
        with pytest.raises(ValueError, match="Expected 1-6"):
            view_napari(*vols)

    def test_wrong_factors_length_raises(self, mock_napari_patch):
        """factors doit avoir la même longueur que le nombre de volumes."""
        vol = make_random_volume()
        with pytest.raises(ValueError, match="scale factors"):
            view_napari(vol, factors=[2, 2])

    def test_napari_run_called(self, mock_napari_patch):
        """napari.run() doit être appelé une fois pour démarrer l'event loop."""
        mock_napari, _ = mock_napari_patch
        view_napari(make_random_volume())
        mock_napari.run.assert_called_once()


# =============================================================================
# Tests — view_napari avec fichiers NIfTI (intégration load_file -> napari)
# =============================================================================


class TestViewNapariWithNiftiFiles:
    """Vérifie que view_napari charge correctement un fichier NIfTI via load_file."""

    @requires_nibabel
    def test_nifti_file_path(self, nifti_file, mock_napari_patch):
        """Le nom du layer napari doit correspondre au stem du fichier."""
        mock_napari, mock_viewer = mock_napari_patch
        view_napari(nifti_file)
        mock_viewer.add_image.assert_called_once()
        call_kwargs = mock_viewer.add_image.call_args.kwargs
        assert call_kwargs.get("name") == nifti_file.stem

    @requires_nibabel
    def test_nifti_gz_file_path(self, nifti_gz_file, mock_napari_patch):
        mock_napari, mock_viewer = mock_napari_patch
        view_napari(nifti_gz_file)
        mock_viewer.add_image.assert_called_once()

    @requires_nibabel
    def test_two_nifti_files_grid(self, nifti_file, nifti_gz_file, mock_napari_patch):
        """Deux fichiers NIfTI → add_image appelé deux fois."""
        mock_napari, mock_viewer = mock_napari_patch
        view_napari(nifti_file, nifti_gz_file)
        assert mock_viewer.add_image.call_count == 2

    @pytest.mark.real_data
    @requires_nibabel
    def test_real_nifti_view(self, real_nifti, mock_napari_patch):
        mock_napari, mock_viewer = mock_napari_patch
        view_napari(real_nifti)
        mock_viewer.add_image.assert_called_once()


# =============================================================================
# Tests — arguments passés à viewer.add_image
# =============================================================================


class TestViewNapariAddImageArgs:
    """Vérifie que add_image reçoit les bons arguments (scale, données normalisées)."""

    def test_scale_applied(self, mock_napari_patch):
        """Le paramètre factors=[2] doit se traduire par scale=(2, 2, 2) dans add_image."""
        mock_napari, mock_viewer = mock_napari_patch
        vol = make_random_volume()
        view_napari(vol, factors=[2])
        kwargs = mock_viewer.add_image.call_args.kwargs
        assert kwargs["scale"] == (2, 2, 2)

    def test_data_normalised_between_0_and_1(self, mock_napari_patch):
        """Les données passées à add_image doivent être normalisées dans [0, 1]."""
        mock_napari, mock_viewer = mock_napari_patch
        vol = make_random_volume() * 1000  # valeurs brutes non normalisées
        view_napari(vol)
        data_passed = mock_viewer.add_image.call_args.args[0]
        assert data_passed.max() <= 1.0 + 1e-6
        assert data_passed.min() >= 0.0 - 1e-6
