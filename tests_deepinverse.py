"""
Tests de load_file() et view_napari() avant déploiement dans DeepInverse.

Lancer avec :
    pytest test_plot_3D.py -v

Ce fichier teste deux fonctions :
  - load_file()   : charge un fichier IRM (.npy, NIfTI...) et retourne un np.ndarray (D, H, W)
  - view_napari() : ouvre un viewer napari 3D à partir de fichiers ou d'arrays

Note sur le mock napari
-----------------------
view_napari() ouvre une fenêtre GUI : on remplace napari par un MagicMock
pour tester la logique sans jamais ouvrir d'affichage.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from P2I_deepinverse.load_file import load_file
from P2I_deepinverse.plot_3D import view_napari


# =============================================================================
# Helper
# =============================================================================


def make_random_volume(shape=(16, 32, 32), seed=42) -> np.ndarray:
    """Génère un volume 3D aléatoire reproductible (float32)."""
    rng = np.random.default_rng(seed)
    return rng.random(shape).astype(np.float32)


@pytest.fixture
def tmp(tmp_path):
    return tmp_path


# =============================================================================
# Fixture mock napari
# =============================================================================
# view_napari() appelle napari.Viewer() et napari.run(), ce qui ouvre une
# fenêtre GUI. Pour tester sans affichage, on remplace napari dans sys.modules
# par un MagicMock avant que view_napari() ne l'importe.


@pytest.fixture
def mock_napari_patch():
    mock_napari = MagicMock()
    mock_viewer = MagicMock()
    mock_napari.Viewer.return_value = mock_viewer
    with patch.dict("sys.modules", {"napari": mock_napari}):
        yield mock_napari, mock_viewer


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
# Tests — view_napari (napari mocké)
# =============================================================================


class TestViewNapari:

    def test_single_array(self, mock_napari_patch):
        """Un seul array → Viewer créé en 3D, add_image appelé une fois."""
        mock_napari, mock_viewer = mock_napari_patch
        vol = make_random_volume()
        view_napari(vol)
        mock_napari.Viewer.assert_called_once_with(ndisplay=3)
        mock_viewer.add_image.assert_called_once()

    def test_multiple_arrays_enable_grid(self, mock_napari_patch):
        """Plusieurs arrays → grid activée, add_image appelé autant de fois."""
        mock_napari, mock_viewer = mock_napari_patch
        vols = [make_random_volume() for _ in range(4)]
        view_napari(*vols)
        assert mock_viewer.add_image.call_count == 4

    def test_napari_run_called(self, mock_napari_patch):
        """napari.run() doit être appelé une fois pour démarrer l'event loop."""
        mock_napari, _ = mock_napari_patch
        view_napari(make_random_volume())
        mock_napari.run.assert_called_once()

    def test_zero_files_raises(self, mock_napari_patch):
        """0 argument → ValueError."""
        with pytest.raises(ValueError, match="Expected 1-6"):
            view_napari()

    def test_seven_files_raises(self, mock_napari_patch):
        """7 arguments → ValueError (au-delà du maximum)."""
        vols = [make_random_volume() for _ in range(7)]
        with pytest.raises(ValueError, match="Expected 1-6"):
            view_napari(*vols)

    def test_wrong_factors_length_raises(self, mock_napari_patch):
        """factors doit avoir la même longueur que le nombre de volumes."""
        vol = make_random_volume()
        with pytest.raises(ValueError, match="scale factors"):
            view_napari(vol, factors=[2, 2])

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
        vol = make_random_volume() * 1000
        view_napari(vol)
        data_passed = mock_viewer.add_image.call_args.args[0]
        assert data_passed.max() <= 1.0 + 1e-6
        assert data_passed.min() >= 0.0 - 1e-6
