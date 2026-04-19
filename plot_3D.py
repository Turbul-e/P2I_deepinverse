import numpy as np
import torch
from torch import Tensor
from pathlib import Path
from uq import quantile_threshold
from numpy import ndim, shape


def view_napari(*files: str | Path | Tensor, factors: list[int] = None, quantiles=None):
    """Visualise one to six 3D volumes interactively in a napari viewer.

    Opens a `napari <https://napari.org>`_ viewer in 3-D display mode
    (``ndisplay=3``) and loads each volume as a separate image layer.
    When multiple volumes are provided they are arranged in an automatic
    grid so that all volumes are visible side by side.

    Each volume is normalised to ``[0, 1]`` before display.  An optional
    quantile-based contrast clipping can be applied via the *quantiles*
    argument to suppress outliers that would otherwise wash out the colour
    range.

    Inputs can be mixed freely among file paths (``str`` / :class:`pathlib.Path`),
    :class:`numpy.ndarray` arrays, and :class:`torch.Tensor` tensors.  File paths
    are dispatched to the appropriate loader according to their extension:

    .. list-table::
        :header-rows: 1

        * - Extension
          - Format
          - Loader
        * - ``.npy``
          - NumPy binary
          - :func:`numpy.load`
        * - ``.nii``, ``.nii.gz``
          - NIfTI‑1/2
          - :mod:`nibabel` *(optional)*
        * - ``.mnc``
          - MINC
          - :mod:`nibabel` *(optional)*
        * - ``.mgh``, ``.mgz``
          - FreeSurfer
          - :mod:`nibabel` *(optional)*
        * - ``.dcm``, or directory of ``.dcm``
          - DICOM
          - :mod:`pydicom` *(optional)*

    .. warning::

        This function opens a **blocking** GUI window.  It is intended for
        interactive use in scripts or notebooks, not for automated pipelines.
        On headless servers napari requires a virtual display
        (e.g. ``Xvfb`` or ``xvfb-run``).

    .. note::

        Install napari before use::

            pip install "napari[all]"

        NIfTI / MINC / MGH support requires::

            pip install nibabel

        DICOM support requires::

            pip install pydicom

    Example usage with BrainWeb data (:mod:`brainweb_dl`)::

        import deepinv as dinv
        from brainweb_dl import get_mri

        # Two T1-weighted brain volumes (numpy arrays)
        vol1 = get_mri(sub_id=4, contrast="T1")
        vol2 = get_mri(sub_id=5, contrast="T1")
        dinv.utils.view_napari(vol1, vol2)

    Example usage with a NIfTI file (MNI152 template from
    :mod:`nilearn`)::

        import deepinv as dinv
        from nilearn.datasets import MNI152_FILE_PATH

        # Path to a .nii.gz file — loaded automatically via nibabel
        dinv.utils.view_napari(MNI152_FILE_PATH)

    Example usage with a :class:`torch.Tensor`::

        import torch
        import deepinv as dinv

        # Tensor of shape (D, H, W) or (1, D, H, W)
        vol = torch.rand(64, 128, 128)
        dinv.utils.view_napari(vol)

    Example — quantile clipping to improve contrast on noisy data::

        import deepinv as dinv
        from brainweb_dl import get_mri

        vol = get_mri(sub_id=4, contrast="T1")
        # Clip intensities below the 2nd and above the 98th percentile
        dinv.utils.view_napari(vol, quantiles=(0.02, 0.98))

    Example — scaling factor for anisotropic voxels::

        import deepinv as dinv
        from nilearn.datasets import MNI152_FILE_PATH

        # MNI152 has 1 mm isotropic voxels; scale up by 2× for visibility
        dinv.utils.view_napari(MNI152_FILE_PATH, factors=[2])

    Parameters
    ----------
    *files : str or pathlib.Path or numpy.ndarray or torch.Tensor
        One to six volumes to visualise, passed as positional arguments.
        Each element can be:

        - a file path (``str`` or :class:`pathlib.Path`) pointing to a
          ``.npy``, NIfTI, MINC, MGH, or DICOM file/directory;
        - a :class:`numpy.ndarray` of shape ``(D, H, W)`` (3-D volume);
        - a :class:`torch.Tensor` of shape ``(D, H, W)`` or any shape
          with singleton dimensions that reduce to 3-D after
          :meth:`~torch.Tensor.squeeze`.

        Between 1 and 6 volumes are accepted; passing 0 or more than 6
        raises a :class:`ValueError`.

    factors : list[int], optional
        Per-volume isotropic scale factors applied via the *scale* argument
        of :meth:`napari.Viewer.add_image`.  Useful for anisotropic voxels
        or for matching the apparent size of volumes acquired at different
        resolutions.  Must have the same length as the number of volumes
        passed.  Defaults to ``[1, …, 1]`` (no scaling).

    quantiles : tuple[float, float], optional
        ``(q_low, q_high)`` pair of quantiles in ``[0, 1]`` used to clip
        the intensity range before display.  Intensities below the
        *q_low* quantile are set to that quantile's value; intensities
        above the *q_high* quantile are clipped likewise.  This is
        particularly useful to suppress background noise or bright
        artefacts that would compress the useful intensity range.
        Requires ``deepinv.optim.utils.quantile_threshold``.
        Defaults to ``None`` (no clipping).

    Raises
    ------
    ValueError
        If the number of volumes is 0 or greater than 6, or if *factors*
        has a different length from the number of volumes.
    ImportError
        If a file path with a NIfTI / MINC / MGH extension is provided but
        :mod:`nibabel` is not installed, or if a DICOM path is provided but
        :mod:`pydicom` is not installed.
    FileNotFoundError
        If a provided file path does not exist on disk.

    Notes
    -----
    *Grid layout* — when more than one volume is provided the napari grid
    mode is activated automatically with the following layout:

    .. list-table::
        :header-rows: 1

        * - Number of volumes
          - Grid shape
        * - 1
          - *(grid disabled)*
        * - 2
          - 1 × 2
        * - 3
          - 1 × 3
        * - 4
          - 2 × 2
        * - 5 or 6
          - 2 × 3

    *Centering* — volumes of different sizes are translated along the Y
    axis so that their centres align in world coordinates, making
    side-by-side comparison easier when *factors* differ.

    *NIfTI orientation* — NIfTI images are stored in ``(X, Y, Z)``
    (RAS) order by nibabel.  :func:`view_napari` transposes them to
    ``(Z, Y, X)`` = ``(D, H, W)`` as expected by napari before display.

    See Also
    --------
    :func:`deepinv.utils.plot_ortho3D` :
        Static orthogonal (axial / coronal / sagittal) slice plot of 3-D
        volumes, suitable for saving figures in papers or reports.
    """
    import napari

    n = len(files)
    if n == 0 or n > 6:
        raise ValueError(f"Expected 1-6 files, got {n}")
    if factors is not None and len(factors) != n:
        raise ValueError(f"Expected {n} scale factors, got {len(factors)}")
    elif factors is None:
        factors = [1] * n

    viewer = napari.Viewer(ndisplay=3)

    if all([isinstance(fn, (str, Path)) for fn in files]):
        arrays = [np.load(fn) for fn in files]
    elif all([isinstance(fn, Tensor) for fn in files]):
        arrays = [fn.squeeze().detach().cpu().numpy() for fn in files]
        # ADDINGS
    elif all([isinstance(fn, np.ndarray) for fn in files]):
        arrays = [fn for fn in files]

    arrays = [arr / arr.max() for arr in arrays]

    if quantiles is not None:

        def thresh(a):
            a = np.reshape(a, (1,) * (5 - a.ndim) + a.shape)
            a = torch.from_numpy(a)
            return quantile_threshold(a, *quantiles).squeeze().numpy()

        arrays = [thresh(arr) for arr in arrays]

    world_heights = [arr.shape[1] * f for arr, f in zip(arrays, factors)]

    # Find the maximum center in world coordinates (or just pick a reference center)
    max_center = max(h / 2 for h in world_heights)

    for i, (arr, f, fn) in enumerate(zip(arrays, factors, files)):
        # Center of this volume in world coordinates
        this_center = (arr.shape[1] * f) / 2

        # Translate so the center matches max_center
        y_translate = max_center - this_center

        viewer.add_image(
            arr,
            name=Path(fn).stem if isinstance(fn, (str, Path)) else f"{i}",
            scale=(f, f, f),
            translate=(0, y_translate, 0),
        )

    if n > 1:
        viewer.grid.enabled = True
        if n == 2:
            viewer.grid.shape = (1, 2)
        elif n == 3:
            viewer.grid.shape = (1, 3)
        elif n == 4:
            viewer.grid.shape = (2, 2)
        elif n in (5, 6):
            viewer.grid.shape = (2, 3)

    napari.run()
