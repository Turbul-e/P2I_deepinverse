import numpy as np
import torch
from torch import Tensor
from pathlib import Path


def view_napari(*files: str | Path | Tensor, factors: list[int] = None, quantiles=None):
    """View Chipiron experiment npys with napari.

    Install napari with `pip install "napari[all]"`.

    :param str, Path, torch.Tensor files: either filenames or arrays/tensors passed as args, accepts 1 to 4.
        Or pass in tensors to visualise directly from tensors, must be 3D with
        optional singleton dims.
    :param list[int] factors: optionally specify list of factors to scale up, must be same length as filenames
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

    arrays = [arr / arr.max() for arr in arrays]

    if quantiles is not None:
        from ram import quantile_threshold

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
