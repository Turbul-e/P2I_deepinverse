# P2I DeepInverse: 3D MRI Visualization with `view_napari`

> An open-source contribution to [DeepInverse](https://deepinv.github.io/deepinv/), a PyTorch library for solving imaging inverse problems with deep learning.

![3D MRI volume displayed in napari](./files/imge_numpy_1.png)

## Overview

DeepInverse had no way to visualize 3D volumes, which is a real limitation for researchers working with MRI data. This project adds an interactive 3D viewer, `view_napari`, built on [napari](https://napari.org), together with the supporting utilities needed to load and display real-world medical imaging files.

The work was done as a P2I project at ENSC and is prepared as a pull request to the DeepInverse repository.

## Key Features

- **`view_napari`**: displays 1 to 6 volumes in an interactive 3D napari window.
  - Accepts file paths (`str` / `pathlib.Path`), NumPy arrays and PyTorch tensors.
  - Automatically arranges multiple volumes in a centered grid for side-by-side comparison.
  - Optional `factors` parameter and quantile-based contrast clipping.
- **`quantile_threshold`**: clips outlier voxels (artifacts, noisy background) per `(batch, channel)`, compatible with DeepInverse's `(B, C, H, W)` and `(B, C, D, H, W)` conventions.
- **`load_file`**: a single entry point for common MRI formats, returning a `float32` array of shape `(D, H, W)`.

| Format | Extension | Library |
|---|---|---|
| NumPy | `.npy` | numpy |
| NIfTI-1/2 | `.nii`, `.nii.gz` | nibabel |
| MINC | `.mnc` | nibabel |
| FreeSurfer | `.mgh`, `.mgz` | nibabel |

  It also handles the nibabel `(X, Y, Z)` → napari `(Z, Y, X)` axis convention.
- **Automated tests**: pytest suite that mocks napari, so the full viewer logic is tested without opening a GUI.

## Demo

| Synthetic blobs | BrainWeb (3D) | Multiple volumes |
|---|---|---|
| ![](./files/imge_blobs.png) | ![](./files/imge_numpy_1.png) | ![](./files/imge_numpy_2.png) |

| NIfTI + NumPy | Custom colormap | Iso-surface rendering |
|---|---|---|
| ![](./files/imge_nifti_numpy.png) | ![](./files/imge_nifti_earth.png) | ![](./files/imge_nifti_iso.png) |

## Tech Stack

- **Language:** Python
- **Libraries:** PyTorch, NumPy, napari, nibabel
- **Data:** MNI152 template (nilearn), BrainWeb (brainweb-dl)
- **Testing:** pytest, `unittest.mock` / `monkeypatch`

## Getting Started

```bash
git clone https://github.com/Turbul-e/P2I_deepinverse.git
cd P2I_deepinverse
```

Open `demo-view_napari.py`, uncomment the use case you want (synthetic blobs, BrainWeb, or a NIfTI file) and run:

```bash
python demo-view_napari.py
```

### Run the tests

```bash
pytest test_plot_3D.py -v
```

Tests cover `.npy` loading, error handling (`FileNotFoundError`, `ValueError`, missing nibabel), and `view_napari` logic: `add_image` calls, `scale`/`translate` arguments, normalization to `[0, 1]`, and invalid inputs.

## What This Project Demonstrates

- Contributing to a real open-source scientific library and following its contribution requirements (tests, Sphinx/NumPy-style docstrings).
- Working with medical imaging formats and coordinate conventions.
- Designing a clean API that accepts several input types.
- Writing GUI-independent tests through mocking.

## Repository Structure

```
├── demo-view_napari.py           # plotting code
├── uq.py                         # quantile_threshold
├── load_file.py                  # multi-format MRI loader
├── test_plot_3D.py               # pytest suite
├── demo-view_napari.py           # usage examples
└── files/                        # demo images
```

## Author

Lucas Sainte-Croix · [LinkedIn](https://www.linkedin.com/in/lucas-sainte-croix-recherche-cognitique-biomedical/) · [GitHub](https://github.com/Alyaa203)

*Detailed French-language comments are included in the code for the ENSC jury. They will be removed for the pull request, except the English `view_napari` docstring.*