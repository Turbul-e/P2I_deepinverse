import deepinv as dinv
from tqdm import tqdm

import torch


def quantile_threshold(img: torch.Tensor, q_low=0.05, q_high=0.95):
    """
    Valeurs d’image seuillées dans les quantiles q_low et q_high par (B, C).

    Args :
        img (torch.Tensor) : Tenseur d’entrée de forme (B, C, H, W) ou (B, C, D, H, W)
        q_low (flottant) : Quantile inférieur (0,05 par défaut)
        q_high (flottant) : Quantile supérieur (par défaut 0,95)

    Returns :
        torch.Tensor : Tenseur avec des valeurs hors quantiles écrêtées par (B, C).
    """
    assert img.ndim in (
        4,
        5,
    ), "L'input doit être de forme (B, C, H, W) ou (B, C, D, H, W)"
    B, C = img.shape[:2]

    # Aplatit toutes les dimensions spatiales pour le calcul des quantiles (sortie 3D)
    img_flat = img.view(B, C, -1)

    # Compute par quantiles (B, C)
    q_low_vals = torch.quantile(img_flat, q_low, dim=-1, keepdim=True)
    q_high_vals = torch.quantile(img_flat, q_high, dim=-1, keepdim=True)

    # Reshape to broadcast across spatial dims
    spatial_shape = (1,) * (img.ndim - 2)
    q_low_vals = q_low_vals.view(B, C, *spatial_shape)
    q_high_vals = q_high_vals.view(B, C, *spatial_shape)

    # Valeurs de clamp dans les quantiles
    img_clamped = torch.clamp(img, min=q_low_vals, max=q_high_vals)

    return img_clamped
