import deepinv as dinv
from tqdm import tqdm


import torch


def quantile_threshold(img: torch.Tensor, q_low=0.05, q_high=0.95):
    """
    Thresholds image values within the q_low and q_high quantiles per (B, C).
    Args:
        img (torch.Tensor): Input tensor of shape (B, C, H, W) or (B, C, D, H, W)
        q_low (float): Lower quantile (default 0.05)
        q_high (float): Upper quantile (default 0.95)
    Returns:
        torch.Tensor: Tensor with values outside quantiles clipped per (B, C).
    """
    assert img.ndim in (4, 5), "Input must have shape (B, C, H, W) or (B, C, D, H, W)"
    B, C = img.shape[:2]

    # Flatten all spatial dimensions for quantile computation
    img_flat = img.view(B, C, -1)

    # Compute per-(B, C) quantiles
    q_low_vals = torch.quantile(img_flat, q_low, dim=-1, keepdim=True)
    q_high_vals = torch.quantile(img_flat, q_high, dim=-1, keepdim=True)

    # Reshape to broadcast across spatial dims
    spatial_shape = (1,) * (img.ndim - 2)
    q_low_vals = q_low_vals.view(B, C, *spatial_shape)
    q_high_vals = q_high_vals.view(B, C, *spatial_shape)

    # Clamp values within quantiles
    img_clamped = torch.clamp(img, min=q_low_vals, max=q_high_vals)

    return img_clamped
