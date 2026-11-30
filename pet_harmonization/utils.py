import random
from typing import Callable, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import torchio as tio
from torch.utils.data import DataLoader
from tqdm import tqdm


def set_seed(seed: int, deterministic: bool = False, workers: bool = False):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    pl.seed_everything(seed, workers=workers)
    print(f"Deterministic set to {deterministic}")


# =============================================================================
# Primitives critiques partagees entre toutes les methodes d'harmonisation
# =============================================================================

def suv_to_norm(suv: torch.Tensor, log_max: float = 6.0) -> torch.Tensor:
    """Normalisation SUV quantitative partagee : log1p(SUV) -> [-1, 1]."""
    log = torch.log1p(suv.clamp(min=0.0))
    return 2.0 * (log.clamp(0.0, log_max) / log_max) - 1.0


def norm_to_suv(x_norm: torch.Tensor, log_max: float = 6.0) -> torch.Tensor:
    """Denormalisation inverse : [-1, 1] -> SUV."""
    log = 0.5 * (x_norm.clamp(-1.0, 1.0) + 1.0) * log_max
    return torch.expm1(log)


def dinsdale_confusion_loss(logits: torch.Tensor) -> torch.Tensor:
    """Perte de confusion de Dinsdale : pousse le classifieur de domaine vers la distribution uniforme."""
    probs = F.softmax(logits, dim=1)
    return -torch.log(probs + 1e-8).mean()


def compute_ssim_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    ssim_metric,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calcule (1 - SSIM, SSIM) en float32 sur des tenseurs normalises dans [-1, 1].
    Pour les volumes 5D (B, C, D, H, W), evalue le SSIM 2D moyenne sur toutes les coupes D
    (rapide, stable en bf16-mixed et independant de la profondeur du patch).
    """
    x_01 = ((x.clamp(-1.0, 1.0) + 1.0) / 2.0).float()
    x_hat_01 = ((x_hat.clamp(-1.0, 1.0) + 1.0) / 2.0).float()
    if x_01.ndim == 5:
        b, c, d, h, w = x_01.shape
        x_2d = x_01.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        xh_2d = x_hat_01.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        score = ssim_metric(xh_2d, x_2d)
    else:
        score = ssim_metric(x_hat_01, x_01)
    return 1.0 - score, score


def infer_volume_hann(
    subject: tio.Subject,
    predict_patch_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    spatial_dims: int = 3,
    patch_size: Tuple[int, int, int] = (16, 64, 64),
    patch_overlap: Tuple[int, int, int] = (8, 32, 32),
    patch_batch_size: int = 8,
    desc: str = "Inference",
    empty_threshold: float = 1e-3,
) -> tio.ScalarImage:
    """
    Inference corps entier par fenetre glissante 3D + agregation ponderee de Hann.
    predict_patch_fn recoit un lot de patchs SUV bruts sur `device` et retourne
    les patchs harmonises en SUV bruts (meme forme).
    """
    grid_sampler = tio.data.GridSampler(subject, patch_size, patch_overlap)
    patch_loader = DataLoader(grid_sampler, batch_size=patch_batch_size, num_workers=0)
    aggregator = tio.data.GridAggregator(grid_sampler, overlap_mode="hann")

    with torch.inference_mode():
        for patch_batch in tqdm(patch_loader, desc=desc, leave=False):
            locations = patch_batch[tio.LOCATION]
            patch_tio = patch_batch["source"][tio.DATA].to(device).float()
            patch_src = patch_tio.squeeze(1) if spatial_dims == 2 else patch_tio

            if patch_src.mean() < empty_threshold:
                aggregator.add_batch(torch.zeros_like(patch_tio).cpu(), locations)
                continue

            patch_pred = predict_patch_fn(patch_src)
            patch_pred_tio = patch_pred.unsqueeze(1) if spatial_dims == 2 else patch_pred
            aggregator.add_batch(patch_pred_tio.cpu(), locations)

    recon_tensor = aggregator.get_output_tensor()
    return tio.ScalarImage(tensor=recon_tensor, affine=subject["source"].affine)


# =============================================================================
# Utilitaires generaux
# =============================================================================

def parse_dtype(dtype: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "int16": torch.int16,
        "int32": torch.int32,
        "int64": torch.int64,
    }
    if dtype not in mapping:
        raise ValueError(f"Invalid dtype: {dtype}")
    return mapping[dtype]


def kl_gaussians(mean1, logvar1, mean2, logvar2):
    """Compute the KL divergence between two gaussians."""
    return 0.5 * (logvar2 - logvar1 + torch.exp(logvar1 - logvar2) + torch.pow(mean1 - mean2, 2) * torch.exp(-logvar2) - 1.0)


def dice_score(pred_mask, true_mask):
    intersection = (pred_mask * true_mask).sum()
    union = pred_mask.sum() + true_mask.sum()
    return (2 * intersection + 1e-8) / (union + 1e-8)


def root_mean_squared_error(pred, true):
    """Compute the RMSE between two tensors."""
    return torch.sqrt(torch.mean((pred - true) ** 2))


def continuous_nll_loss(prediction, target):
    assert torch.all((prediction >= 0) & (prediction <= 1)), "Les predictions doivent etre des probabilites (entre 0 et 1)"
    assert torch.all((target >= 0) & (target <= 1)), "Les cibles doivent etre des probabilites (entre 0 et 1)"
    return -(target * torch.log(prediction + 1e-10)).mean()


def kl_divergence(p: torch.Tensor, q: torch.Tensor, epsilon: float = 1e-8):
    p = p / (p.sum(dim=(-2, -1), keepdim=True) + epsilon)
    q = q / (q.sum(dim=(-2, -1), keepdim=True) + epsilon)
    q = q.clamp(min=epsilon)
    p = p.clamp(min=epsilon)
    kl = (p * (p.log() - q.log())).sum(dim=(-2, -1))
    return kl.mean() if kl.dim() > 0 else kl
