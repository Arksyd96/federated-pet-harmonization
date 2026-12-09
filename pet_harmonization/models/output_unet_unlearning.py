from collections import deque
import os
from typing import Deque, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchio as tio
import wandb
from monai.networks.blocks import UnetOutBlock
from pytorch_lightning import LightningModule
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchvision.utils import make_grid

from pet_harmonization.models.attention import zero_module
from pet_harmonization.models.base import BasicBlock, BasicDown, BasicUp, UnetBasicBlock, UnetResBlock
from pet_harmonization.models.radiomics_unlearning import (
    DifferentiableHFRadiomicsExtractor,
    RadiomicsDomainClassifier,
)
from pet_harmonization.utils import compute_ssim_loss, dinsdale_confusion_loss, norm_to_suv, suv_to_norm


def _safe_num_groups(channels: int, max_groups: int = 8) -> int:
    g = min(max_groups, channels)
    while channels % g != 0 and g > 1:
        g -= 1
    return g


def _make_gaussian_1d(sigma: float) -> torch.Tensor:
    r = max(1, int(round(2.5 * sigma)))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-0.5 * (t / max(sigma, 1e-4)).pow(2))
    return g / g.sum()


def _apply_separable_gaussian(x: torch.Tensor, gxy: torch.Tensor, gz: Optional[torch.Tensor]) -> torch.Tensor:
    """Filtrage gaussien 3D/2D separable (convolution depthwise, 100% differentiable)."""
    c = x.shape[1]
    gxy = gxy.to(device=x.device, dtype=x.dtype)
    rxy = gxy.numel() // 2
    if x.ndim == 5:
        y = x
        if gz is not None and x.shape[2] > 1:
            gz_t = gz.to(device=x.device, dtype=x.dtype)
            rz = gz_t.numel() // 2
            if rz > 0:
                y = F.pad(y, (0, 0, 0, 0, rz, rz), mode="replicate")
                y = F.conv3d(y, gz_t.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1), groups=c)
        y = F.pad(y, (0, 0, rxy, rxy, 0, 0), mode="replicate")
        y = F.conv3d(y, gxy.view(1, 1, 1, -1, 1).expand(c, 1, 1, -1, 1), groups=c)
        y = F.pad(y, (rxy, rxy, 0, 0, 0, 0), mode="replicate")
        y = F.conv3d(y, gxy.view(1, 1, 1, 1, -1).expand(c, 1, 1, 1, -1), groups=c)
        return y
    y = F.pad(x, (0, 0, rxy, rxy), mode="replicate")
    y = F.conv2d(y, gxy.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    y = F.pad(y, (rxy, rxy, 0, 0), mode="replicate")
    y = F.conv2d(y, gxy.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return y


class OutputSkipGate(nn.Module):
    """Porte d'attention legere (canal + spatiale) sur chaque skip connection du UNet global."""

    def __init__(self, channels: int, spatial_dims: int = 3, reduction: int = 4):
        super().__init__()
        Conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        Pool = nn.AdaptiveAvgPool3d if spatial_dims == 3 else nn.AdaptiveAvgPool2d
        hidden = max(8, channels // reduction)

        self.pool = Pool(1)
        self.channel_gate = nn.Sequential(
            Conv(channels, hidden, kernel_size=1),
            nn.SiLU(),
            Conv(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            Conv(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.channel_gate(self.pool(x)) * self.spatial_gate(x)


class OutputUNet(nn.Module):
    """
    UNet 3D/2D global servant d'encodeur/harmoniseur de bout en bout (x -> x_hat) pour OutputUnlearningUNet :
    - GroupNorm partout (encodeur + bottleneck + decodeur) : zero BatchNorm interne, donc zero derive
      de running-stats entre train/eval et inference deterministe independante de la taille de lot.
    - Conserve toutes les skip connections (y compris s0, indispensable au contraste tumoral / histologie),
      filtrees par OutputSkipGate.
    - Initialisation Gaussienne calibree (std=0.1 sur in_conv, std=0.02 ailleurs).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        spatial_dims: int = 3,
        hidden_channels: List[int] = [32, 64, 128, 256],
        kernel_sizes: List[int] = [3, 3, 3, 3],
        strides: List[Union[int, List[int]]] = [[1, 1, 1], [1, 2, 2], [1, 2, 2], [2, 2, 2]],
        num_res_blocks: int = 1,
        num_groups: int = 8,
        dropout: float = 0.0,
        use_res_block: bool = True,
        learnable_interpolation: bool = True,
        use_skip_gates: bool = True,
        use_residual: bool = False,
        alpha_residual: float = 1.0,
    ):
        super().__init__()
        assert len(hidden_channels) == len(kernel_sizes) == len(strides), (
            "hidden_channels, kernel_sizes et strides doivent avoir la meme longueur."
        )

        self.spatial_dims = spatial_dims
        self.hidden_channels = list(hidden_channels)
        self.strides = list(strides)
        self.depth = len(hidden_channels)
        self.num_groups = int(num_groups)
        self.use_skip_gates = bool(use_skip_gates)
        self.use_residual = bool(use_residual)
        self.alpha_residual = float(alpha_residual)

        ConvBlock = UnetResBlock if use_res_block else UnetBasicBlock
        act_name = ("swish", {})

        def _gn(ch: int):
            return ("group", {"num_groups": _safe_num_groups(ch, self.num_groups), "affine": True})

        # --- Entree ---
        self.in_conv = BasicBlock(
            spatial_dims,
            in_channels,
            hidden_channels[0],
            kernel_size=kernel_sizes[0],
            stride=strides[0],
        )

        # --- Branche descendante ---
        self.enc_levels = nn.ModuleList()
        self.skip_gates = nn.ModuleList()
        self.downs = nn.ModuleList()

        for lvl in range(self.depth - 1):
            in_ch = hidden_channels[lvl - 1] if lvl > 0 else hidden_channels[0]
            out_ch = hidden_channels[lvl]
            blocks = [
                ConvBlock(
                    spatial_dims=spatial_dims,
                    in_channels=in_ch if k == 0 else out_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_sizes[lvl],
                    stride=1,
                    norm_name=_gn(out_ch),
                    act_name=act_name,
                    dropout=dropout,
                    emb_channels=None,
                )
                for k in range(num_res_blocks)
            ]
            self.enc_levels.append(nn.ModuleList(blocks))
            self.skip_gates.append(
                OutputSkipGate(out_ch, spatial_dims=spatial_dims) if self.use_skip_gates else nn.Identity()
            )
            self.downs.append(
                BasicDown(
                    spatial_dims=spatial_dims,
                    in_channels=out_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_sizes[lvl + 1],
                    stride=strides[lvl + 1],
                    learnable_interpolation=learnable_interpolation,
                )
            )

        # --- Bottleneck ---
        bn_in = hidden_channels[-2]
        bn_ch = hidden_channels[-1]
        self.bottleneck = nn.ModuleList([
            ConvBlock(
                spatial_dims=spatial_dims,
                in_channels=bn_in,
                out_channels=bn_ch,
                kernel_size=kernel_sizes[-1],
                stride=1,
                norm_name=_gn(bn_ch),
                act_name=act_name,
                dropout=dropout,
                emb_channels=None,
            ),
            ConvBlock(
                spatial_dims=spatial_dims,
                in_channels=bn_ch,
                out_channels=bn_ch,
                kernel_size=kernel_sizes[-1],
                stride=1,
                norm_name=_gn(bn_ch),
                act_name=act_name,
                dropout=dropout,
                emb_channels=None,
            ),
        ])

        # --- Branche montante ---
        self.ups = nn.ModuleList()
        self.dec_levels = nn.ModuleList()
        for lvl in reversed(range(self.depth - 1)):
            up_in = hidden_channels[lvl + 1]
            skip_ch = hidden_channels[lvl]
            up_stride = strides[lvl + 1]
            self.ups.append(
                BasicUp(
                    spatial_dims=spatial_dims,
                    in_channels=up_in,
                    out_channels=up_in,
                    kernel_size=up_stride,
                    stride=up_stride,
                    learnable_interpolation=learnable_interpolation,
                )
            )
            blocks = [
                ConvBlock(
                    spatial_dims=spatial_dims,
                    in_channels=(up_in + skip_ch) if k == 0 else skip_ch,
                    out_channels=skip_ch,
                    kernel_size=kernel_sizes[lvl],
                    stride=1,
                    norm_name=_gn(skip_ch),
                    act_name=act_name,
                    dropout=dropout,
                    emb_channels=None,
                )
                for k in range(num_res_blocks)
            ]
            self.dec_levels.append(nn.ModuleList(blocks))

        # --- Projection de sortie ---
        self.out_conv = UnetOutBlock(spatial_dims, hidden_channels[0], out_channels, dropout=None)

        self._init_weights()
        if self.use_residual:
            self.out_conv = zero_module(self.out_conv)

    def _init_weights(self):
        for name, m in self.named_modules():
            cname = m.__class__.__name__
            if "Conv" in cname and hasattr(m, "weight") and m.weight is not None:
                std = 0.1 if name.startswith("in_conv") else 0.02
                nn.init.normal_(m.weight.data, mean=0.0, std=std)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias.data)
            elif "Norm" in cname and hasattr(m, "weight") and m.weight is not None:
                nn.init.normal_(m.weight.data, mean=1.0, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias.data)
            elif "Linear" in cname and hasattr(m, "weight") and m.weight is not None:
                nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(x)
        skips: List[torch.Tensor] = []

        for blocks, gate, down in zip(self.enc_levels, self.skip_gates, self.downs):
            for blk in blocks:
                h = blk(h, None)
            skips.append(gate(h))
            h = down(h)

        for blk in self.bottleneck:
            h = blk(h, None)

        for up, blocks, skip in zip(self.ups, self.dec_levels, reversed(skips)):
            h = up(h)
            if h.shape[2:] != skip.shape[2:]:
                mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
                h = F.interpolate(h, size=skip.shape[2:], mode=mode, align_corners=False)
            h = torch.cat([h, skip], dim=1)
            for blk in blocks:
                h = blk(h, None)

        if h.shape[2:] != x.shape[2:]:
            mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            h = F.interpolate(h, size=x.shape[2:], mode=mode, align_corners=False)
        out = self.out_conv(h)
        return (x + self.alpha_residual * out) if self.use_residual else out

    def body_parameters(self) -> List[nn.Parameter]:
        """Tous les parametres du UNet hors out_conv (evite les derives globales de biais SUV en confusion)."""
        params: List[nn.Parameter] = []
        for mod in [self.in_conv, self.enc_levels, self.skip_gates, self.downs, self.bottleneck, self.ups, self.dec_levels]:
            params.extend(mod.parameters())
        return params


class _ResStage(nn.Module):
    """Bloc residuel 3D/2D a BatchNorm (ou GroupNorm) pour PatchResNetDomainClassifier."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Union[int, Tuple[int, ...]],
        spatial_dims: int = 3,
        norm_type: str = "batch",
        num_groups: int = 8,
        use_spectral_norm: bool = False,
    ):
        super().__init__()
        Conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        BN = nn.BatchNorm3d if spatial_dims == 3 else nn.BatchNorm2d

        def _conv(ci, co, k, s, p):
            layer = Conv(ci, co, kernel_size=k, stride=s, padding=p, bias=False)
            return nn.utils.spectral_norm(layer) if use_spectral_norm else layer

        def _norm(ch):
            if norm_type == "batch":
                return BN(ch)
            return nn.GroupNorm(_safe_num_groups(ch, num_groups), ch)

        self.conv1 = _conv(in_ch, out_ch, 3, stride, 1)
        self.norm1 = _norm(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = _conv(out_ch, out_ch, 3, 1, 1)
        self.norm2 = _norm(out_ch)

        needs_proj = (in_ch != out_ch) or (
            any(s != 1 for s in stride) if isinstance(stride, (tuple, list)) else (stride != 1)
        )
        if needs_proj:
            self.shortcut = nn.Sequential(
                _conv(in_ch, out_ch, 1, stride, 0),
                _norm(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.shortcut(x))


class PatchResNetDomainClassifier(nn.Module):
    """
    Classifieur de domaine image-level (PatchResNet3D/2D) applique directement sur l'image harmonisee x_hat :
    - Recoit 2 canaux : [x_hat, hf_gain * (x_hat - Gauss3D(x_hat))] avec hf_gain=10.0 pour equilibrer
      l'amplitude de la bande haute frequence (std ~0.015) avec celle de x_hat (std ~0.14).
    - BatchNorm3d par defaut (indispensable pour preserver l'ecart inter-scanners d'amplitude de bruit
      entre patchs, la ou GroupNorm normalise chaque patch individuellement et efface la signature).
      Le UNet reste 100% GroupNorm (ce classifieur externe est jete a l'inference).
    - Tete MLP legere sans LayerNorm (alignee sur le PatchResNet3D valide du depot).
    """

    def __init__(
        self,
        num_domains: int = 5,
        spatial_dims: int = 3,
        base_channels: int = 32,
        hidden_dim: int = 128,
        norm_type: str = "batch",
        num_groups: int = 8,
        dropout: float = 0.2,
        use_hf_channel: bool = True,
        hf_gain: float = 10.0,
        hf_sigma_xy: float = 1.5,
        hf_sigma_z: float = 1.5,
        use_spectral_norm: bool = False,
    ):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.norm_type = str(norm_type)
        self.use_hf_channel = bool(use_hf_channel)
        self.hf_gain = float(hf_gain)
        Conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        BN = nn.BatchNorm3d if spatial_dims == 3 else nn.BatchNorm2d
        Pool = nn.AdaptiveAvgPool3d if spatial_dims == 3 else nn.AdaptiveAvgPool2d

        if self.use_hf_channel:
            self.register_buffer("_hf_gxy", _make_gaussian_1d(hf_sigma_xy), persistent=False)
            self.register_buffer("_hf_gz", _make_gaussian_1d(hf_sigma_z), persistent=False)

        in_ch = 2 if self.use_hf_channel else 1
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        stem_conv = Conv(in_ch, c1, kernel_size=3, stride=1, padding=1, bias=False)
        if use_spectral_norm:
            stem_conv = nn.utils.spectral_norm(stem_conv)
        stem_norm = BN(c1) if self.norm_type == "batch" else nn.GroupNorm(_safe_num_groups(c1, num_groups), c1)
        self.stem = nn.Sequential(stem_conv, stem_norm, nn.SiLU(inplace=True))

        # Strides adaptes aux patchs 3D (16, 64, 64) : preserve la resolution Z=2mm au debut
        s1 = (1, 2, 2) if spatial_dims == 3 else 2
        s2 = (2, 2, 2) if spatial_dims == 3 else 2
        s3 = (2, 2, 2) if spatial_dims == 3 else 2
        s4 = (2, 2, 2) if spatial_dims == 3 else 2

        self.stages = nn.Sequential(
            _ResStage(c1, c2, stride=s1, spatial_dims=spatial_dims, norm_type=self.norm_type, num_groups=num_groups, use_spectral_norm=use_spectral_norm),
            _ResStage(c2, c3, stride=s2, spatial_dims=spatial_dims, norm_type=self.norm_type, num_groups=num_groups, use_spectral_norm=use_spectral_norm),
            _ResStage(c3, c4, stride=s3, spatial_dims=spatial_dims, norm_type=self.norm_type, num_groups=num_groups, use_spectral_norm=use_spectral_norm),
            _ResStage(c4, c4, stride=s4, spatial_dims=spatial_dims, norm_type=self.norm_type, num_groups=num_groups, use_spectral_norm=use_spectral_norm),
        )

        self.pool = Pool(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, x_hat: torch.Tensor) -> torch.Tensor:
        if self.use_hf_channel:
            low = _apply_separable_gaussian(x_hat, self._hf_gxy, self._hf_gz if self.spatial_dims == 3 else None)
            inp = torch.cat([x_hat, self.hf_gain * (x_hat - low)], dim=1)
        else:
            inp = x_hat
        feat = self.stages(self.stem(inp))
        return self.head(self.pool(feat))


class OutputUNetUnlearning(LightningModule):
    """
    Pipeline Lightning Dinsdale Image-Level (Axe 2) :
    - L'integralite du UNet (OutputUNet, GroupNorm partout) joue le role d'encodeur/harmoniseur global (x -> x_hat).
    - L'unlearning de Dinsdale agit directement sur l'image reconstruite x_hat via :
        1) Un classifieur convolutionnel 3D image-level externe (PatchResNetDomainClassifier, sur [x_hat, HF(x_hat)]),
        2) Le classifieur radiomique differentiable cible Rad27 (DifferentiableHFRadiomicsExtractor + MLP).
    - Stage 1 (Warmup decouple, x_hat.detach() vers les classifieurs) :
        Reconstruction nette (L1 + SSIM) sur tout le UNet + entrainement des classifieurs sur x_hat.detach()
        sans jamais forcer le UNet a amplifier la signature scanner.
    - Stage 2 (Unlearning A/B/C) :
        A. Reconstruction quantitative : L1-GaussIso1.5 en vrai espace SUV + ancres SUVmean/Energy
           (+ optionnellement L1 voxel douce sur les zones chaudes > hot_suv_threshold).
        B. Mise a jour des classifieurs image-level + Rad27 sur x_hat.detach().
        C. Confusion de Dinsdale retropropagee dans tout le UNet (hors out_conv par defaut).
    """

    def __init__(
        self,
        model: OutputUNet,
        num_domains: int = 5,
        # Classifieur image-level (PatchResNet3D)
        img_clf_base_channels: int = 32,
        img_clf_hidden_dim: int = 128,
        img_clf_norm_type: str = "batch",
        img_clf_num_groups: int = 8,
        img_clf_dropout: float = 0.2,
        img_clf_use_hf_channel: bool = True,
        img_clf_hf_gain: float = 10.0,
        img_clf_hf_sigma_xy: Optional[float] = None,
        img_clf_hf_sigma_z: Optional[float] = None,
        img_clf_use_spectral_norm: bool = False,
        img_clf_weight: float = 1.0,
        img_conf_weight: float = 1.0,
        bn_recalib_batches: int = 25,
        # Classifieur radiomique differentiable cible (Rad27)
        use_radiomics_clf: bool = True,
        rad_spatial_mode: str = "hf_6",
        rad_use_fft: bool = False,
        rad_use_soft_glcm: bool = True,
        rad_use_glcm_extended: bool = True,
        rad_use_soft_glrlm: bool = True,
        rad_use_soft_gldm: bool = True,
        rad_use_fo_dispersion: bool = False,
        rad_fo_mode: str = "targeted_4",
        rad_clf_hidden_dim: int = 128,
        rad_clf_weight: float = 1.0,
        rad_conf_weight: float = 1.0,
        rad_body_suv_threshold: float = 0.2,
        # Reconstruction & invariants quantitatifs
        warmup_epochs: int = 20,
        max_epochs: int = 150,
        rec_weight: float = 1.0,
        ssim_weight: float = 0.1,
        stage2_ssim_weight: float = 0.0,
        stage2_lowfreq_weight: float = 1.0,
        lowfreq_mode: str = "gaussian",
        lowfreq_sigma_xy: float = 1.5,
        lowfreq_sigma_z: float = 1.5,
        stage2_l1_weight: float = 0.0,
        stage2_suv_mean_weight: float = 0.20,
        stage2_suv_energy_weight: float = 0.04,
        suv_anchor_body_threshold: float = 0.2,
        # Optimisation Dinsdale (simple et lisible : 1 LR Stage 1, 1 LR Stage 2, 1 LR conf)
        k_conf_steps: int = 1,
        conf_exclude_out_conv: bool = True,
        lr_main: float = 1e-4,
        lr_main_stage2: float = 1e-5,
        lr_dm: Optional[float] = None,
        lr_dm_stage2: Optional[float] = None,
        lr_conf_init: float = 1e-6,
        lr_conf: float = 5e-6,
        conf_ramp_epochs: int = 5,
        weight_decay: float = 1e-6,
        dm_weight_decay: float = 1e-4,
        lambda_composite: float = 0.1,
        suv_global_log_max: float = 6.0,
        **_legacy_kwargs,
    ):
        super().__init__()
        self.model = model
        self.num_domains = int(num_domains)
        self.spatial_dims = model.spatial_dims
        self.warmup_epochs = int(warmup_epochs)
        self.max_epochs = int(max_epochs)
        self.rec_weight = float(rec_weight)
        self.ssim_weight = float(ssim_weight)
        self.stage2_ssim_weight = float(stage2_ssim_weight)
        self.stage2_lowfreq_weight = float(stage2_lowfreq_weight)
        self.lowfreq_mode = str(lowfreq_mode)
        assert self.lowfreq_mode in {"box", "gaussian"}, f"lowfreq_mode inconnu: {self.lowfreq_mode}"
        self.lowfreq_sigma_xy = float(lowfreq_sigma_xy)
        self.lowfreq_sigma_z = float(lowfreq_sigma_z)
        self.stage2_l1_weight = float(stage2_l1_weight)
        self.stage2_suv_mean_weight = float(stage2_suv_mean_weight)
        self.stage2_suv_energy_weight = float(stage2_suv_energy_weight)
        self.suv_anchor_body_threshold = float(suv_anchor_body_threshold)
        self.img_clf_weight = float(img_clf_weight)
        self.img_conf_weight = float(img_conf_weight)
        self.use_radiomics_clf = bool(use_radiomics_clf) and (self.spatial_dims == 3)
        self.rad_clf_weight = float(rad_clf_weight)
        self.rad_conf_weight = float(rad_conf_weight)
        self.k_conf_steps = int(k_conf_steps)
        self.conf_exclude_out_conv = bool(conf_exclude_out_conv)
        self.conf_ramp_epochs = int(conf_ramp_epochs)
        self.weight_decay = float(weight_decay)
        self.dm_weight_decay = float(dm_weight_decay)
        self.lambda_composite = float(lambda_composite)
        self.suv_global_log_max = float(suv_global_log_max)
        self.bn_recalib_batches = int(bn_recalib_batches)

        self.lrs = {
            "main": float(lr_main),
            "main_stage2": float(lr_main_stage2),
            "dm": float(lr_main if lr_dm is None else lr_dm),
            "dm_stage2": float(lr_main_stage2 if lr_dm_stage2 is None else lr_dm_stage2),
            "conf_init": float(lr_conf_init),
            "conf": float(lr_conf),
        }

        # 1. Adversaire image-level externe (PatchResNet3D/2D sur x_hat)
        self.img_domain_classifier = PatchResNetDomainClassifier(
            num_domains=self.num_domains,
            spatial_dims=self.spatial_dims,
            base_channels=img_clf_base_channels,
            hidden_dim=img_clf_hidden_dim,
            norm_type=img_clf_norm_type,
            num_groups=img_clf_num_groups,
            dropout=img_clf_dropout,
            use_hf_channel=img_clf_use_hf_channel,
            hf_gain=img_clf_hf_gain,
            hf_sigma_xy=self.lowfreq_sigma_xy if img_clf_hf_sigma_xy is None else float(img_clf_hf_sigma_xy),
            hf_sigma_z=self.lowfreq_sigma_z if img_clf_hf_sigma_z is None else float(img_clf_hf_sigma_z),
            use_spectral_norm=img_clf_use_spectral_norm,
        )

        # 2. Adversaire radiomique differentiable cible (Rad27 sur x_hat)
        if self.use_radiomics_clf:
            self.radiomics_extractor = DifferentiableHFRadiomicsExtractor(
                suv_global_log_max=self.suv_global_log_max,
                body_suv_threshold=rad_body_suv_threshold,
                spatial_mode=rad_spatial_mode,
                use_fft=rad_use_fft,
                use_soft_glcm=rad_use_soft_glcm,
                use_glcm_extended=rad_use_glcm_extended,
                use_soft_glrlm=rad_use_soft_glrlm,
                use_soft_gldm=rad_use_soft_gldm,
                use_fo_dispersion=rad_use_fo_dispersion,
                fo_mode=rad_fo_mode,
            )
            self.radiomics_classifier = RadiomicsDomainClassifier(
                in_features=self.radiomics_extractor.num_features,
                num_domains=self.num_domains,
                hidden_dim=rad_clf_hidden_dim,
            )
        else:
            self.radiomics_extractor = None
            self.radiomics_classifier = None

        if self.lowfreq_mode == "gaussian":
            self.register_buffer("_lf_gxy", _make_gaussian_1d(self.lowfreq_sigma_xy), persistent=False)
            self.register_buffer("_lf_gz", _make_gaussian_1d(self.lowfreq_sigma_z), persistent=False)

        self._bn_cache: Deque[torch.Tensor] = deque(maxlen=max(1, self.bn_recalib_batches))
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
        self.automatic_optimization = False
        self.save_hyperparameters(ignore=["model"])

    # --- Normalisation SUV <-> [-1, 1] ---
    def _normalize(self, suv: torch.Tensor) -> torch.Tensor:
        return suv_to_norm(suv, log_max=self.suv_global_log_max)

    def _denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        return norm_to_suv(x_norm, log_max=self.suv_global_log_max)

    def _prepare_input(self, suv_source: torch.Tensor) -> torch.Tensor:
        if self.spatial_dims == 2 and suv_source.ndim == 5:
            suv_source = suv_source.squeeze(1)
        return self._normalize(suv_source)

    # --- Pertes de reconstruction & invariants quantitatifs ---
    def _smooth_suv(self, suv: torch.Tensor) -> torch.Tensor:
        if self.lowfreq_mode == "gaussian":
            return _apply_separable_gaussian(suv, self._lf_gxy, self._lf_gz if suv.ndim == 5 else None)
        if suv.ndim == 5:
            kd = 3 if suv.shape[2] >= 3 else 1
            return F.avg_pool3d(suv, (kd, 5, 5), stride=1, padding=(kd // 2, 2, 2))
        return F.avg_pool2d(suv, 5, stride=1, padding=2)

    def _compute_lowfreq_l1(self, x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """L1 basse-frequence calculee en vrai espace SUV (sans biais de Jensen) puis remappee en [-1, 1]."""
        with torch.amp.autocast(device_type=x_hat.device.type, enabled=False):
            u_hat = 0.5 * (x_hat.float() + 1.0) * self.suv_global_log_max
            suv_hat = torch.where(
                u_hat >= 0.0,
                torch.expm1(u_hat.clamp(0.0, self.suv_global_log_max)),
                u_hat,
            )
            with torch.no_grad():
                u_ref = (0.5 * (x.detach().float() + 1.0) * self.suv_global_log_max).clamp(0.0, self.suv_global_log_max)
                suv_ref = torch.expm1(u_ref)

            avg_hat = self._smooth_suv(suv_hat)
            avg_ref = self._smooth_suv(suv_ref)

            log_avg_hat = torch.sign(avg_hat) * torch.log1p(avg_hat.abs())
            log_avg_ref = torch.log1p(avg_ref.clamp(min=0.0))
            norm_avg_hat = 2.0 * (log_avg_hat / self.suv_global_log_max) - 1.0
            norm_avg_ref = 2.0 * (log_avg_ref / self.suv_global_log_max) - 1.0
            return F.l1_loss(norm_avg_hat, norm_avg_ref)

    def _compute_suv_anchors(self, x_hat: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ancres SUVmean (globale + locale glissante) et Energy dans le masque corps."""
        with torch.amp.autocast(device_type=x_hat.device.type, enabled=False):
            suv_hat = torch.expm1(
                (0.5 * (x_hat.float() + 1.0) * self.suv_global_log_max).clamp(0.0, self.suv_global_log_max)
            )
            with torch.no_grad():
                suv_ref = torch.expm1(
                    (0.5 * (x.detach().float() + 1.0) * self.suv_global_log_max).clamp(0.0, self.suv_global_log_max)
                )
                mask = (suv_ref > self.suv_anchor_body_threshold).float()
                reduce_dims = tuple(range(1, mask.ndim))
                m_sum = mask.sum(dim=reduce_dims, keepdim=True)
                mask_safe = torch.where(m_sum < 16.0, torch.ones_like(mask), mask)
                w = mask_safe / (mask_safe.sum(dim=reduce_dims, keepdim=True) + 1e-8)

            mean_hat = (w * suv_hat).sum(dim=reduce_dims)
            mean_ref = (w * suv_ref).sum(dim=reduce_dims)
            loss_mean_patch = ((mean_hat - mean_ref).abs() / (mean_ref + 0.2)).mean()

            if suv_hat.ndim == 5:
                kd = 3 if suv_hat.shape[2] >= 3 else 1
                loc_hat = F.avg_pool3d(suv_hat, (kd, 5, 5), stride=1, padding=(kd // 2, 2, 2))
                loc_ref = F.avg_pool3d(suv_ref, (kd, 5, 5), stride=1, padding=(kd // 2, 2, 2))
            else:
                loc_hat = F.avg_pool2d(suv_hat, 5, stride=1, padding=2)
                loc_ref = F.avg_pool2d(suv_ref, 5, stride=1, padding=2)
            loss_mean_local = (w * ((loc_hat - loc_ref).abs() / (loc_ref + 0.5))).sum(dim=reduce_dims).mean()
            loss_suv_mean = 0.5 * loss_mean_patch + 0.5 * loss_mean_local

            log_hat = torch.log1p(suv_hat)
            log_ref = torch.log1p(suv_ref)
            e_hat = (mask_safe * log_hat.pow(2)).sum(dim=reduce_dims)
            e_ref = (mask_safe * log_ref.pow(2)).sum(dim=reduce_dims)
            loss_suv_energy = (torch.log1p(e_hat) - torch.log1p(e_ref)).abs().mean()
            return loss_suv_mean, loss_suv_energy

    def _compute_rec_loss(
        self, x_hat: torch.Tensor, x: torch.Tensor, is_stage_1: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_l1 = F.l1_loss(x_hat, x)
        active_ssim_w = self.ssim_weight if is_stage_1 else self.stage2_ssim_weight
        if active_ssim_w > 0.0:
            loss_ssim, ssim_score = compute_ssim_loss(x_hat, x, self.ssim)
        else:
            with torch.no_grad():
                loss_ssim, ssim_score = compute_ssim_loss(x_hat.detach(), x, self.ssim)

        zero = torch.zeros((), device=x_hat.device, dtype=torch.float32)
        if is_stage_1:
            loss_rec = loss_l1 + active_ssim_w * loss_ssim
            return loss_rec, loss_l1, ssim_score, zero, zero

        if self.stage2_lowfreq_weight > 0.0:
            loss_rec = self.stage2_lowfreq_weight * self._compute_lowfreq_l1(x_hat, x)
            if self.stage2_l1_weight > 0.0:
                loss_rec = loss_rec + self.stage2_l1_weight * loss_l1
        else:
            loss_rec = loss_l1

        if active_ssim_w > 0.0:
            loss_rec = loss_rec + active_ssim_w * loss_ssim

        if self.stage2_suv_mean_weight > 0.0 or self.stage2_suv_energy_weight > 0.0:
            loss_suv_mean, loss_suv_energy = self._compute_suv_anchors(x_hat, x)
            loss_rec = (
                loss_rec
                + self.stage2_suv_mean_weight * loss_suv_mean
                + self.stage2_suv_energy_weight * loss_suv_energy
            )
        else:
            loss_suv_mean, loss_suv_energy = zero, zero
        return loss_rec, loss_l1, ssim_score, loss_suv_mean, loss_suv_energy

    # --- Scheduling & optimiseurs ---
    def _is_warmup(self) -> bool:
        return self.current_epoch < self.warmup_epochs

    def _all_domain_classifier_parameters(self) -> List[nn.Parameter]:
        params = list(self.img_domain_classifier.parameters())
        if self.radiomics_classifier is not None:
            params.extend(self.radiomics_classifier.parameters())
        return params

    def _confusion_target_parameters(self) -> List[nn.Parameter]:
        if self.conf_exclude_out_conv:
            return self.model.body_parameters()
        return list(self.model.parameters())

    def configure_optimizers(self):
        opt_main = torch.optim.AdamW(self.model.parameters(), lr=self.lrs["main"], weight_decay=self.weight_decay)
        opt_dm = torch.optim.AdamW(
            self._all_domain_classifier_parameters(), lr=self.lrs["dm"], weight_decay=self.dm_weight_decay
        )
        opt_conf = torch.optim.AdamW(
            self._confusion_target_parameters(), lr=self.lrs["conf_init"], weight_decay=self.weight_decay
        )
        return [opt_main, opt_dm, opt_conf]

    def on_train_epoch_start(self):
        self._bn_cache.clear()
        if self._is_warmup():
            return
        opt_main, opt_dm, opt_conf = self.optimizers()
        t_s2 = max(0, self.current_epoch - self.warmup_epochs)
        ramp = min(t_s2 / (self.conf_ramp_epochs - 1), 1.0) if self.conf_ramp_epochs > 1 else 1.0

        new_lr_main = self.lrs["main_stage2"]
        new_lr_dm = self.lrs["dm_stage2"]
        new_lr_conf = self.lrs["conf_init"] + ramp * (self.lrs["conf"] - self.lrs["conf_init"])

        for pg in opt_main.param_groups:
            pg["lr"] = new_lr_main
        for pg in opt_dm.param_groups:
            pg["lr"] = new_lr_dm
        for pg in opt_conf.param_groups:
            pg["lr"] = new_lr_conf

        self.log("debug/lr_main", new_lr_main, on_step=False, on_epoch=True)
        self.log("debug/lr_dm", new_lr_dm, on_step=False, on_epoch=True)
        self.log("debug/lr_conf", new_lr_conf, on_step=False, on_epoch=True)

    def _maybe_cache_bn_batch(self, x: torch.Tensor, batch_idx: int):
        if self.bn_recalib_batches <= 0:
            return
        num_batches = getattr(self.trainer, "num_training_batches", None)
        if not isinstance(num_batches, int) or batch_idx >= num_batches - self.bn_recalib_batches:
            self._bn_cache.append(x.detach().to(device="cpu", dtype=torch.float16))

    @torch.no_grad()
    def _refresh_clf_bn_stats(self):
        """Recalibre les running-stats BatchNorm du classifieur externe (PatchResNet3D) avant validation."""
        if self.bn_recalib_batches <= 0 or len(self._bn_cache) == 0:
            return
        bn_layers = [m for m in self.img_domain_classifier.modules() if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d))]
        if not bn_layers:
            self._bn_cache.clear()
            return

        saved_momentum = {m: m.momentum for m in bn_layers}
        was_unet_train = self.model.training
        was_clf_train = self.img_domain_classifier.training
        for m in bn_layers:
            m.reset_running_stats()
            m.momentum = None

        self.model.eval()
        self.img_domain_classifier.train()
        use_bf16 = (
            self.device.type == "cuda"
            and self.trainer is not None
            and "bf16" in str(getattr(self.trainer, "precision", ""))
        )
        for xb_cpu in self._bn_cache:
            xb = xb_cpu.to(device=self.device, dtype=torch.float32, non_blocking=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    self.img_domain_classifier(self.model(xb))
            else:
                self.img_domain_classifier(self.model(xb))

        for m, mom in saved_momentum.items():
            m.momentum = mom
        self.model.train(was_unet_train)
        self.img_domain_classifier.train(was_clf_train)
        self._bn_cache.clear()

    def on_validation_epoch_start(self):
        if self.trainer is not None and self.trainer.sanity_checking:
            return
        self._refresh_clf_bn_stats()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _log_dict(self, d: Dict[str, torch.Tensor], batch_size: int):
        for k, v in d.items():
            self.log(
                k,
                v,
                prog_bar=(
                    k
                    in {
                        "train/rec_loss",
                        "train/domain_acc",
                        "val/rec_loss",
                        "val/domain_acc",
                        "val/rad_domain_acc",
                        "val/composite_score",
                    }
                ),
                sync_dist=True,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

    def _eval_classifiers(
        self, x_hat: torch.Tensor, x_ref: torch.Tensor, domain_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        img_logits = self.img_domain_classifier(x_hat)
        img_loss = F.cross_entropy(img_logits, domain_labels)
        img_acc = (img_logits.argmax(dim=1) == domain_labels).float().mean()

        if self.use_radiomics_clf:
            rad_feats = self.radiomics_extractor(x_hat, x_ref)
            rad_logits = self.radiomics_classifier(rad_feats)
            rad_loss = F.cross_entropy(rad_logits, domain_labels)
            rad_acc = (rad_logits.argmax(dim=1) == domain_labels).float().mean()
        else:
            rad_logits = rad_loss = rad_acc = None
        return img_logits, img_loss, img_acc, rad_logits, rad_loss, rad_acc

    # --- Boucle d'entrainement ---
    def training_step(self, batch, batch_idx):
        opt_main, opt_dm, opt_conf = self.optimizers()
        suv_source = batch["source"][tio.DATA].float()
        domain_labels = batch["domain_id"]
        x = self._prepare_input(suv_source)
        bs = x.shape[0]
        is_stage_1 = self._is_warmup()

        self._maybe_cache_bn_batch(x, batch_idx)

        if is_stage_1:
            # Stage 1 decouple :
            # - Le UNet apprend une reconstruction fidele x_hat ~= x (sans aucun gradient domain classifier).
            # - PatchResNet3D + Rad27 apprennent a reconnaitre les scanners sur x_hat.detach().
            x_hat = self.model(x)
            loss_rec, loss_l1, ssim_score, _, _ = self._compute_rec_loss(x_hat, x, is_stage_1=True)

            opt_main.zero_grad(set_to_none=True)
            self.manual_backward(self.rec_weight * loss_rec)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            opt_main.step()

            _, img_loss, img_acc, _, rad_loss, rad_acc = self._eval_classifiers(x_hat.detach(), x, domain_labels)
            loss_dm_total = self.img_clf_weight * img_loss
            if rad_loss is not None:
                loss_dm_total = loss_dm_total + self.rad_clf_weight * rad_loss

            opt_dm.zero_grad(set_to_none=True)
            self.manual_backward(loss_dm_total)
            torch.nn.utils.clip_grad_norm_(self._all_domain_classifier_parameters(), max_norm=2.0)
            opt_dm.step()

            logs = {
                "train/rec_loss": loss_rec,
                "train/l1": loss_l1,
                "train/ssim": ssim_score,
                "train/domain_loss": img_loss,
                "train/domain_acc": img_acc,
            }
            if rad_loss is not None:
                logs["train/rad_domain_loss"] = rad_loss
                logs["train/rad_domain_acc"] = rad_acc
            self._log_dict(logs, bs)
            return

        # Stage 2 : Unlearning de Dinsdale Image-Level (A / B / C)
        # Etape A : Reconstruction basse-frequence + ancres SUV sur tout le UNet
        x_hat = self.model(x)
        x_hat_det = x_hat.detach()
        loss_rec, loss_l1, ssim_score, loss_suv_mean, loss_suv_energy = self._compute_rec_loss(
            x_hat, x, is_stage_1=False
        )
        opt_main.zero_grad(set_to_none=True)
        self.manual_backward(self.rec_weight * loss_rec)
        del x_hat
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
        opt_main.step()

        # Etape B : Mise a jour des adversaires image-level (PatchResNet3D + Rad27) sur x_hat detache
        _, img_loss, img_acc, _, rad_loss, rad_acc = self._eval_classifiers(x_hat_det, x, domain_labels)
        del x_hat_det
        loss_dm_total = self.img_clf_weight * img_loss
        if rad_loss is not None:
            loss_dm_total = loss_dm_total + self.rad_clf_weight * rad_loss

        opt_dm.zero_grad(set_to_none=True)
        self.manual_backward(loss_dm_total)
        torch.nn.utils.clip_grad_norm_(self._all_domain_classifier_parameters(), max_norm=2.0)
        opt_dm.step()

        # Etape C : Confusion de Dinsdale sur tout le UNet (adversaires geles en eval())
        dm_params = self._all_domain_classifier_parameters()
        for p in dm_params:
            p.requires_grad = False
        self.img_domain_classifier.eval()
        if self.radiomics_classifier is not None:
            self.radiomics_classifier.eval()

        conf_params = self._confusion_target_parameters()
        loss_conf_img = loss_conf_rad = loss_conf = None
        try:
            for _ in range(self.k_conf_steps):
                x_hat_conf = self.model(x)
                img_logits_conf = self.img_domain_classifier(x_hat_conf)
                loss_conf_img = dinsdale_confusion_loss(img_logits_conf)
                loss_conf = self.img_conf_weight * loss_conf_img
                if self.use_radiomics_clf:
                    rad_feats_conf = self.radiomics_extractor(x_hat_conf, x)
                    rad_logits_conf = self.radiomics_classifier(rad_feats_conf)
                    loss_conf_rad = dinsdale_confusion_loss(rad_logits_conf)
                    loss_conf = loss_conf + self.rad_conf_weight * loss_conf_rad

                opt_conf.zero_grad(set_to_none=True)
                self.manual_backward(loss_conf)
                torch.nn.utils.clip_grad_norm_(conf_params, max_norm=2.0)
                opt_conf.step()
        finally:
            self.img_domain_classifier.train()
            if self.radiomics_classifier is not None:
                self.radiomics_classifier.train()
            for p in dm_params:
                p.requires_grad = True

        logs = {
            "train/rec_loss": loss_rec,
            "train/l1": loss_l1,
            "train/ssim": ssim_score,
            "train/suv_mean_loss": loss_suv_mean,
            "train/suv_energy_loss": loss_suv_energy,
            "train/domain_loss": img_loss,
            "train/domain_acc": img_acc,
            "train/confusion_loss": loss_conf,
            "train/img_confusion_loss": loss_conf_img,
        }
        if rad_loss is not None:
            logs["train/rad_domain_loss"] = rad_loss
            logs["train/rad_domain_acc"] = rad_acc
            logs["train/rad_confusion_loss"] = loss_conf_rad
        self._log_dict(logs, bs)

    def validation_step(self, batch, batch_idx):
        suv_source = batch["source"][tio.DATA].float()
        domain_labels = batch["domain_id"]
        x = self._prepare_input(suv_source)
        bs = x.shape[0]
        is_stage_1 = self._is_warmup()

        x_hat = self.model(x)
        loss_rec, loss_l1, ssim_score, loss_suv_mean, loss_suv_energy = self._compute_rec_loss(
            x_hat, x, is_stage_1=is_stage_1
        )
        img_logits, img_loss, img_acc, rad_logits, rad_loss, rad_acc = self._eval_classifiers(
            x_hat, x, domain_labels
        )
        img_conf = dinsdale_confusion_loss(img_logits)

        logs = {
            "val/rec_loss": loss_rec,
            "val/l1": loss_l1,
            "val/ssim": ssim_score,
            "val/suv_mean_loss": loss_suv_mean,
            "val/suv_energy_loss": loss_suv_energy,
            "val/domain_loss": img_loss,
            "val/domain_acc": img_acc,
            "val/confusion_loss": img_conf,
        }

        eff_dm_acc = img_acc
        if rad_logits is not None:
            rad_conf = dinsdale_confusion_loss(rad_logits)
            logs["val/rad_domain_loss"] = rad_loss
            logs["val/rad_domain_acc"] = rad_acc
            logs["val/rad_confusion_loss"] = rad_conf
            eff_dm_acc = 0.5 * img_acc + 0.5 * rad_acc

        chance = 1.0 / self.num_domains
        if is_stage_1:
            composite = 10.0 + loss_rec + self.lambda_composite * (1.0 - eff_dm_acc).clamp(min=0.0)
        else:
            composite = loss_rec + self.lambda_composite * (eff_dm_acc - chance).clamp(min=0.0)

        logs["val/composite_score"] = composite
        self._log_dict(logs, bs)

        if batch_idx == 0 and self.logger is not None:
            self._log_images(x, x_hat, suv_source)
        return loss_rec

    def on_validation_epoch_end(self):
        self.log("stage", 1.0 if self._is_warmup() else 2.0, sync_dist=True)

        if (
            self.current_epoch == self.warmup_epochs - 1
            and not self.trainer.sanity_checking
            and len(self.trainer.checkpoint_callbacks) > 0
        ):
            metrics = self.trainer.callback_metrics
            rec = float(metrics.get("val/rec_loss", 0.0))
            dm_acc = float(metrics.get("val/domain_acc", 0.0))
            rad_acc = float(metrics.get("val/rad_domain_acc", 0.0))
            fname = f"stage1_final_epoch={self.current_epoch:03d}-rec={rec:.4f}-dm={dm_acc:.3f}-rad={rad_acc:.3f}.ckpt"
            ckpt_dir = os.path.join(self.trainer.default_root_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            self.trainer.save_checkpoint(os.path.join(ckpt_dir, fname))
            self.print(f"\n[OutputUNetUnlearning] Checkpoint pre-unlearning sauvegarde : {fname}")

    def _log_images(self, x_norm: torch.Tensor, x_hat_norm: torch.Tensor, suv_source: torch.Tensor):
        if self.trainer.global_rank != 0:
            return
        suv_pred = self._denormalize(x_hat_norm).float()
        suv_src = suv_source.float()
        if suv_src.ndim == 5:
            mid = suv_src.shape[2] // 2
            src_s = suv_src[:, :, mid, :, :]
            pred_s = suv_pred[:, :, mid, :, :]
        else:
            mid = suv_src.shape[1] // 2
            src_s = suv_src[:, mid : mid + 1, :, :]
            pred_s = suv_pred[:, mid : mid + 1, :, :]

        src_vis = src_s[:8]
        pred_vis = pred_s[:8]
        dmax = max(5.0, float(torch.quantile(src_vis.reshape(-1), 0.995).item()))
        imgs = (torch.cat([src_vis, pred_vis], dim=3) / dmax).clamp(0.0, 1.0)
        grid = make_grid(imgs, nrow=2, padding=2).float()
        grid_u8 = grid.permute(1, 2, 0).mul(255.0).round().clamp(0.0, 255.0).byte().cpu().numpy()
        wandb.log({
            "Validation/Reconstruction": wandb.Image(
                grid_u8,
                caption=f"Gauche: PET Standard | Droite: Output-UNet Harmonise (epoch {self.current_epoch}, dmax={dmax:.1f} SUV)",
            )
        })
