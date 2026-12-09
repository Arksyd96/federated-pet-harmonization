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
    CrossCenterContrastiveAlignment,
    DifferentiableHFRadiomicsExtractor,
    RadiomicsDomainClassifier,
)
from pet_harmonization.utils import compute_ssim_loss, dinsdale_confusion_loss, norm_to_suv, suv_to_norm


class SkipGate(nn.Module):
    """Porte d'attention legere (canal + spatiale) filtrant chaque skip connection avant le decodeur."""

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
        w_c = self.channel_gate(self.pool(x))
        w_s = self.spatial_gate(x)
        return x * w_c * w_s


class ScaleDomainClassifier(nn.Module):
    """
    Classifieur de domaine par echelle, directement aligne sur le classifieur valide du VAE :
    - Tete MLP 2 couches avec LayerNorm + SiLU (sans Dropout) apres AdaptiveAvgPool.
    - Sur l'echelle la plus superficielle (s0, sortie apres un seul bloc residuel), un mini-extracteur
      convolutif (2 convolutions stridees + GroupNorm + SiLU, sans BatchNorm interne pour eviter toute
      derive de stats eval() pendant le Stage 2) capte les textures locales (PSF, bruit haute frequence)
      avant le pooling global.
    """

    def __init__(
        self,
        channels: int,
        num_domains: int,
        hidden_dim: int = 256,
        spatial_dims: int = 3,
        use_pre_conv: bool = False,
        pre_conv_channels: int = 64,
    ):
        super().__init__()
        Conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        Pool = nn.AdaptiveAvgPool3d if spatial_dims == 3 else nn.AdaptiveAvgPool2d

        if use_pre_conv:
            g = min(8, pre_conv_channels)
            while pre_conv_channels % g != 0 and g > 1:
                g -= 1
            stride1 = (1, 2, 2) if spatial_dims == 3 else 2
            stride2 = (2, 2, 2) if spatial_dims == 3 else 2
            self.pre_conv = nn.Sequential(
                Conv(channels, pre_conv_channels, kernel_size=3, stride=stride1, padding=1, bias=False),
                nn.GroupNorm(g, pre_conv_channels),
                nn.SiLU(),
                Conv(pre_conv_channels, pre_conv_channels, kernel_size=3, stride=stride2, padding=1, bias=False),
                nn.GroupNorm(g, pre_conv_channels),
                nn.SiLU(),
            )
            in_dim = pre_conv_channels
        else:
            self.pre_conv = nn.Identity()
            in_dim = channels

        self.pool = Pool(1)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(self.pool(self.pre_conv(feat)))


class SkipUNet(nn.Module):
    """
    UNet 3D/2D pour l'harmonisation par unlearning multi-echelles (Dinsdale).
    - Encodeur en BatchNorm par defaut (preserve la signature inter-scanners pour les classifieurs,
      comme dans ContentStyleEncoder du VAE).
    - Decodeur en GroupNorm par defaut (evite les pics de running-stats BatchNorm en validation et
      empeche le decodeur de reinjecter des stats de lot specifiques au scanner).
    - Initialisation Gaussienne (std=0.02, avec std=0.1 sur in_conv pour eviter l'effondrement de
      running_var=1e-6 dans le premier BatchNorm) comme dans ContentStyleEncoder.
    - Skip connections filtrees par SkipGate avant concatenation au decodeur.
    - Compatible strides anisotropes 3D (ex: [[1,1,1],[1,2,2],[1,2,2],[2,2,2]] pour 16x64x64)
      ou isotropes ([[1,1,1],[2,2,2],[2,2,2],[2,2,2]] pour 64x64x64).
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
        norm_type: str = "batch",
        decoder_norm_type: Optional[str] = "group",
        num_groups: int = 8,
        dropout: float = 0.0,
        use_res_block: bool = True,
        learnable_interpolation: bool = True,
        use_skip_gates: bool = True,
        skip_start_level: int = 0,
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
        self.norm_type = norm_type
        self.decoder_norm_type = decoder_norm_type or norm_type
        self.use_skip_gates = use_skip_gates
        self.skip_start_level = int(skip_start_level)
        assert 0 <= self.skip_start_level <= self.depth - 1, (
            f"skip_start_level doit etre dans [0, {self.depth - 1}], recu {self.skip_start_level}."
        )
        self.use_residual = use_residual
        self.alpha_residual = alpha_residual

        ConvBlock = UnetResBlock if use_res_block else UnetBasicBlock
        act_name = ("swish", {})

        def _norm(ch: int, kind: str):
            if kind == "batch":
                return ("batch", {"affine": True})
            if kind == "group":
                g = min(num_groups, ch)
                while ch % g != 0 and g > 1:
                    g -= 1
                return ("group", {"num_groups": g, "affine": True})
            raise ValueError(f"Type de normalisation inconnu : {kind} (attendu: 'batch' ou 'group')")

        # --- Entree ---
        self.in_conv = BasicBlock(
            spatial_dims, in_channels, hidden_channels[0],
            kernel_size=kernel_sizes[0], stride=strides[0],
        )

        # --- Encodeur (depth - 1 niveaux de skip) ---
        self.enc_levels = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.skip_gates = nn.ModuleList()

        for lvl in range(self.depth - 1):
            in_ch = hidden_channels[lvl - 1] if lvl > 0 else hidden_channels[0]
            out_ch = hidden_channels[lvl]
            blocks = []
            for k in range(num_res_blocks):
                blocks.append(
                    ConvBlock(
                        spatial_dims=spatial_dims,
                        in_channels=in_ch if k == 0 else out_ch,
                        out_channels=out_ch,
                        kernel_size=kernel_sizes[lvl],
                        stride=1,
                        norm_name=_norm(out_ch, self.norm_type),
                        act_name=act_name,
                        dropout=dropout,
                        emb_channels=None,
                    )
                )
            self.enc_levels.append(nn.ModuleList(blocks))
            has_skip = lvl >= self.skip_start_level
            self.skip_gates.append(
                SkipGate(out_ch, spatial_dims=spatial_dims) if (use_skip_gates and has_skip) else nn.Identity()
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
                norm_name=_norm(bn_ch, self.norm_type),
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
                norm_name=_norm(bn_ch, self.norm_type),
                act_name=act_name,
                dropout=dropout,
                emb_channels=None,
            ),
        ])

        # --- Decodeur ---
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
            blocks = []
            has_skip = lvl >= self.skip_start_level
            dec_in_ch = (up_in + skip_ch) if has_skip else up_in
            for k in range(num_res_blocks):
                blocks.append(
                    ConvBlock(
                        spatial_dims=spatial_dims,
                        in_channels=dec_in_ch if k == 0 else skip_ch,
                        out_channels=skip_ch,
                        kernel_size=kernel_sizes[lvl],
                        stride=1,
                        norm_name=_norm(skip_ch, self.decoder_norm_type),
                        act_name=act_name,
                        dropout=dropout,
                        emb_channels=None,
                    )
                )
            self.dec_levels.append(nn.ModuleList(blocks))

        # --- Sortie ---
        self.out_conv = UnetOutBlock(spatial_dims, hidden_channels[0], out_channels, dropout=None)

        # --- Initialisation Gaussienne (active les blocs residuels zero_conv tout en evitant l'explosion L1) ---
        self._init_weights()
        if self.use_residual:
            self.out_conv = zero_module(self.out_conv)

    def _init_weights(self):
        for name, m in self.named_modules():
            cname = m.__class__.__name__
            if "Conv" in cname and hasattr(m, "weight") and m.weight is not None:
                # in_conv a un fan_in reduit (1 canal -> 27 poids) : std=0.1 evite running_var ~ 1e-6 dans le 1er BN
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

    @property
    def feature_channels(self) -> List[int]:
        """Canaux des tenseurs exposes aux classifieurs de domaine : [skip_{start}, ..., skip_{L-2}, bottleneck]."""
        return list(self.hidden_channels[self.skip_start_level:])

    def encode_gated_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Point d'entree unique de l'encodeur (utilise en reconstruction ET en unlearning).
        Retourne [gated_skip_{start}, ..., gated_skip_{L-2}, bottleneck].
        """
        h = self.in_conv(x)
        gated_features: List[torch.Tensor] = []

        for lvl, (blocks, gate, down) in enumerate(zip(self.enc_levels, self.skip_gates, self.downs)):
            for blk in blocks:
                h = blk(h, None)
            if lvl >= self.skip_start_level:
                gated_features.append(gate(h))
            h = down(h)

        for blk in self.bottleneck:
            h = blk(h, None)
        gated_features.append(h)
        return gated_features

    def decode(self, gated_features: List[torch.Tensor], x_in: torch.Tensor) -> torch.Tensor:
        h = gated_features[-1]
        skips_by_lvl = {
            self.skip_start_level + i: feat
            for i, feat in enumerate(gated_features[:-1])
        }
        for idx, (up, blocks) in enumerate(zip(self.ups, self.dec_levels)):
            lvl = (self.depth - 2) - idx
            h = up(h)
            if lvl in skips_by_lvl:
                skip = skips_by_lvl[lvl]
                if h.shape[2:] != skip.shape[2:]:
                    mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
                    h = F.interpolate(h, size=skip.shape[2:], mode=mode, align_corners=False)
                h = torch.cat([h, skip], dim=1)
            for blk in blocks:
                h = blk(h, None)
        if h.shape[2:] != x_in.shape[2:]:
            mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            h = F.interpolate(h, size=x_in.shape[2:], mode=mode, align_corners=False)
        out = self.out_conv(h)
        return (x_in + self.alpha_residual * out) if self.use_residual else out

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        gated_features = self.encode_gated_features(x)
        y = self.decode(gated_features, x)
        return y, gated_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.forward_with_features(x)
        return y

    def encoder_and_gate_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for mod in [self.in_conv, self.enc_levels, self.skip_gates, self.downs, self.bottleneck]:
            params.extend(mod.parameters())
        return params


class SkipUNetUnlearning(LightningModule):
    """
    Pipeline Lightning Dinsdale en 2 phases pour SkipUNet :
    - Stage 1 (Warmup conjoint, comme UnlearningVAE) :
        Reconstruction (avec warmup progressif rec_weight : 0.1 -> 1.0) + classification de domaine
        multi-echelles sans detach, pour forcer l'encodeur a capturer la signature scanner avant unlearning.
    - Stage 2 (Unlearning A/B/C) :
        A. Reconstruction (L1 basse-frequence glissante + SSIM) sur tout le UNet.
        B. Classifieurs multi-echelles sur features detachees (+ classifieur radiomique haute-frequence sur x_hat si active).
        C. Confusion loss de Dinsdale sur encodeur + skip gates (et decodeur si le classifieur radiomique sur x_hat est active).
    - Recalibration propre des running-stats BatchNorm sur les derniers lots d'entrainement avant chaque
      validation (aucune fuite de donnees de validation ; checkpoints calibres pour l'inference).
    """

    def __init__(
        self,
        model: SkipUNet,
        num_domains: int = 5,
        classifier_hidden_dim: int = 256,
        use_shallow_pre_conv: bool = True,
        scale_weights: Optional[List[float]] = None,
        warmup_epochs: int = 20,
        max_epochs: int = 150,
        clf_weight: float = 1.0,
        rec_weight: float = 1.0,
        k_conf_steps: int = 1,
        ssim_weight: float = 0.1,
        stage2_ssim_weight: Optional[float] = None,
        stage2_lowfreq_weight: float = 1.0,
        lowfreq_mode: str = "box",
        lowfreq_sigma_xy: float = 1.75,
        lowfreq_sigma_z: float = 1.25,
        stage2_suv_mean_weight: float = 0.0,
        stage2_suv_energy_weight: float = 0.0,
        suv_anchor_body_threshold: float = 0.2,
        lambda_composite: float = 0.1,
        use_radiomics_clf: bool = False,
        rad_spatial_mode: str = "full_10",
        rad_use_fft: bool = True,
        rad_use_soft_glcm: bool = True,
        rad_use_glcm_extended: bool = False,
        rad_use_soft_glrlm: bool = False,
        rad_use_soft_gldm: bool = False,
        rad_use_fo_dispersion: bool = False,
        rad_fo_mode: str = "",
        rad_clf_hidden_dim: int = 128,
        rad_clf_weight: float = 1.0,
        rad_conf_weight: float = 1.0,
        rad_decoder_lr_scale: float = 0.25,
        rad_body_suv_threshold: float = 0.2,
        stage2_contrastive_rad_weight: float = 0.0,
        stage2_coral_rad_weight: float = 0.0,
        stage2_contrastive_bn_weight: float = 0.0,
        contrastive_tau_nce: float = 0.2,
        contrastive_tau_bio: float = 0.35,
        lr_main: float = 1e-4,
        lr_main_stage2: float = 1e-5,
        lr_dm: Optional[float] = None,
        lr_dm_stage2: Optional[float] = None,
        lr_conf_init: Optional[float] = None,
        lr_conf: float = 5e-6,
        conf_ramp_epochs: int = 1,
        weight_decay: float = 1e-6,
        bn_recalib_batches: int = 25,
        suv_global_log_max: float = 6.0,
        **_legacy_kwargs,
    ):
        super().__init__()
        self.model = model
        self.num_domains = num_domains
        self.spatial_dims = model.spatial_dims
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.clf_weight = clf_weight
        self.rec_weight = rec_weight
        self.k_conf_steps = k_conf_steps
        self.ssim_weight = float(ssim_weight)
        self.stage2_ssim_weight = float(ssim_weight if stage2_ssim_weight is None else stage2_ssim_weight)
        self.stage2_lowfreq_weight = float(stage2_lowfreq_weight)
        self.lowfreq_mode = str(lowfreq_mode)
        assert self.lowfreq_mode in {"box", "gaussian"}, f"lowfreq_mode inconnu: {self.lowfreq_mode}"
        self.lowfreq_sigma_xy = float(lowfreq_sigma_xy)
        self.lowfreq_sigma_z = float(lowfreq_sigma_z)
        self.stage2_suv_mean_weight = float(stage2_suv_mean_weight)
        self.stage2_suv_energy_weight = float(stage2_suv_energy_weight)
        self.suv_anchor_body_threshold = float(suv_anchor_body_threshold)
        self.lambda_composite = lambda_composite
        self.use_radiomics_clf = bool(use_radiomics_clf) and (self.spatial_dims == 3)
        self.rad_clf_weight = float(rad_clf_weight)
        self.rad_conf_weight = float(rad_conf_weight)
        self.rad_decoder_lr_scale = float(rad_decoder_lr_scale)
        self.stage2_contrastive_rad_weight = float(stage2_contrastive_rad_weight)
        self.stage2_coral_rad_weight = float(stage2_coral_rad_weight)
        self.stage2_contrastive_bn_weight = float(stage2_contrastive_bn_weight)
        self.use_contrastive = (
            self.stage2_contrastive_rad_weight > 0.0
            or self.stage2_coral_rad_weight > 0.0
            or self.stage2_contrastive_bn_weight > 0.0
        )
        self.lrs = {
            "main": float(lr_main),
            "main_stage2": float(lr_main_stage2),
            "dm": float(lr_main if lr_dm is None else lr_dm),
            "dm_stage2": float(lr_main_stage2 if lr_dm_stage2 is None else lr_dm_stage2),
            "conf_init": float(lr_conf if lr_conf_init is None else lr_conf_init),
            "conf": float(lr_conf),
        }
        self.conf_ramp_epochs = int(conf_ramp_epochs)
        self.weight_decay = weight_decay
        self.bn_recalib_batches = int(bn_recalib_batches)
        self.suv_global_log_max = suv_global_log_max

        feat_chs = model.feature_channels
        if scale_weights is None:
            # Pression plus forte sur les skip connections superficielles (bruit/PSF)
            scale_weights = [2.0, 1.2, 1.0, 1.0][: len(feat_chs)]
            while len(scale_weights) < len(feat_chs):
                scale_weights.append(1.0)
        assert len(scale_weights) == len(feat_chs), "scale_weights doit correspondre au nombre d'echelles."
        w_sum = sum(scale_weights)
        self.scale_weights = [w / w_sum for w in scale_weights]

        self.domain_classifiers = nn.ModuleList([
            ScaleDomainClassifier(
                channels=ch,
                num_domains=num_domains,
                hidden_dim=classifier_hidden_dim,
                spatial_dims=self.spatial_dims,
                use_pre_conv=(use_shallow_pre_conv and idx == 0),
            )
            for idx, ch in enumerate(feat_chs)
        ])

        if self.use_radiomics_clf:
            self.radiomics_extractor = DifferentiableHFRadiomicsExtractor(
                suv_global_log_max=suv_global_log_max,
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
                num_domains=num_domains,
                hidden_dim=rad_clf_hidden_dim,
            )
        else:
            self.radiomics_extractor = None
            self.radiomics_classifier = None

        if self.use_contrastive:
            self.contrastive_module = CrossCenterContrastiveAlignment(
                suv_global_log_max=suv_global_log_max,
                body_suv_threshold=rad_body_suv_threshold,
                tau_nce=contrastive_tau_nce,
                tau_bio=contrastive_tau_bio,
            )
        else:
            self.contrastive_module = None

        # Noyaux gaussiens 1D separables precalcules pour L1 lissee mode="gaussian" (sans lobe sinc)
        if self.lowfreq_mode == "gaussian":
            def _make_g1d(sigma: float) -> torch.Tensor:
                r = max(1, int(round(2.5 * sigma)))
                t = torch.arange(-r, r + 1, dtype=torch.float32)
                g = torch.exp(-0.5 * (t / max(sigma, 1e-4)).pow(2))
                return g / g.sum()
            self.register_buffer("_lf_gxy", _make_g1d(self.lowfreq_sigma_xy), persistent=False)
            self.register_buffer("_lf_gz", _make_g1d(self.lowfreq_sigma_z), persistent=False)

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

    # --- Pertes ---
    def _confusion_loss(self, logits: torch.Tensor) -> torch.Tensor:
        return dinsdale_confusion_loss(logits)

    def _compute_ssim_loss(self, x_hat: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return compute_ssim_loss(x_hat, x, self.ssim)

    def _smooth_suv(self, suv: torch.Tensor) -> torch.Tensor:
        """Lissage basse-frequence en espace SUV (box 3x5x5 ou gaussien 3D separable calibre ~5% COV)."""
        if self.lowfreq_mode == "gaussian":
            c = suv.shape[1]
            gxy = self._lf_gxy.to(device=suv.device, dtype=suv.dtype)
            rxy = gxy.numel() // 2
            if suv.ndim == 5:
                gz = self._lf_gz.to(device=suv.device, dtype=suv.dtype)
                rz = gz.numel() // 2
                y = suv
                if suv.shape[2] > 1 and rz > 0:
                    y = F.pad(y, (0, 0, 0, 0, rz, rz), mode="replicate")
                    y = F.conv3d(y, gz.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1), groups=c)
                y = F.pad(y, (0, 0, rxy, rxy, 0, 0), mode="replicate")
                y = F.conv3d(y, gxy.view(1, 1, 1, -1, 1).expand(c, 1, 1, -1, 1), groups=c)
                y = F.pad(y, (rxy, rxy, 0, 0, 0, 0), mode="replicate")
                y = F.conv3d(y, gxy.view(1, 1, 1, 1, -1).expand(c, 1, 1, 1, -1), groups=c)
                return y
            y = F.pad(suv, (0, 0, rxy, rxy), mode="replicate")
            y = F.conv2d(y, gxy.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
            y = F.pad(y, (rxy, rxy, 0, 0), mode="replicate")
            y = F.conv2d(y, gxy.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
            return y

        if suv.ndim == 5:
            kd = 3 if suv.shape[2] >= 3 else 1
            pad = (kd // 2, 2, 2)
            return F.avg_pool3d(suv, (kd, 5, 5), stride=1, padding=pad)
        return F.avg_pool2d(suv, 5, stride=1, padding=2)

    def _compute_lowfreq_l1(self, x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        L1 basse-frequence glissante (box 3x5x5 ou gaussienne 3D separable calibree ~5% COV) calculee
        en vrai espace SUV puis remappee en [-1, 1] par log1p.
        Elimine le biais de Jensen de avg_pool(log1p(SUV)) qui assombrissait automatiquement l'image
        des qu'on debruitait, tout en restant C1-lisse dans l'air (autour de x=-1) et bien conditionne
        entre bas et hauts SUV.
        """
        with torch.amp.autocast(device_type=x_hat.device.type, enabled=False):
            u_hat = 0.5 * (x_hat.float() + 1.0) * self.suv_global_log_max
            # Extension C1 pour u < 0 (expm1(u) ~= u pres de 0) : gradient non nul si x_hat < -1 dans l'air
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
        """
        Conservation quantitative en vrai espace SUV (deux termes separes, pas un ratio) :
        - loss_suv_mean : 0.5 * erreur relative SUVmean patch (masque corps)
                        + 0.5 * erreur relative SUVmean local glissant (fenetre 3x5x5, empeche
                          l'overshoot exponentiel expm1 sur les tumeurs chaudes tout en laissant
                          le bruit haute-frequence et SUVmax libres d'etre harmonises).
        - loss_suv_energy : |log1p(Energy_hat) - log1p(Energy_ref)| dans le masque corps.
        """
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

            # 1. SUVmean global du patch (masque corps)
            mean_hat = (w * suv_hat).sum(dim=reduce_dims)
            mean_ref = (w * suv_ref).sum(dim=reduce_dims)
            loss_mean_patch = ((mean_hat - mean_ref).abs() / (mean_ref + 0.2)).mean()

            # 2. SUVmean local glissant en vrai SUV (bloque l'overshoot sur les lesions chaudes)
            if suv_hat.ndim == 5:
                kd = 3 if suv_hat.shape[2] >= 3 else 1
                pad = (kd // 2, 2, 2)
                loc_hat = F.avg_pool3d(suv_hat, (kd, 5, 5), stride=1, padding=pad)
                loc_ref = F.avg_pool3d(suv_ref, (kd, 5, 5), stride=1, padding=pad)
            else:
                loc_hat = F.avg_pool2d(suv_hat, 5, stride=1, padding=2)
                loc_ref = F.avg_pool2d(suv_ref, 5, stride=1, padding=2)
            loss_mean_local = (w * ((loc_hat - loc_ref).abs() / (loc_ref + 0.5))).sum(dim=reduce_dims).mean()
            loss_suv_mean = 0.5 * loss_mean_patch + 0.5 * loss_mean_local

            # 3. Energy (somme des log1p(SUV)^2 dans le corps : evite le ratio de gradient 1600:1 entre SUV=20 et SUV=0.5)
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
            loss_ssim, ssim_score = self._compute_ssim_loss(x_hat, x)
        else:
            # SSIM garde uniquement comme metrique d'evaluation (aucun gradient)
            with torch.no_grad():
                loss_ssim, ssim_score = self._compute_ssim_loss(x_hat.detach(), x)

        zero = torch.zeros((), device=x_hat.device, dtype=torch.float32)
        if is_stage_1:
            loss_rec = loss_l1 + active_ssim_w * loss_ssim
            return loss_rec, loss_l1, ssim_score, zero, zero

        if self.stage2_lowfreq_weight > 0.0:
            loss_lf = self._compute_lowfreq_l1(x_hat, x)
            loss_rec = self.stage2_lowfreq_weight * loss_lf
        else:
            # Baseline Dinsdale pure : L1 voxel standard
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

    # --- Scheduling ---
    def _is_warmup(self) -> bool:
        return self.current_epoch < self.warmup_epochs

    def _scheduled_rec_weight(self) -> float:
        """Warmup progressif de la reconstruction : de 0.1 a rec_weight sur warmup_epochs (comme UnlearningVAE)."""
        if self.warmup_epochs > 0 and self.current_epoch < self.warmup_epochs:
            progress = self.current_epoch / max(1, self.warmup_epochs - 1) if self.warmup_epochs > 1 else 1.0
            return 0.1 + progress * (self.rec_weight - 0.1)
        return self.rec_weight

    def on_train_epoch_start(self):
        self._bn_cache.clear()
        if self._is_warmup():
            return

        # Schema Stage 2 coherent a la Dinsdale (sans decroissance cosine) :
        # - lr_main et lr_dm fixes aux valeurs Stage 2
        # - lr_conf monte lineairement de lr_conf_init -> lr_conf sur conf_ramp_epochs puis reste constant
        opt_main, opt_dm, opt_conf = self.optimizers()
        t_s2 = max(0, self.current_epoch - self.warmup_epochs)
        if self.conf_ramp_epochs > 1:
            ramp = min(t_s2 / (self.conf_ramp_epochs - 1), 1.0)
        else:
            ramp = 1.0
        new_lr_main = self.lrs["main_stage2"]
        new_lr_dm = self.lrs["dm_stage2"]
        new_lr_conf = self.lrs["conf_init"] + ramp * (self.lrs["conf"] - self.lrs["conf_init"])

        for pg in opt_main.param_groups:
            pg["lr"] = new_lr_main
        for pg in opt_dm.param_groups:
            pg["lr"] = new_lr_dm
        for pg in opt_conf.param_groups:
            pg["lr"] = new_lr_conf * pg.get("lr_scale", 1.0)

        self.log("debug/lr_main", new_lr_main, on_step=False, on_epoch=True)
        self.log("debug/lr_dm", new_lr_dm, on_step=False, on_epoch=True)
        self.log("debug/lr_conf", new_lr_conf, on_step=False, on_epoch=True)

    @torch.no_grad()
    def _refresh_bn_stats(self):
        """
        Recalibre exactement les running_mean / running_var des couches BatchNorm sur les derniers lots
        d'entrainement (poids figes, moyenne cumulative exacte, aucune donnee de validation utilisee).
        Elimine les oscillations de validation et garantit des checkpoints calibres pour l'inference.
        """
        if self.bn_recalib_batches <= 0 or len(self._bn_cache) == 0:
            return
        bn_layers = [m for m in self.model.modules() if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d))]
        if not bn_layers:
            self._bn_cache.clear()
            return

        saved_momentum = {m: m.momentum for m in bn_layers}
        was_training = self.model.training
        for m in bn_layers:
            m.reset_running_stats()
            m.momentum = None  # Moyenne cumulative exacte

        self.model.train()
        use_bf16 = (
            self.device.type == "cuda"
            and self.trainer is not None
            and "bf16" in str(getattr(self.trainer, "precision", ""))
        )
        run_full = self.model.decoder_norm_type == "batch"
        for xb_cpu in self._bn_cache:
            xb = xb_cpu.to(device=self.device, dtype=torch.float32, non_blocking=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if run_full:
                        self.model.forward_with_features(xb)
                    else:
                        self.model.encode_gated_features(xb)
            else:
                if run_full:
                    self.model.forward_with_features(xb)
                else:
                    self.model.encode_gated_features(xb)

        for m, mom in saved_momentum.items():
            m.momentum = mom
        self.model.train(was_training)
        self._bn_cache.clear()

    def on_validation_epoch_start(self):
        if self.trainer is not None and self.trainer.sanity_checking:
            return
        self._refresh_bn_stats()

    def _all_domain_classifier_parameters(self) -> List[nn.Parameter]:
        params = list(self.domain_classifiers.parameters())
        if self.radiomics_classifier is not None:
            params.extend(self.radiomics_classifier.parameters())
        return params

    def _decoder_body_parameters(self) -> List[nn.Parameter]:
        """Parametres du decodeur (ups + dec_levels) hors out_conv (qui reste controle uniquement par opt_main)."""
        params: List[nn.Parameter] = []
        for mod in [self.model.ups, self.model.dec_levels]:
            params.extend(mod.parameters())
        return params

    def _confusion_target_parameters(self) -> List[nn.Parameter]:
        # Encodeur + skip gates (+ corps du decodeur si classifieur radiomique actif ; out_conv reste gere
        # uniquement par la reconstruction pour empecher toute derive de biais global SUVmean).
        if self.use_radiomics_clf:
            return self.model.encoder_and_gate_parameters() + self._decoder_body_parameters()
        return self.model.encoder_and_gate_parameters()

    def configure_optimizers(self):
        opt_main = torch.optim.AdamW(self.model.parameters(), lr=self.lrs["main"], weight_decay=self.weight_decay)
        opt_dm = torch.optim.AdamW(self._all_domain_classifier_parameters(), lr=self.lrs["dm"], weight_decay=self.weight_decay)
        if self.use_radiomics_clf:
            # 2 groupes de LR : evite que rad_conf_weight s'annule dans AdamW sur le decodeur
            # (puisque loss_conf_skip a un gradient nul sur le decodeur).
            conf_groups = [
                {"params": self.model.encoder_and_gate_parameters(), "lr": self.lrs["conf"], "lr_scale": 1.0},
                {"params": self._decoder_body_parameters(), "lr": self.lrs["conf"] * self.rad_decoder_lr_scale, "lr_scale": self.rad_decoder_lr_scale},
            ]
            opt_conf = torch.optim.AdamW(conf_groups, weight_decay=self.weight_decay)
        else:
            opt_conf = torch.optim.AdamW(self.model.encoder_and_gate_parameters(), lr=self.lrs["conf"], weight_decay=self.weight_decay)
        return [opt_main, opt_dm, opt_conf]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _log_dict(self, d: Dict[str, torch.Tensor], batch_size: int):
        for k, v in d.items():
            self.log(
                k,
                v,
                prog_bar=(k in {"train/rec_loss", "train/domain_acc", "val/rec_loss", "val/domain_acc", "val/rad_domain_acc", "val/composite_score"}),
                sync_dist=True,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

    def _eval_domain_classifiers(self, feats: List[torch.Tensor], domain_labels: torch.Tensor):
        logits_list = [clf(f) for clf, f in zip(self.domain_classifiers, feats)]
        ce_per_scale = [F.cross_entropy(lg, domain_labels) for lg in logits_list]
        acc_per_scale = [(lg.argmax(dim=1) == domain_labels).float().mean() for lg in logits_list]
        loss_dm = sum(w * ce for w, ce in zip(self.scale_weights, ce_per_scale))
        mean_acc = sum(acc_per_scale) / len(acc_per_scale)
        return logits_list, loss_dm, mean_acc, acc_per_scale

    def _eval_radiomics_classifier(self, x_hat: torch.Tensor, x_ref: torch.Tensor, domain_labels: torch.Tensor):
        rad_feats = self.radiomics_extractor(x_hat, x_ref)
        rad_logits = self.radiomics_classifier(rad_feats)
        rad_loss = F.cross_entropy(rad_logits, domain_labels)
        rad_acc = (rad_logits.argmax(dim=1) == domain_labels).float().mean()
        return rad_logits, rad_loss, rad_acc

    def _maybe_cache_bn_batch(self, x: torch.Tensor, batch_idx: int):
        if self.bn_recalib_batches <= 0:
            return
        num_batches = getattr(self.trainer, "num_training_batches", None)
        if not isinstance(num_batches, int) or batch_idx >= num_batches - self.bn_recalib_batches:
            self._bn_cache.append(x.detach().to(device="cpu", dtype=torch.float16))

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
            # Stage 1 conjoint (sans detach sur les skips) + warmup progressif de rec_weight (0.1 -> 1.0)
            x_hat, gated_feats = self.model.forward_with_features(x)
            loss_rec, loss_l1, ssim_score, _, _ = self._compute_rec_loss(x_hat, x, is_stage_1=True)
            _, loss_dm, mean_acc, _ = self._eval_domain_classifiers(gated_feats, domain_labels)

            current_rec_weight = self._scheduled_rec_weight()
            total_loss = self.clf_weight * loss_dm + current_rec_weight * loss_rec

            logs = {
                "train/rec_loss": loss_rec,
                "train/rec_weight": torch.tensor(current_rec_weight, device=self.device),
                "train/l1": loss_l1,
                "train/ssim": ssim_score,
                "train/domain_loss": loss_dm,
                "train/domain_acc": mean_acc,
            }

            if self.use_radiomics_clf:
                # Entraine le classifieur radiomique sur x_hat detache en Stage 1 afin qu'il soit pret des le debut du Stage 2
                _, loss_dm_rad, rad_acc = self._eval_radiomics_classifier(x_hat.detach(), x, domain_labels)
                total_loss = total_loss + self.clf_weight * self.rad_clf_weight * loss_dm_rad
                logs["train/rad_domain_loss"] = loss_dm_rad
                logs["train/rad_domain_acc"] = rad_acc

            opt_main.zero_grad(set_to_none=True)
            opt_dm.zero_grad(set_to_none=True)
            self.manual_backward(total_loss)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            torch.nn.utils.clip_grad_norm_(self._all_domain_classifier_parameters(), max_norm=2.0)
            opt_main.step()
            opt_dm.step()

            self._log_dict(logs, bs)
        else:
            # Etape A : Reconstruction (L1 basse-frequence + ancres SUV + alignement contrastif inter-centres)
            x_hat, gated_feats = self.model.forward_with_features(x)
            loss_rec, loss_l1, ssim_score, loss_suv_mean, loss_suv_energy = self._compute_rec_loss(x_hat, x, is_stage_1=False)
            loss_main_step = loss_rec
            rad_feats_step_a = None
            loss_nce_rad = loss_coral_rad = loss_nce_bn = None

            if self.use_contrastive and self.radiomics_extractor is not None:
                rad_feats_step_a = self.radiomics_extractor(x_hat, x)
                bn_feat = gated_feats[-1] if self.stage2_contrastive_bn_weight > 0.0 else None
                loss_nce_rad, loss_coral_rad, loss_nce_bn = self.contrastive_module(
                    rad_feats_step_a, x, domain_labels, bottleneck_feat=bn_feat
                )
                loss_main_step = (
                    loss_rec
                    + self.stage2_contrastive_rad_weight * loss_nce_rad
                    + self.stage2_coral_rad_weight * loss_coral_rad
                    + self.stage2_contrastive_bn_weight * loss_nce_bn
                )

            opt_main.zero_grad(set_to_none=True)
            self.manual_backward(loss_main_step)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            opt_main.step()

            # Etape B : Classifieurs multi-echelles (+ classifieur radiomique sur x_hat detache si active)
            feats_det = [f.detach() for f in gated_feats]
            _, loss_dm, mean_acc, _ = self._eval_domain_classifiers(feats_det, domain_labels)
            loss_dm_total = loss_dm

            logs = {
                "train/rec_loss": loss_rec,
                "train/l1": loss_l1,
                "train/ssim": ssim_score,
                "train/suv_mean_loss": loss_suv_mean,
                "train/suv_energy_loss": loss_suv_energy,
                "train/domain_loss": loss_dm,
                "train/domain_acc": mean_acc,
            }
            if loss_nce_rad is not None:
                logs["train/contrastive_rad_loss"] = loss_nce_rad.detach()
                logs["train/coral_rad_loss"] = loss_coral_rad.detach()
                logs["train/contrastive_bn_loss"] = loss_nce_bn.detach()

            if self.use_radiomics_clf:
                if rad_feats_step_a is not None:
                    rad_logits = self.radiomics_classifier(rad_feats_step_a.detach())
                    loss_dm_rad = F.cross_entropy(rad_logits, domain_labels)
                    rad_acc = (rad_logits.argmax(dim=1) == domain_labels).float().mean()
                else:
                    _, loss_dm_rad, rad_acc = self._eval_radiomics_classifier(x_hat.detach(), x, domain_labels)
                loss_dm_total = loss_dm_total + self.rad_clf_weight * loss_dm_rad
                logs["train/rad_domain_loss"] = loss_dm_rad
                logs["train/rad_domain_acc"] = rad_acc

            opt_dm.zero_grad(set_to_none=True)
            self.manual_backward(loss_dm_total)
            torch.nn.utils.clip_grad_norm_(self._all_domain_classifier_parameters(), max_norm=2.0)
            opt_dm.step()

            # Etape C : Confusion de Dinsdale (classifieurs geles en eval())
            dm_params = self._all_domain_classifier_parameters()
            for p in dm_params:
                p.requires_grad = False
            self.domain_classifiers.eval()
            if self.radiomics_classifier is not None:
                self.radiomics_classifier.eval()
            conf_params = self._confusion_target_parameters()
            try:
                for _ in range(self.k_conf_steps):
                    if self.use_radiomics_clf:
                        x_hat_conf, feats_conf = self.model.forward_with_features(x)
                        logits_conf = [clf(f) for clf, f in zip(self.domain_classifiers, feats_conf)]
                        loss_conf_skip = sum(w * self._confusion_loss(lg) for w, lg in zip(self.scale_weights, logits_conf))
                        rad_feats_conf = self.radiomics_extractor(x_hat_conf, x)
                        rad_logits_conf = self.radiomics_classifier(rad_feats_conf)
                        loss_conf_rad = self._confusion_loss(rad_logits_conf)
                        loss_conf = loss_conf_skip + self.rad_conf_weight * loss_conf_rad
                    else:
                        feats_conf = self.model.encode_gated_features(x)
                        logits_conf = [clf(f) for clf, f in zip(self.domain_classifiers, feats_conf)]
                        loss_conf = sum(w * self._confusion_loss(lg) for w, lg in zip(self.scale_weights, logits_conf))
                        loss_conf_rad = None

                    opt_conf.zero_grad(set_to_none=True)
                    self.manual_backward(loss_conf)
                    torch.nn.utils.clip_grad_norm_(conf_params, max_norm=2.0)
                    opt_conf.step()
            finally:
                self.domain_classifiers.train()
                if self.radiomics_classifier is not None:
                    self.radiomics_classifier.train()
                for p in dm_params:
                    p.requires_grad = True

            logs["train/confusion_loss"] = loss_conf
            if loss_conf_rad is not None:
                logs["train/rad_confusion_loss"] = loss_conf_rad
            self._log_dict(logs, bs)

    def validation_step(self, batch, batch_idx):
        suv_source = batch["source"][tio.DATA].float()
        domain_labels = batch["domain_id"]
        x = self._prepare_input(suv_source)
        bs = x.shape[0]
        is_stage_1 = self._is_warmup()

        x_hat, gated_feats = self.model.forward_with_features(x)
        loss_rec, loss_l1, ssim_score, loss_suv_mean, loss_suv_energy = self._compute_rec_loss(x_hat, x, is_stage_1=is_stage_1)
        logits_list, loss_dm, mean_acc, acc_per_scale = self._eval_domain_classifiers(gated_feats, domain_labels)
        loss_conf = sum(w * self._confusion_loss(lg) for w, lg in zip(self.scale_weights, logits_list))

        logs = {
            "val/rec_loss": loss_rec,
            "val/l1": loss_l1,
            "val/ssim": ssim_score,
            "val/suv_mean_loss": loss_suv_mean,
            "val/suv_energy_loss": loss_suv_energy,
            "val/domain_loss": loss_dm,
            "val/domain_acc": mean_acc,
            "val/confusion_loss": loss_conf,
        }
        for i, acc_s in enumerate(acc_per_scale):
            logs[f"val/domain_acc_s{i + self.model.skip_start_level}"] = acc_s

        eff_dm_acc = mean_acc
        if self.use_radiomics_clf:
            rad_feats_val = self.radiomics_extractor(x_hat, x)
            rad_logits = self.radiomics_classifier(rad_feats_val)
            rad_loss = F.cross_entropy(rad_logits, domain_labels)
            rad_acc = (rad_logits.argmax(dim=1) == domain_labels).float().mean()
            rad_conf = self._confusion_loss(rad_logits)
            logs["val/rad_domain_loss"] = rad_loss
            logs["val/rad_domain_acc"] = rad_acc
            logs["val/rad_confusion_loss"] = rad_conf
            eff_dm_acc = 0.5 * mean_acc + 0.5 * rad_acc
            if self.use_contrastive:
                bn_val = gated_feats[-1] if self.stage2_contrastive_bn_weight > 0.0 else None
                v_nce, v_cor, v_bn = self.contrastive_module(rad_feats_val, x, domain_labels, bottleneck_feat=bn_val)
                logs["val/contrastive_rad_loss"] = v_nce
                logs["val/coral_rad_loss"] = v_cor
                logs["val/contrastive_bn_loss"] = v_bn

        chance = 1.0 / self.num_domains
        if is_stage_1:
            # Offset +10.0 en Stage 1 pour que save_top_k ne selectionne que des checkpoints harmonises (Stage 2)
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

        # Sauvegarde d'un checkpoint unique de reference a la fin exacte du Stage 1 (avant unlearning)
        if (
            self.current_epoch == self.warmup_epochs - 1
            and not self.trainer.sanity_checking
            and len(self.trainer.checkpoint_callbacks) > 0
        ):
            metrics = self.trainer.callback_metrics
            rec = float(metrics.get("val/rec_loss", 0.0))
            dm_acc = float(metrics.get("val/domain_acc", 0.0))
            fname = f"stage1_final_epoch={self.current_epoch:03d}-rec={rec:.4f}-dm={dm_acc:.3f}.ckpt"
            ckpt_dir = os.path.join(self.trainer.default_root_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            self.trainer.save_checkpoint(os.path.join(ckpt_dir, fname))
            self.print(f"\n[SkipUNetUnlearning] Checkpoint pre-unlearning sauvegarde : {fname}")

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
            src_s = suv_src[:, mid:mid + 1, :, :]
            pred_s = suv_pred[:, mid:mid + 1, :, :]

        # Affiche jusqu'a 8 patchs en uint8 [0, 255] (wandb 0.31 n'echelle plus les float32 [0, 1])
        # et normalise sur le percentile 99.5 de la source pour eviter qu'un seul voxel chaud noircisse tout le lot
        src_vis = src_s[:8]
        pred_vis = pred_s[:8]
        dmax = max(5.0, float(torch.quantile(src_vis.reshape(-1), 0.995).item()))
        imgs = (torch.cat([src_vis, pred_vis], dim=3) / dmax).clamp(0.0, 1.0)
        grid = make_grid(imgs, nrow=2, padding=2).float()
        grid_u8 = grid.permute(1, 2, 0).mul(255.0).round().clamp(0.0, 255.0).byte().cpu().numpy()
        wandb.log({
            "Validation/Reconstruction": wandb.Image(
                grid_u8,
                caption=f"Gauche: PET Standard | Droite: Skip-UNet Harmonise (epoch {self.current_epoch}, dmax={dmax:.1f} SUV)",
            )
        })
