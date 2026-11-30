from collections import deque
import math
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
            self.skip_gates.append(SkipGate(out_ch, spatial_dims=spatial_dims) if use_skip_gates else nn.Identity())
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
            for k in range(num_res_blocks):
                blocks.append(
                    ConvBlock(
                        spatial_dims=spatial_dims,
                        in_channels=(up_in + skip_ch) if k == 0 else skip_ch,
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
        """Canaux des tenseurs exposes aux classifieurs de domaine : [skip_0, ..., skip_{L-2}, bottleneck]."""
        return list(self.hidden_channels)

    def encode_gated_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Point d'entree unique de l'encodeur (utilise en reconstruction ET en unlearning).
        Retourne [gated_skip_0, ..., gated_skip_{L-2}, bottleneck].
        """
        h = self.in_conv(x)
        gated_features: List[torch.Tensor] = []

        for blocks, gate, down in zip(self.enc_levels, self.skip_gates, self.downs):
            for blk in blocks:
                h = blk(h, None)
            gated_features.append(gate(h))
            h = down(h)

        for blk in self.bottleneck:
            h = blk(h, None)
        gated_features.append(h)
        return gated_features

    def decode(self, gated_features: List[torch.Tensor], x_in: torch.Tensor) -> torch.Tensor:
        h = gated_features[-1]
        skips = gated_features[:-1]
        for up, blocks, skip in zip(self.ups, self.dec_levels, reversed(skips)):
            h = up(h)
            if h.shape[2:] != skip.shape[2:]:
                mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
                h = F.interpolate(h, size=skip.shape[2:], mode=mode, align_corners=False)
            h = torch.cat([h, skip], dim=1)
            for blk in blocks:
                h = blk(h, None)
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
        A. Reconstruction (L1 basse-frequence + SSIM + L1 pondere) sur tout le UNet.
        B. Classifieurs multi-echelles sur features detachees issues de l'etape A.
        C. Confusion loss de Dinsdale sur l'encodeur + skip gates seuls (classifieurs geles).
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
        beta_confusion: float = 0.5,
        beta_max: float = 2.0,
        k_conf_steps: int = 1,
        ssim_weight: float = 0.2,
        stage2_l1_weight: float = 0.25,
        stage2_lowfreq_weight: float = 1.0,
        lambda_composite: float = 0.1,
        lr_main: float = 1e-4,
        lr_dm: float = 5e-5,
        lr_dm_min_factor: float = 0.2,
        lr_conf: float = 1e-5,
        lr_conf_final: float = 1e-6,
        weight_decay: float = 1e-6,
        bn_recalib_batches: int = 25,
        suv_global_log_max: float = 6.0,
    ):
        super().__init__()
        self.model = model
        self.num_domains = num_domains
        self.spatial_dims = model.spatial_dims
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.clf_weight = clf_weight
        self.rec_weight = rec_weight
        self.beta = beta_confusion
        self.beta_init = beta_confusion
        self.beta_max = beta_max
        self.k_conf_steps = k_conf_steps
        self.ssim_weight = ssim_weight
        self.stage2_l1_weight = stage2_l1_weight
        self.stage2_lowfreq_weight = stage2_lowfreq_weight
        self.lambda_composite = lambda_composite
        self.lrs = {"main": lr_main, "dm": lr_dm, "conf": lr_conf}
        self.lr_dm_min_factor = lr_dm_min_factor
        self.lr_conf_final = lr_conf_final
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

    def _compute_lowfreq_l1(self, x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            kd = 2 if x.shape[2] >= 4 else 1
            return F.l1_loss(F.avg_pool3d(x_hat, (kd, 4, 4)), F.avg_pool3d(x, (kd, 4, 4)))
        return F.l1_loss(F.avg_pool2d(x_hat, 4), F.avg_pool2d(x, 4))

    def _compute_rec_loss(self, x_hat: torch.Tensor, x: torch.Tensor, is_stage_1: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_l1 = F.l1_loss(x_hat, x)
        loss_ssim, ssim_score = self._compute_ssim_loss(x_hat, x)
        if is_stage_1:
            loss_rec = loss_l1 + self.ssim_weight * loss_ssim
        else:
            loss_lf = self._compute_lowfreq_l1(x_hat, x)
            loss_rec = (
                self.stage2_lowfreq_weight * loss_lf
                + self.ssim_weight * loss_ssim
                + self.stage2_l1_weight * loss_l1
            )
        return loss_rec, loss_l1, ssim_score

    # --- Scheduling ---
    def _is_warmup(self) -> bool:
        return self.current_epoch < self.warmup_epochs

    def _scheduled_rec_weight(self) -> float:
        """Warmup progressif de la reconstruction : de 0.1 a rec_weight sur warmup_epochs (comme UnlearningVAE)."""
        if self.warmup_epochs > 0 and self.current_epoch < self.warmup_epochs:
            progress = self.current_epoch / max(1, self.warmup_epochs - 1) if self.warmup_epochs > 1 else 1.0
            return 0.1 + progress * (self.rec_weight - 0.1)
        return self.rec_weight

    def _stage2_progress(self) -> float:
        t = max(0, self.current_epoch - self.warmup_epochs)
        T = max(1, self.max_epochs - self.warmup_epochs)
        return min(t / T, 1.0)

    def on_train_epoch_start(self):
        self._bn_cache.clear()
        if self._is_warmup():
            return
        p = self._stage2_progress()
        self.beta = self.beta_init + (self.beta_max - self.beta_init) * (1.0 - math.cos(math.pi * p)) / 2.0

        _, opt_dm, opt_conf = self.optimizers()
        lr_dm_min = self.lrs["dm"] * self.lr_dm_min_factor
        new_lr_dm = lr_dm_min + (self.lrs["dm"] - lr_dm_min) * (1.0 + math.cos(math.pi * p)) / 2.0
        new_lr_conf = self.lr_conf_final + (self.lrs["conf"] - self.lr_conf_final) * (1.0 + math.cos(math.pi * p)) / 2.0

        for pg in opt_dm.param_groups:
            pg["lr"] = new_lr_dm
        for pg in opt_conf.param_groups:
            pg["lr"] = new_lr_conf

        self.log("debug/beta", self.beta, on_step=False, on_epoch=True)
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

    def configure_optimizers(self):
        opt_main = torch.optim.AdamW(self.model.parameters(), lr=self.lrs["main"], weight_decay=self.weight_decay)
        opt_dm = torch.optim.AdamW(self.domain_classifiers.parameters(), lr=self.lrs["dm"], weight_decay=self.weight_decay)
        opt_conf = torch.optim.AdamW(self.model.encoder_and_gate_parameters(), lr=self.lrs["conf"], weight_decay=self.weight_decay)
        return [opt_main, opt_dm, opt_conf]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _log_dict(self, d: Dict[str, torch.Tensor], batch_size: int):
        for k, v in d.items():
            self.log(
                k,
                v,
                prog_bar=(k in {"train/rec_loss", "train/domain_acc", "val/rec_loss", "val/domain_acc", "val/composite_score"}),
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
            # Stage 1 conjoint (sans detach) + warmup progressif de rec_weight (0.1 -> 1.0)
            x_hat, gated_feats = self.model.forward_with_features(x)
            loss_rec, loss_l1, ssim_score = self._compute_rec_loss(x_hat, x, is_stage_1=True)
            _, loss_dm, mean_acc, _ = self._eval_domain_classifiers(gated_feats, domain_labels)

            current_rec_weight = self._scheduled_rec_weight()
            total_loss = self.clf_weight * loss_dm + current_rec_weight * loss_rec

            opt_main.zero_grad(set_to_none=True)
            opt_dm.zero_grad(set_to_none=True)
            self.manual_backward(total_loss)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            torch.nn.utils.clip_grad_norm_(self.domain_classifiers.parameters(), max_norm=2.0)
            opt_main.step()
            opt_dm.step()

            self._log_dict({
                "train/rec_loss": loss_rec,
                "train/rec_weight": torch.tensor(current_rec_weight, device=self.device),
                "train/l1": loss_l1,
                "train/ssim": ssim_score,
                "train/domain_loss": loss_dm,
                "train/domain_acc": mean_acc,
            }, bs)
        else:
            # Etape A : Reconstruction (UNet complet)
            x_hat, gated_feats = self.model.forward_with_features(x)
            loss_rec, loss_l1, ssim_score = self._compute_rec_loss(x_hat, x, is_stage_1=False)

            opt_main.zero_grad(set_to_none=True)
            self.manual_backward(loss_rec)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            opt_main.step()

            # Etape B : Classifieurs multi-echelles sur features detachees (stats coherentes avec Etape A)
            feats_det = [f.detach() for f in gated_feats]
            _, loss_dm, mean_acc, _ = self._eval_domain_classifiers(feats_det, domain_labels)

            opt_dm.zero_grad(set_to_none=True)
            self.manual_backward(loss_dm)
            torch.nn.utils.clip_grad_norm_(self.domain_classifiers.parameters(), max_norm=2.0)
            opt_dm.step()

            # Etape C : Confusion de Dinsdale sur encodeur + skip gates seuls (classifieurs geles)
            for p in self.domain_classifiers.parameters():
                p.requires_grad = False
            self.domain_classifiers.eval()
            try:
                for _ in range(self.k_conf_steps):
                    feats_conf = self.model.encode_gated_features(x)
                    logits_conf = [clf(f) for clf, f in zip(self.domain_classifiers, feats_conf)]
                    loss_conf = self.beta * sum(w * self._confusion_loss(lg) for w, lg in zip(self.scale_weights, logits_conf))

                    opt_conf.zero_grad(set_to_none=True)
                    self.manual_backward(loss_conf)
                    torch.nn.utils.clip_grad_norm_(self.model.encoder_and_gate_parameters(), max_norm=2.0)
                    opt_conf.step()
            finally:
                self.domain_classifiers.train()
                for p in self.domain_classifiers.parameters():
                    p.requires_grad = True

            self._log_dict({
                "train/rec_loss": loss_rec,
                "train/l1": loss_l1,
                "train/ssim": ssim_score,
                "train/domain_loss": loss_dm,
                "train/domain_acc": mean_acc,
                "train/confusion_loss": loss_conf,
            }, bs)

    def validation_step(self, batch, batch_idx):
        suv_source = batch["source"][tio.DATA].float()
        domain_labels = batch["domain_id"]
        x = self._prepare_input(suv_source)
        bs = x.shape[0]
        is_stage_1 = self._is_warmup()

        x_hat, gated_feats = self.model.forward_with_features(x)
        loss_rec, loss_l1, ssim_score = self._compute_rec_loss(x_hat, x, is_stage_1=is_stage_1)
        logits_list, loss_dm, mean_acc, acc_per_scale = self._eval_domain_classifiers(gated_feats, domain_labels)
        loss_conf = sum(w * self._confusion_loss(lg) for w, lg in zip(self.scale_weights, logits_list))

        chance = 1.0 / self.num_domains
        if is_stage_1:
            # Offset +10.0 en Stage 1 pour que save_top_k ne selectionne que des checkpoints harmonises (Stage 2)
            composite = 10.0 + loss_rec + self.lambda_composite * (1.0 - mean_acc).clamp(min=0.0)
        else:
            composite = loss_rec + self.lambda_composite * (mean_acc - chance).clamp(min=0.0)

        logs = {
            "val/rec_loss": loss_rec,
            "val/l1": loss_l1,
            "val/ssim": ssim_score,
            "val/domain_loss": loss_dm,
            "val/domain_acc": mean_acc,
            "val/confusion_loss": loss_conf,
            "val/composite_score": composite,
        }
        for i, acc_s in enumerate(acc_per_scale):
            logs[f"val/domain_acc_s{i}"] = acc_s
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

        dmax = max(5.0, src_s.max().item(), pred_s.max().item())
        imgs = (torch.cat([src_s, pred_s], dim=3) / dmax).clamp(0.0, 1.0)
        grid = make_grid(imgs, nrow=1, padding=2).float()
        wandb.log({
            "Validation/Reconstruction": wandb.Image(
                grid.permute(1, 2, 0).cpu().numpy(),
                caption=f"Gauche: PET Standard | Droite: Skip-UNet Harmonise (epoch {self.current_epoch})",
            )
        })
