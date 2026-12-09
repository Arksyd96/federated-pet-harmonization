from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableHFRadiomicsExtractor(nn.Module):
    """
    Extracteur differentiable 3D de radiomiques sensibles au scanner sur l'image reconstruite x_hat.

    Exclut volontairement les ancres biologiques/pronostiques First-Order (SUVmean, Median, Energy,
    TotalEnergy, RMS), qui sont preservees separement dans la perte de reconstruction.
    Cible les familles fortement biaisees par le scanner, la PSF (Point Spread Function) et le bruit :
      - Gradients 3D, Laplacien 3D, ecart-type local et ratio haute-frequence (10 features)
      - Spectre de puissance radial 3D par FFT / rfftn (8 bandes)
      - Soft-GLCM 3D differentiable (6 features : contraste, dissimilarite, homogeneite, ASM, entropie, correlation)
      - First-Order de dispersion, forme d'histogramme et pic (11 features si use_fo_dispersion=True) :
        fo_std, fo_mad, fo_iqr, fo_range_p99_p10, fo_softmax (proxy lisse SUVmax), fo_skew, fo_kurt,
        fo_soft_entropy, fo_soft_uniformity, plus fo_loc_mad et fo_loc_range locaux (fenetre 3x5x5,
        isolant la dispersion intra-organe meme sur des patchs anatomiquement heterogenes).

    Total : 24 features (HF + FFT + GLCM6), 35 features (legacy_11 FO), ou 39 features en mode cible
    Shiri/Alsyed/Curie (HF10 + FFT8 + GLCM9 + GLRLM4 + GLDM/GLSZM4 + FO_targeted4), calculees en float32
    pour garantir des gradients stables sous entrainement bf16-mixed.
    """

    def __init__(
        self,
        suv_global_log_max: float = 6.0,
        body_suv_threshold: float = 0.2,
        spatial_mode: str = "full_10",
        use_fft: bool = True,
        n_fft_bands: int = 8,
        use_soft_glcm: bool = True,
        use_glcm_extended: bool = False,
        use_soft_glrlm: bool = False,
        use_soft_gldm: bool = False,
        glcm_bins: int = 16,
        use_fo_dispersion: bool = False,
        fo_mode: str = "",
        fo_hist_bins: int = 32,
    ):
        super().__init__()
        self.suv_global_log_max = float(suv_global_log_max)
        self.body_log_threshold = float(torch.log1p(torch.tensor(body_suv_threshold)).item())
        self.spatial_mode = str(spatial_mode)
        assert self.spatial_mode in {"full_10", "hf_6"}, f"spatial_mode inconnu: {self.spatial_mode}"
        self.use_fft = bool(use_fft)
        self.n_fft_bands = int(n_fft_bands) if self.use_fft else 0
        self.use_soft_glcm = bool(use_soft_glcm)
        self.use_glcm_extended = bool(use_glcm_extended) and self.use_soft_glcm
        self.use_soft_glrlm = bool(use_soft_glrlm)
        self.use_soft_gldm = bool(use_soft_gldm)
        self.glcm_bins = int(glcm_bins)
        # Retro-compatibilite : fo_mode="" mappe use_fo_dispersion -> "legacy_11" ou "none"
        if fo_mode:
            self.fo_mode = str(fo_mode)
        else:
            self.fo_mode = "legacy_11" if use_fo_dispersion else "none"
        assert self.fo_mode in {"none", "legacy_11", "targeted_4"}, f"fo_mode inconnu: {self.fo_mode}"
        self.use_fo_dispersion = self.fo_mode != "none"
        self.fo_hist_bins = int(fo_hist_bins)

        # Cache pour les masques radiaux FFT (depend de la forme D, H, W du patch)
        self._fft_cache_key: Tuple[int, int, int, torch.device] = (-1, -1, -1, torch.device("cpu"))
        self._fft_band_masks: torch.Tensor = torch.empty(0)
        self._fft_band_counts: torch.Tensor = torch.empty(0)

        # Buffers partages pour Soft-GLCM / Soft-GLRLM / Soft-GLDM-GLSZM
        centers = torch.linspace(0.0, 3.8, self.glcm_bins)
        self.register_buffer("_glcm_centers", centers, persistent=False)
        self._glcm_sigma = (3.8 / max(1, self.glcm_bins - 1)) * 0.75
        idx = torch.arange(self.glcm_bins, dtype=torch.float32)
        ii, jj = torch.meshgrid(idx, idx, indexing="ij")
        self.register_buffer("_glcm_idx", idx, persistent=False)
        self.register_buffer("_glcm_ii", ii, persistent=False)
        self.register_buffer("_glcm_jj", jj, persistent=False)
        self.register_buffer("_glcm_diff", ii - jj, persistent=False)
        # Poids IBSI bas-niveaux de gris 1 / i^2 (i = 1..K) pour LRLGLE / LDLGLE / LALGLE
        inv_i2 = 1.0 / torch.arange(1, self.glcm_bins + 1, dtype=torch.float32).pow(2)
        self.register_buffer("_glcm_inv_i2", inv_i2, persistent=False)
        # Masque d'aggregation |i - j| == k pour DifferenceEntropy (K, K, K)
        abs_diff = (ii - jj).abs().long()
        diff_mask = torch.stack([(abs_diff == k).float() for k in range(self.glcm_bins)], dim=0)
        self.register_buffer("_glcm_diff_mask", diff_mask, persistent=False)

        # Buffers pour l'histogramme doux First-Order (entropie + uniformite)
        fo_centers = torch.linspace(0.0, 4.0, self.fo_hist_bins)
        self.register_buffer("_fo_centers", fo_centers, persistent=False)
        self._fo_sigma = (4.0 / max(1, self.fo_hist_bins - 1)) * 0.75
        self.register_buffer("_fo_qs", torch.tensor([0.10, 0.25, 0.75, 0.99], dtype=torch.float32), persistent=False)

    @property
    def num_features(self) -> int:
        n_sp = 6 if self.spatial_mode == "hf_6" else 10
        n_glcm = (9 if self.use_glcm_extended else 6) if self.use_soft_glcm else 0
        n_rlm = 4 if self.use_soft_glrlm else 0
        n_gldm = 4 if self.use_soft_gldm else 0
        n_fo = 11 if self.fo_mode == "legacy_11" else (4 if self.fo_mode == "targeted_4" else 0)
        return n_sp + self.n_fft_bands + n_glcm + n_rlm + n_gldm + n_fo

    @property
    def feature_names(self) -> List[str]:
        if self.spatial_mode == "hf_6":
            names = ["sp_gz", "sp_gy", "sp_gx", "sp_gmag_mean", "sp_lap_abs", "sp_hf_ratio"]
        else:
            names = [
                "sp_gz", "sp_gy", "sp_gx", "sp_gmag_mean", "sp_gmag_std",
                "sp_lap_abs", "sp_lap_std", "sp_locstd_mean", "sp_locstd_std", "sp_hf_ratio",
            ]
        if self.use_fft:
            names.extend([f"fft_band_{k}" for k in range(self.n_fft_bands)])
        if self.use_soft_glcm:
            names.extend([
                "glcm_contrast", "glcm_dissim", "glcm_homog",
                "glcm_asm", "glcm_entropy", "glcm_corr",
            ])
            if self.use_glcm_extended:
                names.extend(["glcm_id", "glcm_diff_entropy", "glcm_max_prob"])
        if self.use_soft_glrlm:
            names.extend(["rlm_sre", "rlm_lre", "rlm_rp", "rlm_lrlgle"])
        if self.use_soft_gldm:
            names.extend(["gldm_sde", "gldm_lde", "gldm_ldlgle", "glszm_zp"])
        if self.fo_mode == "legacy_11":
            names.extend([
                "fo_std", "fo_mad", "fo_iqr", "fo_range_p99_p10", "fo_softmax",
                "fo_skew", "fo_kurt", "fo_soft_entropy", "fo_soft_uniformity",
                "fo_loc_mad", "fo_loc_range",
            ])
        elif self.fo_mode == "targeted_4":
            names.extend(["fo_rel_var", "fo_soft_uniformity", "fo_loc_var", "fo_loc_mad"])
        return names

    def _norm_to_log1p_suv(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Convertit [-1, 1] vers log1p(SUV) >= 0 tout en gardant un gradient propre."""
        return (0.5 * (x_norm.float() + 1.0) * self.suv_global_log_max).clamp(min=0.0)

    def _get_fft_band_masks(self, d: int, h: int, w: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (d, h, w, device)
        if self._fft_cache_key != key:
            rad = (
                torch.fft.fftfreq(d, device=device).view(d, 1, 1).pow(2)
                + torch.fft.fftfreq(h, device=device).view(1, h, 1).pow(2)
                + torch.fft.rfftfreq(w, device=device).view(1, 1, w // 2 + 1).pow(2)
            ).sqrt()
            edges = torch.linspace(0.0, float(rad.max().item()) + 1e-6, self.n_fft_bands + 1, device=device)
            masks = torch.stack(
                [((rad >= edges[k]) & (rad < edges[k + 1])).float() for k in range(self.n_fft_bands)],
                dim=0,
            )  # (K, D, H, W2)
            counts = masks.sum(dim=(1, 2, 3)).clamp(min=1.0)  # (K,)
            self._fft_band_masks = masks
            self._fft_band_counts = counts
            self._fft_cache_key = key
        return self._fft_band_masks, self._fft_band_counts

    def _extract_grad_lap_local(self, x_log: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        dz = (x_log[:, :, 1:, :, :] - x_log[:, :, :-1, :, :]).pow(2).add(eps).sqrt()
        dy = (x_log[:, :, :, 1:, :] - x_log[:, :, :, :-1, :]).pow(2).add(eps).sqrt()
        dx = (x_log[:, :, :, :, 1:] - x_log[:, :, :, :, :-1]).pow(2).add(eps).sqrt()

        m_sub = mask[:, :, :-1, :-1, :-1]
        m_sub = torch.where(
            (m_sub.sum(dim=(1, 2, 3, 4)) < 16.0).view(-1, 1, 1, 1, 1),
            torch.ones_like(m_sub),
            m_sub,
        )
        w_sub = m_sub / (m_sub.sum(dim=(1, 2, 3, 4), keepdim=True) + 1e-8)

        gz = dz[:, :, :, :-1, :-1]
        gy = dy[:, :, :-1, :, :-1]
        gx = dx[:, :, :-1, :-1, :]
        gmag = (gz.pow(2) + gy.pow(2) + gx.pow(2) + eps).sqrt()

        gz_m = (w_sub * gz).sum(dim=(1, 2, 3, 4))
        gy_m = (w_sub * gy).sum(dim=(1, 2, 3, 4))
        gx_m = (w_sub * gx).sum(dim=(1, 2, 3, 4))
        gmag_m = (w_sub * gmag).sum(dim=(1, 2, 3, 4))
        gmag_s = (w_sub * (gmag - gmag_m.view(-1, 1, 1, 1, 1)).pow(2)).sum(dim=(1, 2, 3, 4)).add(eps).sqrt()

        lap = (
            x_log[:, :, 2:, 1:-1, 1:-1] + x_log[:, :, :-2, 1:-1, 1:-1]
            + x_log[:, :, 1:-1, 2:, 1:-1] + x_log[:, :, 1:-1, :-2, 1:-1]
            + x_log[:, :, 1:-1, 1:-1, 2:] + x_log[:, :, 1:-1, 1:-1, :-2]
            - 6.0 * x_log[:, :, 1:-1, 1:-1, 1:-1]
        )
        m_in = mask[:, :, 1:-1, 1:-1, 1:-1]
        m_in = torch.where(
            (m_in.sum(dim=(1, 2, 3, 4)) < 16.0).view(-1, 1, 1, 1, 1),
            torch.ones_like(m_in),
            m_in,
        )
        w_in = m_in / (m_in.sum(dim=(1, 2, 3, 4), keepdim=True) + 1e-8)
        lap_abs = (w_in * lap.pow(2).add(eps).sqrt()).sum(dim=(1, 2, 3, 4))
        lap_std = (w_in * lap.pow(2)).sum(dim=(1, 2, 3, 4)).add(eps).sqrt()

        lm = F.avg_pool3d(x_log, 3, stride=1, padding=1)
        lsq = F.avg_pool3d(x_log.pow(2), 3, stride=1, padding=1)
        lstd = (lsq - lm.pow(2)).clamp(min=eps).sqrt()
        mf = torch.where(
            (mask.sum(dim=(1, 2, 3, 4)) < 16.0).view(-1, 1, 1, 1, 1),
            torch.ones_like(mask),
            mask,
        )
        wf = mf / (mf.sum(dim=(1, 2, 3, 4), keepdim=True) + 1e-8)
        lstd_m = (wf * lstd).sum(dim=(1, 2, 3, 4))
        lstd_s = (wf * (lstd - lstd_m.view(-1, 1, 1, 1, 1)).pow(2)).sum(dim=(1, 2, 3, 4)).add(eps).sqrt()

        hf_ratio = lap_std / (gmag_m + 1e-3)

        if self.spatial_mode == "hf_6":
            return torch.stack([gz_m, gy_m, gx_m, gmag_m, lap_abs, hf_ratio], dim=1)

        return torch.stack(
            [gz_m, gy_m, gx_m, gmag_m, gmag_s, lap_abs, lap_std, lstd_m, lstd_s, hf_ratio],
            dim=1,
        )

    def _extract_fft_radial(self, x_log: torch.Tensor) -> torch.Tensor:
        xc = x_log - x_log.mean(dim=(2, 3, 4), keepdim=True)
        F3 = torch.fft.rfftn(xc.squeeze(1), dim=(-3, -2, -1), norm="ortho")
        psd = F3.real.pow(2) + F3.imag.pow(2)  # (B, D, H, W2)
        masks, counts = self._get_fft_band_masks(x_log.shape[2], x_log.shape[3], x_log.shape[4], psd.device)
        band_means = torch.einsum("bdhw,kdhw->bk", psd, masks) / counts.unsqueeze(0)
        return torch.log1p(band_means.clamp(min=0.0))

    def _compute_soft_bins(self, x_log: torch.Tensor) -> torch.Tensor:
        """Assignation douce aux K niveaux de gris (B, D, H, W, K), partagee par GLCM/GLRLM/GLDM."""
        xl = x_log.squeeze(1)  # (B, D, H, W)
        return torch.softmax(
            -0.5 * ((xl.unsqueeze(-1) - self._glcm_centers) / self._glcm_sigma).pow(2),
            dim=-1,
        )

    def _extract_soft_glcm(self, assign: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B = assign.shape[0]
        m = mask.squeeze(1)     # (B, D, H, W)
        n_bins = self.glcm_bins

        P_total = torch.zeros(B, n_bins, n_bins, device=assign.device, dtype=torch.float32)
        for a1, a2, mp in (
            (assign[:, :, :, :-1, :], assign[:, :, :, 1:, :], m[:, :, :, :-1] * m[:, :, :, 1:]),
            (assign[:, :, :-1, :, :], assign[:, :, 1:, :, :], m[:, :, :-1, :] * m[:, :, 1:, :]),
            (assign[:, :-1, :, :, :], assign[:, 1:, :, :, :], m[:, :-1, :, :] * m[:, 1:, :, :]),
        ):
            c_mat = torch.bmm(
                (a1 * mp.unsqueeze(-1)).reshape(B, -1, n_bins).transpose(1, 2),
                a2.reshape(B, -1, n_bins),
            )
            P_total = P_total + 0.5 * (c_mat + c_mat.transpose(1, 2))

        P = P_total / (P_total.sum(dim=(1, 2), keepdim=True) + 1e-6)
        d = self._glcm_diff.unsqueeze(0)
        d_abs = d.abs()
        contrast = (P * d.pow(2)).sum(dim=(1, 2))
        dissim = (P * d_abs).sum(dim=(1, 2))
        homog = (P / (1.0 + d.pow(2))).sum(dim=(1, 2))
        asm = P.pow(2).sum(dim=(1, 2))
        ent = -(P * torch.log2(P.clamp(min=1e-7))).sum(dim=(1, 2))

        px = P.sum(dim=2)
        mu = (px * self._glcm_idx.unsqueeze(0)).sum(dim=1)
        sig = (px * (self._glcm_idx.unsqueeze(0) - mu.unsqueeze(1)).pow(2)).sum(dim=1).add(1e-6).sqrt()
        corr = (
            P
            * (self._glcm_ii.unsqueeze(0) - mu.view(-1, 1, 1))
            * (self._glcm_jj.unsqueeze(0) - mu.view(-1, 1, 1))
        ).sum(dim=(1, 2)) / (sig.pow(2) + 1e-6)

        feats = [contrast, dissim, homog, asm, ent, corr]
        if self.use_glcm_extended:
            glcm_id = (P / (1.0 + d_abs)).sum(dim=(1, 2))
            p_diff = torch.einsum("bij,kij->bk", P, self._glcm_diff_mask).clamp(min=1e-7)
            diff_ent = -(p_diff * torch.log2(p_diff)).sum(dim=1)
            w_max = torch.softmax(P.reshape(B, -1) / 0.02, dim=1).reshape(B, n_bins, n_bins)
            max_prob = (P * w_max).sum(dim=(1, 2))
            feats.extend([glcm_id, diff_ent, max_prob])
        return torch.stack(feats, dim=1)

    def _extract_soft_glrlm(self, assign: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Proxys differentiables 3D de GLRLM (SRE, LRE, RunPercentage, LongRunLowGrayLevelEmphasis).
        Estime la longueur de plage locale L in [1, 5] le long des 3 axes X, Y, Z a partir de la
        probabilite douce que des voxels consecutifs partagent le meme niveau de gris.
        """
        m = mask.squeeze(1)  # (B, D, H, W)
        w_low = (assign * self._glcm_inv_i2).sum(dim=-1)  # (B, D, H, W)

        m_safe = torch.where(
            (m.sum(dim=(1, 2, 3)) < 16.0).view(-1, 1, 1, 1),
            torch.ones_like(m),
            m,
        )
        w = m_safe / (m_safe.sum(dim=(1, 2, 3), keepdim=True) + 1e-8)

        sre_acc = lre_acc = rp_acc = lrlgle_acc = 0.0
        for axis in (1, 2, 3):  # D, H, W
            # Probabilite que deux voxels adjacents sur l'axe partagent le meme niveau de gris
            a0 = assign.narrow(axis, 0, assign.shape[axis] - 1)
            a1 = assign.narrow(axis, 1, assign.shape[axis] - 1)
            m0 = m.narrow(axis, 0, m.shape[axis] - 1)
            m1 = m.narrow(axis, 1, m.shape[axis] - 1)
            s1 = (a0 * a1).sum(dim=-1) * m0 * m1  # longueur (N-1) sur axis

            pad_shape = list(s1.shape)
            pad_shape[axis] = 1
            z1 = torch.zeros(pad_shape, device=assign.device, dtype=s1.dtype)
            c1 = torch.cat([s1, z1], dim=axis)  # (B, D, H, W)

            # Continuation multi-pas jusqu'a 4 pas (L in [1, 5])
            L = 1.0 + c1
            prev = s1
            for step in range(2, 5):
                if s1.shape[axis] <= step - 1:
                    break
                nxt = prev.narrow(axis, 0, prev.shape[axis] - 1) * s1.narrow(axis, step - 1, s1.shape[axis] - (step - 1))
                p_shape = list(nxt.shape)
                p_shape[axis] = step
                L = L + torch.cat([nxt, torch.zeros(p_shape, device=assign.device, dtype=nxt.dtype)], dim=axis)
                prev = nxt

            L2 = L.pow(2)
            sre_acc = sre_acc + (w / L2).sum(dim=(1, 2, 3))
            lre_acc = lre_acc + (w * L2).sum(dim=(1, 2, 3))
            rp_acc = rp_acc + (w / L).sum(dim=(1, 2, 3))
            lrlgle_acc = lrlgle_acc + (w * L2 * w_low).sum(dim=(1, 2, 3))

        return torch.stack([sre_acc / 3.0, lre_acc / 3.0, rp_acc / 3.0, lrlgle_acc / 3.0], dim=1)

    def _extract_soft_gldm(self, assign: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Proxys differentiables 3D de GLDM/GLSZM (SDE/SAE, LDE/LAE, LDLGLE/LALGLE, ZonePercentage).
        Calcule le nombre doux de voisins 26-connexes dans le meme niveau de gris via avg_pool3d(3).
        """
        m = mask.squeeze(1)  # (B, D, H, W)
        w_low = (assign * self._glcm_inv_i2).sum(dim=-1)  # (B, D, H, W)

        a_ch = (assign * m.unsqueeze(-1)).permute(0, 4, 1, 2, 3).contiguous()  # (B, K, D, H, W)
        nbr_sum = F.avg_pool3d(a_ch, kernel_size=3, stride=1, padding=1) * 27.0 - a_ch
        dep = 1.0 + (a_ch * nbr_sum.clamp(min=0.0)).sum(dim=1)  # (B, D, H, W) in [1, 27]

        m_safe = torch.where(
            (m.sum(dim=(1, 2, 3)) < 16.0).view(-1, 1, 1, 1),
            torch.ones_like(m),
            m,
        )
        w = m_safe / (m_safe.sum(dim=(1, 2, 3), keepdim=True) + 1e-8)

        dep2 = dep.pow(2)
        sde = (w / dep2).sum(dim=(1, 2, 3))
        lde = (w * dep2).sum(dim=(1, 2, 3)) / 100.0
        ldlgle = (w * dep2 * w_low).sum(dim=(1, 2, 3)) / 10.0
        zp = (w / dep).sum(dim=(1, 2, 3))
        return torch.stack([sde, lde, ldlgle, zp], dim=1)

    def _extract_fo_targeted(self, x_log: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        4 features First-Order ciblees Shiri/Alsyed/Curie uniquement :
        - fo_rel_var : Variance relative (Shiri COV > 20%, cov_ctr = 30.3%, H = 223)
        - fo_soft_uniformity : Uniformity sur histogramme normalise (H = 221, dOS = +0.020)
        - fo_loc_var & fo_loc_mad : Variance et MAD locales relatives 3x5x5 (isole le bruit machine
          intra-organe sans detruire le contraste tumoral global / Entropy / IQR / SUVmax).
        """
        eps = 1e-6
        B = x_log.shape[0]
        xf = x_log.reshape(B, -1)
        mf = mask.reshape(B, -1)
        mf_safe = torch.where(mf.sum(dim=1, keepdim=True) < 16.0, torch.ones_like(mf), mf)
        w = mf_safe / (mf_safe.sum(dim=1, keepdim=True) + 1e-8)

        mean = (w * xf).sum(dim=1, keepdim=True)
        scale_ref = mean.squeeze(1) + 0.2
        diff = xf - mean
        rel_var = (w * diff.pow(2)).sum(dim=1) / scale_ref.pow(2)

        xf_norm = (xf / (mean + 0.2)).clamp(0.0, 4.0)
        probs = (
            torch.softmax(-0.5 * ((xf_norm.unsqueeze(-1) - self._fo_centers.view(1, 1, -1)) / self._fo_sigma).pow(2), dim=-1)
            * w.unsqueeze(-1)
        ).sum(dim=1).clamp(min=1e-7)
        fo_unif = probs.pow(2).sum(dim=1)

        kd = 3 if x_log.shape[2] >= 3 else 1
        pad = (kd // 2, 2, 2)
        loc_mean = F.avg_pool3d(x_log, (kd, 5, 5), stride=1, padding=pad)
        loc_scale = loc_mean + 0.2
        loc_diff = x_log - loc_mean
        loc_var_map = loc_diff.pow(2) / loc_scale.pow(2)
        loc_mad_map = loc_diff.pow(2).add(eps).sqrt() / loc_scale

        m5 = torch.where(
            (mask.sum(dim=(1, 2, 3, 4)) < 16.0).view(-1, 1, 1, 1, 1),
            torch.ones_like(mask),
            mask,
        )
        w5 = m5 / (m5.sum(dim=(1, 2, 3, 4), keepdim=True) + 1e-8)
        fo_loc_var = (w5 * loc_var_map).sum(dim=(1, 2, 3, 4))
        fo_loc_mad = (w5 * loc_mad_map).sum(dim=(1, 2, 3, 4))

        return torch.stack([rel_var, fo_unif, fo_loc_var, fo_loc_mad], dim=1)

    def _extract_fo_dispersion(self, x_log: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        11 features First-Order de dispersion, forme d'histogramme et pic (sans Mean/Median/Energy/RMS).
        Inclut fo_loc_mad et fo_loc_range (fenetre 3x5x5) qui isolent la dispersion scanner intra-organe
        meme sur des patchs corps entier anatomiquement heterogenes.
        """
        eps = 1e-6
        B = x_log.shape[0]
        xf = x_log.reshape(B, -1)
        mf = mask.reshape(B, -1)
        mf_safe = torch.where(mf.sum(dim=1, keepdim=True) < 16.0, torch.ones_like(mf), mf)
        w = mf_safe / (mf_safe.sum(dim=1, keepdim=True) + 1e-8)

        # Moments centres (dispersion & forme) normalises par mean (invariants d'echelle :
        # empeche la confusion de tricher en assombrissant globalement l'image pour reduire std/mad/iqr)
        mean = (w * xf).sum(dim=1, keepdim=True)
        scale_ref = mean.squeeze(1) + 0.2
        diff = xf - mean
        var = (w * diff.pow(2)).sum(dim=1).add(eps)
        std = var.sqrt()
        rel_std = std / scale_ref
        rel_mad = (w * diff.pow(2).add(eps).sqrt()).sum(dim=1) / scale_ref

        # Skewness et Kurtosis (deja invariants d'echelle ; denominateur >= 0.05 pour stabilite)
        z = diff / (std.unsqueeze(1) + 0.05)
        skew = (w * z.pow(3)).sum(dim=1).clamp(-10.0, 10.0)
        kurt = torch.log1p((w * z.pow(4)).sum(dim=1).clamp(min=0.0, max=100.0))

        # Quantiles relatifs (IQR/mean, Range/mean) et ratio pic/moyenne (proxy SUVmax / SUVmean)
        tau = 0.08
        q_list = []
        smax_list = []
        for i in range(B):
            vals = xf[i][mf[i] > 0.5]
            if vals.numel() < 16:
                vals = xf[i]
            q_list.append(torch.quantile(vals, self._fo_qs))
            ws = torch.softmax(vals / tau, dim=0)
            smax_list.append((ws * vals).sum())
        Q = torch.stack(q_list, dim=0)  # (B, 4) -> [p10, p25, p75, p99]
        rel_iqr = (Q[:, 2] - Q[:, 1]) / scale_ref
        rel_rng = (Q[:, 3] - Q[:, 0]) / scale_ref
        rel_softmax = torch.stack(smax_list, dim=0) / scale_ref

        # Histogramme doux sur valeurs normalisees par mean (entropie & uniformite sans biais d'assombrissement)
        xf_norm = (xf / (mean + 0.2)).clamp(0.0, 4.0)
        probs = (
            torch.softmax(-0.5 * ((xf_norm.unsqueeze(-1) - self._fo_centers.view(1, 1, -1)) / self._fo_sigma).pow(2), dim=-1)
            * w.unsqueeze(-1)
        ).sum(dim=1).clamp(min=1e-7)
        fo_ent = -(probs * torch.log2(probs)).sum(dim=1)
        fo_unif = probs.pow(2).sum(dim=1)

        # Dispersion First-Order locale relative intra-organe sur fenetre 3x5x5 (isole bruit scanner sans biais global)
        kd = 3 if x_log.shape[2] >= 3 else 1
        pad = (kd // 2, 2, 2)
        loc_mean = F.avg_pool3d(x_log, (kd, 5, 5), stride=1, padding=pad)
        loc_scale = loc_mean + 0.2
        loc_mad_map = (x_log - loc_mean).pow(2).add(eps).sqrt() / loc_scale
        loc_max_map = F.max_pool3d(x_log, (kd, 5, 5), stride=1, padding=pad)
        loc_min_map = -F.max_pool3d(-x_log, (kd, 5, 5), stride=1, padding=pad)
        loc_rng_map = (loc_max_map - loc_min_map).clamp(min=0.0) / loc_scale

        m5 = torch.where(
            (mask.sum(dim=(1, 2, 3, 4)) < 16.0).view(-1, 1, 1, 1, 1),
            torch.ones_like(mask),
            mask,
        )
        w5 = m5 / (m5.sum(dim=(1, 2, 3, 4), keepdim=True) + 1e-8)
        fo_loc_mad = (w5 * loc_mad_map).sum(dim=(1, 2, 3, 4))
        fo_loc_rng = (w5 * loc_rng_map).sum(dim=(1, 2, 3, 4))

        return torch.stack(
            [rel_std, rel_mad, rel_iqr, rel_rng, rel_softmax, skew, kurt, fo_ent, fo_unif, fo_loc_mad, fo_loc_rng],
            dim=1,
        )

    def forward(self, x_hat_norm: torch.Tensor, x_ref_norm: torch.Tensor) -> torch.Tensor:
        """
        Extrait le vecteur de radiomiques sensibles au scanner (B, F) depuis x_hat_norm en float32.
        Le masque corps est calcule sur l'image d'entree x_ref_norm detachee (support fixe).
        """
        if x_hat_norm.ndim != 5:
            raise ValueError(f"DifferentiableHFRadiomicsExtractor attend un volume 5D (B,C,D,H,W), recu {tuple(x_hat_norm.shape)}")

        with torch.amp.autocast(device_type=x_hat_norm.device.type, enabled=False):
            x_log = self._norm_to_log1p_suv(x_hat_norm)
            with torch.no_grad():
                ref_log = self._norm_to_log1p_suv(x_ref_norm.detach())
                mask = (ref_log > self.body_log_threshold).float()

            f_grad = self._extract_grad_lap_local(x_log, mask)
            parts = [f_grad]
            if self.use_fft:
                parts.append(self._extract_fft_radial(x_log))
            if self.use_soft_glcm or self.use_soft_glrlm or self.use_soft_gldm:
                assign = self._compute_soft_bins(x_log)
                if self.use_soft_glcm:
                    parts.append(self._extract_soft_glcm(assign, mask))
                if self.use_soft_glrlm:
                    parts.append(self._extract_soft_glrlm(assign, mask))
                if self.use_soft_gldm:
                    parts.append(self._extract_soft_gldm(assign, mask))
            if self.fo_mode == "legacy_11":
                parts.append(self._extract_fo_dispersion(x_log, mask))
            elif self.fo_mode == "targeted_4":
                parts.append(self._extract_fo_targeted(x_log, mask))
            return torch.cat(parts, dim=1)


class RadiomicsDomainClassifier(nn.Module):
    """
    Classifieur de domaine leger sur le vecteur de radiomiques differentiables (24 ou 35 features).
    Utilise BatchNorm1d en entree pour normaliser les echelles heterogenes (ex: fft_band vs glcm_contrast)
    avec statistiques figees en mode eval() pendant l'etape de confusion.
    """

    def __init__(self, in_features: int, num_domains: int, hidden_dim: int = 128):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_features, affine=True)
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, rad_feats: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=rad_feats.device.type, enabled=False):
            return self.net(self.input_norm(rad_feats.float()))


class CrossCenterContrastiveAlignment(nn.Module):
    """
    Module contrastif + alignement de moments inter-centres (non-adversarial, minimisation directe) :
    1. InfoNCE doux apparie par tissu (inter-centres) :
       - Calcule un profil biologique de tissu (moyenne corps, RMS corps, fraction corps) sur l'entree
         detachee x_ref (invariant au bruit scanner : COV SUVmean ~ 2.9%).
       - Rapproche les embeddings (radiomiques 27D ou bottleneck) de patchs provenant de SCANNERS
         DIFFERENTS mais de meme profil tissulaire, tout en repoussant les tissus differents.
    2. Alignement de moments inter-centres (CORAL diagonal) :
       - Aligne la moyenne et l'ecart-type par centre des features standardisees sur (0, 1).
    """

    def __init__(
        self,
        suv_global_log_max: float = 6.0,
        body_suv_threshold: float = 0.2,
        tau_nce: float = 0.2,
        tau_bio: float = 0.35,
    ):
        super().__init__()
        self.suv_global_log_max = float(suv_global_log_max)
        self.body_log_threshold = float(torch.log1p(torch.tensor(body_suv_threshold)).item())
        self.tau_nce = float(tau_nce)
        self.tau_bio = float(tau_bio)

    @torch.no_grad()
    def _tissue_profile(self, x_ref_norm: torch.Tensor) -> torch.Tensor:
        ref_log = (0.5 * (x_ref_norm.detach().float() + 1.0) * self.suv_global_log_max).clamp(min=0.0)
        reduce_dims = tuple(range(1, ref_log.ndim))
        mask = (ref_log > self.body_log_threshold).float()
        body_frac = mask.mean(dim=reduce_dims)
        m_sum = mask.sum(dim=reduce_dims, keepdim=True)
        m_safe = torch.where(m_sum < 16.0, torch.ones_like(mask), mask)
        w = m_safe / (m_safe.sum(dim=reduce_dims, keepdim=True) + 1e-8)
        bio_mean = (w * ref_log).sum(dim=reduce_dims)
        bio_rms = (w * ref_log.pow(2)).sum(dim=reduce_dims).add(1e-6).sqrt()
        t = torch.stack([bio_mean, bio_rms, body_frac], dim=1)  # (B, 3)
        t_std = t.std(dim=0, keepdim=True).clamp(min=1e-4)
        return (t - t.mean(dim=0, keepdim=True)) / t_std

    def _soft_infonce(
        self, emb: torch.Tensor, t_bio: torch.Tensor, domain_labels: torch.Tensor
    ) -> torch.Tensor:
        B = emb.shape[0]
        if B < 4:
            return emb.new_zeros(())
        z = emb / emb.pow(2).sum(dim=1, keepdim=True).add(1e-8).sqrt()
        sim = torch.mm(z, z.t()) / self.tau_nce

        with torch.no_grad():
            d2_bio = torch.cdist(t_bio, t_bio).pow(2)
            same_dom = domain_labels.unsqueeze(1) == domain_labels.unsqueeze(0)
            diff_dom = (~same_dom).float()
            w_pos = diff_dom * torch.exp(-d2_bio / (2.0 * self.tau_bio * self.tau_bio))
            w_sum = w_pos.sum(dim=1, keepdim=True)
            valid = w_sum.squeeze(1) > 1e-4
            p_pos = w_pos / (w_sum + 1e-8)

        if not valid.any():
            return emb.new_zeros(())
        # Masque les paires intra-centre (diagonale incluse) pour eviter de repousser deux patchs
        # d'un meme organe issus du meme scanner ; les 32 autres patchs inter-centres servent de contrastes.
        sim = sim.masked_fill(same_dom, -1e9)
        log_prob = F.log_softmax(sim, dim=1)
        loss_per = -(p_pos * log_prob).sum(dim=1)
        return loss_per[valid].mean()

    def _moment_alignment(self, r_std: torch.Tensor, domain_labels: torch.Tensor) -> torch.Tensor:
        losses = []
        for dom in torch.unique(domain_labels):
            m = domain_labels == dom
            if int(m.sum().item()) < 2:
                continue
            rc = r_std[m]
            mu_c = rc.mean(dim=0)
            sd_c = rc.var(dim=0, unbiased=False).add(1e-4).sqrt()
            losses.append(mu_c.pow(2).mean() + 0.5 * (sd_c - 1.0).pow(2).mean())
        if not losses:
            return r_std.new_zeros(())
        return torch.stack(losses).mean()

    def forward(
        self,
        rad_feats: torch.Tensor,
        x_ref_norm: torch.Tensor,
        domain_labels: torch.Tensor,
        bottleneck_feat: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=rad_feats.device.type, enabled=False):
            rf = rad_feats.float()
            mu = rf.mean(dim=0, keepdim=True)
            sd = rf.var(dim=0, keepdim=True, unbiased=False).add(1e-6).sqrt()
            r_std = (rf - mu) / sd

            t_bio = self._tissue_profile(x_ref_norm)
            loss_nce_rad = self._soft_infonce(r_std, t_bio, domain_labels)
            loss_coral_rad = self._moment_alignment(r_std, domain_labels)

            if bottleneck_feat is not None:
                bn = bottleneck_feat.float()
                reduce_dims = tuple(range(2, bn.ndim))
                bn_gap = bn.mean(dim=reduce_dims)
                bn_sd = bn_gap.var(dim=0, keepdim=True, unbiased=False).add(1e-6).sqrt()
                bn_std = (bn_gap - bn_gap.mean(dim=0, keepdim=True)) / bn_sd
                loss_nce_bn = self._soft_infonce(bn_std, t_bio, domain_labels)
            else:
                loss_nce_bn = rf.new_zeros(())
            return loss_nce_rad, loss_coral_rad, loss_nce_bn
