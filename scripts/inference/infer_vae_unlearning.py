import argparse
import os
import torch
import torchio as tio
from omegaconf import OmegaConf

from pet_harmonization.data import CachedUnlearningDataModule, MultiDomainUnlearningDataModule
from pet_harmonization.models.vae_unlearning import UnlearningVAE
from pet_harmonization.utils import infer_volume_hann, set_seed

# Checkpoint de reference du VAE Gaussien entraine le 23 oct. 2026
DEFAULT_GAUSSIAN_CKPT = (
    "runs/vae-unlearning/2026_10_23_162550_gaussian/checkpoints/"
    "2-epoch=127-rec=0.0201-style=0.960-content=0.172.ckpt"
)


def process_subject(
    model: UnlearningVAE,
    batch: dict,
    device: torch.device,
    curr_idx: int,
    total_subjects: int,
    spatial_dims: int,
    harmonization_mode: str,
    alpha: float,
    patch_size: tuple,
    patch_overlap: tuple,
    patch_batch_size: int,
    filename: str,
    override: bool,
    z_style_fixed: torch.Tensor = None,
    sample_posterior: bool = True,
):
    subject = tio.utils.get_subjects_from_batch(batch)[0]
    subject_name = subject["subject_name"]
    subj_out_dir = batch["subject_path"][0]
    pred_path = os.path.join(subj_out_dir, f"harmonized-pet-{filename}.nii.gz")

    print(f"\n[{curr_idx}/{total_subjects}] Sujet : {subject_name} (mode={harmonization_mode}, sample_posterior={sample_posterior})")
    if os.path.exists(pred_path) and not override:
        print(f"Skip : {os.path.basename(pred_path)} existe deja.")
        return

    style_channels = getattr(model.hparams, "style_channels", 256)
    if z_style_fixed is not None:
        current_z_style = z_style_fixed
        current_alpha = 1.0
    elif harmonization_mode == "gaussian":
        current_z_style = torch.randn(1, style_channels, device=device)
        current_alpha = 1.0
    elif harmonization_mode == "zero":
        current_z_style = torch.zeros(1, style_channels, device=device)
        current_alpha = 1.0
    elif harmonization_mode == "original":
        current_z_style = None
        current_alpha = alpha
    else:
        raise ValueError(f"Mode d'harmonisation inconnu : {harmonization_mode}")

    def _predict(patch_src: torch.Tensor) -> torch.Tensor:
        patch_norm = model._normalize(patch_src)
        pred_norm = model.vae.harmonize(
            patch_norm,
            x_style_ref=None,
            z_style_fixed=current_z_style,
            alpha_style=current_alpha,
            sample_posterior=sample_posterior,
        )
        return model._denormalize(pred_norm)

    output_image = infer_volume_hann(
        subject=subject,
        predict_patch_fn=_predict,
        device=device,
        spatial_dims=spatial_dims,
        patch_size=patch_size,
        patch_overlap=patch_overlap,
        patch_batch_size=patch_batch_size,
        desc=f"VAE ({subject_name})",
    )
    output_image.save(pred_path)
    print(f"Sauvegarde : {pred_path}")


def main():
    parser = argparse.ArgumentParser(description="Inference dediee UnlearningVAE (NIfTI complets, sliding window + Hann)")
    parser.add_argument("-c", "--config-file", type=str, default="configs/unlearning/vae.yaml")
    parser.add_argument("-m", "--ckpt-path", type=str, default=DEFAULT_GAUSSIAN_CKPT, help="Checkpoint .ckpt a charger")
    parser.add_argument("--harmonization-mode", type=str, choices=["gaussian", "zero", "original"], default="gaussian")
    parser.add_argument("--style-key", type=str, default=None, help="Cle dans styles.pt (ex: global-median, nantes) ; prioritaire")
    parser.add_argument("--styles-dict", type=str, default="./data/style_embeddings/styles.pt")
    parser.add_argument("--global-gaussian-style", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sample-posterior", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--alpha", type=float, default=1.0, help="Facteur de style (uniquement si mode=original)")
    parser.add_argument("-f", "--filename", type=str, default=None, help="Suffixe de sortie harmonized-pet-<filename>.nii.gz")
    parser.add_argument("--manifest-csv", type=str, default=None, help="Surcharge optionnelle du manifest.csv")
    parser.add_argument("--domains", type=str, nargs="+", default=None, help="Domaines a inferer (ex: curie)")
    parser.add_argument("--eval-splits", type=str, nargs="+", default=["test"], help="Splits du manifest a inferer")
    parser.add_argument("-o", "--patch-overlap", type=int, nargs=3, default=None, help="Chevauchement (D, H, W) (defaut: patch_size // 2)")
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--override", action="store_true")
    args = parser.parse_args()

    config = OmegaConf.to_container(OmegaConf.load(args.config_file), resolve=True)
    set_seed(config.get("SEED", 101), workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.ckpt_path):
        raise FileNotFoundError(f"Checkpoint introuvable : {args.ckpt_path}")

    # Compatible strict=True avec tous les checkpoints existants (y compris le VAE Gaussien du 23 oct. 2026)
    model = UnlearningVAE.load_from_checkpoint(args.ckpt_path, strict=True, map_location=device)
    model.to(device).eval()

    spatial_dims = getattr(model.hparams, "spatial_dims", config.get("model", {}).get("spatial_dims", 3))
    style_channels = getattr(model.hparams, "style_channels", 256)

    global_z_style = None
    active_mode = args.harmonization_mode
    if args.style_key is not None:
        if not os.path.exists(args.styles_dict):
            raise FileNotFoundError(f"Fichier de styles introuvable : {args.styles_dict}")
        styles_dict = torch.load(args.styles_dict, map_location=device)
        if args.style_key not in styles_dict:
            raise KeyError(f"Cle '{args.style_key}' absente de {args.styles_dict}. Cles : {list(styles_dict.keys())}")
        global_z_style = styles_dict[args.style_key].to(device)
        if global_z_style.dim() == 1:
            global_z_style = global_z_style.unsqueeze(0)
        active_mode = "median" if args.style_key in ("global-median", "global_median") else args.style_key
    elif active_mode == "gaussian" and args.global_gaussian_style:
        global_z_style = torch.randn(1, style_channels, device=device)
    elif active_mode == "zero":
        global_z_style = torch.zeros(1, style_channels, device=device)

    out_suffix = args.filename
    if out_suffix is None:
        out_suffix = active_mode if args.sample_posterior else f"{active_mode}-no-reparametrize"

    dm_cfg = dict(config.get("datamodule", {}))
    use_cache = dm_cfg.pop("use_cache", False)
    if args.manifest_csv is not None:
        dm_cfg["manifest_csv"] = args.manifest_csv
    if args.domains is not None:
        dm_cfg["active_domains"] = args.domains
    dm_cfg["eval_splits"] = args.eval_splits

    # L'inference repart toujours des NIfTI complets originaux (stage="test" ne charge aucun .npy)
    datamodule = CachedUnlearningDataModule(**dm_cfg) if use_cache else MultiDomainUnlearningDataModule(**dm_cfg)
    datamodule.setup(stage="test")
    loader = datamodule.test_dataloader()
    if loader is None:
        raise RuntimeError("Aucun sujet a inferer (verifier active_domains / eval_splits / manifest_csv).")

    patch_size = tuple(dm_cfg.get("patch_size", [16, 64, 64]))
    patch_overlap = tuple(args.patch_overlap) if args.patch_overlap is not None else tuple(p // 2 for p in patch_size)
    print(
        f"Inference UnlearningVAE | Device={device} | ckpt={os.path.basename(args.ckpt_path)} | "
        f"mode={active_mode} | patch={patch_size} | overlap={patch_overlap} | sujets={len(loader)}"
    )

    for idx, batch in enumerate(loader, start=1):
        process_subject(
            model=model,
            batch=batch,
            device=device,
            curr_idx=idx,
            total_subjects=len(loader),
            spatial_dims=spatial_dims,
            harmonization_mode=active_mode,
            alpha=args.alpha,
            patch_size=patch_size,
            patch_overlap=patch_overlap,
            patch_batch_size=args.patch_batch_size,
            filename=out_suffix,
            override=args.override,
            z_style_fixed=global_z_style,
            sample_posterior=args.sample_posterior,
        )


if __name__ == "__main__":
    main()
