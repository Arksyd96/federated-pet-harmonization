import argparse
import os
import torch
import torchio as tio
from omegaconf import OmegaConf

from pet_harmonization.data import CachedUnlearningDataModule, MultiDomainUnlearningDataModule
from pet_harmonization.models.output_unet_unlearning import OutputUNet, OutputUNetUnlearning
from pet_harmonization.utils import infer_volume_hann, set_seed


def process_subject(
    pipeline: OutputUNetUnlearning,
    batch: dict,
    device: torch.device,
    curr_idx: int,
    total_subjects: int,
    spatial_dims: int,
    patch_size: tuple,
    patch_overlap: tuple,
    patch_batch_size: int,
    filename: str,
    override: bool,
):
    subject = tio.utils.get_subjects_from_batch(batch)[0]
    subject_name = subject["subject_name"]
    subj_out_dir = batch["subject_path"][0]
    pred_path = os.path.join(subj_out_dir, f"harmonized-pet-{filename}.nii.gz")

    print(f"\n[{curr_idx}/{total_subjects}] Sujet : {subject_name}")
    if os.path.exists(pred_path) and not override:
        print(f"Skip : {os.path.basename(pred_path)} existe deja.")
        return

    def _predict(patch_src: torch.Tensor) -> torch.Tensor:
        return pipeline._denormalize(pipeline.model(pipeline._normalize(patch_src)))

    output_image = infer_volume_hann(
        subject=subject,
        predict_patch_fn=_predict,
        device=device,
        spatial_dims=spatial_dims,
        patch_size=patch_size,
        patch_overlap=patch_overlap,
        patch_batch_size=patch_batch_size,
        desc=f"Output-UNet ({subject_name})",
    )
    output_image.save(pred_path)
    print(f"Sauvegarde : {pred_path}")


def main():
    parser = argparse.ArgumentParser(description="Inference dediee Output-UNet Unlearning (sliding window + Hann)")
    parser.add_argument("-c", "--config-file", type=str, default="configs/unlearning/output_unet.yaml")
    parser.add_argument("-m", "--ckpt-path", type=str, required=True)
    parser.add_argument("-f", "--filename", type=str, default="output-unet", help="Suffixe de sortie harmonized-pet-<filename>.nii.gz")
    parser.add_argument("--manifest-csv", type=str, default=None, help="Surcharge optionnelle du manifest.csv")
    parser.add_argument("--domains", type=str, nargs="+", default=None, help="Domaines a inferer (ex: curie)")
    parser.add_argument("--eval-splits", type=str, nargs="+", default=["test"], help="Splits du manifest a inferer")
    parser.add_argument("-o", "--patch-overlap", type=int, nargs=3, default=None, help="Chevauchement (D, H, W) (defaut : patch_size // 2)")
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--override", action="store_true")
    args = parser.parse_args()

    config = OmegaConf.to_container(OmegaConf.load(args.config_file), resolve=True)
    set_seed(config.get("SEED", 42), workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = config.get("model", {})
    spatial_dims = model_cfg.get("spatial_dims", 3)
    model = OutputUNet(**model_cfg)
    pipeline = OutputUNetUnlearning.load_from_checkpoint(
        args.ckpt_path, model=model, strict=True, map_location=device, **config.get("pipeline", {})
    )
    pipeline.to(device).eval()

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
    print(f"Inference Output-UNet | Device={device} | patch_size={patch_size} | overlap={patch_overlap} | sujets={len(loader)}")

    for idx, batch in enumerate(loader, start=1):
        process_subject(
            pipeline=pipeline,
            batch=batch,
            device=device,
            curr_idx=idx,
            total_subjects=len(loader),
            spatial_dims=spatial_dims,
            patch_size=patch_size,
            patch_overlap=patch_overlap,
            patch_batch_size=args.patch_batch_size,
            filename=args.filename,
            override=args.override,
        )


if __name__ == "__main__":
    main()
