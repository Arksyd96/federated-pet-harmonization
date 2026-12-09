import resource
try:
    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (4096, rlimit[1]))
except Exception:
    pass

import argparse
import logging
import os
from datetime import datetime

import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.trainer import Trainer

from pet_harmonization.data import CachedUnlearningDataModule, MultiDomainUnlearningDataModule
from pet_harmonization.models.output_unet_unlearning import OutputUNet, OutputUNetUnlearning
from pet_harmonization.utils import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

torch.set_float32_matmul_precision("high")
torch.multiprocessing.set_sharing_strategy("file_system")


def main(args):
    config = OmegaConf.to_container(OmegaConf.load(args.config_file), resolve=True)
    if config.get("WANDB_API_KEY"):
        os.environ["WANDB_API_KEY"] = str(config["WANDB_API_KEY"])

    set_seed(config.get("SEED", 42), workers=True)

    if not args.debug:
        timestamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
        save_dir = os.path.join(os.path.curdir, config.get("dir_name", "runs/output-unet-unlearning-3d"), timestamp)
        os.makedirs(save_dir, exist_ok=True)
        OmegaConf.save(config, os.path.join(save_dir, "config.yaml"))
        wb_logger = WandbLogger(
            project=config.get("project_name", "federated-pet"),
            name=config.get("name", "Output-UNet-Unlearning"),
            save_dir=save_dir,
            config=config,
        )
    else:
        save_dir = "./runs/temporary_output_unet/"
        os.makedirs(save_dir, exist_ok=True)
        wb_logger = False
        logger.info("Mode DEBUG active : aucun logging WandB.")

    dm_cfg = dict(config.get("datamodule", {}))
    use_cache = dm_cfg.pop("use_cache", False)
    datamodule = CachedUnlearningDataModule(**dm_cfg) if use_cache else MultiDomainUnlearningDataModule(**dm_cfg)

    model = OutputUNet(**config.get("model", {}))
    pipeline = OutputUNetUnlearning(model=model, **config.get("pipeline", {}))

    if args.init_weights:
        assert not args.resume_checkpoint, "Ne pas combiner --init-weights et --resume-checkpoint."
        logger.info(f"Initialisation des poids seuls (optimiseurs frais) depuis : {args.init_weights}")
        ckpt_data = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        state = ckpt_data["state_dict"] if "state_dict" in ckpt_data else ckpt_data
        pipeline.load_state_dict(state, strict=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(save_dir, "checkpoints"),
            **config.get("model_checkpoint", {}),
        )
    ]
    if not args.debug:
        callbacks.append(LearningRateMonitor(logging_interval="step"))

    trainer = Trainer(
        logger=wb_logger,
        default_root_dir=save_dir,
        callbacks=callbacks,
        **config.get("trainer", {}),
    )

    if args.resume_checkpoint:
        logger.info(f"Reprise exacte (poids + optimiseurs + epoch) depuis : {args.resume_checkpoint}")
    logger.info("Lancement de l'entrainement Output-UNet Unlearning (image-level).")
    trainer.fit(pipeline, datamodule=datamodule, ckpt_path=args.resume_checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrainement Output-UNet + Unlearning image-level (PatchResNet3D + Rad27)")
    parser.add_argument("-c", "--config-file", type=str, default="configs/unlearning/output_unet.yaml")
    parser.add_argument("-d", "--debug", action="store_true", help="Mode debug sans WandB")
    parser.add_argument("-r", "--resume-checkpoint", type=str, default=None, help="Checkpoint de reprise exacte")
    parser.add_argument("--init-weights", type=str, default=None, help="Initialise uniquement les poids (ex: stage1_final.ckpt) avec optimiseurs frais")
    args = parser.parse_args()

    if not os.path.exists(args.config_file):
        raise FileNotFoundError(f"Config introuvable : {args.config_file}")
    main(args)
