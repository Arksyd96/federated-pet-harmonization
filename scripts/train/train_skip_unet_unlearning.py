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
from pet_harmonization.models.skip_unet_unlearning import SkipUNet, SkipUNetUnlearning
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
        save_dir = os.path.join(os.path.curdir, config.get("dir_name", "runs/skip-unet"), timestamp)
        os.makedirs(save_dir, exist_ok=True)
        OmegaConf.save(config, os.path.join(save_dir, "config.yaml"))
        wb_logger = WandbLogger(
            project=config.get("project_name", "federated-pet"),
            name=config.get("name", "Skip-UNet-Unlearning"),
            save_dir=save_dir,
            config=config,
        )
    else:
        save_dir = "./runs/temporary_skip_unet/"
        os.makedirs(save_dir, exist_ok=True)
        wb_logger = False
        logger.info("Mode DEBUG activé : aucun logging WandB.")

    dm_cfg = dict(config.get("datamodule", {}))
    use_cache = dm_cfg.pop("use_cache", False)
    datamodule = CachedUnlearningDataModule(**dm_cfg) if use_cache else MultiDomainUnlearningDataModule(**dm_cfg)
    model = SkipUNet(**config.get("model", {}))

    if args.resume_checkpoint:
        logger.info(f"Reprise depuis : {args.resume_checkpoint}")
        pipeline = SkipUNetUnlearning.load_from_checkpoint(
            args.resume_checkpoint, model=model, strict=False, **config.get("pipeline", {})
        )
    else:
        pipeline = SkipUNetUnlearning(model=model, **config.get("pipeline", {}))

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

    logger.info("Lancement de l'entraînement Skip-UNet Unlearning.")
    trainer.fit(pipeline, datamodule=datamodule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement Skip-UNet + Unlearning multi-échelles")
    parser.add_argument("-c", "--config-file", type=str, default="configs/unlearning/skip_unet.yaml")
    parser.add_argument("-d", "--debug", action="store_true", help="Mode debug sans WandB")
    parser.add_argument("-r", "--resume-checkpoint", type=str, default=None, help="Checkpoint de reprise")
    args = parser.parse_args()

    if not os.path.exists(args.config_file):
        raise FileNotFoundError(f"Config introuvable : {args.config_file}")
    main(args)
