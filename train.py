import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.transforms import MelSpectrogram, MelSpectrogramConfig
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="hifigan")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    torch.backends.cudnn.benchmark = True

    dataloaders, batch_transforms = get_dataloaders(config, device)

    model = instantiate(config.model).to(device)
    logger.info(model)

    mel_spec = MelSpectrogram(MelSpectrogramConfig()).to(device)

    loss_function = {
        "d": instantiate(config.loss_function.discriminator).to(device),
        "g": instantiate(config.loss_function.generator).to(device),
    }
    metrics = instantiate(config.metrics)

    optimizer_g = instantiate(config.optimizer_g, params=model.generator.parameters())
    optimizer_d = instantiate(
        config.optimizer_d, params=model.discriminator.parameters()
    )
    lr_scheduler_g = instantiate(config.lr_scheduler_g, optimizer=optimizer_g)
    lr_scheduler_d = instantiate(config.lr_scheduler_d, optimizer=optimizer_d)

    epoch_len = config.trainer.get("epoch_len")

    trainer = Trainer(
        model=model,
        criterion=loss_function,
        metrics=metrics,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d,
        lr_scheduler_g=lr_scheduler_g,
        lr_scheduler_d=lr_scheduler_d,
        mel_spec=mel_spec,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()
