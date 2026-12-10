import torch
import torch.nn.functional as F

from src.logger.utils import plot_spectrogram
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def __init__(self, mel_spec, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.mel_spec = mel_spec
        self.use_amp = (
            self.config.trainer.get("use_amp", False) and self.device == "cuda"
        )

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]

        amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp)

        audio = batch["audio"]
        mel = self.mel_spec(audio.squeeze(1))
        with amp:
            audio_fake = self.model.generator(mel)
        audio_fake = audio_fake.float()[..., : audio.shape[-1]]
        batch["mel"] = mel
        batch["audio_fake"] = audio_fake

        if self.is_train:
            self.optimizer_d.zero_grad()
            with amp:
                real_scores, _ = self.model.discriminator(audio)
                fake_scores, _ = self.model.discriminator(audio_fake.detach())
                batch.update(self.criterion["d"](real_scores, fake_scores))
            batch["d_loss"].backward()
            self._clip_grad_norm(self.model.discriminator.parameters())
            metrics.update(
                "grad_norm_d",
                self._get_grad_norm(self.model.discriminator.parameters()),
            )
            self.optimizer_d.step()

            self.optimizer_g.zero_grad()
            mel_fake = self.mel_spec(audio_fake.squeeze(1))
            with amp:
                _, real_fmaps = self.model.discriminator(audio)
                fake_scores, fake_fmaps = self.model.discriminator(audio_fake)
                batch.update(
                    self.criterion["g"](
                        fake_scores, real_fmaps, fake_fmaps, mel, mel_fake
                    )
                )
            batch["g_loss"].backward()
            self._clip_grad_norm(self.model.generator.parameters())
            metrics.update(
                "grad_norm_g",
                self._get_grad_norm(self.model.generator.parameters()),
            )
            self.optimizer_g.step()
        else:
            mel_fake = self.mel_spec(audio_fake.squeeze(1))
            batch["mel_loss"] = F.l1_loss(mel_fake, mel)

        batch["mel_fake"] = mel_fake

        for loss_name in self.config.writer.loss_names:
            if loss_name in batch:
                metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        if self.writer is None:
            return

        sr = self.mel_spec.config.sr
        audio = batch["audio"][0].detach().cpu().squeeze(0)
        audio_fake = batch["audio_fake"][0].detach().cpu().squeeze(0)
        self.writer.add_audio("audio_real", audio, sample_rate=sr)
        self.writer.add_audio("audio_fake", audio_fake, sample_rate=sr)

        mel = batch["mel"][0].detach().cpu()
        mel_fake = batch["mel_fake"][0].detach().cpu()
        self.writer.add_image("mel_real", plot_spectrogram(mel))
        self.writer.add_image("mel_fake", plot_spectrogram(mel_fake))
