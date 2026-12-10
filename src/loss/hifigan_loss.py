import torch
import torch.nn.functional as F
from torch import nn


class DiscriminatorLoss(nn.Module):
    def forward(self, real_scores, fake_scores):
        loss = 0
        for real, fake in zip(real_scores, fake_scores):
            loss += F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(
                fake, torch.zeros_like(fake)
            )

        return {"d_loss": loss}


class GeneratorLoss(nn.Module):
    def __init__(self, lambda_fm=2, lambda_mel=45):
        super().__init__()

        self.lambda_fm = lambda_fm
        self.lambda_mel = lambda_mel

    def forward(self, fake_scores, real_fmaps, fake_fmaps, real_mel, fake_mel):
        adv_loss = 0
        for fake in fake_scores:
            adv_loss += F.mse_loss(fake, torch.ones_like(fake))

        fmap_loss = 0
        for real_disc, fake_disc in zip(real_fmaps, fake_fmaps):
            for real_layer, fake_layer in zip(real_disc, fake_disc):
                real = real_layer.detach()
                fmap_loss += F.l1_loss(real, fake_layer)

        mel_loss = F.l1_loss(real_mel, fake_mel)

        return {
            "g_loss": adv_loss
            + self.lambda_fm * fmap_loss
            + self.lambda_mel * mel_loss,
            "adv_loss": adv_loss,
            "fm_loss": fmap_loss,
            "mel_loss": mel_loss,
        }
