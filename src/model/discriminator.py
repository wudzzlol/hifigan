from torch import nn

from src.model.mpd import MPD
from src.model.msd import MSD


class Discriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()

        self.mpd = MPD(periods=periods)
        self.msd = MSD()

    def forward(self, x):
        mpd_scores, mpd_fmaps = self.mpd(x)
        msd_scores, msd_fmaps = self.msd(x)
        all_scores, all_fmaps = mpd_scores + msd_scores, mpd_fmaps + msd_fmaps
        return all_scores, all_fmaps
