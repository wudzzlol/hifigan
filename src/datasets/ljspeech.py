import random
from pathlib import Path

import torch.nn.functional as F
import torchaudio

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH


class LjDataset(BaseDataset):
    def __init__(
        self,
        data_dir=None,
        part="train",
        val_size=100,
        segment_size=8192,
        *args,
        **kwargs,
    ):
        index = []

        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "LJSpeech-1.1"

        self.data_dir = Path(data_dir)
        metadata_path = self.data_dir / "metadata.csv"
        if not metadata_path.exists():
            raise FileNotFoundError(f"metadata.csv not found: {metadata_path}")

        with open(metadata_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                index.append(
                    {
                        "path": str(self.data_dir / "wavs" / f"{parts[0]}.wav"),
                        "text": parts[2],
                    }
                )

        self.part = part

        if self.part == "train":
            index = index[: len(index) - val_size]
        elif self.part == "val":
            index = index[len(index) - val_size :]
        else:
            raise ValueError(f"Wrong part: {self.part}. Expected train or val")

        self.segment_size = segment_size

        super().__init__(index, *args, **kwargs)

    def __getitem__(self, ind):
        data_dict = self._index[ind]
        path = data_dict["path"]
        text = data_dict["text"]
        audio, _ = torchaudio.load(path)
        if self.segment_size is not None:
            if audio.shape[-1] < self.segment_size:
                audio = F.pad(audio, (0, self.segment_size - audio.shape[-1]))
            else:
                start = random.randint(0, audio.shape[-1] - self.segment_size)
                audio = audio[:, start : start + self.segment_size]
        instance_data = {"audio": audio, "path": path, "text": text}
        instance_data = self.preprocess_data(instance_data)
        return instance_data

    @staticmethod
    def _assert_index_is_valid(index):
        """
        Check the structure of the index and ensure it satisfies the desired
        conditions.

        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                path to audio and text.
        """
        for entry in index:
            assert "path" in entry, (
                "Each dataset item should include field 'path'" " - path to audio file."
            )
