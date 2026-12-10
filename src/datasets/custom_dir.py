from pathlib import Path

import torchaudio

from src.datasets.base_dataset import BaseDataset


class CustomDirDataset(BaseDataset):
    def __init__(self, data_dir, target_sr=22050, *args, **kwargs):
        self.data_dir = Path(data_dir)
        self.target_sr = target_sr
        transc_path = self.data_dir / "transcriptions"

        if not transc_path.exists():
            raise FileNotFoundError(f"transcriptions not found: {transc_path}")

        index = []

        for path in sorted(transc_path.iterdir()):
            data = {}
            if path.suffix == ".txt":
                name = path.stem
                data["id"] = name
                audio_path = self.data_dir / "gt_audio" / f"{name}.wav"
                if audio_path.exists():
                    data["audio_path"] = str(audio_path)
                else:
                    data["audio_path"] = None
                with open(path, encoding="utf-8") as f:
                    data["text"] = f.read().strip()
                index.append(data)

        super().__init__(index, *args, **kwargs)

    def __getitem__(self, ind):
        data_dict = self._index[ind]
        file_id = data_dict["id"]
        text = data_dict["text"]
        audio_path = data_dict["audio_path"]
        instance_data = {"text": text, "id": file_id}
        if audio_path is not None:
            audio, sr = torchaudio.load(audio_path)
            audio = audio.mean(dim=0, keepdim=True)
            if sr != self.target_sr:
                audio = torchaudio.functional.resample(audio, sr, self.target_sr)
            instance_data["audio"] = audio
        instance_data = self.preprocess_data(instance_data)
        return instance_data

    @staticmethod
    def _assert_index_is_valid(index):
        """
        Check the structure of the index and ensure it satisfies the desired
        conditions.

        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has utterance id, transcription text
                and optional path to ground-truth audio.
        """
        for entry in index:
            assert "id" in entry, (
                "Each dataset item should include field 'id'"
                " - utterance id (transcription file name without extension)."
            )
            assert "text" in entry, (
                "Each dataset item should include field 'text'"
                " - transcription to synthesize."
            )
