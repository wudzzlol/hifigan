import warnings
from pathlib import Path

import hydra
import torch
import torchaudio
from hydra.utils import instantiate

from src.transforms import MelSpectrogram, MelSpectrogramConfig
from src.utils.synthesis_utils import split_text

warnings.filterwarnings("ignore", category=UserWarning)


def load_generator(config, device):
    generator = instantiate(config.model.generator)
    weights = torch.load(config.synthesizer.checkpoint, map_location=device)
    generator.load_state_dict(weights)
    return generator.to(device).eval()


def load_acoustic_model(config, device):
    from speechbrain.inference.TTS import Tacotron2
    from speechbrain.utils.fetching import LocalStrategy

    return Tacotron2.from_hparams(
        source=config.acoustic_model.source,
        savedir=config.acoustic_model.savedir,
        local_strategy=LocalStrategy.COPY,
        run_opts={"device": device},
    )


def get_items(config):
    if config.synthesizer.text is not None:
        return [{"id": "cli_text", "text": config.synthesizer.text}]
    if config.dataset.data_dir is not None:
        return instantiate(config.dataset)
    raise ValueError("Provide synthesizer.text or dataset.data_dir")


@torch.no_grad()
def text_to_audio(text, tacotron2, generator, max_chunk_chars, device):
    chunks = []
    for chunk in split_text(text, max_chunk_chars):
        mel, _, _ = tacotron2.encode_text(chunk)
        chunks.append(generator(mel.to(device)))
    return torch.cat(chunks, dim=-1).squeeze(0)


@torch.no_grad()
def resynthesize_audio(audio, mel_spec, generator, device):
    mel = mel_spec(audio.to(device))
    return generator(mel).squeeze(0)


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    torch.manual_seed(config.synthesizer.seed)

    if config.synthesizer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.synthesizer.device

    generator = load_generator(config, device)
    items = get_items(config)

    mel_spec = MelSpectrogram(MelSpectrogramConfig()).to(device)
    sample_rate = mel_spec.config.sr

    resynthesize = config.synthesizer.resynthesize
    tacotron2 = None if resynthesize else load_acoustic_model(config, device)

    output_dir = Path(config.synthesizer.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        if resynthesize:
            if "audio" not in item:
                print(f"Skip {item['id']}: no ground-truth audio for resynthesis")
                continue
            audio = resynthesize_audio(item["audio"], mel_spec, generator, device)
        else:
            audio = text_to_audio(
                item["text"],
                tacotron2,
                generator,
                config.acoustic_model.max_chunk_chars,
                device,
            )

        save_path = output_dir / f"{item['id']}.wav"
        torchaudio.save(str(save_path), audio.cpu(), sample_rate)
        print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
