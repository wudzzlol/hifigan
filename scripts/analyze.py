import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torchaudio

from src.transforms import MelSpectrogram, MelSpectrogramConfig

plt.switch_backend("agg")

N_FFT = 1024
HOP = 256
HF_BAND = (8000, 11025)


def load_audio(path, sr):
    audio, orig_sr = torchaudio.load(path)
    audio = audio.mean(dim=0, keepdim=True)
    if orig_sr != sr:
        audio = torchaudio.functional.resample(audio, orig_sr, sr)
    return audio


def log_power_stft(audio):
    spec = torch.stft(
        audio.squeeze(0),
        n_fft=N_FFT,
        hop_length=HOP,
        window=torch.hann_window(N_FFT),
        return_complex=True,
    )
    return 10 * torch.log10(spec.abs().pow(2).clamp(min=1e-10))


def hf_energy_ratio(audio, sr):
    power = (
        torch.stft(
            audio.squeeze(0),
            n_fft=N_FFT,
            hop_length=HOP,
            window=torch.hann_window(N_FFT),
            return_complex=True,
        )
        .abs()
        .pow(2)
    )
    freqs = torch.linspace(0, sr / 2, power.shape[0])
    band = (freqs >= HF_BAND[0]) & (freqs <= HF_BAND[1])
    return (power[band].sum() / power.sum()).item()


def compare_aligned(gt, gen, mel_spec, sr):
    length = min(gt.shape[-1], gen.shape[-1])
    gt, gen = gt[..., :length], gen[..., :length]
    mel_l1 = (mel_spec(gt) - mel_spec(gen)).abs().mean().item()
    lsd = (log_power_stft(gt) - log_power_stft(gen)).pow(2).mean(dim=0).sqrt()
    return {
        "mel_l1": mel_l1,
        "lsd_db": lsd.mean().item(),
        "hf_share_gt": hf_energy_ratio(gt, sr),
        "hf_share_gen": hf_energy_ratio(gen, sr),
    }


def compare_unaligned(gt, gen, sr):
    return {
        "dur_gt": gt.shape[-1] / sr,
        "dur_gen": gen.shape[-1] / sr,
        "hf_share_gt": hf_energy_ratio(gt, sr),
        "hf_share_gen": hf_energy_ratio(gen, sr),
    }


def plot_pair(gt, gen, mel_spec, sr, title, save_path, aligned):
    n_rows = 4 if aligned else 3
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.2 * n_rows))
    fig.suptitle(title)

    for col, (name, audio) in enumerate([("ground truth", gt), ("generated", gen)]):
        t = torch.arange(audio.shape[-1]) / sr
        axes[0, col].plot(t.numpy(), audio.squeeze(0).numpy(), linewidth=0.3)
        axes[0, col].set_title(f"{name}: waveform")
        axes[0, col].set_xlabel("time, s")
        axes[0, col].set_ylim(-1, 1)

        mel = mel_spec(audio).squeeze(0).numpy()
        axes[1, col].imshow(mel, aspect="auto", origin="lower", vmin=-11.5, vmax=2)
        axes[1, col].set_title(f"{name}: log-mel")

        stft = log_power_stft(audio).numpy()
        axes[2, col].imshow(
            stft,
            aspect="auto",
            origin="lower",
            vmin=-100,
            vmax=20,
            extent=[0, stft.shape[1] * HOP / sr, 0, sr / 2],
        )
        axes[2, col].axhline(8000, color="red", linewidth=0.8, linestyle="--")
        axes[2, col].set_title(f"{name}: STFT, dB (red: mel f_max = 8 kHz)")
        axes[2, col].set_ylabel("Hz")

    if aligned:
        length = min(gt.shape[-1], gen.shape[-1])
        gt_mel = mel_spec(gt[..., :length]).squeeze(0)
        gen_mel = mel_spec(gen[..., :length]).squeeze(0)
        im = axes[3, 0].imshow(
            (gt_mel - gen_mel).abs().numpy(),
            aspect="auto",
            origin="lower",
            vmin=0,
            vmax=3,
        )
        axes[3, 0].set_title("|log-mel difference|")
        fig.colorbar(im, ax=axes[3, 0])

        center = int(gt[..., :length].abs().squeeze(0).argmax())
        start = max(0, center - int(0.015 * sr))
        end = min(length, center + int(0.015 * sr))
        t = torch.arange(start, end) / sr
        axes[3, 1].plot(
            t.numpy(), gt.squeeze(0)[start:end].numpy(), label="ground truth"
        )
        axes[3, 1].plot(
            t.numpy(), gen.squeeze(0)[start:end].numpy(), label="generated", alpha=0.8
        )
        axes[3, 1].set_title("waveform zoom (30 ms around the peak)")
        axes[3, 1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare generated and real audio")
    parser.add_argument(
        "--pairs",
        type=str,
        nargs="+",
        required=True,
        help="NAME:GT_DIR:GEN_DIR:aligned|unaligned "
        "(aligned for resynthesis, unaligned for full TTS)",
    )
    parser.add_argument("--output", type=str, default="analysis")
    parser.add_argument("--max_plots", type=int, default=3)
    args = parser.parse_args()

    mel_spec = MelSpectrogram(MelSpectrogramConfig())
    sr = mel_spec.config.sr
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for pair in args.pairs:
        name, gt_dir, gen_dir, mode = pair.split(":")
        aligned = mode == "aligned"
        rows = []
        for i, gen_path in enumerate(sorted(Path(gen_dir).glob("*.wav"))):
            gt_path = Path(gt_dir) / gen_path.name
            if not gt_path.exists():
                continue
            gt = load_audio(gt_path, sr)
            gen = load_audio(gen_path, sr)

            with torch.no_grad():
                if aligned:
                    metrics = compare_aligned(gt, gen, mel_spec, sr)
                else:
                    metrics = compare_unaligned(gt, gen, sr)
                if i < args.max_plots:
                    plot_pair(
                        gt,
                        gen,
                        mel_spec,
                        sr,
                        f"{name}: {gen_path.stem}",
                        output_dir / f"{name}_{gen_path.stem}.png",
                        aligned,
                    )
            rows.append({"id": gen_path.stem, **metrics})

        if not rows:
            print(f"{name}: no matching files")
            continue

        with open(output_dir / f"{name}_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        print(f"{name} ({len(rows)} utterances)")
        for key in rows[0]:
            if key == "id":
                continue
            values = torch.tensor([row[key] for row in rows])
            print(f"{key} {values.mean().item()} +- {values.std().item()}")


if __name__ == "__main__":
    main()
