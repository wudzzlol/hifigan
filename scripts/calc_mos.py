import argparse
from pathlib import Path

import torch
import torchaudio

UTMOS_REPO = "tarepan/SpeechMOS:v1.2.0"
UTMOS_MODEL = "utmos22_strong"


def load_mos_model(device):
    predictor = torch.hub.load(UTMOS_REPO, UTMOS_MODEL, trust_repo=True)
    return predictor.to(device).eval()


@torch.no_grad()
def calc_mos(audio_dir, predictor, device):
    scores = {}
    for path in sorted(audio_dir.glob("*.wav")):
        wave, sr = torchaudio.load(path)
        wave = wave.mean(dim=0, keepdim=True).to(device)
        scores[path.stem] = predictor(wave, sr).item()
    return scores


def print_scores(name, scores):
    values = torch.tensor(list(scores.values()))
    print(name)
    for utt_id, score in scores.items():
        print(f"{utt_id} {score}")
    std = values.std().item() if len(values) > 1 else 0.0
    print(f"{'MEAN'} {values.mean().item()} +- {std}")


def main():
    parser = argparse.ArgumentParser(description="Neural MOS (UTMOS22) for wav files")
    parser.add_argument(
        "--dirs",
        type=str,
        nargs="+",
        required=True,
        help="directories with wav files to evaluate",
    )
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    predictor = load_mos_model(device)
    for audio_dir in args.dirs:
        audio_dir = Path(audio_dir)
        scores = calc_mos(audio_dir, predictor, device)
        if not scores:
            print(f"{audio_dir}: no wav files found")
            continue
        print_scores(str(audio_dir), scores)


if __name__ == "__main__":
    main()
