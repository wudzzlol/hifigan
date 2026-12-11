import argparse
from pathlib import Path

import torch

ROOT_PATH = Path(__file__).absolute().resolve().parent.parent
GENERATOR_PREFIX = "generator."


def export_generator(checkpoint_path, output_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]

    generator_state_dict = {
        key[len(GENERATOR_PREFIX) :]: value
        for key, value in state_dict.items()
        if key.startswith(GENERATOR_PREFIX)
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(generator_state_dict, output_path)
    print(f"Saved {len(generator_state_dict)} generator tensors to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export HiFi-GAN generator")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(ROOT_PATH / "saved" / "hifigan_v1_final" / "model_best.pth"),
        help="path to the full training checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT_PATH / "generator.pth"),
        help="path to save generator weights",
    )
    args = parser.parse_args()

    export_generator(Path(args.checkpoint), Path(args.output))


if __name__ == "__main__":
    main()
