import argparse
from pathlib import Path

import gdown

ROOT_PATH = Path(__file__).absolute().resolve().parent.parent
GENERATOR_FILE_ID = "14O4HNln6A_B926kOOgspqIVC7XkVUNTb"


def main():
    parser = argparse.ArgumentParser(description="Download HiFi-GAN generator weights")
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT_PATH / "generator.pth"),
        help="path to save generator weights",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    if output_path.exists():
        print(f"Checkpoint already exists at {output_path}, skipping")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=GENERATOR_FILE_ID, output=str(output_path), quiet=False)
    print(f"Done: {output_path}")


if __name__ == "__main__":
    main()
