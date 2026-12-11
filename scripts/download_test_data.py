import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import yadisk

ROOT_PATH = Path(__file__).absolute().resolve().parent.parent
DEFAULT_URL = "https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww"


def find_dataset_root(directory):
    for path in sorted(directory.rglob("transcriptions")):
        if path.is_dir() and "__MACOSX" not in path.parts:
            return path.parent
    raise FileNotFoundError(f"No 'transcriptions' folder found in {directory}")


def download_dataset(url, output_dir):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        archive_path = tmp_dir / "dataset.zip"

        print(f"Downloading {url}")
        yadisk.Client().download_public(url, str(archive_path))

        print("Extracting archive")
        extract_dir = tmp_dir / "extracted"
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(extract_dir)

        dataset_root = find_dataset_root(extract_dir)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dataset_root), str(output_dir))


def main():
    parser = argparse.ArgumentParser(
        description="Download a test dataset (zip) from a public Yandex Disk link"
    )
    parser.add_argument(
        "--url", type=str, default=DEFAULT_URL, help="public Yandex Disk link"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT_PATH / "data" / "test_data"),
        help="directory to place the dataset into",
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    download_dataset(args.url, output_dir)

    n_texts = len(list((output_dir / "transcriptions").glob("*.txt")))
    print(f"Done: {output_dir} ({n_texts} transcriptions)")


if __name__ == "__main__":
    main()
