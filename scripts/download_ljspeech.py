import argparse
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm

URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
ROOT_PATH = Path(__file__).absolute().resolve().parent.parent


def download(url, path, chunk_size=1024 * 1024):
    print(f"Downloading {url} -> {path}")
    with urllib.request.urlopen(url) as response, open(path, "wb") as f:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024) as pbar:
            while chunk := response.read(chunk_size):
                f.write(chunk)
                pbar.update(len(chunk))


def extract(archive_path, out_dir):
    print(f"Extracting {archive_path} -> {out_dir}")
    with tarfile.open(archive_path, "r:bz2") as tar:
        tar.extractall(out_dir)


def main():
    parser = argparse.ArgumentParser(description="Download LJSpeech dataset")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(ROOT_PATH / "data"),
        help="directory to put LJSpeech-1.1 into",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    target_dir = data_dir / "LJSpeech-1.1"

    if (target_dir / "metadata.csv").exists():
        print(f"LJSpeech already exists at {target_dir}, skipping")
        return

    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "LJSpeech-1.1.tar.bz2"

    if not archive_path.exists():
        download(URL, archive_path)
    extract(archive_path, data_dir)
    archive_path.unlink()

    print(f"Done: {target_dir}")


if __name__ == "__main__":
    main()
